import { createApi } from "./api.js";
import { Thumbs } from "./thumbs.js";
import { clipInfo, drawScope } from "./scope.js";
import * as F from "./format.js";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const h = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const icon = (id) => `<svg><use href="#${id}"/></svg>`;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const flash = (el, cls, ms = 700) => { el.classList.remove(cls); void el.offsetWidth; el.classList.add(cls); setTimeout(() => el.classList.remove(cls), ms); };

const ui = {
  st: null, sel: new Set(), faceSel: new Set(), anchor: null,
  rAsked: new Set(), rSig: null, rTimer: 0,
  tab: (() => { try { return localStorage.getItem("sb.tab") || "exp"; } catch { return "exp"; } })(),
  src: (() => { try { return localStorage.getItem("sb.src") === "resolve" ? "resolve" : "sb"; } catch { return "sb"; } })(), filter: "all", scope: "cut", compare: false, size: "m",
  view: "cut", sort: "time", edge: null, pairs: new Map(), pairList: [],
  cards: new Map(), chips: new Map(), byId: new Map(), groups: new Map(),
  entered: false, hadJob: false, railSig: "", lastValue: null, lastTarget: "", pop: null,
};
let api;
const thumbs = new Thumbs();
const stored = (k, d) => { try { return localStorage.getItem(k) ?? d; } catch { return d; } };
const keep = (k, v) => { try { localStorage.setItem(k, v); } catch { /* 저장 못 해도 동작은 같다 */ } };
ui.scopeMode = ["off", "wave", "parade", "vector"].includes(stored("sb.scope", "wave")) ? stored("sb.scope", "wave") : "wave";
ui.clip = stored("sb.clip", "0") === "1";
thumbs.setClip(ui.clip);
const app = $("#app");

/* ────────────────────────────────────────────────────── 상태 */
async function boot() {
  buildTape();
  wire();
  api = await createApi();
  api.onEvent(onEvent);
  apply(await api.state());
  requestAnimationFrame(() => app.classList.remove("is-booting"));
  if (api.demo) setTimeout(() => toast("합성 영상으로 도는 미리보기입니다. 자동 매칭을 눌러 보세요"), 1400);
}

let refreshTimer = 0;
function onEvent(ev) {
  if (ev.type === "state") {
    clearTimeout(refreshTimer);
    refreshTimer = setTimeout(async () => apply(await api.state()), 40);
  } else if (ev.type === "toast") {
    toast(ev.text, ev.level);
  } else if (ev.type === "push") {
    apply(ev.state);
  }
}

async function act(name, body) {
  try {
    const r = await api.post(name, body);
    if (r && r.state) apply(r.state);
    if (r && r.ok === false && r.error) toast(r.error, "error");
    return r;
  } catch {
    toast("앱과 연결이 끊겼습니다. 다시 실행해 주세요", "error");
    return null;
  }
}

function apply(st) {
  if (!st) return;
  if (ui.st && st.version < ui.st.version && st.conn.project_id === ui.st.conn.project_id) return;
  ui.st = st;
  ui.byId = new Map(st.cuts.map((c) => [c.id, c]));
  ui.groups = new Map(st.groups.map((g) => [g.id, g]));
  for (const id of [...ui.sel]) if (!ui.byId.has(id)) ui.sel.delete(id);
  if (ui.filter !== "all" && ui.filter !== "none" && !ui.groups.has(ui.filter)) ui.filter = "all";
  if (ui.filter === "none" && !st.cuts.some((c) => !c.group)) ui.filter = "all";
  // Resolve 에서 재생헤드를 옮겼다: 그 컷을 고른다 (Resolve 로 다시 보내지 않는다)
  // 무언가를 입력 · 끌고 있을 때는 고른 컷을 바꾸지 않는다 (그룹 이름을 쓰다가 패널이 바뀌지 않게)
  const typing = /^(input|textarea|select)$/i.test((document.activeElement || {}).tagName || "");
  const ph = st.playhead, follow = ph && ui.phSeq != null && ph.seq !== ui.phSeq && ph.id && ui.byId.has(ph.id) && !ui.pop && !ui.menu
    && !typing && !ui.dragging;
  if (ph) ui.phSeq = ph.seq;
  if (follow && !(ui.sel.size === 1 && ui.sel.has(ph.id))) {
    const c = ui.byId.get(ph.id);
    if (!inFilter(c)) { ui.filter = "all"; ui.railSig = ""; }
    ui.sel = new Set([ph.id]);
    ui.anchor = ph.id;
    ui.edge = null;
    clearTimeout(gotoTimer);
    render();
    requestAnimationFrame(() => ui.cards.get(ph.id)?.el.scrollIntoView({ block: "nearest", behavior: "smooth" }));
    return;
  }
  render();
}

const inFilter = (c) => ui.filter === "all" || (ui.filter === "none" ? !c.group : c.group === ui.filter);
const visibleCuts = () => ui.st.cuts.filter(inFilter);
const selCuts = () => ui.st.cuts.filter((c) => ui.sel.has(c.id));
const selKeys = () => [...new Set(selCuts().map((c) => c.key))];
const hasAuto = (c) => !!c.auto && !["none", "excluded"].includes(c.auto.method);
const isSuggestion = (c) => hasAuto(c) && !c.total.use_exp && !c.excluded && !c.locked && !["ref", "median"].includes(c.auto.method);

function activeGroup() {
  if (ui.groups.has(ui.filter)) return ui.groups.get(ui.filter);
  const gs = new Set(selCuts().map((c) => c.group));
  if (gs.size === 1) { const g = [...gs][0]; return g ? ui.groups.get(g) : null; }
  return null;
}

function mode() {
  const n = ui.sel.size, g = activeGroup();
  if (!n) return g && ui.groups.has(ui.filter) ? "group" : "none";
  return ui.scope === "group" && g ? "group" : "cut";
}

/* ────────────────────────────────────────────────────── 그리기 */
function render() {
  renderBar();
  renderRail();
  renderEmpty();
  if (ui.view === "edge") renderPairs(); else renderGrid();
  renderWedge();
  renderMeter();
  renderAdj();
  queueScope();
  if (!ui.entered && ui.st.cuts.length) {
    ui.entered = true;
    app.classList.add("is-entering");
    setTimeout(() => app.classList.remove("is-entering"), 1500);
  }
}

function renderBar() {
  const st = ui.st, c = st.conn;
  const status = c.status === "demo" ? "connected" : c.status;
  $("#conn").dataset.status = status;
  $("#conn").title = { connected: "Resolve 에 연결됨", connecting: "연결하는 중", error: "연결 실패", disconnected: "연결 안 됨" }[status] || "";
  $("#where-project").textContent = c.project || (status === "connecting" ? "Resolve 에 연결하는 중" : "연결 안 됨");
  $("#where-timeline").textContent = c.timeline || "";
  $(".where-sep").hidden = !c.timeline;
  $("#demo-tag").hidden = !(c.demo || api.demo);
  $("#btn-undo").disabled = !st.can_undo || !!st.job;
  $("#btn-redo").disabled = !st.can_redo || !!st.job;
  $("#btn-rescan").disabled = !c.project;
  {
    // Resolve 와 동기화: 값이 다르면 '동기화 하기'
    const keys = selKeys(), pool = keys.length ? st.cuts.filter((x) => keys.includes(x.key)) : st.cuts;
    const off = pool.filter((x) => x.sync && x.sync !== "ok");
    const sb = $("#btn-sync");
    sb.hidden = !c.project;
    sb.classList.toggle("is-off", off.length > 0);
    $("#sync-label").textContent = off.length ? `동기화 하기 · ${new Set(off.map((x) => x.key)).size}` : (keys.length ? "고른 컷 동기화됨" : "동기화됨");
    sb.title = off.length
      ? `Resolve 와 다른 컷 ${new Set(off.map((x) => x.key)).size}개: ${off.filter((x) => x.sync === "pending").length}컷은 아직 쓰지 않은 값, ${off.filter((x) => x.sync === "drift").length}컷은 Resolve 의 노드가 다름 (${[...new Set(off.flatMap((x) => x.drift || []))].join(" · ")}). 누르면 ShotBalance 의 값으로 맞춥니다`
      : "Resolve 와 같습니다. 누르면 다시 확인합니다 (노출 값은 Resolve 에서 읽을 수 없어 ShotBalance 가 마지막으로 쓴 값과 견줍니다)";
    sb.disabled = !!st.job;
  }
  for (const [id, has, on] of [["#tg-nr", "has_nr", "nr_on"], ["#tg-grain", "has_grain", "grain_on"]]) {
    const b = $(id), keys = selKeys();
    const pool = st.cuts.filter((x) => x[has] && (!keys.length || keys.includes(x.key)));
    const n = pool.filter((x) => x[on]).length;
    b.hidden = !st.cuts.some((x) => x[has]);
    b.disabled = !c.project || !pool.length || capOff("node_enable");
    b.classList.toggle("is-on", pool.length > 0 && n === pool.length);
    b.classList.toggle("is-mixed", n > 0 && n < pool.length);
    b.title = `${b.dataset.which === "nr" ? "NR" : "Grain"}: ${keys.length ? `고른 ${pool.length}컷` : `전체 ${pool.length}컷`} 중 ${n}컷 켜짐. 누르면 ${n ? "끕니다" : "켭니다"}`;
  }
  const qn = st.qc ? new Set(st.qc.issues.flatMap((i) => i.keys)).size : 0;
  $("#qc-count").hidden = !qn;
  $("#qc-count").textContent = qn;
  $("#btn-qc").classList.toggle("has-issues", qn > 0);
  $("#btn-qc").disabled = !c.project || !!st.job || capOff("still");
  if (capOff("still")) $("#btn-qc").title = CAP_WHY.still;
  $$("#seg-src button").forEach((b) => b.classList.toggle("is-on", b.dataset.v === ui.src));
  // Resolve 화면 보기: Resolve 에 이미 쓴 값이 받아 둔 그림과 다르면 (적용 · 마지막 다듬기 뒤) 그 컷만 다시 받는다
  if (ui.src === "resolve" && c.project) {
    const staleNow = () => {
      const s2 = ui.st, out = new Map();
      for (const x of s2.cuts) if (x.rthumb && x.rthumb.stale && !x.pending && !ui.rAsked.has(x.key + x.rthumb.url + x.rthumb.now)) out.set(x.key, x);
      return out;
    };
    const want = staleNow();
    const sig = [...want.keys()].join("|") + JSON.stringify(st.cuts.map((x) => x.pending ? 1 : 0));
    if (want.size && sig !== ui.rSig) {
      ui.rSig = sig;
      clearTimeout(ui.rTimer);
      ui.rTimer = setTimeout(() => {
        if (ui.src !== "resolve" || ui.st.job) { ui.rSig = null; return; }
        const w = staleNow();
        if (!w.size) return;
        w.forEach((x, k) => ui.rAsked.add(k + x.rthumb.url + x.rthumb.now));
        act("thumbs/resolve", { keys: [...w.keys()] });
        toast(`값이 바뀐 ${w.size}컷의 Resolve 화면을 다시 받습니다`);
      }, 2500);
    } else if (!want.size) { clearTimeout(ui.rTimer); ui.rSig = null; }
  }

  const job = st.job, btn = $("#btn-match");
  app.classList.toggle("is-busy", !!job || status === "connecting");
  btn.classList.toggle("is-running", !!job);
  btn.disabled = !c.project;
  if (job) {
    const p = job.total ? job.done / job.total : 0.08;
    btn.style.setProperty("--p", p);
    $("#progress").style.setProperty("--p", p);
    $("#match-label").textContent = job.cancel ? "멈추는 중" : job.kind === "models" ? (job.total > 2 ? `모델 받는 중 ${job.done}%` : "모델 받는 중")
      : job.kind === "finish" ? `스틸 재는 중 ${job.done}/${job.total}`
      : job.kind === "qc" ? `검수 중 ${job.done}/${job.total}`
      : job.kind === "thumbs" ? `Resolve 화면 받는 중 ${job.done}/${job.total}`
      : job.kind === "diag" ? `연동 점검 중 ${job.done}/${job.total}`
      : job.kind === "shadow" ? `암부 곡선 재는 중 ${job.done}/${job.total}`
      : job.kind === "nr" ? `NR 판단용 노이즈 재는 중 ${job.done}/${job.total}`
      : job.kind === "grain" ? `노이즈 재는 중 ${job.done}/${job.total}`
      : job.kind === "suggest" ? `같은 세팅 찾는 중 ${job.done}/${job.total}`
      : job.kind === "sync" ? `타임라인에 쓰는 중 ${job.done}/${job.total}` : `분석 중 ${job.done}/${job.total}`;
    btn.title = "누르면 멈춥니다";
  } else {
    $("#match-label").textContent = "자동 매칭";
    btn.title = "분석하고 그룹별로 노출 · 화이트밸런스를 맞춥니다 (A)";
    $("#progress").style.setProperty("--p", 0);
    if (ui.hadJob) flash(btn, "is-done", 750);
  }
  ui.hadJob = !!job;

  const pending = st.cuts.filter((x) => x.pending).length;
  const ab = $("#btn-apply");
  ab.hidden = !(st.settings.auto_apply === false && pending > 0);
  ab.textContent = `Resolve 에 적용 ${pending}`;
}

function renderRail() {
  const st = ui.st;
  const loose = st.cuts.filter((c) => !c.group).length;
  const rows = [{ id: "all", name: "전체", count: st.cuts.length, kind: "all" }];
  for (const g of st.groups) rows.push({ ...g, kind: "group" });
  if (loose && st.groups.length) rows.push({ id: "none", name: "미지정", count: loose, kind: "none" });
  const sig = JSON.stringify([rows.map((r) => [r.id, r.name, r.count, r.color, r.ref, r.mode, r.flagged, r.busy > 0]), ui.filter]);
  $("#btn-new-group").disabled = !ui.sel.size;
  const nsug = (st.suggestions || []).filter((x) => x.keys.length).length;
  const sb = $("#btn-suggest");
  sb.hidden = !st.cuts.length || (!nsug && loose < 2);
  sb.disabled = !!st.job;
  sb.classList.toggle("has-news", nsug > 0);
  $("#suggest-label").textContent = nsug ? `묶음 제안 ${nsug}개 보기` : "같은 세팅 찾기";
  if (nsug && !ui.sugSeen && !st.job) { ui.sugSeen = true; requestAnimationFrame(() => openPop(sb, suggestPop(), "suggest")); }
  if (!nsug) ui.sugSeen = false;
  if (sig === ui.railSig) return;
  ui.railSig = sig;
  const list = $("#rail-list");
  list.innerHTML = "";
  for (const r of rows) {
    if (r.kind === "none") list.append(h("div", "rail-sep"));
    const b = h("button", "g-row" + (ui.filter === r.id ? " is-on" : ""));
    b.dataset.gid = r.id;
    let sub = "";
    if (r.kind === "group") {
      const ref = r.ref ? st.cuts.find((c) => c.key === r.ref) : null;
      const parts = [];
      if (r.busy) parts.push(`<i class="g-busy"></i>`);
      if (r.flagged) parts.push(`<span class="g-flag" title="확인이 필요한 컷">${icon("i-ring")}${r.flagged}</span>`);
      parts.push(`<span>${ref ? "기준 " + F.pad2(ref.index) : r.mode === "median" ? "중앙값 기준" : "기준 컷 없음"}</span>`);
      sub = `<span class="g-sub">${parts.join("")}</span>`;
    }
    b.innerHTML = `<i class="g-chip ${r.kind === "all" ? "is-all" : r.kind === "none" ? "is-none" : ""}" style="--gc:${r.color || ""}"></i>` +
      `<span class="g-name">${F.esc(r.name)}</span><span class="g-count">${r.count}</span>${sub}`;
    list.append(b);
    if (r.kind === "all" && st.groups.length) list.append(h("div", "rail-sep"));
  }
}

function renderEmpty() {
  const st = ui.st, c = st.conn, box = $("#empty"), grid = $("#grid");
  let html = "";
  if (c.status === "connecting") {
    html = `<svg class="boot-mark" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9.25" fill="none" stroke="currentColor" stroke-width="1.2"/><path d="M12 2.75a9.25 9.25 0 0 1 0 18.5z" fill="currentColor"/></svg><p>Resolve 에 연결하는 중입니다</p>`;
  } else if (c.status === "error" || c.status === "disconnected") {
    html = `<h2>Resolve 에 연결하지 못했습니다</h2><p>${F.esc(c.message || "Resolve Studio 가 실행 중인지 확인해 주세요.")}</p>
      <ol><li><b>DaVinci Resolve Studio</b> 를 실행하고 프로젝트와 타임라인을 엽니다.</li>
      <li>환경설정 &gt; 시스템 &gt; 일반에서 <b>외부 스크립트 사용</b>을 <b>로컬</b>로 바꿉니다.</li>
      <li>아래에서 다시 연결합니다.</li></ol>
      <div class="empty-actions"><button class="btn is-solid" data-do="connect">다시 연결</button><button class="btn" data-do="demo">데모로 둘러보기</button></div>`;
  } else if (!st.cuts.length) {
    html = `<h2>읽을 수 있는 컷이 없습니다</h2><p>현재 타임라인의 비디오 트랙에 미디어 클립이 있는지 확인해 주세요.</p>
      <div class="empty-actions"><button class="btn is-solid" data-do="rescan">타임라인 다시 읽기</button></div>`;
  }
  box.hidden = !html;
  grid.hidden = !!html || ui.view === "edge";
  $("#bgrid").hidden = !!html || ui.view !== "edge";
  $(".sheet-head").hidden = !!html;
  if (html && box.dataset.sig !== html) { box.innerHTML = html; box.dataset.sig = html; }

  const rows = [];
  if (!html) {
    if (!st.models.detector || !st.models.recognizer) {
      rows.push(`${icon("i-target")}<span><b>얼굴 인식 모델</b>이 없습니다. 지금은 스킨 대신 밝기 분포로만 맞춥니다.</span><button data-do="models">모델 내려받기</button>`);
    }
    if (c.dwg === false && !c.aces && st.settings.apply_mode === "linear_gain") {
      rows.push(`${icon("i-warn")}<span>타임라인 색공간이 <b>${F.esc(c.timeline_space || "알 수 없음")}</b> 입니다. <b>DaVinci WG/Intermediate</b> 가 아니면 Gamma=Linear 노드의 Gain 이 실제 노출과 달라집니다. 프로젝트 설정 &gt; 컬러 매니지먼트에서 바꿔 주세요.</span>`);
    }
    if (st.lut_error) {
      rows.push(`${icon("i-warn")}<span>Resolve 의 <b>LUT 폴더</b>에 쓸 수 없어 채도 값을 적용하지 못했습니다. 폴더 쓰기 권한을 확인해 주세요.</span>`);
    }
    if (st.conn.project && !st.conn.demo && !(st.caps && st.caps.at) && !st.job) {
      rows.push(`${icon("i-zap")}<span>이 Resolve${st.conn.resolve_version ? ` (${F.esc(st.conn.resolve_version)})` : ""} 에서 아직 <b>연동 점검</b>을 하지 않았습니다. 노드 켜기 · 스틸 · LUT 읽기가 되는지 한 번 확인하세요</span><button data-do="diag">점검하기</button>`);
    }
    const nerr = (st.node_check && st.node_check.issues || []).filter((i) => i.level !== "info");
    if (nerr.length) {
      const n = new Set(nerr.flatMap((i) => i.cuts)).size;
      rows.push(`${icon("i-warn")}<span><b>노드 구성</b>이 맞지 않는 컷이 ${n}개 있습니다: ${F.esc(nerr[0].text)}${nerr.length > 1 ? ` 외 ${nerr.length - 1}가지` : ""}</span><button data-do="node-guide">노드 구성 보기</button>`);
    }
    // 수동 컬러 매니지먼트 (IDT CST 노드) 를 알아냈을 때
    const man = st.cuts.filter((x) => x.cm);
    if (man.length) {
      const c0 = man[0], cams = [...new Set(man.filter((x) => x.camera).map((x) => x.space_label))];
      const before = man.filter((x) => x.cm.exposure_before_idt).length;
      rows.push(`${icon("i-layers")}<span><b>수동 컬러 매니지먼트</b>로 인식했습니다 (${man.length}컷, IDT ${c0.cm.idt}번 노드${c0.cm.odt ? `, 출력 ${c0.cm.odt}번 노드` : ""}). 입력 색공간은 ${cams.length ? `카메라 메타데이터로 ${cams.join(" · ")}` : "파일 정보로 추정"}.${before ? ` <b>${F.esc(st.settings.node_label)} 노드가 IDT 앞에 있는 컷이 ${before}개</b> 있습니다: IDT 뒤로 옮겨 주세요.` : ""}</span>`);
    }
    const nomatch = st.cuts.filter((x) => !x.match_node && Math.abs(x.total.sat - 1) > 0.004).length;
    if (nomatch > 0) {
      rows.push(`${icon("i-unlink")}<span><b>${F.esc(st.settings.match_label)}</b> 노드가 없는 컷이 ${nomatch}개 있습니다. 채도 값은 Resolve 에 쓸 수 없습니다.</span><button data-do="node-guide">노드 만드는 방법</button>`);
    }
    const nonode = st.cuts.filter((x) => !x.node).length;
    if (nonode > 0) {
      rows.push(`${icon("i-unlink")}<span><b>${F.esc(st.settings.node_label)}</b> 노드가 없는 컷이 ${nonode}개 있습니다. 값은 계산하지만 Resolve 에는 쓸 수 없습니다.</span><button data-do="node-guide">노드 만드는 방법</button>`);
    }
  }
  const n = $("#notice"), nsig = rows.join("|");
  n.hidden = !rows.length;
  if (n.dataset.sig !== nsig) { n.dataset.sig = nsig; n.innerHTML = rows.map((r) => `<div class="notice-row">${r}</div>`).join(""); }
}

function makeCard(c) {
  const el = h("article", "cut");
  el.dataset.id = c.id;
  el.draggable = true;
  el.innerHTML = `<div class="frame"><canvas width="320" height="180"></canvas><div class="scan"></div><div class="hatch"></div><i class="playhead"></i>
    <span class="ref-tag">기준</span><div class="tags"></div></div>
    <div class="cap"><span class="cap-no"></span><span class="cap-name"></span><span class="cap-val"></span></div>
    <div class="mini"><i></i></div>`;
  const card = { el, canvas: $("canvas", el), tags: $(".tags", el), no: $(".cap-no", el), name: $(".cap-name", el),
                 val: $(".cap-val", el), needle: $(".mini i", el), prev: {}, ready: false, tagSig: "" };
  thumbs.attach(c.id, card.canvas, () => { el.classList.add("has-thumb"); card.ready = true; });
  // 훑어보기: 썸네일 위에서 마우스를 좌우로 움직이면 컷 안의 프레임이 따라 바뀐다
  const frame = $(".frame", el), head = $(".playhead", el);
  frame.addEventListener("mousemove", (e) => {
    const cut = ui.st && ui.st.cuts.find((x) => x.id === el.dataset.id);
    if (!cut || !cut.strip || cut.strip.at.length < 2 || ui.dragging) return;
    const r = frame.getBoundingClientRect(), x = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
    let k = 0;
    cut.strip.at.forEach((a, i) => { if (Math.abs(a - x) < Math.abs(cut.strip.at[k] - x)) k = i; });
    thumbs.scrub(cut.id, cut.strip.url, cut.strip.at.length, k);
    head.style.left = (x * 100).toFixed(2) + "%";
    el.classList.add("is-scrub");
  });
  frame.addEventListener("mouseleave", () => { if (el.classList.contains("is-scrub")) { el.classList.remove("is-scrub"); thumbs.endScrub(el.dataset.id); } });
  return card;
}

function renderGrid() {
  const st = ui.st, grid = $("#grid");
  grid.dataset.size = ui.size;
  const seen = new Set();
  let prevEl = null, vis = 0;
  for (const c of st.cuts) {
    let card = ui.cards.get(c.id);
    if (!card) { card = makeCard(c); ui.cards.set(c.id, card); }
    const el = card.el, p = card.prev;
    if (el.parentNode !== grid || el.previousElementSibling !== prevEl) grid.insertBefore(el, prevEl ? prevEl.nextSibling : grid.firstChild);
    prevEl = el;
    seen.add(c.id);
    const shown = inFilter(c);
    el.hidden = !shown;
    if (shown) el.style.setProperty("--i", Math.min(vis++, 44));

    const g = c.group ? ui.groups.get(c.group) : null;
    el.style.setProperty("--gc", g ? g.color : "transparent");
    const sugg = isSuggestion(c);
    const cls = {
      "is-selected": ui.sel.has(c.id), "is-busy": c.busy, "is-ref": c.is_ref, "is-excluded": c.excluded,
      "no-media": !c.media_ok, "has-value": c.analyzed || Math.abs(c.total.exp) > 0.005 || c.locked,
    };
    for (const k in cls) el.classList.toggle(k, !!cls[k]);

    if (p.no !== c.index) card.no.textContent = F.pad2(c.index);
    if (p.name !== c.name) { card.name.textContent = c.name; card.name.title = c.name; }

    // 값 표시: 적용 안 된 제안은 흐리게 (노란 고리)
    const ghost = sugg && Math.abs(c.total.exp) < 0.005;
    const shownVal = ghost ? c.auto.exp : c.total.exp;
    const vsig = `${shownVal.toFixed(3)}|${ghost}|${cls["has-value"]}`;
    if (p.vsig !== vsig) {
      card.val.textContent = cls["has-value"] || ghost ? F.dec(shownVal) : "";
      card.val.classList.toggle("is-zero", Math.abs(shownVal) < 0.005);
      card.val.classList.toggle("is-ghost", ghost);
      card.val.title = ghost ? "제안값입니다. 아직 적용하지 않았습니다" : "";
      card.needle.style.setProperty("--x", `${50 + clamp(shownVal, -2, 2) * 24}%`);
      card.needle.classList.toggle("is-ghost", ghost);
      if (p.vsig !== undefined && card.ready) flash(card.val, "is-pop", 420);
    }

    // 썸네일: Resolve 화면으로 보기를 골랐고 받아 둔 그림이 있으면 그것을 그대로, 아니면 원본에 보정값을 입혀서
    // 받은 뒤에 값이 바뀌었으면(오래된 그림) 바뀐 값이 보이도록 ShotBalance 의 그림으로 그린다
    const useR = ui.src === "resolve" && c.rthumb && !c.rthumb.stale && !ui.compare;
    thumbs.setSource(c.id, useR ? c.rthumb.url : c.thumb);
    thumbs.setRaw(c.id, useR, useR ? c.rthumb.lut : null);
    card.el.classList.toggle("is-rthumb", !!useR);
    if (ui.compare) thumbs.setGain(c.id, [1, 1, 1], [0, 0, 0], card.ready);
    else thumbs.setGain(c.id, c.total.slope, c.total.offset, card.ready);
    thumbs.setLook(c.id, ui.compare ? 1 : c.total.sat, st.settings.density, ui.compare ? 1 : (c.total.con || 1));
    thumbs.setPost(c.id, ui.compare || useR ? null : c.post);

    // 표식
    const tags = [];
    if (c.qc && c.qc.length) {
      const bad = c.qc.some((i) => i.level === "error");
      tags.push(["i-target", bad ? "t-err" : "t-warn", "검수: " + c.qc.map((i) => i.text).join(" / ")]);
    }
    if (c.sync === "drift") tags.push(["i-unlink", "t-warn", `Resolve 의 ${(c.drift || []).join(" · ")} 노드가 ShotBalance 와 다릅니다. 우클릭 → 이 컷 동기화`]);
    else if (c.sync === "pending" && !ui.st.settings.auto_apply) tags.push(["i-unlink", "", "아직 Resolve 에 쓰지 않은 값"]);
    if (c.shared > 1) tags.push(["i-layers", "", `같은 소스 구간을 ${c.shared}컷이 함께 씁니다: 값도 함께 바뀝니다. 우클릭 → 이 컷만 따로 보정`]);
    if (c.split) tags.push(["i-unlink", "", "같은 소스 구간이지만 이 컷만 따로 보정합니다. 우클릭 → 다시 함께 보정"]);
    if (c.tint && c.tint.flag) tags.push(["i-tint", "t-warn", `${tintText(c.tint).head}. ${tintText(c.tint).sub.replace(/<br>/g, " ")}`]);
    if (c.skin && c.skin.flag) tags.push(["i-ring", "t-warn", `피부톤: ${skinText(c.skin)} (${SKIN_BASIS[c.skin.basis] || ""}). 노출 · WB 탭 → 피부톤 맞추기`]);
    if (c.locked) tags.push(["i-lock", "", "잠금"]);
    if (c.kind && F.KIND_ICON[c.kind]) tags.push([F.KIND_ICON[c.kind], "", F.KIND_LABEL[c.kind]]);
    if (c.fade && (c.fade.in || c.fade.out)) tags.push(["i-ramp", "", c.fade.in && c.fade.out ? "페이드 인 · 아웃" : c.fade.in ? "페이드 인" : "페이드 아웃"]);
    if (c.space_warn) tags.push(["i-warn", "t-warn", "입력 색공간 확인"]);
    if (c.stale) tags.push(["i-refresh", "t-warn", "다시 분석 필요"]);
    if (sugg) tags.push(["i-ring", "t-warn", "신뢰도가 낮아 적용하지 않은 제안값"]);
    if (!c.node) tags.push(["i-unlink", "", "EXPOSURE 노드 없음"]);
    if (!c.media_ok) tags.push(["i-file", "t-bad", c.media_note || "읽을 수 없음"]);
    if (c.write_failed) tags.push(["i-warn", "t-bad", "Resolve 가 값을 받지 않음"]);
    const tsig = tags.map((t) => t[0] + t[1]).join(",");
    if (tsig !== card.tagSig) {
      card.tagSig = tsig;
      card.tags.innerHTML = tags.map(([i, k, t]) => `<span class="tag ${k}" title="${F.esc(t)}">${icon(i)}</span>`).join("");
    }

    if (p.busy && !c.busy && c.analyzed) flash(el, "just-done", 650);
    if (p.group !== undefined && p.group !== c.group && c.group) flash(el, "just-grouped", 400);
    if (p.is_ref === false && c.is_ref) flash(el, "just-ref", 400);
    card.prev = { no: c.index, name: c.name, vsig, busy: c.busy, group: c.group, is_ref: c.is_ref };
  }
  for (const [id, card] of ui.cards) if (!seen.has(id)) { card.el.remove(); thumbs.detach(id); ui.cards.delete(id); }

  const g = ui.groups.get(ui.filter);
  $("#sheet-title").textContent = g ? g.name : ui.filter === "none" ? "미지정" : "전체";
  $("#sheet-count").textContent = vis ? `${vis}컷` : "";
}

/* ────────────────────────────────────────────────────── 경계 리뷰 */
// 맞춘 뒤에 남는 노출 차이: 자동값을 그대로 쓰고 의도가 없으면 0 이다
const resid = (c) => (hasAuto(c) ? c.total.exp - c.auto.exp : null);

function buildPairs() {
  const byGroup = new Map();
  for (const c of ui.st.cuts) {
    if (!c.group || (ui.filter !== "all" && ui.filter !== c.group)) continue;
    if (!byGroup.has(c.group)) byGroup.set(c.group, []);
    byGroup.get(c.group).push(c);
  }
  const out = [];
  for (const list of byGroup.values()) {
    for (let i = 0; i + 1 < list.length; i++) {
      const a = list[i], b = list[i + 1], ra = resid(a), rb = resid(b);
      // 컷 안에서 노출이 변하는 컷은 끝 프레임이 대표값과 다르다
      const ea = a.kind === "ramp" && a.edge ? a.edge.t : 0, eb = b.kind === "ramp" && b.edge ? b.edge.h : 0;
      const jump = ra === null || rb === null ? null : rb + eb - (ra + ea);
      // 확인 우선순위: 사람이 일부러 뺀 컷은 뒤로, 판단이 덜 끝난 컷은 앞으로
      let risk = jump === null ? 0 : Math.abs(jump) / 0.15;
      const notes = [];                                   // [중요도, 문구]. 가장 중요한 것 하나만 보여 준다
      for (const [c, side] of [[a, "앞"], [b, "뒤"]]) {
        if (isSuggestion(c)) { risk += 2; notes.push([5, `<span class="t-warn">${icon("i-ring")}</span><span>${side} 컷은 적용하지 않은 제안값</span>`]); }
        else if (c.space_warn) { risk += 2; notes.push([4, `<span class="t-warn">${icon("i-warn")}</span><span>${side} 컷 입력 색공간 확인</span>`]); }
        else if (c.excluded) { risk += 0.1; notes.push([2, `<span>${side} 컷은 매칭에서 제외</span>`]); }
        else if (!c.analyzed) { risk += 1.5; notes.push([3, `<span>${side} 컷은 아직 분석 전</span>`]); }
        if (c.kind && F.KIND_ICON[c.kind]) { risk += 0.6; notes.push([1, `${icon(F.KIND_ICON[c.kind])}<span>${side} 컷 ${F.KIND_LABEL[c.kind]}</span>`]); }
        if (hasAuto(c) && c.auto.exp_conf === "medium") risk += 0.3;
      }
      const gap = b.index - a.index - 1;
      if (gap > 0) notes.push([0, `<span>사이에 다른 컷 ${gap}개</span>`]);
      const note = notes.length ? notes.sort((x, y) => y[0] - x[0])[0][1] : "";
      out.push({ key: a.id + "|" + b.id, a, b, gap, jump, risk, note });
    }
  }
  out.sort(ui.sort === "risk" ? (x, y) => y.risk - x.risk || x.b.index - y.b.index : (x, y) => x.b.index - y.b.index);
  return out;
}

function makePair(pr) {
  const el = h("article", "pair");
  el.dataset.key = pr.key;
  el.innerHTML = `<div class="pair-frames"><div class="pf" data-side="a"><canvas width="320" height="180"></canvas><span class="pf-no"></span></div>` +
    `<div class="pf" data-side="b"><canvas width="320" height="180"></canvas><span class="pf-no"></span></div><i class="pair-seam"></i></div>` +
    `<div class="pair-cap"><span class="cap-no"></span><span class="pair-note"></span><span class="pair-jump"></span></div>`;
  const [fa, fb] = $$(".pf", el);
  const p = { el, fa, fb, no: $(".pair-cap .cap-no", el), note: $(".pair-note", el), jump: $(".pair-jump", el), ready: [false, false], sig: "" };
  thumbs.attach(pr.key + ":a", $("canvas", fa), () => { fa.classList.add("has-thumb"); p.ready[0] = true; });
  thumbs.attach(pr.key + ":b", $("canvas", fb), () => { fb.classList.add("has-thumb"); p.ready[1] = true; });
  return p;
}

function renderPairs() {
  const box = $("#bgrid"), list = (ui.pairList = buildPairs());
  box.dataset.size = ui.size;
  const seen = new Set();
  let prevEl = null, i = 0;
  for (const pr of list) {
    let p = ui.pairs.get(pr.key);
    if (!p) { p = makePair(pr); ui.pairs.set(pr.key, p); }
    if (p.el.parentNode !== box || p.el.previousElementSibling !== prevEl) box.insertBefore(p.el, prevEl ? prevEl.nextSibling : box.firstChild);
    prevEl = p.el;
    seen.add(pr.key);
    p.el.style.setProperty("--i", Math.min(i++, 30));
    p.el.classList.toggle("is-far", pr.gap > 0);
    const g = ui.groups.get(pr.a.group);
    p.fa.style.setProperty("--gc", g ? g.color : "transparent");
    for (const [f, c, side, url, k] of [[p.fa, pr.a, "a", pr.a.thumb_tail, 0], [p.fb, pr.b, "b", pr.b.thumb_head, 1]]) {
      thumbs.setSource(pr.key + ":" + side, url || c.thumb);
      if (ui.compare) thumbs.setGain(pr.key + ":" + side, [1, 1, 1], [0, 0, 0], p.ready[k]);
      else thumbs.setGain(pr.key + ":" + side, c.total.slope, c.total.offset, p.ready[k]);
      thumbs.setLook(pr.key + ":" + side, ui.compare ? 1 : c.total.sat, ui.st.settings.density, ui.compare ? 1 : (c.total.con || 1));
      thumbs.setPost(pr.key + ":" + side, ui.compare ? null : c.post);
      f.classList.toggle("is-approx", !url);
      f.classList.toggle("is-selected", ui.sel.has(c.id));
      f.title = `${F.pad2(c.index)}  ${c.name}` + (url ? (side === "a" ? "  (끝 프레임)" : "  (첫 프레임)") : "  (분석 전이라 컷 가운데 프레임)");
      $(".pf-no", f).textContent = F.pad2(c.index);
    }
    const sig = `${pr.a.index}|${pr.b.index}|${pr.note}|${pr.jump}`;
    if (sig !== p.sig) {
      p.sig = sig;
      p.no.textContent = `${F.pad2(pr.a.index)} → ${F.pad2(pr.b.index)}`;
      p.note.innerHTML = pr.note;
      const z = pr.jump === null || Math.abs(pr.jump) < 0.05;
      p.jump.textContent = pr.jump === null ? "" : z ? "0" : F.dec(pr.jump);
      p.jump.classList.toggle("is-zero", z);
      p.jump.title = pr.jump === null ? "" : "이 경계에서 예상되는 노출 차이 (스톱). 자동값을 그대로 쓰면 0 입니다";
    }
  }
  for (const [key, p] of ui.pairs) if (!seen.has(key)) { p.el.remove(); thumbs.detach(key + ":a"); thumbs.detach(key + ":b"); ui.pairs.delete(key); }
  let empty = $(".bgrid-empty", box);
  if (!list.length) {
    if (!empty) box.append((empty = h("div", "bgrid-empty")));
    empty.innerHTML = "같은 그룹 안에서 이어지는 컷 사이에 경계가 생깁니다.<br>먼저 컷을 그룹으로 묶어 주세요.";
  } else if (empty) empty.remove();
  const g = ui.groups.get(ui.filter);
  $("#sheet-title").textContent = g ? g.name : "전체";
  $("#sheet-count").textContent = list.length ? `경계 ${list.length}곳` : "";
}

function setView(v) {
  if (ui.view === v) return;
  ui.view = v;
  ui.edge = null;
  $$("#seg-view button").forEach((x) => x.classList.toggle("is-on", x.dataset.v === v));
  $("#seg-sort").hidden = v !== "edge";
  if (v === "edge" && ui.filter === "none") ui.filter = "all";
  ui.railSig = "";
  render();
}

function selectSide(key, side) {
  const pr = ui.pairList.find((x) => x.key === key);
  if (!pr) return;
  ui.edge = { key, side };
  ui.sel = new Set([pr[side].id]);
  ui.anchor = pr[side].id;
  afterSelect();
}

function movePair(dir) {
  const list = ui.pairList;
  if (!list.length) return;
  const cur = ui.edge ? list.findIndex((x) => x.key === ui.edge.key) : -1;
  const next = list[cur < 0 ? (dir > 0 ? 0 : list.length - 1) : clamp(cur + dir, 0, list.length - 1)];
  selectSide(next.key, ui.edge ? ui.edge.side : "b");
  ui.pairs.get(next.key)?.el.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function renderWedge() {
  const st = ui.st, track = $("#wedge-track");
  const seen = new Set();
  let prevEl = null, i = 0;
  for (const c of st.cuts) {
    let chip = ui.chips.get(c.id);
    if (!chip) {
      chip = h("button", "w-chip", `<i></i><i></i><i class="w-g"></i>`);
      chip.dataset.id = c.id;
      ui.chips.set(c.id, chip);
    }
    if (chip.parentNode !== track || chip.previousElementSibling !== prevEl) track.insertBefore(chip, prevEl ? prevEl.nextSibling : track.firstChild);
    prevEl = chip;
    seen.add(c.id);
    chip.style.setProperty("--d", c.dur);
    chip.style.setProperty("--i", Math.min(i++, 60));
    const g = c.group ? ui.groups.get(c.group) : null;
    chip.style.setProperty("--gc", g ? g.color : "transparent");
    const [a, b] = chip.children;
    const dev = hasAuto(c) ? -c.auto.exp : null;
    const known = dev !== null;
    const lum = (v) => `${clamp(46 + v * 15, 8, 88).toFixed(1)}%`;
    a.classList.toggle("is-unknown", !known);
    b.classList.toggle("is-unknown", !known);
    if (known) { a.style.setProperty("--l", lum(dev)); b.style.setProperty("--l", lum(dev + c.total.exp)); }
    chip.classList.toggle("is-selected", ui.sel.has(c.id));
    chip.classList.toggle("is-dim", !inFilter(c));
    chip.classList.toggle("is-busy", c.busy);
    chip.title = `${F.pad2(c.index)}  ${c.name}`;
  }
  for (const [id, chip] of ui.chips) if (!seen.has(id)) { chip.remove(); ui.chips.delete(id); }
}

/* ────────────────────────────────────────────────────── 노출 패널 */
function buildTape() {
  const strip = $("#tape-strip");
  let html = `<i class="tape-auto is-off" id="tape-auto"></i>`;
  for (let k = -27; k <= 27; k++) {
    const s = k / 3, major = k % 3 === 0;
    html += `<i class="tick${major ? " is-major" : ""}" style="--s:${s.toFixed(4)}"></i>`;
    if (major) html += `<span class="tick-label${k === 0 ? " is-zero" : ""}" style="--s:${s}">${k === 0 ? "0" : (k > 0 ? "+" : "−") + Math.abs(k / 3)}</span>`;
  }
  strip.innerHTML = html;
}

function setReadout(target, value, html, mixed) {
  const el = $("#readout-val");
  const changed = ui.lastTarget === target && ui.lastValue !== null && Math.abs(ui.lastValue - value) > 1e-4;
  const dir = value > (ui.lastValue ?? 0) ? 1 : -1;
  el.classList.toggle("is-mixed", !!mixed);
  if (el.dataset.html !== html) { el.innerHTML = html; el.dataset.html = html; }
  if (changed && el.animate) {
    el.animate([{ transform: `translateY(${dir * 46}%)`, opacity: 0 }, { transform: "none", opacity: 1 }],
      { duration: 240, easing: "cubic-bezier(.3,1.4,.45,1)" });
  }
  ui.lastTarget = target;
  ui.lastValue = value;
}

function setLayer(id, value, { off = false, text = null } = {}) {
  const row = $("#layer-" + id), v = $("#lv-" + id);
  row.classList.toggle("is-off", off);
  $(".layer-bar i", row).style.setProperty("--w", clamp(value || 0, -2, 2) * 25);
  v.innerHTML = text ?? F.stops(value);
  v.classList.toggle("is-zero", !text && Math.abs(value) < 0.005);
}

function wbCoords(wb) {
  const k = ui.st.steps.wb, l = wb.map((x) => Math.log2(x));
  return [(l[0] - l[2]) / (2 * k), ((l[0] + l[2]) / 2 - l[1]) / (1.5 * k)];
}

function padPos(el, temp, tint) {
  const r = 24, s = 2.6;
  let x = temp * s, y = tint * s;
  const m = Math.hypot(x, y);
  if (m > r) { x *= r / m; y *= r / m; }
  el.style.setProperty("--x", `${x}px`);
  el.style.setProperty("--y", `${y}px`);
}

function renderMeter() {
  const st = ui.st, m = mode(), body = $("#meter-body"), meter = $("#meter");
  $("#meter-none").hidden = m !== "none";
  body.hidden = m === "none";
  if (m !== "none" && !meter.classList.contains("is-open") && matchMedia("(max-width: 900px)").matches) meter.classList.add("is-min");
  meter.classList.toggle("is-open", m !== "none");
  if (m === "none") { ui.lastTarget = ""; return; }

  const cuts = selCuts(), g = activeGroup(), one = cuts.length === 1 ? cuts[0] : null;
  const groupMode = m === "group";
  $$("#seg-scope button").forEach((b) => {
    b.classList.toggle("is-on", b.dataset.v === m);
    b.disabled = b.dataset.v === "group" ? !g : !cuts.length;
  });

  // 제목
  if (groupMode) {
    $("#m-no").innerHTML = `<i class="g-chip" style="--gc:${g.color};display:inline-block"></i>`;
    $("#m-name").textContent = g.name;
    $("#m-count").textContent = `${g.count}컷`;
  } else if (one) {
    $("#m-no").textContent = F.pad2(one.index);
    $("#m-name").textContent = one.name;
    $("#m-count").textContent = "";
  } else {
    $("#m-no").textContent = "";
    $("#m-name").textContent = `${cuts.length}컷 선택`;
    $("#m-count").textContent = "";
  }
  $("#m-name").title = $("#m-name").textContent;

  // 값
  let value, html, mixed = false, sub = "";
  const target = groupMode ? "g:" + g.id : "c:" + cuts.map((c) => c.id).join(",");
  if (groupMode) {
    value = g.intent.exp;
    html = F.stops(value);
    sub = "그룹 전체에 더하는 값";
  } else {
    const vals = cuts.map((c) => c.total.exp), lo = Math.min(...vals), hi = Math.max(...vals);
    value = (lo + hi) / 2;
    if (hi - lo > 0.005) { mixed = true; html = `${F.stops(lo)} … ${F.stops(hi)}`; sub = "컷마다 값이 다릅니다. 함께 움직입니다"; }
    else { html = F.stops(lo); sub = one && one.locked ? "잠근 값" : html.includes("frac") ? F.dec(lo) : ""; }
  }
  setReadout(target, value, html, mixed);
  $("#readout-sub").innerHTML = sub;
  $("#tape-strip").style.setProperty("--v", value.toFixed(4));
  const ta = $("#tape-auto");
  const showAuto = !groupMode && one && hasAuto(one) && !one.excluded && !["ref", "median"].includes(one.auto.method);
  ta.classList.toggle("is-off", !showAuto);
  if (showAuto) { ta.style.setProperty("--a", one.auto.exp.toFixed(4)); ta.title = "자동 매칭값"; }

  const allLocked = !groupMode && cuts.every((c) => c.locked);
  $("#step-down").disabled = $("#step-up").disabled = allLocked;

  // 세 층
  $("#m-layers").hidden = false;
  $("#layer-auto").hidden = groupMode || !one;
  $("#layer-black").hidden = groupMode || !one || !(st.settings.black_enabled && st.settings.apply_mode === "linear_gain");
  $("#layer-group").hidden = !groupMode && !one;
  $("#layer-cut").hidden = groupMode;
  if (groupMode) {
    setLayer("group", g.intent.exp);
  } else if (one) {
    const a = one.auto, has = hasAuto(one);
    setLayer("auto", has ? a.exp : 0, { off: !one.total.use_exp, text: has ? null : "–" });
    const sw = $("#sw-auto");
    sw.setAttribute("aria-checked", String(!!one.total.use_exp));
    sw.disabled = !has || one.excluded || one.locked || ["ref", "median"].includes(a.method);
    let note = "";
    if (one.locked) note = "잠겨 있습니다. 풀면 자동값과 의도 값이 다시 적용됩니다";
    else if (one.excluded) note = "매칭에서 제외한 컷입니다";
    else if (one.busy) note = "분석하는 중";
    else if (one.stale) note = "입력 색공간이 바뀌었습니다. 자동 매칭을 다시 눌러 주세요";
    else if (!one.group) note = "그룹에 넣으면 자동으로 맞춥니다";
    else if (!has) note = one.analyzed ? "" : "아직 분석하지 않았습니다";
    else note = `<i class="conf" data-c="${a.exp_conf}" title="${F.CONF[a.exp_conf]}"></i><span>${F.METHOD[a.method] || ""}${one.total.use_exp ? "" : " (적용 안 함)"}</span>`;
    $("#auto-note").innerHTML = note;
    // 블랙/헤이즈
    const hasBlack = has && ["ref", "floor"].includes(a.black_method);
    setLayer("black", hasBlack ? a.black * 100 : 0, { off: !one.total.use_black, text: hasBlack ? F.pct(a.black) : "–" });
    const sb = $("#sw-black");
    sb.setAttribute("aria-checked", String(!!one.total.use_black));
    sb.disabled = !hasBlack || one.excluded || one.locked || a.black_method === "ref" || !one.total.use_exp;
    let bn = "";
    if (hasBlack && !one.locked && !one.excluded) {
      const text = a.black_method === "ref" ? F.BLACK_METHOD.ref : Math.abs(a.black) < 1e-5 ? "블랙이 이미 맞아 있습니다" : F.BLACK_METHOD.floor;
      bn = `<i class="conf" data-c="${a.black_conf}" title="${F.CONF[a.black_conf]}"></i><span>${text}${one.total.use_black || a.black_method === "ref" ? "" : " (적용 안 함)"}</span>`;
    } else if (has && !one.locked && !one.excluded) bn = `<span>${F.BLACK_METHOD.none}</span>`;
    $("#black-note").innerHTML = bn;
    setLayer("group", one.total.group_exp);
    setLayer("cut", one.total.cut_exp);
  } else {
    const ce = cuts.map((c) => c.total.cut_exp);
    setLayer("cut", ce[0], { text: Math.max(...ce) - Math.min(...ce) > 0.005 ? "여러 값" : null });
  }
  const it = groupMode ? [g.intent] : cuts.map((c) => c.intent);
  const dirty = it.some((x) => Math.abs(x.exp) > 0.001 || Math.abs(x.temp) > 0.001 || Math.abs(x.tint) > 0.001 || Math.abs(x.sat || 0) > 1e-4);
  $("#btn-reset-intent").disabled = !dirty || groupMode;

  // 화이트밸런스
  const gi = !groupMode && one && one.group ? ui.groups.get(one.group)?.intent : null;
  const temp = groupMode ? g.intent.temp : (one ? one.intent.temp + (gi ? gi.temp : 0) : cuts[0].intent.temp);
  const tint = groupMode ? g.intent.tint : (one ? one.intent.tint + (gi ? gi.tint : 0) : cuts[0].intent.tint);
  padPos($("#wb-dot"), temp, tint);
  const wa = $("#wb-auto"), sw = $("#sw-wb");
  const hasWb = !groupMode && one && hasAuto(one) && !["none", "ref", "median"].includes(one.auto.wb_method);
  wa.classList.toggle("is-off", !hasWb);
  if (hasWb) { const [x, y] = wbCoords(one.auto.wb); padPos(wa, x, y); }
  sw.hidden = groupMode || !one;
  if (one) {
    sw.setAttribute("aria-checked", String(!!one.total.use_wb));
    sw.disabled = !hasWb || one.excluded || one.locked || !st.settings.wb_enabled;
  }
  $$(".wb-btn").forEach((b) => (b.disabled = allLocked));
  let wn = "";
  if (hasWb) wn = `<i class="conf" data-c="${one.auto.wb_conf}"></i><span>자동: ${F.WB_METHOD[one.auto.wb_method]}${one.total.use_wb ? "" : " (적용 안 함)"}</span>`;
  else if (one && hasAuto(one) && one.auto.wb_method === "none" && !["ref", "median"].includes(one.auto.method)) wn = "<span>자동 WB 는 맞추지 않았습니다</span>";
  if (Math.abs(temp) > 0.01 || Math.abs(tint) > 0.01) {
    const parts = [];
    if (Math.abs(temp) > 0.01) parts.push(`${temp > 0 ? "따뜻하게" : "차갑게"} ${Math.abs(temp)}`);
    if (Math.abs(tint) > 0.01) parts.push(`${tint > 0 ? "마젠타" : "그린"} ${Math.abs(tint)}`);
    wn += `<span>${wn ? "/ " : ""}의도 ${parts.join(", ")}</span>`;
  }
  $("#wb-note").innerHTML = wn;
  renderTint(groupMode);
  renderSkin(groupMode);

  // 채도
  let sv = 1, sMixed = false;
  if (groupMode) sv = Math.pow(2, g.intent.sat || 0);
  else { const vs = cuts.map((c) => c.total.sat); sv = vs[0]; sMixed = Math.max(...vs) - Math.min(...vs) > 0.004; }
  $("#sat-val").textContent = sMixed ? "여러 값" : groupMode ? F.percent(sv, true) : F.percent(sv);
  $("#sat-val").classList.toggle("is-zero", !sMixed && Math.abs(sv - 1) < 0.004);
  const ss = $("#sw-sat"), hasSat = !groupMode && !!one && hasAuto(one) && one.auto.sat_method === "camera";
  ss.hidden = groupMode || !one;
  if (one) {
    ss.setAttribute("aria-checked", String(!!one.total.use_sat));
    ss.disabled = !hasSat || one.excluded || one.locked || !st.settings.sat_enabled || !one.total.use_exp;
  }
  $("#sat-down").disabled = $("#sat-up").disabled = $("#sat-down-h").disabled = $("#sat-up-h").disabled = allLocked;
  {
    // 대비: EXPOSURE 다음, 채도 앞 (MATCH 노드의 LUT 안에서 대비 → 채도)
    let cv = 1, cMixed = false;
    if (groupMode) cv = Math.pow(2, (g.intent && g.intent.con) || 0);
    else { const vs = cuts.map((c) => c.total.con || 1); cv = vs[0]; cMixed = Math.max(...vs) - Math.min(...vs) > 0.004; }
    $("#con-val").textContent = cMixed ? "여러 값" : groupMode ? F.percent(cv, true) : F.percent(cv);
    $("#con-val").classList.toggle("is-zero", !cMixed && Math.abs(cv - 1) < 0.004);
    ["#con-down", "#con-up", "#con-down-h", "#con-up-h"].forEach((id) => { $(id).disabled = allLocked; });
    let cn = groupMode ? "그룹 전체에 더하는 값" : "18% 그레이는 그대로, 밝기만 벌리거나 모읍니다. 채도는 변하지 않습니다";
    if (one && !one.match_node && Math.abs((one.total.con || 1) - 1) > 0.004) cn = `<span class="is-warn">${F.esc(st.settings.match_label)} 노드가 없어 대비는 Resolve 에 쓰지 못합니다</span>`;
    $("#con-note").innerHTML = cn;
  }
  $$(".wb-half").forEach((b) => { b.disabled = allLocked; });
  renderAdj();
  let sn = "";
  if (hasSat) sn = `<i class="conf" data-c="${one.auto.sat_conf}" title="${F.CONF[one.auto.sat_conf]}"></i><span>자동: 카메라 ${F.esc(one.auto.cam)} 를 기준 카메라에 맞춤 ${F.percent(one.auto.sat)}${one.total.use_sat ? "" : " (적용 안 함)"}</span>`;
  else if (one && hasAuto(one) && one.auto.sat_method === "ref" && one.auto.cam) sn = `<span>기준 카메라 ${F.esc(one.auto.cam)}</span>`;
  const si = groupMode ? 0 : one ? (one.intent.sat || 0) + (gi ? gi.sat || 0 : 0) : 0;
  if (Math.abs(si) > 1e-4) sn += `<span>${sn ? "/ " : ""}의도 ${F.percent(Math.pow(2, si), true)}</span>`;
  if (groupMode) sn = "<span>그룹 전체에 더하는 값</span>";
  if (one && !one.match_node && Math.abs(one.total.sat - 1) > 0.004) sn = `<span class="is-warn">${F.esc(st.settings.match_label)} 노드가 없어 채도는 Resolve 에 쓰지 못합니다</span>`;
  $("#sat-note").innerHTML = sn;

  // 컷 동작
  $("#m-actions").hidden = groupMode;
  $("#m-info").hidden = groupMode;
  $("#m-group").hidden = !groupMode;
  if (!groupMode) {
    const ar = $("#act-ref");
    ar.classList.toggle("is-on", !!one && one.is_ref);
    ar.disabled = !one || !one.group;
    $("#act-lock").classList.toggle("is-on", allLocked);
    $("#act-exclude").classList.toggle("is-on", cuts.every((c) => c.excluded));
    $("#act-exclude").disabled = cuts.every((c) => !c.group);

    const sel = $("#sel-space");
    if (!sel.options.length) {
      const kinds = { log: "카메라 로그", display: "디스플레이", linear: "선형" };
      for (const k of Object.keys(kinds)) {
        const og = document.createElement("optgroup");
        og.label = kinds[k];
        for (const s of st.spaces.filter((x) => x.kind === k)) og.append(new Option(s.label, s.id));
        sel.append(og);
      }
    }
    const spaces = new Set(cuts.map((c) => c.space));
    sel.value = spaces.size === 1 ? [...spaces][0] : "";
    const sn = $("#space-note");
    const ref = one || cuts[0];
    if (one && one.space_warn) { sn.textContent = one.space_warn; sn.classList.add("is-warn"); }
    else { sn.classList.remove("is-warn"); sn.textContent = spaces.size === 1 ? (F.SPACE_SOURCE[ref.space_source] || "") + (ref.space_source === "camera" && ref.camera ? ` (${ref.camera})` : "") : "컷마다 다릅니다"; }
    // Resolve 가 알려 준 값을 그대로 보여 준다 (인식하지 못했을 때 무엇이 왔는지 알 수 있게)
    const conn = ui.st.conn || {};
    sn.title = `Resolve 클립: ${ref.space_raw || "(없음)"}\nResolve 프로젝트 입력: ${conn.input_space || "(없음)"}\n색 관리: ${conn.science || "(없음)"}`;
    if (ref.space_source !== "resolve" && ref.space_source !== "user" && !(one && one.space_warn))
      sn.textContent += ` · Resolve 클립 "${ref.space_raw || "없음"}", 프로젝트 "${conn.input_space || "없음"}"`;

    const notes = [];
    if (one) {
      if (!one.media_ok) notes.push([one.media_note || "원본을 읽을 수 없습니다", true, "i-file"]);
      else if (one.error) notes.push([one.error, true, "i-warn"]);
      if (!one.node) notes.push([`${st.settings.node_label} 노드가 없어 Resolve 에 쓸 수 없습니다`, true, "i-unlink"]);
      if (one.write_failed) notes.push(["Resolve 가 값을 받지 않았습니다. 노드 구성을 확인하세요", true, "i-warn"]);
      if (one.retimed) notes.push(["속도가 바뀐 컷입니다", false, "i-ramp"]);
      if (one.analyzed) {
        notes.push([one.faces ? `얼굴 ${one.faces}명을 찾았습니다` : "얼굴이 없는 컷입니다", false, "i-target"]);
        for (const n of (one.auto?.notes || [])) if (F.NOTE[n]) notes.push([F.NOTE[n][0], F.NOTE[n][1], F.KIND_ICON[n] || (F.NOTE[n][1] ? "i-ring" : "i-ring")]);
      }
    }
    $("#notes").innerHTML = notes.map(([t, w, i]) => `<li class="${w ? "is-warn" : ""}">${icon(i)}<span>${F.esc(t)}</span></li>`).join("");
  } else {
    const gn = $("#g-name");
    if (document.activeElement !== gn) gn.value = g.name;
    $$("#seg-method button").forEach((b) => b.classList.toggle("is-on", b.dataset.v === (g.method || "level")));
    $("#g-method-note").textContent = g.method === "edge"
      ? "컷이 바뀌는 순간의 조명은 같다고 보고, 앞 컷의 끝과 뒤 컷의 처음에서 같은 인물의 스킨을 잇습니다. 컷 안에서 조명이 변해도 됩니다."
      : "";
    $$("#seg-mode button").forEach((b) => b.classList.toggle("is-on", b.dataset.v === (g.ref ? "reference" : g.mode === "median" ? "median" : "reference")));
    const ref = g.ref ? st.cuts.find((c) => c.key === g.ref) : null;
    const lines = [];
    if (g.mode === "median") lines.push("그룹의 가운데 값에 모두 맞춥니다. 실수로 튄 컷 몇 개에 흔들리지 않습니다.");
    else if (ref) lines.push(`${F.pad2(ref.index)}번 컷에 나머지를 맞춥니다.`);
    else lines.push("기준 컷이 없습니다. 컷을 고르고 '기준 컷'을 누르세요. 지금은 그룹 중앙값에 맞춥니다.");
    if (g.identities) lines.push(`인물 ${g.identities}명을 구분했습니다.`);
    if ((g.cameras || []).length > 1) {
      const cams = g.cameras.map((c) => `${c.id} ${c.n}컷` + (c.ref ? " (기준)" : c.conf === "none" ? "" : ` 채도 ${F.percent(c.sat)}`)).join(", ");
      lines.push(`카메라 ${g.cameras.length}대로 나눴습니다 (${g.cameras_by === "image" ? "영상 특성" : "파일 정보"} 기준): ${cams}.`);
    }
    if (g.bridge) lines.push("기준 컷에 얼굴이 없어 밝기 분포로 이었습니다.");
    $("#g-note").innerHTML = lines.map(F.esc).join("<br>");
    $("#g-note").style.marginLeft = "0";
    const gs = $("#g-strength"), pct = Math.round((g.strength ?? 1) * 100);
    if (document.activeElement !== gs) gs.value = pct;
    gs.style.setProperty("--p", gs.value + "%");
    $("#g-strength-out").textContent = gs.value + "%";
    $("#g-strength-note").textContent = pct >= 100 ? "" : pct === 0 ? "자동 보정을 쓰지 않습니다. 직접 더한 값만 남습니다."
      : `기준과의 차이를 ${pct}%만 줄입니다. 컷마다 다른 조명을 일부러 남길 때 씁니다.`;
    renderPeople(g);
  }
}

/* ────────────────────────────────────────────────────── 인물 */
function renderPeople(g) {
  const people = g.people || [], box = $("#g-people");
  box.hidden = !people.length;
  if (!people.length) return;
  const alive = new Set(people.flatMap((p) => p.faces.map((f) => f.key + "#" + f.fi)));
  if (ui.faceGroup !== g.id) { ui.faceGroup = g.id; ui.faceSel = new Set(); }
  for (const k of [...ui.faceSel]) if (!alive.has(k)) ui.faceSel.delete(k);
  const sig = JSON.stringify([g.id, people.map((p) => [p.id, p.edited, p.faces.map((f) => [f.key, f.fi, f.thumb])]), [...ui.faceSel]]);
  if (sig !== ui.peopleSig) {
    ui.peopleSig = sig;
    $("#people-list").innerHTML = people.map((p, i) => `<div class="person${p.edited ? " is-edited" : ""}"><span class="person-n" title="${p.edited ? "직접 고친 인물" : ""}">${i + 1}</span><div class="person-faces">` +
      p.faces.map((f) => { const id = f.key + "#" + f.fi; return `<button class="face${ui.faceSel.has(id) ? " is-on" : ""}" data-face="${F.esc(id)}" title="${F.pad2(f.index)}번 컷">${f.thumb ? `<img src="${F.esc(f.thumb)}" alt="" loading="lazy">` : `<span>${F.pad2(f.index)}</span>`}</button>`; }).join("") +
      `</div></div>`).join("");
  }
  const n = ui.faceSel.size;
  $("#people-merge").disabled = n < 2;
  $("#people-split").disabled = n < 1;
  $("#people-reset").disabled = !people.some((p) => p.edited);
  $("#people-hint").textContent = n ? `얼굴 ${n}개 선택` : "잘못 묶인 얼굴을 눌러 고칩니다";
}

function peopleAct(action) {
  const g = activeGroup(); if (!g) return;
  const faces = [...ui.faceSel].map((id) => { const i = id.lastIndexOf("#"); return [id.slice(0, i), Number(id.slice(i + 1))]; });
  ui.faceSel = new Set(); ui.peopleSig = "";
  act("people", { gid: g.id, action, faces });
}

/* ────────────────────────────────────────────────────── 마지막 다듬기 */
const FIN_WHY = { no_black: "화면에 블랙이 없음", black_far: "블랙이 많이 다름", white_far: "화이트가 많이 다름", white_clip: "화이트 클리핑",
  tint_far: "블랙의 색이 큼 (조명색으로 봄)", no_response: "곡선으로 맞출 수 없는 화면", no_group: "대비: 그룹이 없음", floor_copied: "블랙이 없는 화면: 다른 컷과 같은 만큼 바닥을 옮김", no_source: "대비: 원본 프레임이 없음", write_failed: "Resolve 에 값이 걸리지 않음", con_far: "대비가 많이 다름" };
const FIN_PART = { levels: "레벨", tint: "블랙 색", contrast: "대비", rolloff: "롤오프", sat: "채도" };
const FIN_PARTS = [
  ["levels", "블랙 · 화이트 레벨", "전체 중앙값에서 조금 벗어난 컷의 블랙과 화이트를 맞춥니다"],
  ["tint", "블랙에 낀 색", "가장 어두운 곳에 낀 초록 · 마젠타 같은 색을 뺍니다. 어두운 쪽에만 걸리는 곡선이라 미드톤 · 하이라이트의 색은 그대로입니다"],
  ["contrast", "미드톤 대비", "같은 그룹 안에서 미드톤 대비를 맞춥니다. 블랙과 화이트의 끝은 움직이지 않습니다"],
  ["rolloff", "하이라이트 롤오프", "기준보다 밝은 하이라이트를 미드톤은 그대로 두고 부드럽게 눌러 같은 높이에 닿게 합니다"],
  ["sat", "채도 상한", "색이 유난히 센 컷에서 센 색만 부드럽게 누릅니다. 약한 색은 전혀 건드리지 않습니다"],
];
function finishPop() {
  const st = ui.st, s = st.settings, f = st.finish, pc = (v) => v == null ? "–" : (v * 100).toFixed(1);
  const opt = ui.fin || (ui.fin = { parts: new Set(["levels", "tint", "contrast", "rolloff", "sat"]), tint: "neutral", sat_top: 0.25, floor: null });
  const n = st.cuts.filter((c) => c.has_trim).length, wrote = st.cuts.filter((c) => c.trim).length;
  const rows = f ? f.rows.slice().sort((a, b) => a.index - b.index) : [];
  const tg = f ? f.targets.all : null;
  const tgOf = (r) => f ? (f.targets.groups[r.group] || f.targets.all) : null;
  const tintTxt = (t) => t ? ["R", "G", "B"].map((c, i) => `${c}${t[i] >= 0 ? "+" : "−"}${Math.abs(t[i] * 100).toFixed(2)}`).join(" ") : "–";
  const cell = (r, k) => `${pc(r[k])}${r.status === "fixed" && r.after ? ` → ${pc(r.after[k])}` : ""}`;
  const conCell = (r) => {
    const t = tgOf(r) && tgOf(r).con, a = r.src_con ? r.con / r.src_con : null, b = r.after && r.src_con ? r.after.con / r.src_con : null;
    const x = (v) => v == null ? "–" : "×" + v.toFixed(2);
    return `<td title="원본보다 미드톤을 몇 배 세웠는가. 그룹 기준 ${x(t)}">${x(a)}${r.status === "fixed" && b != null ? ` → ${x(b)}` : ""}</td>`;
  };
  const tintOf = (m) => m && m.black_rgb ? Math.max(...m.black_rgb.map((v) => Math.abs(v - m.black))) : null;
  const list = rows.map((r) => `<tr class="fin-${r.status}"><td>${F.pad2(r.index)}</td><td>${cell(r, "black")}</td>
    <td>${pc(tintOf(r))}${r.status === "fixed" && r.after ? ` → ${pc(tintOf(r.after))}` : ""}</td><td>${cell(r, "white")}</td>
    ${conCell(r)}<td>${cell(r, "sat")}</td>
    <td>${[...(r.did || []).map((d) => FIN_PART[d]), ...r.why.map((w) => FIN_WHY[w] || w)].join(", ") || (r.status === "ref" ? "기준용으로 잼" : "이미 맞음")}</td></tr>`).join("");
  const p = h("div", "pop is-wide is-sug is-fin", `<h3>마지막 다듬기</h3>
    <p class="pop-text">그레이딩이 끝난 화면을 Resolve 에서 컷마다 스틸로 뽑아 재고, 기준(같은 그룹, 없으면 전체의 중앙값)에서 벗어난 컷만 <b>${F.esc(s.trim_label)}</b> 노드의 LUT 로 맞춥니다. 곡선마다 맡은 구간 밖은 건드리지 않습니다. 맞추는 컷은 스틸을 5~15장 뽑으므로 컷당 10~20초 걸리고, 그동안 재생헤드가 움직입니다.</p>
    <div class="pop-row"><span>값을 쓸 노드<small>Grain 바로 앞에 두고 Gamma 는 기본값으로 둡니다. ${n}컷에 있음${wrote ? `, ${wrote}컷에 값을 씀` : ""}</small></span>
      <input type="text" data-set="trim_label" value="${F.esc(s.trim_label)}" maxlength="40" spellcheck="false" style="width:90px"></div>
    ${FIN_PARTS.map(([k, name, tip]) => `<label class="pop-row fin-part" title="${tip}"><span>${name}<small>${tip}</small></span><input type="checkbox" data-part="${k}"${opt.parts.has(k) ? " checked" : ""}></label>`).join("")}
    <div class="pop-row"><span>${F.esc(s.trim_label)} 노드의 위치<small>${f && f.enc ? `지난번에 알아낸 위치: ${f.enc === "d" ? "출력 변환 뒤 (화면 신호)" : "타임라인 색공간 (로그)"}. ` : ""}자동이면 처음에 재서 알아냅니다</small></span>
      <div class="seg" id="fin-space">${[["auto", "자동"], ["log", "타임라인 색공간"], ["display", "출력 변환 뒤"]].map(([v, t]) => `<button data-v="${v}" class="${(s.trim_space || "auto") === v ? "is-on" : ""}">${t}</button>`).join("")}</div></div>
    <div class="pop-row"><span>블랙 바닥<small>컷끼리 맞추기만 하거나, 모든 컷의 블랙을 정한 밝기(화면 신호, 감마 2.4 기준)로 옮깁니다. 바닥 근처만 움직이고 미드톤은 그대로입니다. 유튜브용이면 1.5~2% 를 권합니다${tg && tg.floor != null ? `. 지난번 목표 ${(tg.floor * 100).toFixed(1)}%` : ""}</small></span>
      <div class="seg" id="fin-floor">${[[null, "맞추기만"], [0.015, "1.5%"], [0.02, "2%"], [0.025, "2.5%"]].map(([v, t]) => `<button data-v="${v}" class="${opt.floor === v ? "is-on" : ""}">${t}</button>`).join("")}</div></div>
    <div class="pop-row"><span>블랙의 색을<small>룩에서 일부러 넣은 섀도 색이 있으면 "전체에 맞춤"을 고르세요${tg && tg.tint_seen ? `. 지금 전체의 블랙 색: ${tintTxt(tg.tint_seen)}` : ""}</small></span>
      <div class="seg" id="fin-tint"><button data-v="neutral" class="${opt.tint === "neutral" ? "is-on" : ""}">무채색으로</button><button data-v="match" class="${opt.tint === "match" ? "is-on" : ""}">전체에 맞춤</button></div></div>
    <div class="pop-row"><span>채도를 누를 컷<small>채도가 가장 센 컷부터 이만큼만 누릅니다</small></span>
      <div class="seg" id="fin-sat">${[[0.1, "상위 10%"], [0.25, "25%"], [0.5, "50%"]].map(([v, t]) => `<button data-v="${v}" class="${opt.sat_top === v ? "is-on" : ""}">${t}</button>`).join("")}</div></div>
    <div class="people-actions" style="padding:4px 12px 10px">
      <button class="btn is-solid" data-fin="run"${n ? "" : " disabled"}>${selKeys().length ? `고른 ${selKeys().length}컷 맞추기` : "재고 맞추기"}</button>
      <button class="btn" data-fin="measure"${n ? "" : " disabled"}>재기만 하기</button>
      <button class="tiny-btn" data-fin="reset"${wrote ? "" : " disabled"}>${selKeys().length ? `고른 ${selKeys().length}컷의 ` : ""}${F.esc(s.trim_label)} 값 지우기</button>
    </div>
    ${f ? `<div class="pop-sep"></div><div class="pop-row"><span>기준 (화면 신호 %)<small>블랙 ${pc(tg.black)}, 화이트 ${pc(tg.white)}, 채도 상한 ${pc(tg.sat)}</small></span></div>
      <div class="fin-table"><table><thead><tr><th>컷</th><th>블랙</th><th>블랙 색</th><th>화이트</th><th>대비</th><th>채도</th><th></th></tr></thead><tbody>${list}</tbody></table></div>` : ""}`);
  p.addEventListener("click", (e) => {
    const sp = e.target.closest("#fin-space button");
    if (sp) { act("settings", { trim_space: sp.dataset.v }); [...sp.parentElement.children].forEach((b) => b.classList.toggle("is-on", b === sp)); return; }
    const fl = e.target.closest("#fin-floor button");
    if (fl) {
      opt.floor = fl.dataset.v === "null" ? null : Number(fl.dataset.v);
      if (opt.floor != null) { opt.parts.add("levels"); const cb = p.querySelector('input[data-part="levels"]'); if (cb) cb.checked = true; }
      [...fl.parentElement.children].forEach((b) => b.classList.toggle("is-on", b === fl));
      return;
    }
    const sg = e.target.closest("#fin-tint button, #fin-sat button");
    if (sg) {
      if (sg.parentElement.id === "fin-tint") opt.tint = sg.dataset.v; else opt.sat_top = Number(sg.dataset.v);
      [...sg.parentElement.children].forEach((b) => b.classList.toggle("is-on", b === sg));
      return;
    }
    const b = e.target.closest("[data-fin]"); if (!b || b.disabled) return;
    const keys = selKeys();
    if (b.dataset.fin !== "reset" && !opt.parts.size) { toast("맞출 것을 하나 이상 고르세요"); return; }
    closePop();
    act("finish", { action: b.dataset.fin, keys: keys.length ? keys : null, parts: [...opt.parts], tint: opt.tint, sat_top: opt.sat_top, floor: opt.floor });
    if (b.dataset.fin !== "reset") toast("Resolve 에서 컷마다 스틸을 뽑아 잽니다. 끝날 때까지 Resolve 를 건드리지 마세요");
  });
  p.addEventListener("change", (e) => {
    const c = e.target.closest("input[data-part]");
    if (c) { c.checked ? opt.parts.add(c.dataset.part) : opt.parts.delete(c.dataset.part); return; }
    const i = e.target.closest("input[data-set]"); if (i) act("settings", { [i.dataset.set]: i.value });
  });
  return p;
}

/* ────────────────────────────────────────────────────── 암부 디테일 */
const SH_WHY = { no_look: "LOOK 노드가 없음", no_still: "스틸을 받지 못함", look_off_failed: "LOOK 을 끌 수 없음 (Resolve 19 이상)",
  no_curve: "곡선을 잴 수 없음", no_shadow: "펼칠 암부가 없음", no_crush: "블랙이 뭉치지 않음", write_failed: "Resolve 에 LUT 가 걸리지 않음", moved_mids: "미드톤이 움직여 걸지 않음 (노드 순서 확인)" };
function shadowPop() {
  const st = ui.st, s = st.settings, r0 = st.shadow;
  const opt = ui.sh || (ui.sh = { strength: "mid", top: 0.30 });
  const n = st.cuts.filter((c) => c.has_adj).length, wrote = st.cuts.filter((c) => c.adj).length, sel = selKeys().length;
  const pc = (v) => v == null ? "–" : (v * 100).toFixed(0) + "%";
  const rows = r0 ? r0.rows.slice().sort((a, b) => a.index - b.index).map((r) => `<tr class="fin-${r.status === "fixed" ? "fixed" : "skip"}"><td>${F.pad2(r.index)}</td>
    <td>${r.status === "fixed" ? `${pc(r.crushed_before)} → ${pc(r.crushed_after)}` : "–"}</td>
    <td>${r.detail_x ? "×" + r.detail_x.toFixed(2) : "–"}</td>
    <td>${r.status === "fixed" ? (r.above_shift * 100).toFixed(1) : "–"}</td>
    <td>${r.status === "fixed" ? "펼침 ×" + r.k.toFixed(1) : (SH_WHY[r.why] || "")}</td></tr>`).join("") : "";
  const p = h("div", "pop is-wide is-sug is-fin", `<h3>암부 디테일 (ADJ)</h3>
    <p class="pop-text">필름 에뮬레이션 OFX 처럼 블랙 근처를 눌러 뭉개는 룩 앞에서, 뭉치는 구간만 미리 펼칩니다. 컷마다 같은 프레임을 <b>${F.esc(s.look_label)}</b> 을 끈 채로 한 장, 켠 채로 한 장 뽑아 룩의 곡선을 재고 (같은 그룹은 처음 컷의 곡선을 함께 써서 나머지 컷은 한 장만), 블랙 포인트와 아래에서 고른 밝기 위(미드톤 · 하이라이트 · 대비)는 그대로 둔 채 그 사이만 펼치는 LUT 를 <b>${F.esc(s.adj_label)}</b> 노드에 겁니다. 건 뒤에 한 장 더 뽑아 확인합니다. 컷당 스틸 3장.</p>
    <div class="pop-row"><span>노드<small>순서: NR → IDT → EXPOSURE → MATCH → <b>${F.esc(s.adj_label)}</b> → <b>${F.esc(s.look_label)}</b> → (TRIM) → Grain. ${n}컷에 ${F.esc(s.adj_label)} 있음${wrote ? `, ${wrote}컷에 걸려 있음` : ""}</small></span>
      <span class="pair"><input type="text" data-set="adj_label" value="${F.esc(s.adj_label)}" maxlength="40" spellcheck="false" style="width:64px"><input type="text" data-set="look_label" value="${F.esc(s.look_label)}" maxlength="40" spellcheck="false" style="width:64px"></span></div>
    <div class="pop-row"><span>세기<small>세게 할수록 뭉친 곳의 결이 살아나지만 노이즈도 함께 보입니다. NR 을 먼저 정하세요</small></span>
      <div class="seg" id="sh-strength">${[["low", "약하게"], ["mid", "보통"], ["high", "세게"]].map(([v, t]) => `<button data-v="${v}" class="${opt.strength === v ? "is-on" : ""}">${t}</button>`).join("")}</div></div>
    <div class="pop-row"><span>어디까지 펼칠까<small>화면 밝기 이 위는 그대로 둡니다. 넓을수록 위쪽 암부를 조금 더 모아 깊은 곳을 펼칩니다</small></span>
      <div class="seg" id="sh-top">${[[0.2, "깊은 암부만"], [0.3, "암부"], [0.4, "넓게"]].map(([v, t]) => `<button data-v="${v}" class="${opt.top === v ? "is-on" : ""}">${t}</button>`).join("")}</div></div>
    <div class="people-actions" style="padding:4px 12px 10px">
      <button class="btn is-solid" data-sh="run"${n ? "" : " disabled"}>${sel ? `고른 ${sel}컷에 걸기` : "재고 걸기"}</button>
      <button class="tiny-btn" data-sh="reset"${wrote ? "" : " disabled"}>${sel ? `고른 ${sel}컷의 ` : ""}${F.esc(s.adj_label)} 암부 LUT 떼기</button>
    </div>
    <p class="pop-text" style="padding-top:0">마지막 다듬기(TRIM) 를 쓴다면 암부 디테일을 먼저 하고 다듬기를 하세요.</p>
    ${rows ? `<div class="pop-sep"></div><div class="fin-table"><table><thead><tr><th>컷</th><th>뭉친 넓이</th><th>암부 디테일</th><th>미드톤 변화 %</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>` : ""}`);
  p.addEventListener("click", (e) => {
    const sg = e.target.closest("#sh-strength button, #sh-top button");
    if (sg) {
      if (sg.parentElement.id === "sh-strength") opt.strength = sg.dataset.v; else opt.top = Number(sg.dataset.v);
      [...sg.parentElement.children].forEach((b) => b.classList.toggle("is-on", b === sg));
      return;
    }
    const b = e.target.closest("[data-sh]"); if (!b || b.disabled) return;
    const keys = selKeys();
    closePop();
    act("shadow", { action: b.dataset.sh, keys: keys.length ? keys : null, strength: opt.strength, top: opt.top });
    if (b.dataset.sh === "run") toast(`컷마다 ${s.look_label} 을 잠깐 끄고 켜며 스틸을 뽑습니다. 끝날 때까지 Resolve 를 건드리지 마세요`);
  });
  p.addEventListener("change", (e) => { const i = e.target.closest("input[data-set]"); if (i) act("settings", { [i.dataset.set]: i.value }); });
  return p;
}

/* ────────────────────────────────────────────────────── 검수 */
const QC_KIND = { jump: "경계에서 튐", outlier: "그룹 안에서 혼자 다름", inside: "컷 안에서 변함" };
function qcPop() {
  const st = ui.st, q = st.qc, strict = ui.qcStrict || "normal";
  const issues = q ? q.issues : [];
  const byWhat = (w) => issues.filter((i) => (i.whats || [i.what]).includes(w)).length;
  const list = issues.map((i, n) => `<button class="qc-item ${i.level === "error" ? "is-err" : ""}" data-i="${n}">
      <span class="qc-dot"></span><span class="qc-text">${F.esc(i.text)}</span><small>${QC_KIND[i.kind]}</small></button>`).join("");
  const p = h("div", "pop is-wide is-sug is-fin", `<h3>검수</h3>
    <p class="pop-text">그레이딩된 화면을 컷의 처음과 끝에서 스틸로 뽑아, 같은 그룹 안에서 이어지는 컷끼리 노출 · 대비 · 채도 · 색이 튀는 곳과 그룹 안에서 혼자 다른 컷을 찾습니다. 값은 바꾸지 않습니다. 컷당 스틸 2장.</p>
    <div class="pop-row"><span>얼마나 엄격하게<small>엄격하게를 고르면 그룹이 없는 바로 옆 컷끼리도 봅니다</small></span>
      <div class="seg" id="qc-strict">${[["loose", "느슨하게"], ["normal", "보통"], ["strict", "엄격하게"]].map(([v, t]) => `<button data-v="${v}" class="${strict === v ? "is-on" : ""}">${t}</button>`).join("")}</div></div>
    <div class="people-actions" style="padding:4px 12px 10px">
      <button class="btn is-solid" id="qc-run"${st.conn.project ? "" : " disabled"}>검수하기</button>
      ${selKeys().length > 1 ? `<button class="btn" id="qc-run-sel">고른 ${selKeys().length}컷만</button>` : ""}
    </div>
    ${q ? `<div class="pop-sep"></div><div class="pop-row"><span>${issues.length ? `${issues.length}건` : "튀는 곳을 찾지 못했습니다"}<small>노출 ${byWhat("exposure")} · 대비 ${byWhat("contrast")} · 채도 ${byWhat("sat")} · 색 ${byWhat("color")}. 누르면 그 컷으로 갑니다</small></span></div>
      <div class="qc-list">${list}</div>` : ""}`);
  p.addEventListener("click", (e) => {
    const sb = e.target.closest("#qc-strict button");
    if (sb) { ui.qcStrict = sb.dataset.v; [...sb.parentElement.children].forEach((b) => b.classList.toggle("is-on", b === sb)); return; }
    if (e.target.closest("#qc-run") || e.target.closest("#qc-run-sel")) {
      const keys = e.target.closest("#qc-run-sel") ? selKeys() : null;
      closePop(); act("qc", { keys, strict: ui.qcStrict || "normal" });
      toast("컷마다 처음과 끝을 스틸로 뽑아 봅니다. 끝날 때까지 Resolve 를 건드리지 마세요");
      return;
    }
    const it = e.target.closest(".qc-item");
    if (it) {
      const i = issues[Number(it.dataset.i)];
      const ids = i.keys.map((k) => ui.st.cuts.find((c) => c.key === k)).filter(Boolean).map((c) => c.id);
      if (!ids.length) return;
      setFilter("all"); ui.sel = new Set(ids); ui.anchor = ids[0]; render();
      ui.cards.get(ids[0])?.el.scrollIntoView({ block: "center", behavior: "smooth" });
      const c0 = ui.st.cuts.find((c) => c.id === ids[ids.length - 1]);
      act("goto", { id: c0.id, start: i.kind === "jump" });
      $$(".qc-item", p).forEach((b) => b.classList.toggle("is-on", b === it));
    }
  });
  return p;
}

/* ────────────────────────────────────────────────────── NR · Grain 노드 */
function nodesPop() {
  const st = ui.st, s = st.settings, cuts = st.cuts;
  const nNr = cuts.filter((c) => c.has_nr).length, nGr = cuts.filter((c) => c.has_grain).length;
  // 그레이딩된 화면에서 잰 값이 있으면 그것으로 (섀도를 들어 올려 커진 노이즈까지 잡힌다), 없으면 원본에서 잰 값으로
  const graded = cuts.some((c) => c.has_nr && c.gnoise != null);
  const basis = graded ? "graded" : "source";
  const meas = cuts.filter((c) => c.has_nr && (graded ? c.gnoise : c.noise) != null).map((c) => graded ? c.gnoise : c.noise).sort((a, b) => a - b);
  const nOn = cuts.filter((c) => c.has_nr && c.nr_on).length;
  const sw = (key, on) => `<button class="switch" role="switch" aria-checked="${!!on}" data-set="${key}"><i></i></button>`;
  const todo = cuts.filter((c) => c.media_ok && c.noise == null).length;
  const gl = s.grain_label.trim().toLowerCase(), gcount = (c) => (c.labels || []).filter((l) => l.startsWith(gl)).length;
  const nGrN = cuts.filter((c) => gcount(c) > 0).length, nGrMax = Math.max(0, ...cuts.map(gcount)), gr = st.grain;
  const lo = meas.length ? meas[0] : 0, hi = meas.length ? meas[meas.length - 1] : 1;
  const mid = meas.length ? meas[Math.floor(meas.length / 2)] : 0;
  const row = (which, label, n) => `<div class="pop-row"><span>${which === "nr" ? "노이즈 리덕션" : "그레인"}<small>라벨 <input type="text" data-set="${which}_label" value="${F.esc(label)}" maxlength="40" spellcheck="false" style="width:74px"> , ${n}컷에 있음</small></span>
      <span class="pair"><button class="btn" data-node="${which}" data-on="1">전부 켜기</button><button class="btn" data-node="${which}" data-on="0">전부 끄기</button></span></div>`;
  const p = h("div", "pop is-wide", `<h3>NR · Grain 노드</h3>
    <p class="pop-text">라벨이 이 이름으로 시작하는 노드(NR, NR 2 …)를 모든 컷에서 한꺼번에 켜고 끕니다. 컷을 골라 두면 고른 컷에만 적용합니다. Resolve 19 이상에서 됩니다. Neat Video 의 설정값(강도 · 프로파일)은 Resolve API 로 바꿀 수 없어 켜고 끄기만 합니다.</p>
    ${row("nr", s.nr_label, nNr)}${row("grain", s.grain_label, nGr)}
    <div class="pop-sep"></div>
    <div class="pop-row"><span>노이즈가 많은 컷만 NR 켜기<small id="nz-note"></small></span>
      <button class="btn" id="nz-measure"${nNr ? "" : " disabled"} title="NR 을 끈 채로 컷마다 스틸 2장을 뽑아, 그레이딩된 화면의 노이즈를 잽니다">${graded ? "다시 재기" : "그레이딩된 화면에서 재기"}</button></div>
    ${meas.length >= 2 ? `<div class="strength" style="padding:0 12px 8px"><input type="range" id="nz-thr" min="0" max="1000" value="500" aria-label="노이즈 기준"><output id="nz-out"></output></div>
      <div class="pop-row"><span></span><button class="btn is-solid" id="nz-apply">이 기준으로 적용</button></div>` : ""}
    <div class="pop-row"><span>스틸을 뽑는 동안 NR 끄기<small>마지막 다듬기 · 검수에서 스틸마다 Neat Video 를 렌더하지 않게 잠깐 끄고 원래대로 켭니다. 블랙 측정이 아주 조금 달라질 수 있지만 훨씬 빠릅니다. 지금 ${nOn}컷에서 켜져 있음</small></span>${sw("nr_off_stills", s.nr_off_stills !== false)}</div>
    <div class="pop-sep"></div>
    <div class="pop-row"><span>그레인을 컷의 노이즈에 맞추기<small>라벨이 ${F.esc(s.grain_label)} (으)로 시작하는 노드를 세기별로 여러 개 두면(예: Grain, Grain 2, Grain 3. 뒤로 갈수록 세게) 컷마다 그레이딩된 화면의 노이즈를 재서 하나를 골라 켭니다. 깨끗한 컷에는 센 것을, 거친 컷에는 약한 것을 켜 전체 질감을 맞춥니다. 컷당 스틸 2장. ${nGrN}컷에 ${nGrMax}단계</small></span>
      <button class="btn is-solid" id="grain-auto"${nGrN ? "" : " disabled"}>재고 맞추기</button></div>
    ${gr ? `<div class="fin-table"><table><thead><tr><th>컷</th><th>원래 노이즈</th><th>그레인</th><th>합친 질감</th></tr></thead><tbody>${gr.rows.slice().sort((a, b) => a.index - b.index).map((r) => `<tr class="fin-fixed"><td>${F.pad2(r.index)}</td><td>${(r.noise * 1000).toFixed(1)}</td><td>${r.level ? r.level + "단계" : "없음"}</td><td>${(r.total * 1000).toFixed(1)}</td></tr>`).join("")}</tbody></table></div>
      <div class="pop-row"><span><small>목표 ${(gr.target * 1000).toFixed(1)}, 단계별 세기 ${gr.grains.map((g) => (g * 1000).toFixed(1)).join(" / ")} (화면 신호 ‰)</small></span></div>` : ""}
    ${todo ? `<button class="pop-item" data-do="analyze-all">${icon("i-refresh")}아직 재지 않은 ${todo}컷의 노이즈 측정</button>` : ""}`);
  const thr = () => { const r = $("#nz-thr", p); const t = r ? Number(r.value) / 1000 : 0.5; return lo * Math.pow(hi / Math.max(lo, 1e-9), t); };
  const upd = () => {
    const note = $("#nz-note", p);
    if (meas.length < 2) { note.textContent = todo ? "먼저 노이즈를 측정해야 합니다" : "NR 노드가 있는 분석된 컷이 없습니다"; return; }
    const t = thr(), on = meas.filter((v) => v >= t).length;
    $("#nz-out", p).textContent = on + "컷";
    $("#nz-thr", p).style.setProperty("--p", $("#nz-thr", p).value / 10 + "%");
    note.textContent = `${graded ? "그레이딩된 화면(NR 끈 상태)" : "원본"}에서 잰 ${meas.length}컷 중 ${on}컷은 켜고 ${meas.length - on}컷은 끕니다. 결과를 눈으로 확인하세요`;
  };
  if (meas.length >= 2) {
    const r = $("#nz-thr", p);
    r.value = String(Math.round(1000 * Math.log(Math.max(mid, 1e-9) / Math.max(lo, 1e-9)) / Math.max(Math.log(hi / Math.max(lo, 1e-9)), 1e-9)));
    r.addEventListener("input", upd);
    $("#nz-apply", p).addEventListener("click", () => { act("nodes/auto", { threshold: thr(), basis }); closePop(); });
  }
  upd();
  p.addEventListener("click", (e) => {
    const b = e.target.closest("[data-node]");
    if (b) { const keys = selKeys(); act("nodes", { which: b.dataset.node, on: b.dataset.on === "1", keys: keys.length ? keys : null }); return; }
    const swb = e.target.closest("button.switch[data-set]");
    if (swb) {
      const on = swb.getAttribute("aria-checked") !== "true";
      swb.setAttribute("aria-checked", String(on));
      act("settings", { [swb.dataset.set]: on });
      return;
    }
    if (e.target.closest("#nz-measure")) {
      const keys = selKeys();
      closePop(); act("nodes/measure", { keys: keys.length ? keys : null });
      toast("NR 을 끈 채로 컷마다 스틸을 두 장씩 뽑아 노이즈를 잽니다. 끝나면 NR 은 원래대로 켜집니다");
      return;
    }
    if (e.target.closest("#grain-auto")) { closePop(); act("grain/auto"); toast("컷마다 스틸을 두 장씩 뽑아 노이즈를 잽니다. 끝날 때까지 Resolve 를 건드리지 마세요"); return; }
    if (e.target.closest('[data-do="analyze-all"]')) { closePop(); act("analyze/all"); toast("모든 컷의 노이즈를 측정합니다"); }
  });
  p.addEventListener("change", (e) => { const i = e.target.closest("input[data-set]"); if (i) act("settings", { [i.dataset.set]: i.value }); });
  return p;
}

/* ────────────────────────────────────────────────────── 그룹 제안 */
function suggestPop() {
  const st = ui.st, list = (st.suggestions || []).map((x, i) => ({ ...x, i })).filter((x) => x.keys.length);
  const p = h("div", "pop is-wide is-sug", `<h3>같은 세팅으로 보이는 컷</h3>
    <p class="pop-text">밝기 분포와 색, 인물이 함께 닮은 컷끼리 모았습니다. 틀릴 수 있으니 확인하고 묶으세요. 묶은 뒤에도 컷을 빼거나 더할 수 있습니다.</p>` +
    list.map((x) => {
      const cuts = x.keys.map((k) => st.cuts.find((c) => c.key === k)).filter(Boolean);
      const strip = cuts.slice(0, 5).map((c) => c.thumb ? `<img src="${F.esc(c.thumb)}" alt="" title="${F.pad2(c.index)}번 컷">` : "").join("") + (cuts.length > 5 ? `<span class="sug-more">+${cuts.length - 5}</span>` : "");
      return `<div class="sug" data-i="${x.i}"><div class="sug-strip">${strip}</div><div class="sug-row"><span>${cuts.map((c) => F.pad2(c.index)).join(" · ")}</span>` +
        `<button class="btn" data-sug="show">컷 보기</button><button class="btn" data-sug="skip">넘기기</button><button class="btn is-solid" data-sug="take">그룹으로 묶기</button></div></div>`;
    }).join(""));
  p.addEventListener("click", (e) => {
    const b = e.target.closest("[data-sug]"); if (!b) return;
    const i = Number(b.closest(".sug").dataset.i), x = (ui.st.suggestions || [])[i];
    if (b.dataset.sug === "show" && x) {
      const ids = x.keys.map((k) => ui.st.cuts.find((c) => c.key === k)).filter(Boolean).map((c) => c.id);
      closePop(); setFilter("all"); ui.sel = new Set(ids); ui.anchor = ids[0]; render();
      ui.cards.get(ids[0])?.el.scrollIntoView({ block: "center", behavior: "smooth" });
      return;
    }
    closePop(); ui.sugSeen = false;
    act("suggest/resolve", { index: i, accept: b.dataset.sug === "take" });
  });
  return p;
}

/* ────────────────────────────────────────────────────── 동작 */
function stepSize(ev) {
  const s = ui.st.steps;
  return ev && (ev.ctrlKey || ev.metaKey) ? s.exp_coarse : ev && ev.shiftKey ? s.exp_fine : s.exp;
}

/* 암부 디테일: 지금 고른 범위(컷 / 그룹 전체)의 ADJ 가 있는 컷 */
function adjKeys() {
  const m = mode();
  let cuts = m === "group" ? ui.st.cuts.filter((c) => c.group === activeGroup().id) : m === "cut" ? selCuts() : [];
  return [...new Set(cuts.filter((c) => c.has_adj).map((c) => c.key))];
}
function tbKeys() {
  const m = mode();
  const cuts = m === "group" ? ui.st.cuts.filter((c) => c.group === activeGroup().id) : m === "cut" ? selCuts() : [];
  return [...new Set(cuts.filter((c) => c.has_trim).map((c) => c.key))];
}
function renderTb() {
  const st = ui.st, sec = $("#m-tb");
  if (!sec) return;
  const m = mode();
  sec.hidden = !st.cuts.some((c) => c.has_trim) || m === "none";
  if (sec.hidden) return;
  const keys = tbKeys(), cuts = st.cuts.filter((c) => keys.includes(c.key));
  $("#tb-scope").textContent = m === "group" ? `그룹 ${keys.length}컷` : keys.length > 1 ? `${keys.length}컷` : "";
  const vs = cuts.map((c) => c.trim_black || 0), same = vs.length && Math.max(...vs) - Math.min(...vs) < 1e-5;
  $("#tb-val").textContent = !vs.length ? "–" : same ? `${vs[0] >= 0 ? "+" : "−"}${Math.abs(vs[0] * 100).toFixed(2)}%` : "컷마다 다름";
  $$("#m-tb [data-tb]").forEach((b) => { b.disabled = !keys.length || !!st.job; });
  $("#tb-note").textContent = !keys.length ? `고른 컷에 ${st.settings.trim_label} 노드가 없습니다`
    : `어두운 쪽만 움직이고 미드톤은 그대로입니다. ${m === "group" ? "그룹의 모든 컷에 같은 양을 더합니다" : "고른 컷에 더합니다"}`;
}
function renderFade() {
  const st = ui.st, sec = $("#m-fade");
  if (!sec) return;
  const m = mode();
  sec.hidden = !st.cuts.some((c) => c.has_trim) || m === "none";
  if (sec.hidden) return;
  const keys = tbKeys(), cuts = st.cuts.filter((c) => keys.includes(c.key));
  $("#fd-scope").textContent = m === "group" ? `그룹 ${keys.length}컷` : keys.length > 1 ? `${keys.length}컷` : "";
  const sig = (c) => JSON.stringify(c.film_fade || null), same = new Set(cuts.map(sig)).size <= 1;
  const f = (cuts[0] && cuts[0].film_fade) || { fl: 0, ft: 0, fc: 0, fs: 0 };
  const PRE = { print: { fl: 4, ft: -1, fc: 8, fs: 4 }, matte: { fl: 8, ft: 0, fc: 10, fs: 6 }, vintage: { fl: 12, ft: 1, fc: 14, fs: 8 } };
  const name = !same ? "컷마다 다름" : !cuts[0] || !cuts[0].film_fade ? "꺼짐" : (Object.entries(PRE).find(([, v]) => JSON.stringify(v) === JSON.stringify({ fl: f.fl, ft: f.ft, fc: f.fc, fs: f.fs })) || ["직접"])[0];
  $("#fd-val").textContent = { print: "프린트", matte: "매트", vintage: "빈티지" }[name] || name;
  $("#fd-fl").textContent = `+${(f.fl * 0.5).toFixed(1)}%`;
  $("#fd-fc").textContent = `${(100 - f.fc * 0.5).toFixed(1)}%`;
  $("#fd-fs").textContent = f.fs ? `−${f.fs * 5}%` : "0%";
  $("#fd-ft").textContent = ["쿨 2", "쿨 1", "중성", "웜 1", "웜 2"][f.ft + 2];
  $$("#m-fade button").forEach((b) => { b.disabled = !keys.length || !!st.job; });
  $("#fd-note").textContent = !keys.length ? `고른 컷에 ${st.settings.trim_label} 노드가 없습니다`
    : `LOOK 뒤 ${st.settings.trim_label} 노드에 같은 곡선으로 겁니다 (스틸을 재지 않음). 미드톤은 그대로. ${m === "group" ? "그룹의 모든 컷에" : "고른 컷에"}`;
}
/* 오른쪽 패널 탭: 노출 · WB / 대비 · 채도 / 마감 / 정보. 값이 들어 있는 탭에는 점을 찍는다 */
// 미니 스코프: 고른 컷(없으면 그룹의 기준 컷)의 썸네일을 그대로 읽는다
let scopeRaf = 0;
function scopeCut() {
  if (!ui.st) return null;
  if (ui.sel.size) return ui.byId.get(ui.anchor && ui.sel.has(ui.anchor) ? ui.anchor : [...ui.sel][0]) || null;
  const g = activeGroup();
  return g && g.ref ? ui.st.cuts.find((c) => c.key === g.ref && c.group === g.id) || null : null;
}
function queueScope() { if (!scopeRaf) scopeRaf = requestAnimationFrame(() => { scopeRaf = 0; renderScope(); }); }
const pct = (v) => (v <= 0 ? "0%" : v < 0.001 ? "0.1% 미만" : `${(v * 100).toFixed(1)}%`);
function renderScope() {
  const sec = $("#m-scope");
  if (!sec || !ui.st) return;
  $$("#seg-scopemode button").forEach((b) => b.classList.toggle("is-on", b.dataset.v === ui.scopeMode));
  sec.classList.toggle("is-off", ui.scopeMode === "off");
  if (ui.scopeMode === "off" || $("#meter-body").hidden) return;
  const c = scopeCut();
  const px = c ? thumbs.pixels(c.id) : null;
  const useR = !!(c && ui.src === "resolve" && c.rthumb && !c.rthumb.stale && !ui.compare);
  const floor = useR && ui.st.finish && ui.st.finish.floor != null ? ui.st.finish.floor : null;
  drawScope($("#scope-cv"), px, ui.scopeMode, floor);
  $("#scope-src").textContent = !c ? "" : `${F.pad2(c.index)} · ${ui.compare ? "촬영본" : useR ? "Resolve 화면" : "미리보기"}`;
  $("#scope-src").title = useR ? "Resolve 에서 받은 그레이딩된 화면입니다. 눈금이 출력 신호(%)와 같습니다"
    : "ShotBalance 가 원본에 값을 입혀 그린 미리보기입니다. LOOK 이 빠져 있어 눈금은 참고용입니다. 썸네일을 'Resolve 화면' 으로 바꾸면 출력 신호로 봅니다";
  const stat = $("#scope-stat");
  if (!px) { stat.textContent = c ? "썸네일을 불러오는 중" : "컷을 고르면 보입니다"; return; }
  const ci = clipInfo(px.data, px.w, px.h);
  stat.innerHTML = `<span class="${ci.low >= 0.05 ? "is-low" : ""}" title="블랙 바닥에서 2코드값 안에 붙은 픽셀. 디테일이 뭉개진 곳입니다 (레터박스 띠 제외)"><i class="sw-low"></i>바닥에 붙음 ${pct(ci.low)}</span>`
    + `<span class="${ci.high >= 0.01 ? "is-high" : ""}" title="한 채널이라도 끝까지 찬 픽셀"><i class="sw-high"></i>클립 ${pct(ci.high)}</span>`
    + (useR ? `<span title="화면에서 가장 어두운 0.2% 의 밝기">바닥 ${(ci.floor * 100).toFixed(1)}%</span>` : "");
}
thumbs.onDraw = (id) => { if (ui.scopeMode !== "off") { const c = scopeCut(); if (c && c.id === id) queueScope(); } };
function setClip(on) {
  ui.clip = !!on;
  keep("sb.clip", ui.clip ? "1" : "0");
  thumbs.setClip(ui.clip);
  const b = $("#tg-clip");
  if (b) { b.classList.toggle("is-on", ui.clip); b.setAttribute("aria-pressed", String(ui.clip)); }
}

// 틴트 판정: 피부가 스킨 라인에 있는지 (없으면 무채색이 무채색인지). t 는 제안 (칸, + 는 마젠타를 더하라)
const TINT_BASIS = { out: "Resolve 화면의 피부 기준", skin: "LOOK 전 피부 기준", neutral: "무채색 기준" };
const tintMove = (t) => `${t > 0 ? "마젠타" : "그린"} ${t > 0 ? "+" : "−"}${Math.abs(t).toFixed(1)}칸`;
function tintText(r) {
  if (!r) return null;
  if (r.verdict === "light") {
    const off = r.skin_out ?? r.skin_pre ?? r.neutral;
    return { head: "틴트 판단 안 함", sub: off != null && Math.abs(off) > 5 ? `${r.neutral != null && r.skin_pre == null && r.skin_out == null ? "무채색을" : "피부를"} 바로잡으려면 ${Math.abs(off).toFixed(0)}칸이나 필요합니다. WB 오차보다 의도한 조명 색으로 보입니다` : "피부에 색 조명이 걸린 컷입니다" };
  }
  if (r.verdict === "none") return { head: "틴트 판단 불가", sub: "얼굴도 무채색도 없는 화면입니다" };
  const where = r.deg != null && r.basis !== "neutral"
    ? `피부가 스킨 라인${Math.abs(r.deg) < 1 ? " 위" : `에서 ${r.deg > 0 ? "노랑 · 그린" : "빨강 · 마젠타"} 쪽으로 ${Math.abs(r.deg).toFixed(0)}°`}`
    : r.neutral != null ? `무채색이 ${Math.abs(r.neutral) < 0.3 ? "무채색" : `${r.neutral > 0 ? "그린" : "마젠타"} 쪽으로 ${Math.abs(r.neutral).toFixed(1)}칸`}` : "";
  const extra = [];
  if (r.conflict) extra.push(`무채색은 반대(${r.neutral > 0 ? "그린" : "마젠타"} 쪽)로 나옵니다. 조명 색이 섞였을 수 있습니다`);
  if (r.basis === "skin") extra.push("썸네일을 'Resolve 화면' 으로 받으면 LOOK 뒤 출력으로 잽니다");
  if (r.verdict === "ok") return { head: "틴트 적정", sub: [`${where} · ${TINT_BASIS[r.basis]}`, ...extra].join("<br>"), ok: true };
  return { head: `틴트 ${r.verdict === "green" ? "그린" : "마젠타"} 쪽 · ${tintMove(r.t)} 제안`, sub: [`${where} · ${TINT_BASIS[r.basis]}`, ...extra].join("<br>"), warn: r.flag };
}
function renderTint(groupMode) {
  const row = $("#tint-row");
  if (!row) return;
  const g = groupMode ? activeGroup() : null;
  const cuts = groupMode ? ui.st.cuts.filter((c) => g && c.group === g.id && !c.excluded) : selCuts();
  const rs = cuts.map((c) => c.tint).filter(Boolean);
  row.hidden = !rs.length;
  if (!rs.length) return;
  const b = $("#btn-tint");
  const usable = cuts.filter((c) => c.tint && c.tint.t != null && !c.locked);
  if (!groupMode && cuts.length === 1) {
    const tt = tintText(cuts[0].tint);
    $("#tint-text").innerHTML = `<b class="${tt.warn ? "is-warn" : tt.ok ? "is-ok" : ""}">${tt.head}</b><small>${tt.sub}</small>`;
    const t = cuts[0].tint.t;
    b.disabled = t == null || Math.abs(t) < 0.25 || cuts[0].locked;
    b.textContent = t != null ? tintMove(t) : "틴트 제안대로";
    b.onclick = () => act("tint/fix", { keys: [cuts[0].key] });
    return;
  }
  const n = { green: 0, magenta: 0, ok: 0 };
  for (const r of rs) if (r.verdict in n) n[r.verdict]++;
  const ts = usable.map((c) => c.tint.t).sort((x, y) => x - y);
  const med = ts.length ? (ts.length % 2 ? ts[(ts.length - 1) / 2] : (ts[ts.length / 2 - 1] + ts[ts.length / 2]) / 2) : null;
  const parts = [n.green && `그린 ${n.green}`, n.magenta && `마젠타 ${n.magenta}`, n.ok && `적정 ${n.ok}`].filter(Boolean).join(" · ");
  $("#tint-text").innerHTML = `<b class="${n.green + n.magenta > n.ok ? "is-warn" : ""}">${groupMode ? "그룹 틴트" : `${cuts.length}컷 틴트`}: ${parts || "판단할 컷 없음"}</b>`
    + `<small>${groupMode ? (med != null ? `중앙값으로 그룹 틴트를 옮기면 컷끼리 맞춘 관계는 그대로입니다` : "") : "컷마다 자기 제안만큼 옮깁니다"}</small>`;
  if (groupMode) {
    b.disabled = med == null || Math.abs(med) < 0.25;
    b.textContent = med != null ? `그룹 ${tintMove(med)}` : "틴트 제안대로";
    b.onclick = () => act("tint/fix", { gid: g.id });
  } else {
    const todo = usable.filter((c) => Math.abs(c.tint.t) >= 0.25);
    b.disabled = !todo.length;
    b.textContent = `${todo.length}컷 틴트 제안대로`;
    b.onclick = () => act("tint/fix", { keys: todo.map((c) => c.key) });
  }
}

// 같은 인물 피부톤: 그룹 안의 같은 인물과 WB 버튼 칸 수로 얼마나 다른지
const SKIN_BASIS = { ref: "기준 컷의 같은 인물과 비교", median: "같은 그룹의 같은 인물과 비교", edge: "앞뒤 컷의 같은 인물과 비교", mixed: "같은 그룹의 같은 인물과 비교" };
function skinText(s) {
  const p = [];
  if (Math.abs(s.temp) >= 0.3) p.push(`${s.temp > 0 ? "따뜻함" : "차가움"} ${Math.abs(s.temp).toFixed(1)}칸`);
  if (Math.abs(s.tint) >= 0.3) p.push(`${s.tint > 0 ? "마젠타" : "그린"} ${Math.abs(s.tint).toFixed(1)}칸`);
  if (Math.abs(s.exp) >= 0.15) p.push(`밝기 ${s.exp > 0 ? "+" : "−"}${Math.abs(s.exp).toFixed(1)}스톱`);
  return p.length ? p.join(", ") : "거의 같음";
}
const skinFixable = (c) => c.skin && !c.locked && Math.max(Math.abs(c.skin.temp), Math.abs(c.skin.tint)) >= 0.5;
function renderSkin(groupMode) {
  const row = $("#skin-row");
  if (!row) return;
  const cuts = groupMode ? ui.st.cuts.filter((c) => activeGroup() && c.group === activeGroup().id) : selCuts();
  const withSkin = cuts.filter((c) => c.skin);
  row.hidden = !withSkin.length;
  if (!withSkin.length) return;
  const fix = withSkin.filter(skinFixable);
  if (withSkin.length === 1 && !groupMode) {
    const s = withSkin[0].skin;
    $("#skin-text").innerHTML = `<b class="${s.flag ? "is-warn" : ""}">피부톤 ${F.esc(skinText(s))}</b><small>${SKIN_BASIS[s.basis] || ""}</small>`;
  } else {
    const flagged = withSkin.filter((c) => c.skin.flag).length;
    $("#skin-text").innerHTML = flagged ? `<b class="is-warn">피부톤이 같은 인물과 다른 컷 ${flagged}개</b><small>${withSkin.length}컷 중 · WB 2칸 이상</small>`
      : `<b>피부톤이 같은 인물과 비슷합니다</b><small>${withSkin.length}컷</small>`;
  }
  const b = $("#btn-skin");
  b.disabled = !fix.length;
  b.textContent = fix.length > 1 ? `피부톤 맞추기 (${fix.length}컷)` : "피부톤 맞추기";
  b.onclick = () => act("skin/fix", { keys: [...new Set(fix.map((c) => c.key))] });
}

function renderTabs() {
  const body = $("#meter-body");
  if (!body) return;
  body.dataset.tab = ui.tab;
  const st = ui.st, m = mode();
  const cuts = m === "group" ? st.cuts.filter((c) => activeGroup() && c.group === activeGroup().id) : selCuts();
  const g = m === "group" ? activeGroup() : null;
  const gi = (g && g.intent) || {};
  const on = {
    exp: cuts.some((c) => Math.abs((c.intent || {}).exp || 0) > 1e-4 || Math.abs((c.intent || {}).temp || 0) > 1e-4 || Math.abs((c.intent || {}).tint || 0) > 1e-4)
      || Math.abs(gi.exp || 0) > 1e-4 || Math.abs(gi.temp || 0) > 1e-4 || Math.abs(gi.tint || 0) > 1e-4,
    tone: cuts.some((c) => Math.abs((c.total.con || 1) - 1) > 0.004 || Math.abs((c.intent || {}).sat || 0) > 1e-4) || Math.abs(gi.con || 0) > 1e-4 || Math.abs(gi.sat || 0) > 1e-4,
    fin: cuts.some((c) => c.trim || c.adj || c.film_fade),
    info: false,
  };
  $$("#m-tabs button").forEach((b) => {
    b.classList.toggle("is-on", b.dataset.tab === ui.tab);
    b.setAttribute("aria-selected", String(b.dataset.tab === ui.tab));
    b.classList.toggle("has-value", !!on[b.dataset.tab]);
  });
}
function renderAdj() {
  renderTabs();
  renderTb();
  renderFade();
  queueMicrotask(() => { const e = $("#m-fin-empty"); if (e) e.hidden = !($("#m-tb").hidden && $("#m-fade").hidden && $("#m-adj").hidden); });
  const st = ui.st, sec = $("#m-adj");
  if (!sec) return;
  const any = st.cuts.some((c) => c.has_adj), m = mode();
  sec.hidden = !any || m === "none";
  if (sec.hidden) return;
  const keys = adjKeys(), cuts = st.cuts.filter((c) => keys.includes(c.key)), on = cuts.filter((c) => c.adj);
  $("#adj-scope").textContent = m === "group" ? `그룹 ${keys.length}컷` : keys.length > 1 ? `${keys.length}컷` : "";
  const lv = { low: "약하게", mid: "보통", high: "세게" };
  const ss = new Set(on.map((c) => c.adj.strength));
  $("#adj-val").textContent = !on.length ? "없음" : on.length < cuts.length ? `${on.length}/${cuts.length}컷` : ss.size === 1 ? lv[[...ss][0]] || "" : "여러 값";
  const capBad = capOff("still") || capOff("node_enable");
  $$("#m-adj [data-adj]").forEach((b) => { b.disabled = !keys.length || !!st.job || (b.dataset.adj === "reset" ? !on.length : capBad); });
  if (capBad) { $("#adj-note").textContent = capOff("still") ? CAP_WHY.still : CAP_WHY.node_enable; return; }
  if (st.caps && st.caps.look_raw === false) { $("#adj-note").textContent = "연동 점검: LOOK 을 끈 화면이 로그로 보이지 않습니다. 결과가 맞지 않을 수 있습니다"; return; }
  $("#adj-note").textContent = !keys.length ? `고른 컷에 ${st.settings.adj_label} 노드가 없습니다` : `${st.settings.look_label} 앞 ${st.settings.adj_label} 노드에 겁니다. 스틸: 그룹마다 처음 컷 3장, 나머지 컷 1장`;
}

function intent(delta) {
  const m = mode();
  if (m === "none") return;
  if (m === "group") return act("intent", { scope: "group", group: activeGroup().id, ...delta });
  return act("intent", { scope: "cut", keys: selKeys(), ...delta });
}

function satNudge(dir, ev, half = false) {
  const b = $(dir > 0 ? (half ? "#sat-up-h" : "#sat-up") : (half ? "#sat-down-h" : "#sat-down"));
  if (b.disabled || mode() === "none") return;
  flash(b, "is-down", 130);
  const k = half ? 0.5 : ev && (ev.ctrlKey || ev.metaKey) ? 4 : ev && ev.shiftKey ? 0.4 : 1;      // 2.5% / 20% / 2% / 5%
  intent({ sat: dir * k * ui.st.steps.sat });
}

function conNudge(dir, half) {
  const b = $(dir > 0 ? (half ? "#con-up-h" : "#con-up") : (half ? "#con-down-h" : "#con-down"));
  if (b.disabled || mode() === "none") return;
  flash(b, "is-down", 130);
  intent({ con: dir * (half ? 0.5 : 1) * ui.st.steps.sat });             // 5% · 2.5% (채도와 같은 단위: log2(1.05))
}

// WB 단축키: 화면의 버튼과 같은 양 (1칸, Shift 는 절반 버튼)
function wbNudge(kind, dir, half) {
  const v = dir * (half ? 0.5 : 1);
  const b = $(`${half ? ".wb-half" : ".wb-btn"}[data-${kind}="${v}"]`);
  if (!b || b.disabled || mode() === "none") return;
  flash(b, "is-down", 130);
  intent({ [kind]: v });
}

function nudge(dir, ev) {
  const b = $(dir > 0 ? "#step-up" : "#step-down");
  if (b.disabled || mode() === "none") return;
  flash(b, "is-down", 130);
  intent({ exp: dir * stepSize(ev) });
}

function select(id, ev) {
  const list = visibleCuts().map((c) => c.id);
  if (ev && ev.shiftKey && ui.anchor && list.includes(ui.anchor)) {
    const a = list.indexOf(ui.anchor), b = list.indexOf(id);
    ui.sel = new Set(list.slice(Math.min(a, b), Math.max(a, b) + 1));
  } else if (ev && (ev.ctrlKey || ev.metaKey)) {
    ui.sel.has(id) ? ui.sel.delete(id) : ui.sel.add(id);
    ui.anchor = id;
  } else {
    ui.sel = new Set([id]);
    ui.anchor = id;
  }
  afterSelect();
}

let gotoTimer = 0;
function afterSelect() {
  if (!ui.sel.size) ui.scope = "cut";
  render();
  clearTimeout(gotoTimer);
  if (ui.sel.size === 1 && !api.demo) {
    const id = [...ui.sel][0];
    const pr = ui.view === "edge" && ui.edge ? ui.pairList.find((x) => x.key === ui.edge.key) : null;
    const body = pr ? { id: pr.b.id, start: true } : { id };     // 경계에서는 컷이 바뀌는 프레임으로
    gotoTimer = setTimeout(() => api.post("goto", body).catch(() => {}), 160);
  }
}

function move(dir, ev) {
  const list = visibleCuts().map((c) => c.id);
  if (!list.length) return;
  const cur = ui.anchor && list.includes(ui.anchor) ? list.indexOf(ui.anchor) : dir > 0 ? -1 : list.length;
  const next = list[clamp(cur + dir, 0, list.length - 1)];
  if (ev.shiftKey && ui.sel.size) { ui.sel.add(next); ui.anchor = next; afterSelect(); }
  else { ui.sel = new Set([next]); ui.anchor = next; afterSelect(); }
  ui.cards.get(next)?.el.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function setFilter(f) {
  ui.filter = f;
  ui.sel.clear();
  ui.anchor = null;
  ui.edge = null;
  ui.scope = "cut";
  ui.railSig = "";
  render();
  $("#grid").scrollTop = 0;
  $("#bgrid").scrollTop = 0;
}

function toggleFlag(name) {
  const cuts = selCuts();
  if (!cuts.length || mode() !== "cut") return;
  if (name === "ref") {
    const c = cuts[0];
    if (cuts.length !== 1 || !c.group) return;
    return act("group/update", { id: c.group, ref: c.is_ref ? null : c.key });
  }
  const on = !cuts.every((c) => c[name]);
  return act("cut", { keys: selKeys(), [name]: on });
}

async function newGroup() {
  const keys = selKeys();
  if (!keys.length) return toast("먼저 그룹으로 묶을 컷을 고르세요");
  const r = await act("group/create", { keys });
  if (r && r.result) { ui.filter = r.result; ui.sel.clear(); ui.railSig = ""; render(); }
}

function toast(text, level = "info") {
  const t = h("div", "toast", `${level === "error" || level === "warn" ? icon("i-warn") : ""}<span>${F.esc(text)}</span>`);
  t.dataset.level = level;
  $("#toasts").append(t);
  setTimeout(() => { t.classList.add("is-out"); setTimeout(() => t.remove(), 240); }, level === "error" ? 5200 : 3200);
}

/* ────────────────────────────────────────────────────── 팝오버 */
function closePop() {
  $("#pop-layer").classList.remove("is-open");
  $("#pop-layer").innerHTML = "";
  ui.pop = null;
}

function openPop(anchor, node, name) {
  if (ui.pop === name) return closePop();
  closePop();
  const layer = $("#pop-layer");
  layer.classList.add("is-open");
  layer.append(node);
  const r = anchor.getBoundingClientRect(), w = node.offsetWidth, hh = node.offsetHeight;
  let left = clamp(r.right - w, 8, innerWidth - w - 8);
  let top = r.bottom + 8;
  if (top + hh > innerHeight - 8) top = Math.max(8, innerHeight - hh - 8);
  node.style.left = left + "px";
  node.style.top = top + "px";
  node.style.setProperty("--ox", `${clamp(((r.left + r.width / 2 - left) / w) * 100, 0, 100)}%`);
  ui.pop = name;
}

function settingsPop() {
  const st = ui.st, s = st.settings;
  const logs = st.spaces.filter((x) => x.kind === "log");
  const sw = (key, on) => `<button class="switch" role="switch" aria-checked="${!!on}" data-set="${key}"><i></i></button>`;
  const p = h("div", "pop", `
    <h3>설정</h3>
    <label class="pop-row"><span>값을 쓸 노드 라벨<small>노드 트리에 이 이름의 노드를 만들어 둡니다</small></span>
      <input type="text" data-set="node_label" value="${F.esc(s.node_label)}" maxlength="40" spellcheck="false" style="width:110px"></label>
    <label class="pop-row"><span>쓰는 방식<small>${s.apply_mode === "linear_gain" ? "노드 Gamma 를 Linear 로 둔 Gain. 수학적으로 정확합니다" : "DI 타임라인의 Offset. 섀도에서 조금 달라집니다"}</small></span>
      <select data-set="apply_mode"><option value="linear_gain">Linear Gain</option><option value="di_offset">Offset</option></select></label>
    <div class="pop-row"><span>값이 바뀌면 바로 Resolve 에 쓰기</span>${sw("auto_apply", s.auto_apply)}</div>
    <div class="pop-row"><span>화이트밸런스도 맞추기</span>${sw("wb_enabled", s.wb_enabled)}</div>
    <div class="pop-row"><span>블랙/헤이즈도 맞추기<small>Linear Gain 방식에서만 동작합니다</small></span>${sw("black_enabled", s.black_enabled)}</div>
    <div class="pop-row"><span>채도도 맞추기<small>카메라마다 다른 채도를 ${F.esc(s.match_label)} 노드의 LUT 로 맞춥니다</small></span>${sw("sat_enabled", s.sat_enabled)}</div>
    <label class="pop-row"><span>채도를 바꿀 때 진한 색의 밝기<small>밀도. 일반 채도는 색이 밝아집니다</small></span>
      <select data-set="density"><option value="0">밝아짐 (일반 채도)</option><option value="0.75">그대로</option><option value="1.25">조금 진하게</option><option value="2">진하게</option></select></label>
    <label class="pop-row"><span>채도 LUT 를 넣을 노드 라벨</span>
      <input type="text" data-set="match_label" value="${F.esc(s.match_label)}" maxlength="40" spellcheck="false" style="width:110px"></label>
    <div class="pop-row"><span>신뢰도 낮은 값도 적용<small>끄면 제안만 하고 사람이 고릅니다</small></span>${sw("apply_low", s.apply_low)}</div>
    <div class="pop-row"><span>컷을 고르면 Resolve 재생헤드 이동</span>${sw("follow_selection", s.follow_selection)}</div>
    <div class="pop-row"><span>Resolve 에서 재생헤드를 옮기면 그 컷 고르기</span>${sw("follow_playhead", s.follow_playhead)}</div>
    <label class="pop-row"><span>로그 소스 기본 입력<small>Resolve 에 입력 색공간이 지정돼 있지 않을 때</small></span>
      <select data-set="default_log">${logs.map((x) => `<option value="${x.id}">${F.esc(x.label)}</option>`).join("")}</select></label>
    <div class="pop-sep"></div>
    <button class="pop-item" data-do="finish" title="그레이딩을 끝낸 뒤, 컷마다 조금씩 다른 블랙 · 화이트 레벨을 TRIM 노드로 맞춥니다">${icon("i-ring")}마지막 다듬기 (블랙 · 화이트)</button>
    <button class="pop-item" data-do="diag">${icon("i-zap")}Resolve 연동 점검</button>
    <button class="pop-item" data-do="reset-all">${icon("i-undo")}타임라인 전체 초기화…</button>
    <button class="pop-item" data-do="node-guide">${icon("i-layers")}노드 구성 보기 · 점검</button>
    <button class="pop-item" data-do="shadow" title="필름 룩(LOOK) 이 뭉개는 블랙 근처를 ADJ 노드에서 미리 펼칩니다">${icon("i-wave")}암부 디테일 (ADJ)</button>
    <button class="pop-item" data-do="nodes">${icon("i-layers")}NR · Grain 노드 켜기/끄기</button>
    <button class="pop-item" data-do="import-groups">${icon("i-plus")}Resolve 의 그룹 가져오기</button>
    <button class="pop-item" data-do="export-groups" title="ShotBalance 에서 만든 그룹을 같은 이름의 Resolve 컬러 그룹으로 만듭니다 (Resolve 19 이상)">${icon("i-plus")}그룹을 Resolve 컬러 그룹으로 내보내기</button>
    <button class="pop-item" data-do="rewrite">${icon("i-refresh")}모든 값을 Resolve 에 다시 쓰기</button>
    <button class="pop-item" data-do="check" title="고른 컷의 노드에 시험 값을 잠깐 써 보고, Resolve 가 내보낸 스틸로 Gamma · Lum Mix 설정을 확인합니다. 끝나면 원래 값으로 돌아옵니다">${icon("i-ring")}<span>고른 컷으로 노드 점검<small style="display:block;color:var(--k5);font-size:11.5px">실험 기능. 뷰어가 잠깐 밝아졌다가 돌아옵니다</small></span></button>
    ${(st.timelines || []).length > 1 ? `<button class="pop-item" data-do="timelines">${icon("i-layers")}다른 타임라인에 같은 값 쓰기</button>` : ""}
    ${st.models.detector && st.models.recognizer ? "" : `<button class="pop-item" data-do="models">${icon("i-target")}얼굴 인식 모델 내려받기</button>`}
    ${st.models.hq ? `<div class="pop-row"><span>인물 구분: 고정밀 모델<small>ArcFace (InsightFace). 비상업 용도로만 쓸 수 있습니다</small></span></div>`
      : `<button class="pop-item" data-do="models-hq" title="닮은 사람을 훨씬 잘 구분합니다. 약 280MB 를 한 번 내려받습니다">${icon("i-target")}<span>고정밀 인물 인식 모델 내려받기<small style="display:block;color:var(--k5);font-size:11.5px">ArcFace, 약 280MB. 비상업 용도 전용 라이선스</small></span></button>`}
    <div class="pop-foot">${st.app.name} ${st.app.version}${st.conn.resolve_version ? ", Resolve " + F.esc(st.conn.resolve_version) : ""}</div>`);
  $('[data-set="apply_mode"]', p).value = s.apply_mode;
  $('[data-set="default_log"]', p).value = s.default_log;
  $('[data-set="density"]', p).value = String(s.density);
  p.addEventListener("click", (e) => {
    const b = e.target.closest(".switch[data-set]");
    if (b) {
      const on = b.getAttribute("aria-checked") !== "true";
      b.setAttribute("aria-checked", String(on));
      act("settings", { [b.dataset.set]: on });
    }
  });
  p.addEventListener("change", (e) => {
    const f = e.target.closest("select[data-set], input[data-set]");
    if (f) act("settings", { [f.dataset.set]: f.dataset.set === "density" ? Number(f.value) : f.value });
  });
  return p;
}

function timelinesPop() {
  const others = (ui.st.timelines || []).filter((t) => !t.current), lab = F.esc(ui.st.settings.node_label);
  const p = h("div", "pop is-wide", `<h3>다른 타임라인에 같은 값 쓰기</h3>
    <p class="pop-text">티저나 다른 버전처럼 같은 소스 구간을 쓰는 컷에 지금 값을 그대로 씁니다. 그 타임라인의 ${lab} 노드 값은 덮어씁니다. 쓰는 동안 Resolve 가 타임라인을 잠깐 바꿨다가 돌아옵니다.</p>
    <div class="tl-list">${others.map((t) => `<label class="tl-row"><input type="checkbox" value="${F.esc(t.id)}"><span>${F.esc(t.name)}</span></label>`).join("")}</div>
    <div class="pop-actions"><button class="btn is-solid" data-run disabled>선택한 타임라인에 쓰기</button></div>`);
  const run = $("[data-run]", p);
  p.addEventListener("change", () => { run.disabled = !$$("input:checked", p).length; });
  run.addEventListener("click", () => { const ids = $$("input:checked", p).map((x) => x.value); closePop(); act("sync", { ids }); });
  return p;
}

/* ────────────────────────────────────────────────────── 복사 · 붙여넣기 */
function copyCut() {
  const cuts = selCuts();
  if (!cuts.length) return toast("값을 복사할 컷을 고르세요");
  const c = cuts.find((x) => x.id === ui.anchor) || cuts[0];
  act("copy", { key: c.key });
}

function pasteCut(opts = {}) {
  const keys = selKeys();
  if (!ui.st.clipboard) return toast("먼저 컷을 고르고 Ctrl+C 로 복사하세요");
  if (!keys.length) return toast("붙여 넣을 컷을 고르세요");
  act("paste", { keys, mode: opts.mode || "result", parts: opts.parts || null });
}

const PASTE_PARTS = [["exposure", "노출 · 화이트밸런스"], ["sat", "채도"], ["trim", "마지막 다듬기 (TRIM)"], ["adj", "암부 디테일 (ADJ)"], ["nodes", "NR · 그레인 켜짐"]];
function pastePop() {
  const cb = ui.st.clipboard, opt = ui.paste || (ui.paste = { mode: "result", parts: new Set(["exposure", "sat", "trim", "adj"]) });
  const n = selKeys().length;
  const p = h("div", "pop", `<h3>골라서 붙여넣기</h3>
    <p class="pop-text">${cb ? `${F.pad2(cb.index)}번 컷(${F.esc(cb.name)})의 값을 고른 ${n}컷에 붙여 넣습니다.` : "먼저 컷을 고르고 Ctrl+C 로 복사하세요."}</p>
    <div class="pop-row"><span>무엇을<small>값 그대로: 결과가 원본 컷과 똑같습니다 (붙인 컷은 잠김). 손으로 바꾼 값만: 자동 매칭은 그대로 두고 밝게 · 따뜻하게 · 채도 조정만</small></span>
      <div class="seg" id="ps-mode"><button data-v="result" class="${opt.mode === "result" ? "is-on" : ""}">값 그대로</button><button data-v="intent" class="${opt.mode === "intent" ? "is-on" : ""}">손으로 바꾼 값만</button></div></div>
    ${PASTE_PARTS.map(([k, t]) => `<label class="pop-row fin-part"><span>${t}${k === "trim" && cb && !cb.has_trim ? "<small>복사한 컷에 없음 (붙이면 지워짐)</small>" : ""}${k === "adj" && cb && !cb.has_adj ? "<small>복사한 컷에 없음 (붙이면 지워짐)</small>" : ""}</span><input type="checkbox" data-pp="${k}"${opt.parts.has(k) ? " checked" : ""}></label>`).join("")}
    <div class="people-actions" style="padding:4px 12px 10px"><button class="btn is-solid" id="ps-run"${cb && n ? "" : " disabled"}>붙여넣기</button></div>`);
  p.addEventListener("click", (e) => {
    const m = e.target.closest("#ps-mode button");
    if (m) { opt.mode = m.dataset.v; [...m.parentElement.children].forEach((b) => b.classList.toggle("is-on", b === m)); return; }
    if (e.target.closest("#ps-run")) {
      if (!opt.parts.size) return toast("붙여 넣을 것을 하나 이상 고르세요");
      closePop(); pasteCut({ mode: opt.mode, parts: [...opt.parts] });
    }
  });
  p.addEventListener("change", (e) => { const c = e.target.closest("input[data-pp]"); if (c) c.checked ? opt.parts.add(c.dataset.pp) : opt.parts.delete(c.dataset.pp); });
  return p;
}

/* 우클릭: 브라우저(웹뷰) 기본 메뉴(이미지 복사 등) 대신 ShotBalance 메뉴 */
function cutMenu(x, y) {
  closeMenu();
  const cuts = selCuts(), cb = ui.st.clipboard, one = cuts.length === 1;
  const mac = /mac/i.test(navigator.platform || navigator.userAgent), K = mac ? "⌘" : "Ctrl+", S = mac ? "⇧" : "Shift+";
  const items = [
    ["copy", "값 복사", K + "C", !one],
    ["paste", cb ? `${F.pad2(cb.index)}번 값 붙여넣기` : "값 붙여넣기", K + "V", !cb || !cuts.length],
    ["paste-pick", "골라서 붙여넣기…", mac ? S + K + "V" : K + S + "V", !cb || !cuts.length],
    null,
    ["lock", cuts.every((c) => c.locked) ? "잠금 풀기" : "잠금", "L", !cuts.length],
    ["exclude", cuts.every((c) => c.excluded) ? "매칭에 다시 넣기" : "매칭에서 제외", "X", !cuts.length],
    null,
    ...(cuts.some((c) => c.shared > 1) ? [["split-on", "이 컷만 따로 보정", "", false]] : []),
    ...(cuts.some((c) => c.split) ? [["split-off", "같은 구간과 다시 함께 보정", "", false]] : []),
    ["sync", cuts.length > 1 ? `고른 ${cuts.length}컷 동기화` : (cuts[0] && cuts[0].sync !== "ok" ? "이 컷 동기화 (Resolve 와 다름)" : "이 컷 동기화"), "", !cuts.length],
    ["reset", cuts.length > 1 ? `고른 ${cuts.length}컷 초기화…` : "이 컷 초기화…", "", !cuts.length],
  ];
  const m = h("div", "ctx-menu", items.map((it) => it ? `<button data-cm="${it[0]}"${it[3] ? " disabled" : ""}><span>${it[1]}</span><kbd>${it[2]}</kbd></button>` : "<hr>").join(""));
  document.body.appendChild(m);
  const r = m.getBoundingClientRect();
  m.style.left = Math.min(x, innerWidth - r.width - 6) + "px";
  m.style.top = Math.min(y, innerHeight - r.height - 6) + "px";
  ui.menu = m;
  m.addEventListener("click", (e) => {
    const b = e.target.closest("[data-cm]"); if (!b || b.disabled) return;
    closeMenu();
    const d = b.dataset.cm;
    if (d === "copy") copyCut();
    else if (d === "paste") pasteCut();
    else if (d === "paste-pick") openPop($("#btn-settings"), pastePop(), "paste");
    else if (d === "lock") toggleFlag("locked");
    else if (d === "exclude") toggleFlag("excluded");
    else if (d === "reset") openPop($("#btn-settings"), resetPop(false), "reset");
    else if (d === "sync") act("resolve/sync", { keys: selKeys() });
    else if (d === "split-on") act("split", { ids: cuts.filter((c) => c.shared > 1).map((c) => c.id), on: true });
    else if (d === "split-off") act("split", { ids: cuts.filter((c) => c.split).map((c) => c.id), on: false });
  });
}
function closeMenu() { if (ui.menu) { ui.menu.remove(); ui.menu = null; } }

/* Resolve 연동 점검 */
const DIAG_ICON = { ok: "is-ok", warn: "is-info", fail: "is-err" };
function diagPop() {
  const st = ui.st, d = st.diag, caps = st.caps || {};
  const rows = d ? d.rows.map((r) => `<div class="dg-item ${DIAG_ICON[r.status]}"><span class="qc-dot"></span>
      <div><b>${F.esc(r.name)}</b> <em>${{ ok: "됨", warn: "확인 못 함", fail: "안 됨" }[r.status]}</em><p>${F.esc(r.detail)}</p><small>쓰는 곳: ${F.esc(r.affects)}</small></div></div>`).join("") : "";
  const est = caps.estimate;
  const p = h("div", "pop is-wide is-sug is-fin", `<h3>Resolve 연동 점검</h3>
    <p class="pop-text">지금 Resolve${st.conn.resolve_version ? ` ${F.esc(st.conn.resolve_version)}` : ""} 에서 ShotBalance 가 쓰는 기능이 실제로 되는지 한 컷으로 시험합니다. 값은 바꾸지 않습니다 (노드를 잠깐 껐다 켭니다). 고른 컷이 있으면 그 컷으로, 없으면 노드가 가장 많이 갖춰진 컷으로. 안 되는 기능은 버튼을 막아 둡니다. Resolve 버전이 바뀌면 다시 하세요.</p>
    <div class="people-actions" style="padding:4px 12px 10px"><button class="btn is-solid" id="dg-run"${st.conn.project && !st.job ? "" : " disabled"}>점검하기</button></div>
    ${d ? `<div class="pop-sep"></div><div class="pop-row"><span>${F.pad2(d.cut)}번 컷으로 점검${est ? `<small>스틸 한 장 ${caps.still_secs}초 → 컷당 대략: 검수 ${est.qc}초 · 암부 디테일 ${est.shadow}초 · 마지막 다듬기 ${est.finish}초</small>` : ""}</span></div>
      <div class="qc-list">${rows}</div>` : ""}`);
  p.addEventListener("click", (e) => {
    if (!e.target.closest("#dg-run")) return;
    const k = selKeys();
    closePop(); act("resolve/diagnose", { key: k.length ? k[0] : null });
    toast("Resolve 연동을 점검합니다. 끝날 때까지 Resolve 를 건드리지 마세요");
  });
  return p;
}
/* 점검에서 안 된다고 나온 기능은 막는다. undefined/null = 아직 모름 → 막지 않는다 */
function capOff(name) { const c = ui.st && ui.st.caps; return !!c && c[name] === false; }
const CAP_WHY = { still: "Resolve 가 스틸을 내보내지 않습니다 (연동 점검 결과)", node_enable: "이 Resolve 에서는 노드를 켜고 끌 수 없습니다 (Resolve 19 이상, 연동 점검 결과)" };

/* 초기화: 고른 컷 또는 타임라인 전체 */
function resetPop(whole) {
  const n = whole ? ui.st.cuts.length : selKeys().length;
  const p = h("div", "pop", `<h3>${whole ? "타임라인 전체 초기화" : `고른 ${n}컷 초기화`}</h3>
    <p class="pop-text">Resolve 의 EXPOSURE · MATCH · TRIM · ADJ 노드에도 바로 씁니다. <b>Ctrl+Z</b> 로 되돌릴 수 있습니다 (노드도 함께).</p>
    <button class="pop-item" data-rs="values">${icon("i-undo")}<span><b>보정값만 초기화</b><small>손으로 바꾼 값 · 잠금 · 붙여넣은 값 · 마지막 다듬기 · 암부 디테일을 지웁니다. 그룹과 자동 매칭은 그대로${whole ? ". 그룹 전체에 준 조정도 지웁니다" : ""}</small></span></button>
    <button class="pop-item" data-rs="all">${icon("i-ban")}<span><b>처음 상태로</b><small>${whole ? "위에 더해 그룹을 모두 지우고 자동 매칭 값도 지웁니다. 모든 컷이 보정 없음이 됩니다" : "위에 더해 그룹에서 빼고 자동 매칭 값도 지웁니다. 이 컷은 보정 없음이 됩니다"}</small></span></button>`);
  p.addEventListener("click", (e) => {
    const b = e.target.closest("[data-rs]"); if (!b) return;
    closePop();
    act("reset", { keys: whole ? null : selKeys(), level: b.dataset.rs });
  });
  return p;
}

function helpPop() {
  const row = (keys, text) => `<span>${keys.map((k) => `<kbd>${k}</kbd>`).join("")}</span><span>${text}</span>`;
  return h("div", "pop is-wide", `<h3>단축키</h3><div class="keys">
    ${row(["←", "→"], "앞뒤 컷으로 이동. Shift 를 누르면 이어서 선택")}
    ${row(["↑", "↓"], "노출 올리기와 내리기 (3분의 1 스톱)")}
    ${row(["Shift", "↑"], "10분의 1 스톱씩")}
    ${row(["Ctrl", "↑"], "1 스톱씩")}
    ${row(["[", "]"], "채도 낮추기와 올리기 (5%. Shift 2%, Ctrl 20%)")}
    ${row([";", "'"], "차갑게 · 따뜻하게 (WB 1칸. Shift 절반)")}
    ${row([",", "."], "그린 · 마젠타 (WB 1칸. Shift 절반)")}
    ${row(["Alt", "↑"], "대비 올리기, Alt ↓ 내리기 (5%. Shift 2.5%. Mac 은 ⌥)")}
    ${row(["Tab"], "컷 ↔ 그룹 전체")}
    ${row(["R"], "기준 컷으로 지정")}
    ${row(["L"], "잠금")}
    ${row(["X"], "매칭에서 제외")}
    ${row(["G"], "선택한 컷으로 그룹 만들기")}
    ${row(["0"], "의도 값 지우기")}
    ${row(["A"], "자동 매칭")}
    ${row(["B"], "경계 리뷰: 컷이 바뀌는 지점의 앞뒤 프레임 보기")}
    ${row(["K"], "클리핑 표시: 블랙 바닥에 붙은 곳 파랑, 하이라이트 클립 빨강")}
    ${row(["\\"], "누르고 있는 동안 촬영본 보기")}
    ${row(["Ctrl", "Z"], "되돌리기. Shift 를 더하면 다시 실행")}
    ${row(["Ctrl", "C"], "고른 컷의 값 복사 (Mac 은 ⌘)")}
    ${row(["Ctrl", "V"], "고른 컷에 값 붙여넣기: 결과가 똑같아집니다 (붙인 컷은 잠김)")}
    ${row(["Ctrl", "Shift", "V"], "골라서 붙여넣기 (노출 · 채도 · TRIM · ADJ · NR/그레인, 손으로 바꾼 값만)")}
  </div>`);
}

function nodeGuidePop() {
  const st = ui.st, s = st.settings, nc = st.node_check || { issues: [], labels: {} }, L = (k) => F.esc(nc.labels[k] || k);
  const manual = nc.manual || !nc.rcm;
  const NODES = [
    ["nr", "NR", "Neat Video 등 노이즈 리덕션. 카메라 원본에서 걸어야 잘 잡힙니다. ShotBalance 가 켜고 끕니다", "선택"],
    ...(manual ? [["idt", "IDT", "Color Space Transform: 카메라 로그(예: ARRI LogC4) → DaVinci WG / Intermediate. 라벨을 IDT 로", "수동 CM"]] : []),
    ["exposure", "EXPOSURE", "노출 · 화이트밸런스를 씁니다. 노드 우클릭 → Gamma 를 Linear, 프라이머리 Lum Mix 0", "필수"],
    ["match", "MATCH", "채도 LUT 를 겁니다. Gamma 는 그대로", "채도 맞출 때"],
    ["adj", "ADJ", "암부 디테일 LUT 를 겁니다. LOOK 바로 앞. 다른 보정은 넣지 않습니다", "암부 디테일"],
    ["look", "LOOK", manual ? "필름 에뮬레이션 OFX (DWG/Intermediate → Rec.709 Gamma 2.4). 출력 변환을 OFX 가 하면 출력 CST 는 없습니다" : "룩 노드", "룩"],
    ["trim", "TRIM", "마지막 다듬기 LUT (블랙 바닥 · 블랙 색 · 대비 · 롤오프 · 채도 상한). LOOK 뒤, Grain 바로 앞", "다듬기"],
    ["grain", "Grain", "그레인. 맨 뒤. 세기별로 Grain, Grain 2, Grain 3 을 두면 컷마다 골라 켭니다", "선택"],
  ];
  const chips = NODES.map(([k, , , tag], i) => `<span class="ng-chip"><b>${L(k)}</b><small>${tag}</small></span>${i < NODES.length - 1 ? "<span class=ng-arrow>→</span>" : ""}`).join("");
  const issues = nc.issues.map((it, n) => `<button class="qc-item ${it.level === "error" ? "is-err" : it.level === "info" ? "is-info" : ""}" data-ni="${n}">
      <span class="qc-dot"></span><span class="qc-text">${F.esc(it.text)}</span><small>${it.cuts.length}컷: ${it.cuts.slice(0, 6).map(F.pad2).join(" ")}${it.cuts.length > 6 ? " …" : ""}</small></button>`).join("");
  const p = h("div", "pop is-wide is-sug is-fin", `<h3>노드 구성</h3>
    <p class="pop-text">ShotBalance 는 노드 <b>라벨</b>로 노드를 찾습니다 (NR · LOOK · Grain 은 이 이름으로 시작하면 됩니다). 권장 순서:</p>
    <div class="ng-chain">${chips}</div>
    <ol class="ng-list">${NODES.map(([k, , what]) => `<li><b>${L(k)}</b>: ${F.esc(what)}</li>`).join("")}</ol>
    <div class="pop-sep"></div>
    <div class="pop-row"><span>${issues ? `맞지 않는 곳 ${nc.issues.length}가지` : "지금 타임라인의 노드 구성에서 문제를 찾지 못했습니다"}<small>${issues ? "누르면 그 컷들을 고릅니다" : ""}</small></span></div>
    ${issues ? `<div class="qc-list">${issues}</div>` : ""}
    <div class="pop-sep"></div>
    <div class="pop-row"><span>만드는 방법</span></div>
    <ol class="ng-list">
      <li>컬러 페이지에서 한 컷에 위 순서대로 Serial 노드를 만들고, 노드 우클릭 → <b>Node Label</b> 로 이름을 붙입니다.</li>
      <li>${manual ? `IDT 노드에 Color Space Transform 을 넣습니다 (입력: 카메라 로그, 출력: DaVinci WG / DaVinci Intermediate, Tone mapping 없음).` : `DaVinci 컬러 매니지먼트를 쓰면 IDT 노드는 필요 없습니다.`} LOOK 노드에 필름 룩 OFX 를 넣습니다.</li>
      <li>EXPOSURE 노드는 우클릭 → Node Gamma 를 <b>Linear</b> 로, 프라이머리 <b>Lum Mix 0</b>.</li>
      <li>그 컷을 우클릭 → <b>Grab Still</b>. 나머지 컷을 모두 고르고 스틸을 우클릭 → <b>Apply Grade</b> (이미 그레이딩한 컷이 있으면 <b>Append Node Graph</b> 로 붙이고 순서를 확인).</li>
      <li>위쪽의 <b>타임라인 다시 읽기</b>를 누르면 이 창의 점검이 다시 됩니다.</li>
    </ol>
    <div class="pop-foot" style="padding:8px 0 0">EXPOSURE · MATCH · ADJ · TRIM 은 ShotBalance 전용입니다. 값을 쓸 때마다 그 노드의 프라이머리 · LUT 를 덮어씁니다.</div>`);
  p.addEventListener("click", (e) => {
    const it = e.target.closest("[data-ni]");
    if (!it) return;
    const keys = nc.issues[Number(it.dataset.ni)].keys;
    const ids = ui.st.cuts.filter((c) => keys.includes(c.key)).map((c) => c.id);
    if (!ids.length) return;
    setFilter("all"); ui.sel = new Set(ids); ui.anchor = ids[0]; render();
    ui.cards.get(ids[0])?.el.scrollIntoView({ block: "center", behavior: "smooth" });
    $$(".qc-item", p).forEach((b) => b.classList.toggle("is-on", b === it));
  });
  return p;
}

/* ────────────────────────────────────────────────────── 이벤트 연결 */
function hold(btn, fn) {
  let t1 = 0, t2 = 0, last = null;
  const stop = () => { clearTimeout(t1); clearInterval(t2); };
  btn.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || btn.disabled) return;
    last = e;
    fn(e);
    t1 = setTimeout(() => { t2 = setInterval(() => fn(last), 120); }, 380);
  });
  for (const n of ["pointerup", "pointerleave", "pointercancel", "blur"]) btn.addEventListener(n, stop);
  btn.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fn(e); } });
}

function wire() {
  // 컷 시트
  const grid = $("#grid");
  grid.addEventListener("click", (e) => {
    const el = e.target.closest(".cut");
    if (el) select(el.dataset.id, e);
    else if (ui.sel.size) { ui.sel.clear(); afterSelect(); }
  });
  grid.addEventListener("dragstart", (e) => {
    const el = e.target.closest(".cut");
    if (!el) return;
    if (!ui.sel.has(el.dataset.id)) { ui.sel = new Set([el.dataset.id]); ui.anchor = el.dataset.id; afterSelect(); }
    const n = ui.sel.size;
    e.dataTransfer.effectAllowed = "move";
    e.dataTransfer.setData("text/plain", "balance-cuts");
    const ghost = h("div", "drag-ghost", `${n}컷`);
    document.body.append(ghost);
    e.dataTransfer.setDragImage(ghost, -8, -8);
    setTimeout(() => ghost.remove(), 0);
    for (const id of ui.sel) ui.cards.get(id)?.el.classList.add("is-dragging");
    ui.dragging = true;                                  // 끄는 동안 훑어보기 · 재생헤드 따라가기를 멈춘다
  });
  grid.addEventListener("dragend", () => { ui.dragging = false; $$(".cut.is-dragging").forEach((x) => x.classList.remove("is-dragging")); });

  // 그룹 레일
  const rail = $("#rail-list");
  rail.addEventListener("click", (e) => { const r = e.target.closest(".g-row"); if (r) setFilter(r.dataset.gid); });
  rail.addEventListener("dragover", (e) => {
    const r = e.target.closest(".g-row");
    $$(".g-row.is-drop").forEach((x) => x !== r && x.classList.remove("is-drop"));
    if (!r || r.dataset.gid === "all") return;
    e.preventDefault();
    r.classList.add("is-drop");
  });
  rail.addEventListener("dragleave", (e) => e.target.closest(".g-row")?.classList.remove("is-drop"));
  rail.addEventListener("drop", (e) => {
    const r = e.target.closest(".g-row");
    $$(".g-row.is-drop").forEach((x) => x.classList.remove("is-drop"));
    if (!r || r.dataset.gid === "all") return;
    e.preventDefault();
    act("group/assign", { keys: selKeys(), group: r.dataset.gid === "none" ? null : r.dataset.gid });
  });
  $("#btn-new-group").addEventListener("click", newGroup);

  // 상단
  $("#btn-match").addEventListener("click", () => (ui.st.job ? act("cancel") : act("analyze", {})));
  $("#btn-apply").addEventListener("click", () => act("apply", {}));
  $("#btn-undo").addEventListener("click", () => act("undo"));
  $("#btn-redo").addEventListener("click", () => act("redo"));
  $("#btn-rescan").addEventListener("click", () => { act("rescan"); toast("타임라인을 다시 읽습니다"); });
  $("#btn-sync").addEventListener("click", () => {
    const keys = selKeys(), pool = keys.length ? ui.st.cuts.filter((x) => keys.includes(x.key)) : ui.st.cuts;
    if (pool.some((x) => x.sync !== "ok")) act("resolve/sync", { keys: keys.length ? keys : null });
    else { act("resolve/check", { keys: keys.length ? keys : null }); toast("Resolve 의 노드를 다시 확인합니다"); }
  });
  // 창으로 돌아올 때 Resolve 에서 바뀐 것이 있는지 확인한다 (10초에 한 번까지)
  window.addEventListener("focus", () => {
    if (!ui.st || !ui.st.conn.project || ui.st.job || Date.now() - (ui.syncAt || 0) < 10000) return;
    ui.syncAt = Date.now();
    act("resolve/check", {});
  });
  $("#btn-qc").addEventListener("click", (e) => openPop(e.currentTarget, qcPop(), "qc"));
  $("#seg-src").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    ui.src = b.dataset.v;
    try { localStorage.setItem("sb.src", ui.src); } catch { /* 저장 못 해도 된다 */ }
    if (ui.src === "resolve") {
      const miss = ui.st.cuts.filter((c) => !c.rthumb).map((c) => c.key);
      if (miss.length && ui.st.conn.project) { act("thumbs/resolve", { keys: [...new Set(miss)] }); toast(`Resolve 에서 ${new Set(miss).size}컷의 화면을 받습니다. 끝날 때까지 Resolve 를 건드리지 마세요`); }
    }
    render();
  });
  $("#btn-thumbs").addEventListener("click", () => {
    const keys = selKeys();
    if (ui.src === "resolve" && ui.st.conn.project) {
      act("thumbs/resolve", { keys: keys.length ? keys : null });
      toast(keys.length ? `Resolve 에서 고른 ${keys.length}컷의 화면을 다시 받습니다` : "Resolve 에서 모든 컷의 화면을 다시 받습니다");
    } else {
      act("thumbs/reload", { keys: keys.length ? keys : null });
    }
  });
  $("#btn-settings").addEventListener("click", (e) => openPop(e.currentTarget, settingsPop(), "settings"));
  $("#btn-help").addEventListener("click", (e) => openPop(e.currentTarget, helpPop(), "help"));
  $("#pop-layer").addEventListener("pointerdown", (e) => { if (e.target === e.currentTarget) closePop(); });
  document.addEventListener("click", (e) => {
    const b = e.target.closest("[data-do]");
    if (!b) return;
    const d = b.dataset.do;
    if (d === "connect") act("connect", {});
    else if (d === "demo") act("connect", { demo: true });
    else if (d === "rescan") act("rescan");
    else if (d === "node-guide") openPop(b, nodeGuidePop(), "node");
    else if (d === "import-groups") { closePop(); act("group/import", { source: "resolve" }); }
    else if (d === "export-groups") { closePop(); act("group/export"); }
    else if (d === "finish") { openPop($("#btn-settings"), finishPop(), "finish"); }
    else if (d === "nodes") { openPop($("#btn-settings"), nodesPop(), "nodes"); }
    else if (d === "shadow") { openPop($("#btn-settings"), shadowPop(), "shadow"); }
    else if (d === "reset-all") { openPop($("#btn-settings"), resetPop(true), "reset"); }
    else if (d === "diag") { openPop($("#btn-settings"), diagPop(), "diag"); }
    else if (d === "rewrite") { closePop(); act("apply", { force: true }); }
    else if (d === "check") { closePop(); const ks = selKeys(); if (ks.length === 1) act("check", { key: ks[0] }); else toast("점검할 컷을 하나만 고르세요"); }
    else if (d === "timelines") openPop($("#btn-settings"), timelinesPop(), "timelines");
    else if (d === "models") { closePop(); act("models"); toast("얼굴 인식 모델을 내려받습니다 (약 39MB)"); }
    else if (d === "models-hq") { closePop(); act("models", { hq: true }); toast("고정밀 인물 인식 모델을 내려받습니다 (약 280MB)"); }
  });

  // 보기 옵션
  const redraw = () => (ui.view === "edge" ? renderPairs() : renderGrid());
  $("#seg-scopemode").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    ui.scopeMode = b.dataset.v;
    keep("sb.scope", ui.scopeMode);
    renderScope();
  });
  $("#tg-clip").addEventListener("click", () => setClip(!ui.clip));
  setClip(ui.clip);
  if ("ResizeObserver" in window) new ResizeObserver(() => queueScope()).observe($("#scope-cv"));
  $("#seg-compare").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    ui.compare = b.dataset.v === "before";
    ui.compareHeld = false;
    $$("#seg-compare button").forEach((x) => x.classList.toggle("is-on", x === b));
    redraw();
  });
  $("#seg-size").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    ui.size = b.dataset.v;
    $$("#seg-size button").forEach((x) => x.classList.toggle("is-on", x === b));
    redraw();
  });
  $("#seg-view").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setView(b.dataset.v); });
  $("#seg-sort").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    ui.sort = b.dataset.v;
    $$("#seg-sort button").forEach((x) => x.classList.toggle("is-on", x === b));
    renderPairs();
    $("#bgrid").scrollTop = 0;
  });
  $("#bgrid").addEventListener("click", (e) => {
    const f = e.target.closest(".pf");
    if (f) selectSide(f.closest(".pair").dataset.key, f.dataset.side);
    else if (ui.sel.size) { ui.sel.clear(); ui.edge = null; afterSelect(); }
  });

  // 노출 패널
  hold($("#step-up"), (e) => nudge(1, e));
  hold($("#step-down"), (e) => nudge(-1, e));
  $("#seg-scope").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b || b.disabled) return;
    ui.scope = b.dataset.v;
    renderMeter();
  });
  $$(".wb-btn").forEach((b) => hold(b, () => intent(b.dataset.temp ? { temp: +b.dataset.temp } : { tint: +b.dataset.tint })));
  $("#sw-auto").addEventListener("click", () => { const c = selCuts()[0]; if (c) act("cut", { keys: [c.key], use_exp: !c.total.use_exp }); });
  $("#sw-wb").addEventListener("click", () => { const c = selCuts()[0]; if (c) act("cut", { keys: [c.key], use_wb: !c.total.use_wb }); });
  $("#sw-black").addEventListener("click", () => { const c = selCuts()[0]; if (c) act("cut", { keys: [c.key], use_black: !c.total.use_black }); });
  $("#sw-sat").addEventListener("click", () => { const c = selCuts()[0]; if (c) act("cut", { keys: [c.key], use_sat: !c.total.use_sat }); });
  hold($("#sat-up"), (e) => satNudge(1, e));
  hold($("#sat-down"), (e) => satNudge(-1, e));
  hold($("#sat-up-h"), (e) => satNudge(1, e, true));
  hold($("#con-up"), () => conNudge(1, false));
  hold($("#con-down"), () => conNudge(-1, false));
  hold($("#con-up-h"), () => conNudge(1, true));
  hold($("#con-down-h"), () => conNudge(-1, true));
  hold($("#sat-down-h"), (e) => satNudge(-1, e, true));
  $$(".wb-half").forEach((b) => hold(b, () => intent(b.dataset.temp ? { temp: +b.dataset.temp } : { tint: +b.dataset.tint })));
  // 헤더의 NR · Grain: 고른 컷(없으면 전체)에서 켜져 있는 것이 하나라도 있으면 끄고, 아니면 켠다
  $$(".node-tg").forEach((b) => b.addEventListener("click", () => {
    const which = b.dataset.which, keys = selKeys();
    const pool = ui.st.cuts.filter((c) => (which === "nr" ? c.has_nr : c.has_grain) && (!keys.length || keys.includes(c.key)));
    if (!pool.length) return toast(`${which === "nr" ? ui.st.settings.nr_label : ui.st.settings.grain_label} 노드가 있는 컷이 없습니다`);
    const anyOn = pool.some((c) => (which === "nr" ? c.nr_on : c.grain_on));
    act("nodes", { which, on: !anyOn, keys: keys.length ? keys : null });
  }));
  $$("#m-tabs button").forEach((b) => b.addEventListener("click", () => {
    ui.tab = b.dataset.tab;
    try { localStorage.setItem("sb.tab", ui.tab); } catch { /* 저장 못 해도 된다 */ }
    renderTabs();
  }));
  // 필름 페이드: 프리셋 · 세부
  $$("#m-fade [data-fd]").forEach((b) => b.addEventListener("click", () => { const keys = tbKeys(); if (keys.length) act("fade", { keys, fade: b.dataset.fd }); }));
  $$("#m-fade [data-fc]").forEach((b) => hold(b, () => { const keys = tbKeys(); if (keys.length) act("fade", { keys, change: { [b.dataset.fc]: +b.dataset.d } }); }));
  // TRIM 블랙 레벨: 컷 · 그룹 단위로
  $$("#m-tb [data-tb]").forEach((b) => hold(b, () => { const keys = tbKeys(); if (keys.length) act("trim/black", { keys, delta: +b.dataset.tb }); }));
  // 암부 디테일: 컷 · 그룹 단위로 바로
  $$("#m-adj [data-adj]").forEach((b) => b.addEventListener("click", () => {
    const keys = adjKeys();
    if (!keys.length) return;
    const v = b.dataset.adj;
    act("shadow", v === "reset" ? { action: "reset", keys } : { action: "run", keys, strength: v, top: (ui.sh && ui.sh.top) || 0.30 });
    if (v !== "reset") toast(`${keys.length}컷: ${ui.st.settings.look_label} 을 잠깐 끄고 켜며 스틸을 뽑습니다. 끝날 때까지 Resolve 를 건드리지 마세요`);
  }));
  $("#btn-reset-intent").addEventListener("click", () => intent({ reset: true }));
  $("#act-ref").addEventListener("click", () => toggleFlag("ref"));
  $("#act-lock").addEventListener("click", () => toggleFlag("locked"));
  $("#act-exclude").addEventListener("click", () => toggleFlag("excluded"));
  $("#sel-space").addEventListener("change", (e) => { if (e.target.value) act("cut", { keys: selKeys(), space: e.target.value }); });
  const gn = $("#g-name");
  const rename = () => { const g = activeGroup(); if (g && gn.value.trim() && gn.value.trim() !== g.name) act("group/update", { id: g.id, name: gn.value.trim() }); };
  gn.addEventListener("change", rename);
  gn.addEventListener("keydown", (e) => { if (e.key === "Enter") gn.blur(); });
  $("#seg-method").addEventListener("click", (e) => {
    const b = e.target.closest("button"), g = activeGroup(); if (!b || !g) return;
    act("group/update", { id: g.id, method: b.dataset.v });
  });
  $("#seg-mode").addEventListener("click", (e) => {
    const b = e.target.closest("button"), g = activeGroup(); if (!b || !g) return;
    if (b.dataset.v === "median") act("group/update", { id: g.id, mode: "median", ref: null });
    else if (!g.ref) { act("group/update", { id: g.id, mode: "reference" }); toast("기준으로 삼을 컷을 고르고 '기준 컷'을 누르세요"); }
  });
  const gs = $("#g-strength");
  gs.addEventListener("input", () => { gs.style.setProperty("--p", gs.value + "%"); $("#g-strength-out").textContent = gs.value + "%"; });
  gs.addEventListener("change", () => { const g = activeGroup(); if (g) act("group/update", { id: g.id, strength: Number(gs.value) / 100 }); gs.blur(); });
  $("#people-list").addEventListener("click", (e) => {
    const b = e.target.closest(".face"); if (!b) return;
    ui.faceSel.has(b.dataset.face) ? ui.faceSel.delete(b.dataset.face) : ui.faceSel.add(b.dataset.face);
    render();
  });
  $("#people-merge").addEventListener("click", () => peopleAct("merge"));
  $("#people-split").addEventListener("click", () => peopleAct("split"));
  $("#people-reset").addEventListener("click", () => peopleAct("reset"));
  $("#btn-suggest").addEventListener("click", (e) => {
    const n = (ui.st.suggestions || []).filter((x) => x.keys.length).length;
    if (n) openPop(e.currentTarget, suggestPop(), "suggest");
    else { act("suggest"); toast("그룹에 들지 않은 컷을 살펴봅니다"); }
  });
  $("#btn-del-group").addEventListener("click", () => { const g = activeGroup(); if (g) { act("group/delete", { id: g.id }); setFilter("all"); } });
  $("#meter-handle").addEventListener("click", () => $("#meter").classList.toggle("is-min"));

  // 노출 띠
  $("#wedge-track").addEventListener("click", (e) => {
    const chip = e.target.closest(".w-chip"); if (!chip) return;
    const c = ui.byId.get(chip.dataset.id);
    if (c && !inFilter(c)) { ui.filter = "all"; ui.railSig = ""; }
    select(chip.dataset.id, e);
    ui.cards.get(chip.dataset.id)?.el.scrollIntoView({ block: "center", behavior: "smooth" });
  });

  // 키보드
  // 우클릭: 웹뷰 기본 메뉴(이미지 복사 · 다시 불러오기 등)를 띄우지 않는다. 글을 쓰는 칸에서만 기본 메뉴(붙여넣기 등)를 둔다
  document.addEventListener("contextmenu", (e) => {
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea") return;
    e.preventDefault();
    const el = e.target.closest(".cut");
    if (!el || !ui.st) return closeMenu();
    if (!ui.sel.has(el.dataset.id)) { ui.sel = new Set([el.dataset.id]); ui.anchor = el.dataset.id; afterSelect(); }
    cutMenu(e.clientX, e.clientY);
  });
  document.addEventListener("pointerdown", (e) => { if (ui.menu && !e.target.closest(".ctx-menu")) closeMenu(); }, true);
  window.addEventListener("blur", closeMenu);
  // 썸네일을 끌어 이미지로 내보내지 않게 (드래그는 컷 옮기기에만)
  document.addEventListener("dragstart", (e) => { if (e.target.tagName === "IMG" || e.target.tagName === "CANVAS") e.preventDefault(); }, true);
  document.addEventListener("keydown", (e) => {
    if (!ui.st) return;
    if (e.key === "Escape" && ui.menu) { closeMenu(); return; }
    const tag = (e.target.tagName || "").toLowerCase();
    if (e.key === "Escape") { if (ui.pop) return closePop(); if (tag === "input") return e.target.blur(); if (ui.sel.size) { ui.sel.clear(); afterSelect(); } return; }
    if (tag === "input" || tag === "select" || tag === "textarea") return;
    const mod = e.ctrlKey || e.metaKey;
    if (mod && e.code === "KeyZ") { e.preventDefault(); return act(e.shiftKey ? "redo" : "undo"); }
    if (mod && e.code === "KeyY") { e.preventDefault(); return act("redo"); }
    if (mod && e.code === "KeyC") { e.preventDefault(); return copyCut(); }
    if (mod && e.code === "KeyV") { e.preventDefault(); return e.shiftKey ? openPop($("#btn-settings"), pastePop(), "paste") : pasteCut(); }
    if (mod && e.code === "KeyA") { e.preventDefault(); ui.sel = new Set(visibleCuts().map((c) => c.id)); return afterSelect(); }
    // 기호 · 문자 키는 e.code(자판 위치)로 본다: Shift 를 누르면 e.key 가 "{" 로 바뀌고,
    // 한글 입력 상태에서는 문자 키가 "ㄱ" 같은 글자로 와서 단축키가 먹지 않는다
    if (e.altKey && !mod && (e.key === "ArrowUp" || e.key === "ArrowDown")) { e.preventDefault(); return conNudge(e.key === "ArrowUp" ? 1 : -1, e.shiftKey); }
    if (!mod && !e.altKey) {
      switch (e.code) {
        case "Semicolon": e.preventDefault(); return wbNudge("temp", -1, e.shiftKey);
        case "Quote": e.preventDefault(); return wbNudge("temp", 1, e.shiftKey);
        case "Comma": e.preventDefault(); return wbNudge("tint", -1, e.shiftKey);
        case "Period": e.preventDefault(); return wbNudge("tint", 1, e.shiftKey);
      }
    }
    if (e.code === "BracketRight") { e.preventDefault(); return satNudge(1, e); }
    if (e.code === "BracketLeft") { e.preventDefault(); return satNudge(-1, e); }
    switch (e.key) {
      case "ArrowRight": e.preventDefault(); return ui.view === "edge" ? movePair(1) : move(1, e);
      case "ArrowLeft": e.preventDefault(); return ui.view === "edge" ? movePair(-1) : move(-1, e);
      case "ArrowUp": case "+": case "=": e.preventDefault(); return nudge(1, e);
      case "ArrowDown": case "-": case "_": e.preventDefault(); return nudge(-1, e);
      case "Tab": if (mode() !== "none" && activeGroup() && ui.sel.size) { e.preventDefault(); ui.scope = ui.scope === "cut" ? "group" : "cut"; renderMeter(); } return;
      case "\\": case "₩": if (!ui.compare) { ui.compare = ui.compareHeld = true; $$("#seg-compare button").forEach((x) => x.classList.toggle("is-on", x.dataset.v === "before")); ui.view === "edge" ? renderPairs() : renderGrid(); } return;
      case "?": return openPop($("#btn-help"), helpPop(), "help");
    }
    if (mod || e.altKey) return;
    switch (e.code) {
      case "KeyR": return toggleFlag("ref");
      case "KeyL": return toggleFlag("locked");
      case "KeyX": return toggleFlag("excluded");
      case "KeyG": return newGroup();
      case "KeyB": return setView(ui.view === "edge" ? "cut" : "edge");
      case "KeyK": return setClip(!ui.clip);
      case "Digit0": case "Numpad0": return intent({ reset: true });
      case "KeyA": return ui.st.job ? null : act("analyze", {});
    }
  });
  // 촬영본 보기는 \ 를 누르고 있는 동안만. 한글 자판 · Mac 한글 입력에서는 같은 키가 ₩ 로 온다.
  // 누른 채로 다른 창으로 가면 keyup 이 오지 않으므로 창을 떠날 때도 놓는다
  const releaseCompare = () => {
    if (!ui.compare || !ui.compareHeld) return;
    ui.compare = ui.compareHeld = false;
    $$("#seg-compare button").forEach((x) => x.classList.toggle("is-on", x.dataset.v === "after"));
    ui.view === "edge" ? renderPairs() : renderGrid();
  };
  document.addEventListener("keyup", (e) => { if (e.code === "Backslash" || e.key === "\\" || e.key === "₩") releaseCompare(); });
  window.addEventListener("blur", releaseCompare);
}

boot();
