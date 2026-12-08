// 썸네일 렌더러.
// 서버가 주는 썸네일은 '프리뷰 로그'(Rec.709 선형을 미드그레이 기준 -8..+6 스톱으로 8비트에 담은 것)다.
// 여기서 풀어서 게인을 선형으로 곱하고 뷰 톤커브를 입힌다. 값이 바뀌면 게인을 트윈해서
// 조리개를 돌린 것처럼 밝기가 넘어가게 한다.
// 상수는 balance/color/preview.py 와 같아야 한다.

import { clipInfo, paintClip } from "./scope.js";

const LO = -8, RANGE = 14, K = 1.495, G = 1.15;
const PRE = new Float32Array(256);
for (let v = 1; v < 256; v++) PRE[v] = 0.18 * Math.pow(2, (v / 255) * RANGE + LO);

function srgb8(y) {
  const e = y <= 0.0031308 ? y * 12.92 : 1.055 * Math.pow(y, 1 / 2.4) - 0.055;
  return Math.max(0, Math.min(255, Math.round(e * 255)));
}

function buildLut(gain, offset, out) {
  for (let v = 0; v < 256; v++) out[v] = srgb8(Math.pow(1 - Math.exp(-K * Math.max(0, PRE[v] * gain + offset)), G));
}

const lutR = new Uint8Array(256), lutG = new Uint8Array(256), lutB = new Uint8Array(256);

// 채도 미리보기: 로그(log2 선형)에서 색도를 sat 배 한다. balance/color/lut.py 의 saturate 와 같은 식이다.
// (실제 연산은 DI 코드값에서 한다. DI 는 0.0733 코드 = 1 스톱이라 κ 를 그만큼 환산한다)
const W0 = 0.25, W1 = 0.6, W2 = 0.15, KAP = 40 * 0.07329248;
const L18 = Math.log2(0.18);
const TN = 2048, TLO = -12, TRANGE = 20;
const TONE = new Uint8Array(TN);
for (let i = 0; i < TN; i++) TONE[i] = srgb8(Math.pow(1 - Math.exp(-K * Math.pow(2, TLO + (i / (TN - 1)) * TRANGE)), G));
const tone = (l) => TONE[Math.max(0, Math.min(TN - 1, ((l - TLO) * ((TN - 1) / TRANGE)) | 0))];
const DUR = 380;
const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** 3D LUT (축 순서 [B][G][R], 값 0~1) 를 8비트 RGBA 에 삼선형 보간으로 입힌다. */
function applyLut3(lut, src) {
  const n = lut.n, t = lut.t, m = n - 1, out = new Uint8ClampedArray(src.length);
  for (let i = 0; i < src.length; i += 4) {
    const fr = (src[i] / 255) * m, fg = (src[i + 1] / 255) * m, fb = (src[i + 2] / 255) * m;
    const r0 = Math.min(fr | 0, m - 1), g0 = Math.min(fg | 0, m - 1), b0 = Math.min(fb | 0, m - 1);
    const dr = fr - r0, dg = fg - g0, db = fb - b0;
    for (let c = 0; c < 3; c++) {
      const at = (b, g, r) => t[((b * n + g) * n + r) * 3 + c];
      const c00 = at(b0, g0, r0) * (1 - dr) + at(b0, g0, r0 + 1) * dr;
      const c01 = at(b0, g0 + 1, r0) * (1 - dr) + at(b0, g0 + 1, r0 + 1) * dr;
      const c10 = at(b0 + 1, g0, r0) * (1 - dr) + at(b0 + 1, g0, r0 + 1) * dr;
      const c11 = at(b0 + 1, g0 + 1, r0) * (1 - dr) + at(b0 + 1, g0 + 1, r0 + 1) * dr;
      out[i + c] = ((c00 * (1 - dg) + c01 * dg) * (1 - db) + (c10 * (1 - dg) + c11 * dg) * db) * 255 + 0.5;
    }
    out[i + 3] = 255;
  }
  return out;
}

export class Thumbs {
  constructor() {
    this.items = new Map();       // id → item
    this.anim = new Set();
    this.raf = 0;
    this.clip = false;            // 클리핑 표시 (블랙 바닥에 붙은 곳 · 하이라이트 클립)
    this.onDraw = null;           // (id) => void: 썸네일을 다시 그렸을 때 (스코프 갱신용)
    this.io = "IntersectionObserver" in window
      ? new IntersectionObserver((es) => {
          for (const e of es) {
            const it = e.target.__thumb;
            if (!it) continue;
            it.visible = e.isIntersecting;
            if (it.visible && it.dirty) this._draw(it);
          }
        }, { rootMargin: "200px" })
      : null;
  }

  attach(id, canvas, onReady) {
    const it = { id, canvas, ctx: canvas.getContext("2d", { willReadFrequently: false }), src: null, url: null,
                 cur: [1, 1, 1, 0, 0, 0], from: [1, 1, 1, 0, 0, 0], to: [1, 1, 1, 0, 0, 0], t0: 0, sat: 1, den: 0, visible: !this.io, dirty: false, onReady, out: null };
    canvas.__thumb = it;
    this.items.set(id, it);
    if (this.io) this.io.observe(canvas);
    return it;
  }

  detach(id) {
    const it = this.items.get(id);
    if (!it) return;
    if (this.io) this.io.unobserve(it.canvas);
    this.anim.delete(it);
    this.items.delete(id);
  }

  /** 썸네일 원본을 바꾼다 (같은 URL 이면 아무것도 하지 않는다). */
  setSource(id, url) {
    const it = this.items.get(id);
    if (!it || it.url === url) return;
    it.url = url;
    if (!url) { it.src = null; return; }
    // fetch → 비트맵으로 읽는다 (샌드박스된 프레임에서도 자기 파일은 읽을 수 있다)
    const use = (bmp, w, h) => {
      if (it.url !== url) return;
      if (it.main) { it.main = null; it.tile = null; it.scrubUrl = null; }      // 훑어보는 중에 원본이 바뀌면 훑어보기를 끝낸다
      if (it.canvas.width !== w || it.canvas.height !== h) { it.canvas.width = w; it.canvas.height = h; }
      it.ctx.drawImage(bmp, 0, 0);
      try {
        it.src = it.ctx.getImageData(0, 0, w, h).data;
      } catch { it.src = null; return; }
      it.out = it.ctx.createImageData(w, h);
      it.dirty = true;
      this._draw(it, true);
      if (it.onReady) it.onReady();
    };
    const viaImg = (src, revoke) => {
      const img = new Image();
      img.decoding = "async";
      img.onload = () => { use(img, img.naturalWidth, img.naturalHeight); if (revoke) URL.revokeObjectURL(src); };
      img.src = src;
    };
    fetch(url)
      .then((r) => (r.ok ? r.blob() : Promise.reject(new Error(String(r.status)))))
      .then((blob) => {
        if (typeof createImageBitmap === "function") {
          return createImageBitmap(blob, { colorSpaceConversion: "none" }).then((bmp) => use(bmp, bmp.width, bmp.height));
        }
        viaImg(URL.createObjectURL(blob), true);
      })
      .catch(() => viaImg(url, false));
  }

  /** raw: 원본을 그대로 그린다 (Resolve 에서 받은 그레이딩된 그림). lutUrl: 훑어볼 때 필름스트립 프레임에 입힐 3D LUT. */
  setRaw(id, raw, lutUrl) {
    const it = this.items.get(id);
    if (!it) return;
    const was = !!it.raw;
    it.raw = !!raw;
    if (it.rlutUrl !== lutUrl) {
      it.rlutUrl = lutUrl; it.rlut = null;
      if (lutUrl) {
        fetch(lutUrl).then((r) => (r.ok ? r.arrayBuffer() : null)).then((buf) => {
          if (!buf || it.rlutUrl !== lutUrl) return;
          const b = new Uint8Array(buf), n = b[0], v = new Uint16Array(buf.slice(1));
          const t = new Float32Array(v.length);
          for (let i = 0; i < v.length; i++) t[i] = v[i] / 65535;
          it.rlut = { n, t };
        }).catch(() => {});
      }
    }
    if (was !== it.raw) this._draw(it, true);
  }

  /** 훑어보기: 필름스트립(가로로 n 장 붙인 그림)의 k 번째 프레임을 같은 보정으로 보여 준다. */
  scrub(id, url, n, k) {
    const it = this.items.get(id);
    if (!it || !(it.src || it.main) || n < 2) return;
    it.scrubUrl = url;
    const show = (st) => {
      if (it.scrubUrl !== url) return;
      const tw = Math.floor(st.w / n), th = st.h, kk = Math.max(0, Math.min(n - 1, k));
      if (!it.main) it.main = { src: it.src, w: it.canvas.width, h: it.canvas.height };
      if (it.canvas.width !== tw || it.canvas.height !== th) { it.canvas.width = tw; it.canvas.height = th; }
      if (!it.tile || it.tile.length !== tw * th * 4) { it.tile = new Uint8ClampedArray(tw * th * 4); it.out = it.ctx.createImageData(tw, th); }
      for (let y = 0; y < th; y++) {
        const o = (y * st.w + kk * tw) * 4;
        it.tile.set(st.data.subarray(o, o + tw * 4), y * tw * 4);
      }
      it.src = it.raw && it.rlut ? applyLut3(it.rlut, it.tile) : it.tile;
      it.scrubRaw = !!(it.raw && it.rlut);
      this._draw(it, true);
    };
    if (it.strip && it.strip.url === url) { it.strip.k = k; if (it.strip.data) show(it.strip); return; }
    const st = it.strip = { url, data: null, k };
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      const cv = document.createElement("canvas");
      cv.width = img.naturalWidth; cv.height = img.naturalHeight;
      const cx = cv.getContext("2d");
      cx.drawImage(img, 0, 0);
      try { st.data = cx.getImageData(0, 0, cv.width, cv.height).data; } catch { return; }
      st.w = cv.width; st.h = cv.height;
      k = st.k;
      if (it.strip === st) show(st);
    };
    img.src = url;
  }

  endScrub(id) {
    const it = this.items.get(id);
    if (!it) return;
    it.scrubUrl = null;
    if (!it.main) return;
    const m = it.main;
    it.main = null; it.tile = null;
    if (it.canvas.width !== m.w || it.canvas.height !== m.h) { it.canvas.width = m.w; it.canvas.height = m.h; }
    it.out = it.ctx.createImageData(m.w, m.h);
    it.src = m.src;
    it.scrubRaw = false;
    this._draw(it, true);
  }

  /** 클리핑 표시를 켜고 끈다. 모든 썸네일을 다시 그린다. */
  setClip(on) {
    if (this.clip === !!on) return;
    this.clip = !!on;
    for (const it of this.items.values()) { it.dirty = true; if (it.visible) this._draw(it, true); }
  }

  /** 지금 그려진 그림 (클리핑 칠하기 전). 그리기를 미뤄 둔 썸네일이면 그린다. 없으면 null. */
  pixels(id) {
    const it = this.items.get(id);
    if (!it || !it.src || !it.out) return null;
    if (it.dirty) this._draw(it, true);
    return { data: it.out.data, w: it.out.width, h: it.out.height };
  }

  _put(it) {
    // 클리핑 표시는 트윈이 끝난 뒤에만 칠한다 (프레임마다 모든 썸네일을 다시 재면 버튼을 누를 때 끊긴다)
    if (this.clip && !this.anim.has(it)) {
      if (!it.ov || it.ov.width !== it.out.width || it.ov.height !== it.out.height) it.ov = it.ctx.createImageData(it.out.width, it.out.height);
      paintClip(it.out.data, clipInfo(it.out.data, it.out.width, it.out.height), it.ov.data);
      it.ctx.putImageData(it.ov, 0, 0);
    } else {
      it.ctx.putImageData(it.out, 0, 0);
    }
    it.dirty = false;
    if (this.onDraw) this.onDraw(it.id);
  }

  /** 게인 [r, g, b] 와 오프셋 [r, g, b] (선형. L' = gain·L + offset). animate 면 부드럽게 넘어간다. */
  setGain(id, gain, offset = [0, 0, 0], animate = true) {
    const it = this.items.get(id);
    if (!it) return;
    const to = [gain[0], gain[1], gain[2], offset[0], offset[1], offset[2]];
    if (to.every((v, i) => Math.abs(it.to[i] - v) < (i < 3 ? 1e-4 : 1e-5))) return;
    it.to = to;
    if (!animate || reduce || !it.visible || !it.src) {
      it.cur = to.slice();
      this.anim.delete(it);
      it.dirty = true;
      if (it.visible) this._draw(it);
      return;
    }
    it.from = it.cur.slice();
    it.t0 = performance.now();
    this.anim.add(it);
    if (!this.raf) this.raf = requestAnimationFrame((t) => this._tick(t));
  }

  /** 대비 · 채도 배수와 밀도. 값이 바뀌면 다시 그린다 (트윈 없이). 순서는 Resolve 의 MATCH LUT 와 같다: 대비 → 채도. */
  setLook(id, sat, den, con = 1) {
    const it = this.items.get(id);
    if (!it || (Math.abs(it.sat - sat) < 0.002 && it.den === den && Math.abs((it.con || 1) - con) < 0.002)) return;
    it.sat = sat;
    it.den = den;
    it.con = con;
    it.dirty = true;
    if (it.visible) this._draw(it);
  }

  /** TRIM(블랙 레벨 · 다듬기 · 필름 페이드)의 근사: 화면 신호에서 겹칠 3D LUT. url 이 없으면 끈다. */
  setPost(id, url) {
    const it = this.items.get(id);
    if (!it || it.postUrl === url) return;
    it.postUrl = url;
    if (!url) { it.post = null; it.dirty = true; if (it.visible) this._draw(it); return; }
    fetch(url).then((r) => (r.ok ? r.arrayBuffer() : null)).then((buf) => {
      if (!buf || it.postUrl !== url) return;
      const b = new Uint8Array(buf), n = b[0], v = new Uint16Array(buf.slice(1));
      const t = new Float32Array(v.length);
      for (let i = 0; i < v.length; i++) t[i] = v[i] / 65535;
      it.post = { n, t };
      it.dirty = true;
      if (it.visible) this._draw(it);
    }).catch(() => {});
  }

  _tick(now) {
    this.raf = 0;
    for (const it of this.anim) {
      const p = Math.min(1, (now - it.t0) / DUR);
      const e = 1 - Math.pow(1 - p, 3);
      for (let c = 0; c < 3; c++) {
        // 스톱(로그) 단위로 보간해야 밝기가 고르게 넘어간다
        it.cur[c] = it.from[c] * Math.pow(it.to[c] / it.from[c], e);
        it.cur[c + 3] = it.from[c + 3] + (it.to[c + 3] - it.from[c + 3]) * e;
      }
      if (p >= 1) this.anim.delete(it);        // 마지막 프레임은 트윈이 끝난 것으로 그린다 (클리핑 표시)
      this._draw(it, true);
    }
    if (this.anim.size) this.raf = requestAnimationFrame((t) => this._tick(t));
  }

  _draw(it, force = false) {
    if (!it.src || !it.out) return;
    if (!it.visible && !force) { it.dirty = true; return; }
    // Resolve 에서 받은 그림은 이미 그레이딩돼 있다: 그대로 그린다. 훑어보는 프레임은 LUT 를 입힌 것을 그대로.
    // (LUT 를 못 받았으면 훑어보는 프레임은 ShotBalance 의 보정으로 그린다)
    if ((it.raw && !it.main) || it.scrubRaw) {
      it.out.data.set(it.src);
      this._put(it);
      return;
    }
    const s = it.src, o = it.out.data, c = it.cur;
    const con = it.con || 1;
    if (Math.abs(it.sat - 1) < 0.004 && Math.abs(con - 1) < 0.004) {
      buildLut(c[0], c[3], lutR); buildLut(c[1], c[4], lutG); buildLut(c[2], c[5], lutB);
      for (let i = 0, n = s.length; i < n; i += 4) {
        o[i] = lutR[s[i]]; o[i + 1] = lutG[s[i + 1]]; o[i + 2] = lutB[s[i + 2]]; o[i + 3] = 255;
      }
    } else {
      const sat = it.sat, den = it.den;
      for (let i = 0, n = s.length; i < n; i += 4) {
        let lr = Math.log2(Math.max(PRE[s[i]] * c[0] + c[3], 1e-5));
        let lg = Math.log2(Math.max(PRE[s[i + 1]] * c[1] + c[4], 1e-5));
        let lb = Math.log2(Math.max(PRE[s[i + 2]] * c[2] + c[5], 1e-5));
        if (con !== 1) {
          // 대비: 로그에서 18% 그레이를 기준으로 밝기만 (세 채널에 같은 양). lut.py 의 contrast 와 같은 식 (DI 는 로그2 에 비례)
          const d = (con - 1) * (W0 * lr + W1 * lg + W2 * lb - L18);
          lr += d; lg += d; lb += d;
        }
        const mean = W0 * lr + W1 * lg + W2 * lb;
        let p = mean;
        if (den > 0) {
          const mx = Math.max(lr, lg, lb);
          const ar = Math.exp(KAP * (lr - mx)), ag = Math.exp(KAP * (lg - mx)), ab = Math.exp(KAP * (lb - mx));
          p = mean + den * ((lr * ar + lg * ag + lb * ab) / (ar + ag + ab) - mean);
        }
        o[i] = tone(p + sat * (lr - p)); o[i + 1] = tone(p + sat * (lg - p)); o[i + 2] = tone(p + sat * (lb - p)); o[i + 3] = 255;
      }
    }
    if (it.post && !it.raw) o.set(applyLut3(it.post, o));
    this._put(it);
  }
}
