"""그룹 안의 컷들을 레퍼런스에 맞추는 노출 · WB 게인을 구한다.

원리
  - 같은 인물의 스킨끼리 비교한다. 선형 공간에서 채널별 게인 = 레퍼런스 스킨 / 컷 스킨.
    이 게인을 노출(스칼라)과 WB(휘도 보존 채널 게인)로 나눠 저장한다.
  - 레퍼런스에 없는 인물만 나오는 컷은, 두 인물이 함께 나온 컷을 다리 삼아 이어 붙인다.
  - 얼굴이 없는 컷은 이미 맞춰진 컷들의 밝기 분포 · 중성색에 맞추고, 그것도 불확실하면
    타임라인상 앞뒤 컷의 값을 제안으로만 올린다.
  - 신뢰도가 낮은 값은 계산만 하고 적용하지 않는다 (apply=False).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from ..color import spaces
from ..color.gamuts import EXPOSURE_W
from .faces import LINK_MARGIN, link_threshold, similarity
from .measure import ANCHOR_KEYS

W64 = EXPOSURE_W.astype(np.float64)


@dataclass
class MatchOptions:
    max_exp: float = 3.0          # 자동 노출 한계 (스톱)
    wb_limit: float = 0.5         # 스킨 WB 가 이보다 크게 필요하면 조명색 차이로 보고 WB 제외
    wb_soft_limit: float = 0.35   # 중성색 기반 WB 한계
    neutral_trust: float = 0.7    # 중성색 기반 WB 반영 비율
    anchor_agree: float = 0.30    # 분포 앵커들이 이 안에서 일치해야 신뢰
    min_face_quality: float = 0.25
    black_dead: float = 0.0007    # 블랙 차이가 이보다 작으면 이미 맞은 것으로 본다 (선형, 맞춘 뒤의 노출 기준)
    black_max: float = 0.03       # 이보다 큰 차이는 헤이즈가 아니라 피사체 차이로 본다
    black_solid: float = 0.0015   # 플로어 바로 위 띠와의 차이가 이 안이면 블랙이 면으로 깔려 있다고 본다
    black_depth: float = 0.25     # 플로어가 중간 밝기의 이 비율보다 밝으면 블랙 후보가 아니다
    sat_dead: float = 0.045       # 채도 차이가 이보다 작으면(log2, 약 3%) 같은 것으로 본다
    sat_split: float = 0.15       # 메타데이터가 같을 때, 채도 추정값이 이만큼(log2, 약 11%) 벌어져야 다른 카메라로 본다
    sat_min_bg: float = 0.10      # 배경색이 화면의 이 비율 이상을 차지해야 채도 기준으로 쓴다
    sat_limit: float = 0.6        # 자동 채도 한계 (log2. 0.66배 ~ 1.5배)
    wb_guard: bool = True         # 스킨이 요구하는 색 이동을 화면의 중성색이 뒷받침하는 만큼만 받아들인다
    wb_guard_tol: float = 0.08    # 그 판단의 여유 (log2 색도)
    edge_prior: float = 0.02      # 컷 경계 맞춤: 원래 값에서 벗어나지 않으려는 힘 (경계 하나의 무게가 1 안팎)
    edge_max: float = 2.0         # 컷 경계 맞춤: 경계의 차이가 이보다 크면 카메라 차이가 아니라 조명이 바뀐 것으로 보고 잇지 않는다
    edge_huber: float = 0.4       # 컷 경계 맞춤: 이보다 크게 어긋나는 경계는 조명이 바뀐 것으로 보고 덜 믿는다 (스톱)


@dataclass
class ShotIn:
    id: str
    order: int
    analysis: dict | None
    excluded: bool = False
    name: str = ""                # 클립 이름 (카메라 구분에 쓴다)


@dataclass
class Auto:
    exp: float = 0.0
    wb: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    exp_conf: str = "low"
    wb_conf: str = "low"
    method: str = "none"
    wb_method: str = "none"
    notes: list = field(default_factory=list)
    exp_apply: bool = False
    wb_apply: bool = False
    # 블랙/헤이즈:  L' = (게인 · black_k) · L + black_o   (게인 = 2^exp · wb, 선형)
    black: float = 0.0                 # 표시용: 오프셋의 밝기 성분 (선형. 0.01 = 화이트의 1%)
    black_k: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    black_o: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    black_conf: str = "low"
    black_method: str = "none"         # ref | floor | none
    black_apply: bool = False
    # 채도:  MATCH 노드의 LUT 로 들어간다. 채도를 넣을 때는 게인에 sat_k 를 곱해야 스킨이 제자리에 남는다
    sat: float = 1.0
    sat_k: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    sat_conf: str = "low"
    sat_method: str = "none"           # ref(기준 카메라) | camera | none
    sat_apply: bool = False
    cam: str = ""                      # 카메라 묶음 (A, B, …)
    people: list = field(default_factory=list)   # [[얼굴 번호, 인물 번호], …] 이 컷의 얼굴이 그룹의 누구인지

    def asdict(self) -> dict:
        return dict(exp=round(float(self.exp), 4), wb=[round(float(v), 5) for v in self.wb],
                    exp_conf=self.exp_conf, wb_conf=self.wb_conf, method=self.method, wb_method=self.wb_method,
                    notes=list(dict.fromkeys(self.notes)), exp_apply=bool(self.exp_apply), wb_apply=bool(self.wb_apply),
                    black=round(float(self.black), 5), black_k=[round(float(v), 5) for v in self.black_k],
                    black_o=[round(float(v), 6) for v in self.black_o], black_conf=self.black_conf,
                    black_method=self.black_method, black_apply=bool(self.black_apply),
                    sat=round(float(self.sat), 4), sat_k=[round(float(v), 5) for v in self.sat_k],
                    sat_conf=self.sat_conf, sat_method=self.sat_method, sat_apply=bool(self.sat_apply), cam=self.cam,
                    people=[[int(a), int(b)] for a, b in self.people])


_RANK = {"low": 0, "medium": 1, "high": 2}


def _cap(conf: str, cap: str) -> str:
    return conf if _RANK[conf] <= _RANK[cap] else cap


def _e(rgb) -> float:
    return float(np.dot(np.asarray(rgb, np.float64), W64))


def _wmean(vals, wts):
    v = np.asarray(vals, np.float64)
    w = np.asarray(wts, np.float64)
    return (v * w[:, None]).sum(axis=0) / w.sum() if v.ndim == 2 else float((v * w).sum() / w.sum())


def _wmedian(vals, wts):
    """가중 중앙값 (열별)."""
    v = np.asarray(vals, np.float64)
    w = np.asarray(wts, np.float64)
    if v.ndim == 1:
        v = v[:, None]
    out = []
    for j in range(v.shape[1]):
        o = np.argsort(v[:, j])
        cw = np.cumsum(w[o])
        out.append(v[o, j][int(np.searchsorted(cw, cw[-1] / 2.0))])
    return np.array(out)


def split_gain(g_log: np.ndarray, skin_rgb) -> tuple[float, np.ndarray]:
    """채널별 log2 게인을 (노출 스톱, 휘도 보존 WB 게인)으로 나눈다."""
    c = np.asarray(skin_rgb, np.float64)
    gain = 2.0 ** np.asarray(g_log, np.float64)
    exp = float(np.log2(max(_e(gain * c), 1e-9) / max(_e(c), 1e-9)))
    return exp, gain / (2.0 ** exp)


def _normalize_wb(wb: np.ndarray, color) -> np.ndarray:
    """WB 게인이 주어진 색의 노출 지표를 바꾸지 않도록 정규화."""
    c = np.asarray(color, np.float64)
    return wb * (_e(c) / max(_e(wb * c), 1e-9))


class _Identities:
    """그룹 전체에서 같은 인물끼리 묶는다."""

    def __init__(self):
        self.protos: list[dict] = []     # {emb | ident, n}

    def assign(self, faces: list[dict]) -> list[int | None]:
        cand = []
        for fi, f in enumerate(faces):
            # 사람이 붙인 이름표(ident)가 있는 얼굴은 같은 이름표끼리만 묶인다 ("다른 사람"으로 떼어 낸 얼굴이
            # 닮았다는 이유로 다시 붙지 않게). 이름표가 없는 얼굴은 닮은 인물에 붙되, 떼어 낸 얼굴에는 붙지 않는다
            def sim(p, f=f):
                if f.get("ident") is not None:
                    return 1.0 if p.get("ident") == f["ident"] else 0.0
                if str(p.get("ident") or "").startswith("solo:"):
                    return 0.0
                return similarity({"emb": f.get("emb")}, {"emb": p.get("emb")})
            sims = sorted(((sim(p), gi) for gi, p in enumerate(self.protos)), reverse=True)
            if not sims or sims[0][0] < link_threshold(f):
                continue
            # 둘 이상의 인물과 비슷하게 닮았으면 누구인지 모르는 얼굴이다. 틀리게 잇느니 잇지 않는다
            if len(sims) > 1 and sims[0][0] < 1.0 and sims[0][0] - sims[1][0] < LINK_MARGIN:
                continue
            cand.append((sims[0][0], fi, sims[0][1]))
        cand.sort(reverse=True)
        out: list[int | None] = [None] * len(faces)
        used: set[int] = set()
        for s, fi, gi in cand:
            if out[fi] is None and gi not in used:
                out[fi] = gi
                used.add(gi)
        for fi, f in enumerate(faces):
            if out[fi] is None:
                self.protos.append(dict(emb=f.get("emb"), ident=f.get("ident"), n=1))
                out[fi] = len(self.protos) - 1
            else:
                p = self.protos[out[fi]]
                if p.get("emb") is not None and f.get("emb") is not None:
                    e = np.asarray(p["emb"], np.float32) * p["n"] + np.asarray(f["emb"], np.float32)
                    p["emb"] = (e / max(float(np.linalg.norm(e)), 1e-9)).tolist()
                p["n"] += 1
        return out


def _usable_faces(a: dict, opts: MatchOptions) -> list[dict]:
    out = []
    for f in a.get("faces", []):
        rgb = np.asarray(f["rgb"], np.float64)
        if f["quality"] >= opts.min_face_quality and np.all(rgb > 0) and f.get("clip", 0) < 0.4:
            out.append(f)
    return out


def _anchor_delta(target: dict, st: dict) -> tuple[float, float]:
    d = np.array([target[k] - st[k] for k in ANCHOR_KEYS])
    return float(np.median(d)), float(np.ptp(d))


def _edge_faces(part: dict | None, opts: MatchOptions) -> list[dict]:
    return _usable_faces(part or {}, opts)


def solve_edges(usable: list[ShotIn], pin: str | None, opts: MatchOptions) -> tuple[dict, dict]:
    """컷 경계 맞춤. 앞 컷의 끝과 뒤 컷의 처음이 이어지도록 컷마다 채널별 게인(log2)을 구한다.

    같은 순간의 같은 조명 아래라면 컷이 바뀌어도 같은 인물의 스킨은 같아야 한다 (라이브 · 멀티캠).
    그래서 경계 양쪽에 같은 인물이 있으면 그 스킨 차이를 가장 믿고, 없으면 화면 분포의 차이를 약하게 쓴다.
    경계마다 '뒤 컷 − 앞 컷 = 차이' 식 하나가 나오고, 전체를 최소제곱으로 푼다. 크게 어긋나는 경계는
    (컷 사이에 조명이 실제로 바뀐 곳) 반복하면서 무게를 줄인다. 페이드가 걸린 쪽은 잇지 않는다.

    돌려주는 것: {컷 id: 게인(3)}, {컷 id: {kind: skin|scene|none, resid, q, notes}}
    """
    order = sorted(usable, key=lambda s: s.order)
    idx = {s.id: n for n, s in enumerate(order)}
    n = len(order)
    eqs: list[dict] = []
    broken: set[str] = set()
    for a, b in zip(order, order[1:]):
        gap = b.order - a.order
        if gap > 3:
            continue
        aa, ab = a.analysis, b.analysis
        if (aa.get("fade") or {}).get("out") or (ab.get("fade") or {}).get("in"):
            continue                                   # 페이드로 넘어가는 곳은 이어 맞출 것이 없다
        tail, head = aa.get("tail"), ab.get("head")
        if not tail or not head:
            continue
        wgap = 1.0 if gap == 1 else 0.4
        ft, fh = _edge_faces(tail, opts), _edge_faces(head, opts)
        cand = sorted(((similarity(x, y), i, j) for i, x in enumerate(ft) for j, y in enumerate(fh)), reverse=True)
        used_t, used_h, skin = set(), set(), 0
        for sim, i, j in cand:
            if sim < link_threshold(ft[i]) or i in used_t or j in used_h:
                continue
            used_t.add(i)
            used_h.add(j)
            d = np.log2(np.asarray(ft[i]["rgb"], np.float64)) - np.log2(np.asarray(fh[j]["rgb"], np.float64))
            if float(np.max(np.abs(d))) > opts.edge_max:
                # 한 줄로 이어진 컷들은 어떤 차이든 그대로 메울 수 있어서, 너무 큰 차이는 여기서 끊어야 한다
                broken.update((a.id, b.id))
                skin += 1
                continue
            q = float(min(ft[i]["quality"], fh[j]["quality"]))
            eqs.append(dict(a=a.id, b=b.id, d=d, w=wgap * 2.0 * q, kind="skin", q=q))
            skin += 1
        est, agree = _anchor_delta(tail["stats"], head["stats"])
        if abs(est) > opts.edge_max:
            if not skin:
                broken.update((a.id, b.id))
            continue
        w = wgap * (0.5 if agree <= opts.anchor_agree else 0.1) * (0.3 if skin else 1.0)
        eqs.append(dict(a=a.id, b=b.id, d=np.full(3, est), w=w, kind="scene", q=agree))

    g = np.zeros((n, 3))
    for _ in range(5):
        A = np.eye(n) * opts.edge_prior
        rhs = np.zeros((n, 3))
        if pin in idx:
            A[idx[pin], idx[pin]] += 1e4
        for e in eqs:
            i, j = idx[e["a"]], idx[e["b"]]
            r = float(np.max(np.abs(g[j] - g[i] - e["d"])))
            w = e["w"] * min(1.0, opts.edge_huber / max(r, 1e-9))
            e["resid"], e["weff"] = r, w
            A[i, i] += w
            A[j, j] += w
            A[i, j] -= w
            A[j, i] -= w
            rhs[j] += w * e["d"]
            rhs[i] -= w * e["d"]
        g = np.linalg.solve(A, rhs)
    for e in eqs:
        e["resid"] = float(np.max(np.abs(g[idx[e["b"]]] - g[idx[e["a"]]] - e["d"])))

    link: dict[str, dict] = {}
    for s in order:
        mine = [e for e in eqs if s.id in (e["a"], e["b"])]
        skin = [e for e in mine if e["kind"] == "skin"]
        scene = [e for e in mine if e["kind"] == "scene" and e["q"] <= opts.anchor_agree]
        notes: list[str] = []
        fd = s.analysis.get("fade") or {}
        if fd.get("in"):
            notes.append("fade_in")
        if fd.get("out"):
            notes.append("fade_out")
        if skin:
            best = min(skin, key=lambda e: e["resid"])
            kind, resid, q = "skin", best["resid"], best["q"]
            if all(e["resid"] > opts.edge_huber for e in skin):
                notes.append("edge_conflict")
            if s.id in broken:
                notes.append("edge_break")
        elif scene:
            best = min(scene, key=lambda e: e["resid"])
            kind, resid, q = "scene", best["resid"], 0.0
            notes.append("edge_no_person")
            if s.id in broken:
                notes.append("edge_break")
        else:
            kind, resid, q = "none", 0.0, 0.0
            notes.append("edge_break" if s.id in broken else "edge_none" if mine else "edge_alone")
        link[s.id] = dict(kind=kind, resid=resid, q=q, notes=notes)
    return {s.id: g[idx[s.id]] for s in order}, link


def match_group(shots: list[ShotIn], ref_id: str | None, mode: str = "reference",
                opts: MatchOptions | None = None) -> tuple[dict[str, dict], dict]:
    """{컷 id: Auto dict}, 그룹 진단 정보."""
    opts = opts or MatchOptions()
    res: dict[str, Auto] = {}
    usable = [s for s in shots if s.analysis is not None and not s.excluded]
    for s in shots:
        if s.analysis is None:
            res[s.id] = Auto(notes=["no_analysis"])
        elif s.excluded:
            res[s.id] = Auto(method="excluded", notes=["excluded"])
    info = dict(mode=mode, ref=ref_id, identities=0, solved=0)
    if not usable:
        return {k: v.asdict() for k, v in res.items()}, info
    by_id = {s.id: s for s in usable}
    faces = {s.id: _usable_faces(s.analysis, opts) for s in usable}
    stats = {s.id: s.analysis["stats"] for s in usable}

    # ---------------------------------------------------- 기준 컷 정하기
    pseudo = False
    edge_mode = mode == "continuity"
    if mode not in ("reference", "continuity") or ref_id not in by_id:
        pseudo = True
        if mode == "reference":
            info["ref_missing"] = True
        with_faces = [s for s in usable if faces[s.id]]
        pool = with_faces or usable
        if with_faces:
            lv = {s.id: float(np.log2(_e(faces[s.id][0]["rgb"]))) for s in pool}
        else:
            lv = {s.id: stats[s.id]["p50"] for s in pool}
        med = float(np.median(list(lv.values())))
        ref_id = min(pool, key=lambda s: (abs(lv[s.id] - med), s.order)).id
    info["ref"] = ref_id

    # ---------------------------------------------------- 인물 묶기
    ids = _Identities()
    order = sorted(usable, key=lambda s: (s.id != ref_id, -len(faces[s.id]), s.order))
    gid_of: dict[str, list[int | None]] = {}
    for s in order:
        gid_of[s.id] = ids.assign(faces[s.id])
    info["identities"] = len(ids.protos)
    obs: dict[str, dict[int, tuple[np.ndarray, float]]] = {}
    for s in usable:
        obs[s.id] = {}
        for f, gid in zip(faces[s.id], gid_of[s.id]):
            if gid is not None:
                obs[s.id][gid] = (np.log2(np.asarray(f["rgb"], np.float64)), float(f["quality"]))

    if edge_mode:
        obs = {sid: {} for sid in obs}            # 컷 경계 맞춤은 아래의 스킨 연쇄를 쓰지 않는다

    # ---------------------------------------------------- 스킨 연쇄 풀이
    g: dict[str, np.ndarray] = {ref_id: np.zeros(3)}
    hop: dict[str, int] = {ref_id: 0}
    spread: dict[str, float] = {ref_id: 0.0}
    target: dict[int, np.ndarray] = {gid: m.copy() for gid, (m, _) in obs[ref_id].items()}
    fixed = set(target)
    ref_no_face = not obs[ref_id]

    if ref_no_face:
        # 레퍼런스에 얼굴이 없다: 분포로 레퍼런스와 가장 잘 이어지는 얼굴 컷을 다리로 쓴다
        best = None
        for s in usable:
            if s.id == ref_id or not obs[s.id]:
                continue
            est, agree = _anchor_delta(stats[ref_id], stats[s.id])
            if best is None or agree < best[1]:
                best = (s.id, agree, est)
        if best is not None:
            g[best[0]] = np.full(3, best[2])
            hop[best[0]] = 1
            spread[best[0]] = best[1]
            for gid, (m, _) in obs[best[0]].items():
                target[gid] = m + g[best[0]]
            fixed = set(target)
            info["bridge"] = best[0]

    for _ in range(len(usable) + 1):
        newly = []
        for s in usable:
            if s.id in g:
                continue
            links = [(target[gid] - m, q) for gid, (m, q) in obs[s.id].items() if gid in target]
            if not links:
                continue
            vals = np.array([v for v, _ in links])
            wts = np.array([q for _, q in links])
            g[s.id] = _wmedian(vals, wts) if len(links) >= 3 else _wmean(vals, wts)
            spread[s.id] = float(np.ptp(vals.mean(axis=1))) if len(links) > 1 else 0.0
            newly.append(s.id)
        if not newly:
            break
        h = max(hop.values()) + 1
        for sid in newly:
            hop[sid] = h
        gids = {gid for sid in g for gid in obs[sid]} - fixed
        for gid in gids:
            pts = [(obs[sid][gid][0] + g[sid], obs[sid][gid][1]) for sid in g if gid in obs[sid]]
            target[gid] = _wmean([p for p, _ in pts], [q for _, q in pts])

    anchor: dict[str, np.ndarray] = {}        # 컷마다 노출을 맞춘 지점의 색 (촬영본 단위). 블랙을 맞출 때 이 점은 고정한다
    for sid, gl in g.items():
        a = by_id[sid].analysis
        if sid == ref_id:
            res[sid] = Auto(exp=0.0, exp_conf="high", wb_conf="high", method="ref", wb_method="ref",
                            exp_apply=True, wb_apply=True)
            if faces[sid]:
                anchor[sid] = _wmean([f["rgb"] for f in faces[sid]], [f["quality"] for f in faces[sid]])
            continue
        linked = [(f, gid) for f, gid in zip(faces[sid], gid_of[sid]) if gid in target]
        skin = _wmean([f["rgb"] for f, _ in linked], [f["quality"] for f, _ in linked])
        anchor[sid] = np.asarray(skin, np.float64)
        exp, wb = split_gain(gl, skin)
        guarded = False
        if opts.wb_guard and not ref_no_face:
            # 카메라의 WB 가 다르면 스킨과 배경이 함께 움직인다. 스킨만 크게 다르면 인물에만 다른 색 조명이 들어간 것이라
            # 그대로 맞추면 의도한 조명색을 지워 버린다 (웜톤 조명을 쿨톤으로). 화면이 뒷받침하는 만큼만 맞춘다
            lw = np.log2(wb)
            want = np.array([lw[0] - lw[1], lw[2] - lw[1]])
            scene = np.asarray(stats[ref_id]["chroma_neutral"], np.float64) - np.asarray(stats[sid]["chroma_neutral"], np.float64)
            lo = np.minimum(0.0, scene) - opts.wb_guard_tol
            hi = np.maximum(0.0, scene) + opts.wb_guard_tol
            kept = np.clip(want, lo, hi)
            if float(np.max(np.abs(want - kept))) > 0.02:
                guarded = float(np.max(np.abs(want - kept))) > 0.1
                wb = _normalize_wb(np.array([2.0 ** kept[0], 1.0, 2.0 ** kept[1]]), skin)
        q = float(np.mean([f["quality"] for f, _ in linked]))
        conf = "high" if (q >= 0.45 and hop[sid] <= 2 and spread[sid] <= 0.25) else "medium"
        if q < 0.3 or spread[sid] > 0.6:
            conf = "low"
        r = Auto(exp=exp, wb=list(wb), exp_conf=conf, wb_conf=conf, method="skin", wb_method="skin")
        if guarded:
            r.notes.append("light_on_skin")
        # 신뢰도가 높지 않은 이유를 남긴다
        if q < 0.3:
            r.notes.append("face_weak")
        elif q < 0.45:
            r.notes.append("face_soft")
        if spread[sid] > 0.6:
            r.notes.append("people_disagree")
        elif spread[sid] > 0.25:
            r.notes.append("people_vary")
        if hop[sid] > 2:
            r.notes.append("far_link")
        if ref_no_face:
            r.exp_conf = _cap(r.exp_conf, "medium")
            r.wb_conf = "low"
            r.wb = [1.0, 1.0, 1.0]
            r.wb_method = "none"
            r.notes.append("ref_no_face")
        else:
            dev = float(np.max(np.abs(np.log2(wb))))
            weak = float(np.min(skin) / max(np.max(skin), 1e-9)) < 0.02
            if dev > opts.wb_limit:
                r.wb, r.wb_conf, r.wb_method = [1.0, 1.0, 1.0], "low", "none"
                r.notes.append("light_color")
            elif weak:
                r.wb, r.wb_conf, r.wb_method = [1.0, 1.0, 1.0], "low", "none"
                r.notes.append("mono_light")
        if any(f.get("clip", 0) > 0.1 for f, _ in linked):
            r.notes.append("skin_clipped")
            r.exp_conf = _cap(r.exp_conf, "medium")
        res[sid] = r
    info["solved"] = len(g)

    # ---------------------------------------------------- 기준 분포 (맞춰진 컷들의 보정 후 값)
    def solved_ids():
        return [sid for sid, r in res.items() if r.method in ("ref", "skin") and sid in by_id]

    base = solved_ids()
    wts = [3.0 if sid == ref_id else 1.0 for sid in base]
    tgt_anchor = {k: float(_wmedian([stats[sid][k] + res[sid].exp for sid in base], wts)[0]) for k in ANCHOR_KEYS}

    def chroma_after(sid, key):
        wb = np.log2(np.asarray(res[sid].wb, np.float64))
        c = stats[sid][key]
        return [c[0] + wb[0] - wb[1], c[1] + wb[2] - wb[1]]

    tgt_mid = _wmedian([chroma_after(sid, "chroma_mid") for sid in base], wts)
    tgt_neu = _wmedian([chroma_after(sid, "chroma_neutral") for sid in base], wts)
    tgt_skin_e = None
    if target:
        tgt_skin_e = float(np.mean([np.log2(_e(2.0 ** t)) for t in target.values()]))

    def neighbours(s: ShotIn, pred):
        prev = [o for o in usable if o.order < s.order and pred(o.id)]
        nxt = [o for o in usable if o.order > s.order and pred(o.id)]
        out = []
        if prev:
            out.append(max(prev, key=lambda o: o.order).id)
        if nxt:
            out.append(min(nxt, key=lambda o: o.order).id)
        return out

    # ---------------------------------------------------- 컷 경계 맞춤
    if edge_mode:
        g_edge, link = solve_edges(usable, None if pseudo else ref_id, opts)
        zero = g_edge[ref_id].copy()
        for s in usable:
            sid = s.id
            if faces[sid]:
                skin = np.asarray(_wmean([f["rgb"] for f in faces[sid]], [f["quality"] for f in faces[sid]]), np.float64)
                anchor[sid] = skin
            else:
                skin = np.full(3, 0.18)
            lk = link[sid]
            if sid == ref_id:
                res[sid].notes += [n for n in lk["notes"] if n.startswith("fade")]
                continue
            exp, wb = split_gain(g_edge[sid] - zero, skin)
            r = Auto(exp=exp, wb=list(wb), method="edge_" + lk["kind"], wb_method="edge_" + lk["kind"], notes=list(lk["notes"]))
            if lk["kind"] == "skin":
                conf = "high" if (lk["q"] >= 0.45 and lk["resid"] <= 0.25) else "medium"
                if lk["resid"] > opts.edge_huber:
                    conf = "low"
                r.exp_conf = r.wb_conf = conf
                if float(np.max(np.abs(np.log2(wb)))) > opts.wb_limit:
                    r.wb, r.wb_conf, r.wb_method = [1.0, 1.0, 1.0], "low", "none"
                    r.notes.append("light_color")
            elif lk["kind"] == "scene":
                r.exp_conf = "medium" if lk["resid"] <= 0.3 else "low"
                r.wb, r.wb_conf, r.wb_method = [1.0, 1.0, 1.0], "low", "none"      # 화면 분포만으로는 색을 건드리지 않는다
            else:
                r.exp, r.exp_conf = 0.0, "low"
                r.wb, r.wb_conf, r.wb_method = [1.0, 1.0, 1.0], "low", "none"
            res[sid] = r
        info["solved"] = sum(1 for sid in by_id if res[sid].method in ("ref", "edge_skin"))

    # ---------------------------------------------------- 스킨으로 못 이은 컷
    pending = [s for s in usable if s.id not in res]
    for s in pending:
        st = stats[s.id]
        r = Auto()
        est, agree = _anchor_delta(tgt_anchor, st)
        near = neighbours(s, lambda i: i in res and res[i].method in ("ref", "skin"))
        # 앞뒤 컷이 둘 다 있고 서로 비슷한 보정을 받았을 때만 '같은 세팅으로 찍힌 구간'으로 본다
        e_near = None
        if len(near) == 2 and abs(res[near[0]].exp - res[near[1]].exp) <= 0.3:
            e_near = float(np.mean([res[i].exp for i in near]))
        if faces[s.id] and tgt_skin_e is not None:
            # 레퍼런스와 이어지지 않는 다른 인물: 그룹의 평균 스킨 레벨에 맞춘다
            f = faces[s.id][0]
            r.exp = tgt_skin_e - float(np.log2(_e(f["rgb"])))
            r.method, r.exp_conf = "skin_other", "medium"
            r.notes.append("other_person")
        elif agree <= opts.anchor_agree and (e_near is None or abs(est - e_near) <= 0.6):
            r.exp, r.method, r.exp_conf = est, "anchors", "medium"
        elif e_near is not None:
            r.exp, r.method, r.exp_conf = e_near, "inherit", "low"
            r.notes.append("inherit")
        else:
            r.exp, r.method, r.exp_conf = est, "anchors", "low"
            r.notes.append("uncertain")
        res[s.id] = r

    # WB: 중성색 기준, 불확실하면 앞뒤 컷 상속
    for s in pending:
        st, r = stats[s.id], res[s.id]
        d_mid = tgt_mid - np.asarray(st["chroma_mid"])
        d_neu = tgt_neu - np.asarray(st["chroma_neutral"])
        agree = float(np.max(np.abs(d_mid - d_neu)))
        d = d_neu if st.get("sat_neutral", 1.0) < 0.25 else 0.5 * (d_mid + d_neu)
        size = float(np.max(np.abs(d)))
        if agree < 0.08 and size <= opts.wb_soft_limit:
            d = d * opts.neutral_trust
            wb = np.array([2.0 ** d[0], 1.0, 2.0 ** d[1]])
            mid = st["chroma_mid"]
            wb = _normalize_wb(wb, [2.0 ** mid[0], 1.0, 2.0 ** mid[1]])
            r.wb, r.wb_method, r.wb_conf = list(wb), "neutral", "medium"
        else:
            near = neighbours(s, lambda i: i in res and res[i].wb_method in ("ref", "skin"))
            if len(near) == 2 and float(np.max(np.abs(np.log2(np.asarray(res[near[0]].wb) / np.asarray(res[near[1]].wb))))) <= 0.08:
                lw = np.mean([np.log2(np.asarray(res[i].wb, np.float64)) for i in near], axis=0)
                r.wb, r.wb_method, r.wb_conf = list(2.0 ** lw), "inherit", "low"
            else:
                r.wb, r.wb_method, r.wb_conf = [1.0, 1.0, 1.0], "none", "low"

    # ---------------------------------------------------- 공통 후처리
    for s in usable:
        r, a = res[s.id], s.analysis
        kind = a["temporal"]["kind"]
        fd = a.get("fade") or {}
        for tag in ("in", "out"):
            if fd.get(tag) and f"fade_{tag}" not in r.notes:
                r.notes.append(f"fade_{tag}")
        if kind != "steady":
            r.notes.append(kind)
            # 컷 경계 맞춤은 컷의 처음과 끝을 직접 재므로 컷 안에서 밝기가 변해도 믿을 수 있다
            if kind in ("flicker", "strobe", "ramp") and s.id != ref_id and not edge_mode:
                r.exp_conf = _cap(r.exp_conf, "medium")
        sp = spaces.SPACES.get(a.get("space", ""))
        if sp is not None and sp.kind == "display" and s.id != ref_id:
            r.notes.append("display_source")
            r.exp_conf = _cap(r.exp_conf, "medium")
            r.wb_conf = _cap(r.wb_conf, "medium")
        if abs(r.exp) > opts.max_exp:
            r.exp = float(np.clip(r.exp, -opts.max_exp, opts.max_exp))
            r.exp_conf = "low"
            r.notes.append("clamped")
        r.exp_apply = r.exp_conf != "low"
        r.wb_apply = r.wb_conf != "low" and r.wb_method != "none"

    # 중앙값 모드: 기준 컷도 그룹 중앙값으로 옮긴다
    if pseudo:
        ok = [sid for sid in by_id if res[sid].exp_apply]
        if len(ok) >= 2:
            shift = float(np.median([res[sid].exp for sid in ok]))
            lw = np.median([np.log2(np.asarray(res[sid].wb, np.float64)) for sid in ok if res[sid].wb_apply] or [np.zeros(3)], axis=0)
            for sid in by_id:
                r = res[sid]
                r.exp -= shift
                if r.wb_apply or sid == ref_id:
                    r.wb = list(2.0 ** (np.log2(np.asarray(r.wb, np.float64)) - lw))
                if r.method == "ref":
                    r.method, r.wb_method = "median", "median"

    _match_black(usable, res, stats, anchor, ref_id, opts, info)
    _match_sat(usable, res, stats, faces, gid_of, anchor, ref_id, opts, info)
    for sid, gids in gid_of.items():
        if sid in res:
            res[sid].people = [[f.get("fi", n), g] for n, (f, g) in enumerate(zip(faces[sid], gids)) if g is not None]
    return {k: v.asdict() for k, v in res.items()}, info


def _match_black(usable, res, stats, anchor, ref_id, opts: MatchOptions, info: dict) -> None:
    """블랙/헤이즈. 노출 · WB 를 맞춘 뒤에도 남는 블랙 플로어 차이를 선형 오프셋으로 맞춘다.

    플레어 · 헤이즈는 선형 공간에서 더해지는 빛이라 게인만으로는 못 맞춘다. 그래서 컷마다
    L' = a·L + o 의 두 값을 구한다: 플로어는 기준 플로어로 가고, 노출을 맞춘 지점(스킨)은 그대로 남는다.

    플로어가 블랙인지, 블랙이 화면에 없어서 어두운 피사체가 잡힌 것인지는 한 컷만 봐서는 알 수 없다.
    그래서 양쪽 모두 블랙이 면으로 깔려 있고, 스킨으로 이어진 컷일 때만 적용하고 나머지는 제안으로 둔다.
    """
    def gain(r: Auto) -> np.ndarray:
        return (2.0 ** r.exp) * np.asarray(r.wb, np.float64)

    def floor(sid: str) -> np.ndarray | None:
        k = stats[sid].get("black")
        return None if k is None or "black_spread" not in stats[sid] else np.asarray(k, np.float64)

    def solid(sid: str) -> bool:
        k = floor(sid)
        if k is None:
            return False
        sc, ke = 2.0 ** res[sid].exp, _e(k)
        return (stats[sid]["black_spread"] * sc <= max(opts.black_solid, 0.12 * ke * sc)
                and ke <= opts.black_depth * 2.0 ** stats[sid]["p50"])

    by_id = {s.id: s for s in usable}
    ref = res.get(ref_id)
    target, source = None, None
    if ref is not None and ref_id in by_id and solid(ref_id):
        target, source = gain(ref) * floor(ref_id), "ref"
    else:
        cand = [sid for sid, r in res.items() if sid in by_id and r.method in ("ref", "median", "skin", "edge_skin")
                and r.exp_apply and solid(sid)]
        if len(cand) >= 2:
            target, source = _wmedian([gain(res[sid]) * floor(sid) for sid in cand], [1.0] * len(cand)), "consensus"
    info["black"] = source
    if target is None:
        return
    for s in usable:
        r, k = res[s.id], floor(s.id)
        if k is None or r.method in ("none", "excluded"):
            continue
        a0 = gain(r)
        o = target - a0 * k
        a = a0.copy()
        an = anchor.get(s.id)
        if an is None:
            an = np.full(3, 2.0 ** stats[s.id]["p75"])
        ok = (an - k) > 0.5 * an                      # 고정할 지점이 플로어보다 1스톱 이상 밝을 때만
        a = np.where(ok, (a0 * an - target) / np.where(ok, an - k, 1.0), a0)
        if np.any(a / a0 < 0.8) or np.any(a / a0 > 1.25):
            a = a0.copy()
        o = target - a * k
        r.black, r.black_k, r.black_o = _e(o), list(a / a0), list(o)
        if s.id == ref_id and source == "ref":
            r.black_method, r.black_conf, r.black_apply = "ref", "high", True
            continue
        r.black_method = "floor"
        linked = r.method in ("ref", "median", "skin", "edge_skin")
        conf = "low"
        if solid(s.id) and linked and r.exp_conf != "low":
            conf = "high" if (source == "ref" and r.exp_conf == "high") else "medium"
        elif not solid(s.id):
            r.notes.append("black_unsure")
        elif not linked:
            r.notes.append("black_no_skin")
        if float(np.max(np.abs(o))) > opts.black_max:
            conf = "low"
            r.notes.append("black_large")
        kind = by_id[s.id].analysis["temporal"]["kind"]
        if kind in ("flicker", "strobe", "ramp"):
            conf = _cap(conf, "medium")
        if abs(r.black) < opts.black_dead and float(np.max(np.abs(o))) < 2 * opts.black_dead:
            r.black, r.black_k, r.black_o = 0.0, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]     # 이미 맞아 있다
        r.black_conf, r.black_apply = conf, conf != "low"


# ------------------------------------------------------------------ 채도 · 카메라 묶음
_CAM_NAME = re.compile(r"^([A-Za-z])\d{3}_?[Cc]\d{3}")


def camera_signature(shot: ShotIn) -> tuple:
    """파일에서 읽을 수 있는 카메라 단서: 입력 색공간, 해상도, 코덱, 비트 수, 프레임레이트, 릴 이름의 카메라 글자."""
    a = shot.analysis or {}
    src = a.get("source", {})
    m = _CAM_NAME.match(shot.name or "")
    return (a.get("space"), src.get("width"), src.get("height"), src.get("codec"), src.get("pix_fmt"),
            src.get("bits"), round(float(src.get("fps") or 0)), m.group(1).upper() if m else None)


def _match_sat(usable, res, stats, faces, gid_of, anchor, ref_id, opts: MatchOptions, info: dict) -> None:
    """채도. 카메라(색 과학)마다 다른 채도 응답을 카메라 단위로 한 값으로 맞춘다.

    재는 양: 같은 인물의 스킨 색도와 배경색(화면에서 가장 넓은 색) 색도 사이의 거리 (log2 색도 평면).
    이 거리는 화이트밸런스 · 노출과 무관하고 채도에 비례한다. 컷과 기준의 비율이 필요한 채도 배수다.
    한 컷의 값은 배경이 달라지면 흔들리므로 컷마다 따로 쓰지 않는다. 같은 카메라로 보이는 컷들의
    중앙값 하나를 그 카메라의 모든 컷에 쓴다 (얼굴이 없는 컷에도 같은 값이 들어간다).

    카메라 구분: 파일에서 읽히는 단서가 다르면 다른 카메라다. 단서가 전부 같으면(변환본, 메타데이터 없음)
    채도 추정값 자체가 두 무리로 갈릴 때만 나눈다.
    """
    by_id = {s.id: s for s in usable}
    if ref_id not in by_id:
        return
    ordered = sorted(usable, key=lambda s: s.order)

    def delta(sid: str) -> dict:
        st = stats[sid]
        if "chroma_bg" not in st or st.get("bg_frac", 0.0) < opts.sat_min_bg:
            return {}
        bg = np.asarray(st["chroma_bg"], np.float64)
        out = {}
        for f, gid in zip(faces[sid], gid_of[sid]):
            rgb = np.asarray(f["rgb"], np.float64)
            if gid is not None and f["quality"] >= 0.3:
                out[gid] = (np.array([np.log2(rgb[0] / rgb[1]), np.log2(rgb[2] / rgb[1])]) - bg, float(f["quality"]))
        return out

    d = {s.id: delta(s.id) for s in usable}
    sig = {s.id: camera_signature(s) for s in usable}

    def estimates(members: list[str]) -> dict[str, float]:
        """members(같은 카메라로 보는 기준 쪽 컷들)를 기준 삼아, 다른 컷들의 채도 배수(log2)."""
        tgt: dict[int, np.ndarray] = {}
        for gid in {g for sid in members for g in d[sid]}:
            if gid in d.get(ref_id, {}):
                tgt[gid] = d[ref_id][gid][0]
            else:
                pts = [(d[sid][gid][0], d[sid][gid][1]) for sid in members if gid in d[sid]]
                tgt[gid] = _wmedian([p for p, _ in pts], [q for _, q in pts])
        out = {}
        for s in usable:
            vals, wts = [], []
            for gid, (v, q) in d[s.id].items():
                t = tgt.get(gid)
                if t is None:
                    continue
                nv, nt = float(np.hypot(*v)), float(np.hypot(*t))
                if nv < 0.08 or nt < 0.08 or float(v @ t) / (nv * nt) < 0.94:
                    continue                          # 스킨이 배경색과 너무 가깝거나 방향이 다르다: 같은 배경이 아니다
                vals.append(np.log2(float(t @ v) / float(v @ v)))
                wts.append(q)
            if vals:
                out[s.id] = float(_wmedian(vals, wts)[0])
        return out

    # 1) 카메라 묶음
    by = "meta"
    groups: dict[object, list[str]] = {}
    for s in ordered:
        groups.setdefault(sig[s.id], []).append(s.id)
    if len(groups) == 1:
        by = "image"
        est = estimates([ref_id])
        vals = sorted((v, sid) for sid, v in est.items() if sid != ref_id)
        other: list[str] = []
        if len(vals) >= 2:
            # 기준(0)에서 가장 멀리 떨어진 무리를 찾는다: 정렬한 값 사이의 가장 큰 틈
            pts = sorted([(0.0, ref_id)] + vals)
            gaps = [(pts[i + 1][0] - pts[i][0], i) for i in range(len(pts) - 1)]
            gap, i = max(gaps)
            lo, hi = [sid for _, sid in pts[: i + 1]], [sid for _, sid in pts[i + 1:]]
            side = hi if ref_id in lo else lo
            if gap >= opts.sat_split and len(side) >= 2:
                other = side
        groups = {"ref": [s.id for s in ordered if s.id not in other]}
        if other:
            groups["other"] = [sid for sid in (s.id for s in ordered) if sid in other]
    ref_key = next(k for k, m in groups.items() if ref_id in m)
    est = estimates(groups[ref_key])

    # 2) 카메라별 채도
    labels = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    order = [ref_key] + [k for k in groups if k != ref_key]
    cams = []
    for key in order:
        members = groups[key]
        label = next(labels, "?")
        if key == ref_key:
            for sid in members:
                r = res[sid]
                r.cam = label
                if r.method not in ("none", "excluded"):
                    r.sat_method, r.sat_conf, r.sat_apply = "ref", "high", True
            cams.append(dict(id=label, n=len(members), sat=1.0, ref=True, conf="high"))
            continue
        vals = [est[sid] for sid in members if sid in est and res[sid].method in ("skin", "edge_skin") and res[sid].exp_conf != "low"]
        m, conf = 0.0, "low"
        if vals:
            m = float(np.median(vals))
            spread = float(np.ptp(vals))
            conf = "high" if (len(vals) >= 3 and spread <= 0.10) else "medium" if (len(vals) >= 2 and spread <= 0.15) else "low"
            if abs(m) > opts.sat_limit:
                m, conf = float(np.clip(m, -opts.sat_limit, opts.sat_limit)), "low"
            if abs(m) < opts.sat_dead:
                m = 0.0
        sat = 2.0 ** m
        for sid in members:
            r = res[sid]
            r.cam = label
            if r.method in ("none", "excluded"):
                continue
            if not vals:
                continue                              # 이 카메라에서 잴 수 있는 컷이 없다
            r.sat, r.sat_method, r.sat_conf = sat, "camera", conf
            r.sat_apply = conf != "low" and r.exp_apply
            if m != 0.0:
                # 채도는 중성축을 기준으로 색도를 sat 배 한다. 그 뒤에 스킨이 목표 색에 오려면
                # 게인으로 맞춘 색도를 미리 1/sat 배 한 자리에 두어야 한다.
                g = (2.0 ** r.exp) * np.asarray(r.wb, np.float64)
                an = anchor.get(sid)
                c = g * (an if an is not None else np.ones(3))
                shift = np.array([np.log2(c[0] / c[1]), 0.0, np.log2(c[2] / c[1])]) * (1.0 / sat - 1.0)
                k = 2.0 ** shift
                r.sat_k = list(k * (_e(c) / max(_e(k * c), 1e-9)))
        cams.append(dict(id=label, n=len(members), sat=round(sat, 3), ref=False, conf=conf if vals else "none"))
    info["cameras"] = cams
    info["cameras_by"] = by
