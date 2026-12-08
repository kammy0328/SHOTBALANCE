"""검수. 그레이딩이 끝난 화면을 컷의 처음과 끝에서 재서, 튀는 곳을 찾는다. 값은 바꾸지 않는다.

찾는 것
  jump     이어진 두 컷의 경계에서 노출 · 대비 · 채도 · 색이 튄다 (앞 컷의 끝과 뒤 컷의 처음을 견준다)
  outlier  같은 그룹 안에서 한 컷만 노출 · 대비 · 채도 · 색이 다르다 (컷의 처음과 끝의 평균을 그룹 중앙값과 견준다)
  inside   한 컷 안에서 처음과 끝의 노출이 크게 다르다 (조명 변화 · 자동 노출 · 플리커)

경계는 같은 그룹 안에서 타임라인 순서로 이어지는 컷끼리 본다 (A · B 를 번갈아 붙인 편집에서는 A1 의 끝과 A2 의 처음을
견준다. 보는 사람이 그 둘을 이어서 보기 때문이다). 장면이 바뀌는 경계에서 노출이 다른 것은 정상이라 다른 그룹끼리는
보지 않는다 (엄격하게를 고르면 그룹이 없는 바로 옆 컷끼리도 본다). 페이드로 넘어가는 경계(한쪽이 거의 검은 화면)는 보지 않는다.

노출은 화면 신호의 밝기 중앙값을 감마 2.4 로 풀어 스톱으로 나타낸다 (화면에서 느끼는 차이에 가깝다).
대비는 원본의 같은 자리 프레임이 있으면 '화면의 미드톤 폭 / 원본의 미드톤 폭' 으로 견준다 (넓은 샷과 클로즈업처럼
내용이 달라 생기는 차이를 빼려고). 원본이 없으면 화면의 미드톤 폭을 그대로 견주되 기준을 두 배로 너그럽게 둔다.
채도 · 대비의 비율은 아주 작은 값으로 나눠 부풀지 않게 바닥을 둔다.
"""
from __future__ import annotations

import numpy as np

EDGE_IN = 2               # 컷의 처음 · 끝에서 이만큼 안쪽 프레임을 잰다 (디졸브 · 컷 경계의 섞인 프레임을 피한다)
DARK = 0.04               # 밝기 중앙값이 이 아래면 페이드 · 검은 화면으로 본다

# 엄격함에 따른 기준 (경계). 그룹 안의 튀는 컷은 이 값의 OUTLIER_X 배로 본다 (내용이 다른 컷끼리라서).
LIMITS = {
    "loose":  dict(exposure=0.50, contrast=0.25, sat=0.30, color=0.020),
    "normal": dict(exposure=0.33, contrast=0.15, sat=0.20, color=0.012),
    "strict": dict(exposure=0.20, contrast=0.10, sat=0.12, color=0.008),
}
OUTLIER_X = 1.5
INSIDE_X = 1.5
WHAT = {"exposure": "노출", "contrast": "대비", "sat": "채도", "color": "색"}


def _stops(a: float, b: float) -> float:
    return float(2.4 * np.log2(max(a, 1e-4) / max(b, 1e-4)))


CON_FLOOR = 0.06          # 화면의 미드톤 폭이 이보다 좁으면 이 값으로 나눈다 (평평한 화면에서 비율이 부풀지 않게)
SAT_FLOOR = 0.03          # 채도 중앙값의 바닥 (거의 무채색인 화면)
RAW_CON_X = 2.0           # 원본 없이 화면끼리 대비를 견줄 때 기준을 이만큼 너그럽게


def _rel(a: float, b: float, floor: float) -> float:
    return float((a - b) / max(b, floor))


def _diffs(a: dict, b: dict) -> dict:
    """b 에서 a 로 갈 때의 차이: 노출(스톱), 대비 · 채도(비율), 색(Oklab ab 거리).
    con_raw: 대비를 원본 없이 화면끼리 견줬는가."""
    if a.get("gcon") and b.get("gcon"):
        con, raw = _rel(a["gcon"], b["gcon"], 0.05), False
    else:
        con, raw = _rel(a["con"], b["con"], CON_FLOOR), True
    return dict(exposure=_stops(a["mid"], b["mid"]), contrast=con, con_raw=raw,
                sat=_rel(a["sat_mid"], b["sat_mid"], SAT_FLOOR), color=float(np.hypot(a["cast"][0] - b["cast"][0], a["cast"][1] - b["cast"][1])))


def _mean(r: dict) -> dict | None:
    parts = [r[k] for k in ("head", "tail") if r.get(k)]
    if not parts:
        return None
    g = [p["gcon"] for p in parts if p.get("gcon")]
    return dict(mid=float(np.exp(np.mean([np.log(max(p["mid"], 1e-4)) for p in parts]))),
                con=float(np.mean([p["con"] for p in parts])), sat_mid=float(np.mean([p["sat_mid"] for p in parts])),
                gcon=(float(np.mean(g)) if len(g) == len(parts) else None),
                cast=[float(np.mean([p["cast"][i] for p in parts])) for i in (0, 1)])


def _text(what: str, d: float) -> str:
    if what == "exposure":
        return f"{WHAT[what]} {abs(d):.2f} 스톱 {'밝음' if d > 0 else '어두움'}"
    if what == "color":
        return f"{WHAT[what]} 차이 {d * 1000:.0f}"
    return f"{WHAT[what]} {abs(d) * 100:.0f}% {'높음' if d > 0 else '낮음'}"


def review(rows: list[dict], strict: str = "normal") -> list[dict]:
    """rows: 컷마다 {key, index, group, track, start, head: 측정, tail: 측정}. 찾은 것을 심한 순서로."""
    lim = LIMITS.get(strict, LIMITS["normal"])
    out: list[dict] = []

    found: dict = {}                     # (kind, keys) → 한 항목. 한 경계 · 한 컷에서 여러 가지가 튀면 한 줄로 묶는다

    def add(kind, what, d, keys, idx, x, head, text):
        ratio = abs(d) / (lim[what] * x)
        if ratio < 1.0:
            return
        it = found.get((kind, tuple(keys)))
        if it is None:
            it = found[(kind, tuple(keys))] = dict(kind=kind, what=what, whats=[], value=round(float(d), 4), keys=keys,
                                                    index=idx, level="warn", score=0.0, head=head, parts=[])
        it["whats"].append(what)
        it["parts"].append((ratio, text))
        if ratio > it["score"]:
            it.update(what=what, value=round(float(d), 4), score=round(float(ratio), 2))
        if ratio >= 2.0:
            it["level"] = "error"

    # 경계
    def edge(a, b, label):
        ta, hb = a.get("tail"), b.get("head")
        if not ta or not hb or ta["mid"] < DARK or hb["mid"] < DARK:
            return
        d = _diffs(hb, ta)
        for what in ("exposure", "contrast", "sat", "color"):
            x = RAW_CON_X if what == "contrast" and d["con_raw"] else 1.0
            add("jump", what, d[what], [a["key"], b["key"]], [a["index"], b["index"]], x,
                f"{a['index']:02d} → {b['index']:02d} {label}", _text(what, d[what]))

    order = lambda r: (r.get("track", 1), r.get("start", 0), r["index"])      # noqa: E731
    members: dict = {}
    for r in sorted(rows, key=order):
        if r.get("group"):
            members.setdefault(r["group"], []).append(r)
    for rs in members.values():
        for a, b in zip(rs, rs[1:]):
            edge(a, b, "경계" if b["index"] == a["index"] + 1 else "(같은 그룹)")
    if strict == "strict":
        rs = [r for r in sorted(rows, key=order) if not r.get("group")]
        for a, b in zip(rs, rs[1:]):
            if b["index"] == a["index"] + 1:
                edge(a, b, "경계")
    # 그룹 안에서 튀는 컷
    groups: dict = {}
    for r in rows:
        m = _mean(r)
        if r.get("group") and m and m["mid"] >= DARK:
            groups.setdefault(r["group"], []).append((r, m))
    for items in groups.values():
        if len(items) < 3:
            continue
        gs = [m["gcon"] for _, m in items if m.get("gcon")]
        med = dict(mid=float(np.exp(np.median([np.log(m["mid"]) for _, m in items]))),
                   con=float(np.median([m["con"] for _, m in items])), sat_mid=float(np.median([m["sat_mid"] for _, m in items])),
                   gcon=(float(np.median(gs)) if len(gs) >= 3 else None),
                   cast=[float(np.median([m["cast"][i] for _, m in items])) for i in (0, 1)])
        for r, m in items:
            d = _diffs(m, med)
            for what in ("exposure", "contrast", "sat", "color"):
                x = OUTLIER_X * (RAW_CON_X if what == "contrast" and d["con_raw"] else 1.0)
                add("outlier", what, d[what], [r["key"]], [r["index"]], x, f"{r['index']:02d}: 그룹보다", _text(what, d[what]))
    # 한 컷 안
    for r in rows:
        h, t = r.get("head"), r.get("tail")
        if h and t and h["mid"] >= DARK and t["mid"] >= DARK:
            d = _stops(t["mid"], h["mid"])
            add("inside", "exposure", d, [r["key"]], [r["index"]], INSIDE_X, f"{r['index']:02d}: 컷 안에서",
                f"끝이 처음보다 {abs(d):.2f} 스톱 {'밝음' if d > 0 else '어두움'}")
    for it in found.values():
        parts = [t for _, t in sorted(it.pop("parts"), key=lambda p: -p[0])]
        sep = " " if it["kind"] == "outlier" else ": "
        it["text"] = it.pop("head") + sep + ", ".join(parts)
        out.append(it)
    out.sort(key=lambda i: (-i["score"], i["index"][0]))
    return out
