"""그룹 제안. 같은 세팅(같은 장소 · 같은 조명)으로 보이는 컷끼리 묶어 보여 준다.

제안일 뿐이다. 묶을지는 사람이 정한다. 같은 인물이 나와도 조명이 다르면 맞추면 안 되므로
(실제 작품에서 가까운 컷의 같은 인물 스킨 차이는 중앙값 0.5 스톱이 넘었고 컬러리스트는 그 차이를 남겼다)
인물만으로는 묶지 않고 화면의 밝기 분포 모양과 색이 함께 닮아야 묶는다.

재는 것 (전부 노출과 무관하게):
  · 밝기 분포 모양: 중앙값을 뺀 백분위 (p10 … p95). 노출이 달라도 같은 세팅이면 모양이 같다
  · 화면 색: 중간 밝기 영역의 색도
  · 인물: 둘 다 얼굴이 있으면 같은 인물이 한 명은 있어야 하고, 그 인물의 스킨이 화면 중앙값에 대해
    놓인 자리(스킨 − p50)가 비슷해야 한다. 조명이 바뀌면 이 값이 달라진다
"""
from __future__ import annotations

import numpy as np

from ..color.gamuts import EXPOSURE_W
from .faces import link_threshold, similarity

SHAPE_KEYS = ("p10", "p25", "p75", "p90", "p95")
SHAPE_TOL = 0.55         # 스톱. 분포 모양 차이의 평균
CHROMA_TOL = 0.11        # log2 색도 거리
SKIN_TOL = 0.35          # 스톱. (스킨 − p50) 차이
LEVEL_TOL = 2.0          # 스톱. 노출 자체가 이보다 다르면 같은 세팅으로 보지 않는다
NOFACE = 0.6             # 인물로 확인할 수 없는 쌍은 더 엄격하게
MAX_CUTS = 600


def _desc(a: dict) -> dict:
    st = a["stats"]
    faces = []
    for f in a.get("faces", []):
        rgb = np.asarray(f["rgb"], np.float64)
        if f.get("quality", 0) >= 0.4 and np.all(rgb > 0) and (f.get("emb") is not None or f.get("ident") is not None):
            faces.append(dict(emb=f.get("emb"), ident=f.get("ident"),
                              rel=float(np.log2(max(float(rgb @ np.asarray(EXPOSURE_W)), 1e-6))) - st["p50"]))
    return dict(shape=np.array([st[k] - st["p50"] for k in SHAPE_KEYS]), level=st["p50"],
                chroma=np.asarray(st.get("chroma_mid", [0, 0]), np.float64), faces=faces)


def distance(a: dict, b: dict) -> float:
    """1 이하면 같은 세팅 후보. inf 는 묶지 않는다."""
    if abs(a["level"] - b["level"]) > LEVEL_TOL:
        return float("inf")
    d = max(float(np.mean(np.abs(a["shape"] - b["shape"]))) / SHAPE_TOL,
            float(np.linalg.norm(a["chroma"] - b["chroma"])) / CHROMA_TOL)
    if a["faces"] and b["faces"]:
        best = None
        for fa in a["faces"]:
            for fb in b["faces"]:
                if similarity(fa, fb) >= link_threshold(fa):
                    rel = abs(fa["rel"] - fb["rel"]) / SKIN_TOL
                    best = rel if best is None else min(best, rel)
        if best is None:
            return float("inf")              # 둘 다 인물이 있는데 겹치는 사람이 없다
        return max(d, best)
    return d / NOFACE


def suggest(items: list[tuple[str, int, dict]], min_size: int = 2) -> list[list[str]]:
    """items: (키, 타임라인 순서, 분석). 같은 세팅으로 보이는 컷 묶음들 (큰 묶음부터, 묶음 안은 타임라인 순)."""
    items = sorted(items, key=lambda x: x[1])[:MAX_CUTS]
    n = len(items)
    if n < 2:
        return []
    desc = [_desc(a) for _, _, a in items]
    D = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = distance(desc[i], desc[j])
    # 평균 연결 병합. 한 쌍이라도 묶을 수 없는(inf) 묶음끼리는 합치지 않는다 (사슬처럼 이어 붙는 것을 막는다)
    clusters = {i: [i] for i in range(n)}
    size = np.ones(n)
    alive = np.ones(n, bool)
    while True:
        M = np.where(alive[:, None] & alive[None, :], D, np.inf)
        i, j = np.unravel_index(int(np.argmin(M)), M.shape)
        if not np.isfinite(M[i, j]) or M[i, j] > 1.0:
            break
        new = (D[i] * size[i] + D[j] * size[j]) / (size[i] + size[j])     # inf 는 그대로 inf
        D[i], D[:, i] = new, new
        D[i, i] = np.inf
        size[i] += size[j]
        alive[j] = False
        clusters[i] += clusters.pop(j)
    out = [sorted(c) for c in clusters.values() if len(c) >= min_size]
    out.sort(key=lambda c: (-len(c), c[0]))
    return [[items[i][0] for i in c] for c in out]
