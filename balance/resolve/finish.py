"""마지막 다듬기. 그레이딩이 끝난 화면(Resolve 가 내보낸 스틸)을 재서, 컷마다 조금씩 다른 것을 TRIM 노드로 맞춘다.

맞추는 것 네 가지 (각각 켜고 끌 수 있다):
  levels   블랙 · 화이트 레벨       TRIM 의 CDL Offset · Slope
  tint     블랙에 낀 색             TRIM 의 CDL Offset (채널별)
  rolloff  하이라이트 롤오프        TRIM 의 LUT (color/finlut.py 의 shoulder)
  sat      채도 상한                TRIM 의 LUT (color/finlut.py 의 limit_sat)

TRIM 노드 뒤에 무엇이 있는지(출력 변환, 그레인), 노드가 어떤 인코딩에서 동작하는지는 알 수 없다. 그래서 값이 화면을
얼마나 움직이는지 식으로 구하지 않고, 컷마다 값을 조금 움직여 스틸을 다시 뽑아 그 반응으로 푼다. 처음 어림은 'TRIM 이
화면 신호에서 동작한다'고 보고 계산하고, 실제 반응을 보며 세 번까지 고친다.

모든 컷을 같은 값으로 끌고 가지 않는다. 블랙이 화면에 없는 컷, 원래 어두운 장면의 화이트는 맞출 대상이 아니다.
전체 중앙값에서 조금 벗어난 컷만 고치고, 많이 다른 컷은 그대로 두고 이유를 알려 준다.
"""
from __future__ import annotations

import numpy as np

from ..color import finlut

PARTS = ("levels", "tint", "rolloff", "sat")

PROBE_OFFSET = 0.010      # 반응을 보려고 움직여 보는 양
PROBE_SLOPE = 0.030
BLACK_TOL = 0.030         # 중앙값에서 이 안에 있는 블랙만 맞춘다 (화면 신호 0~1)
WHITE_TOL = 0.060
BLACK_DEAD = 0.002        # 이보다 작은 차이는 이미 맞은 것으로 본다
WHITE_DEAD = 0.004
ROLLOFF_MAX = 0.12        # 롤오프로 한 컷의 화이트를 내리는 양의 한계
ROLLOFF_CLIP_MIN = 0.94   # 클리핑된 하이라이트는 이 아래로 내리지 않는다
WHITE_CLIP = 0.985        # 화이트가 이 위면 클리핑된 것으로 본다
TINT_TOL = 0.020          # 이보다 큰 블랙의 색은 색 끼임이 아니라 어두운 곳의 조명색으로 본다
TINT_DEAD = 0.0015
SAT_OVER = 1.04           # 상한을 이 배율 넘게 넘는 컷만 누른다
MAX_OFFSET = 0.040        # 한 컷에 쓰는 보정의 한계
MAX_SLOPE = 0.120
LUMA = np.array([0.2126, 0.7152, 0.0722])


def _oklab_chroma(rgb: np.ndarray) -> np.ndarray:
    """화면 신호(sRGB · Rec.709 로 본다)의 Oklab 채도. 눈에 보이는 색의 세기에 가깝다."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                  [0.2119034982, 0.6806995451, 0.1073969566],
                  [0.0883024619, 0.2817188376, 0.6299787005]])
    lms = np.cbrt(np.maximum(lin @ m.T, 0.0))
    a = 1.9779984951 * lms[..., 0] - 2.4285922050 * lms[..., 1] + 0.4505937099 * lms[..., 2]
    b = 0.0259040371 * lms[..., 0] + 0.7827717662 * lms[..., 1] - 0.8086757660 * lms[..., 2]
    return np.sqrt(a * a + b * b)


def load(path) -> np.ndarray | None:
    """스틸을 RGB float (0~1) 로. 못 읽으면 None."""
    import cv2
    try:
        # cv2.imread 는 Windows 에서 한글이 들어간 경로를 읽지 못한다. 바이트로 읽어 풀어 준다
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    except (OSError, ValueError, cv2.error):
        img = None
    if img is None or img.ndim < 3:
        return None
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    return img[:, :, 2::-1].astype(np.float64) / scale


def levels(path) -> dict | None:
    """스틸에서 재는 값 (전부 화면 신호 0~1):
    black / black_rgb: 가장 어두운 0.5% 의 밝기와 채널별 값,  black_ok: 블랙이 면으로 깔려 있어 믿을 수 있는가
    white: 밝기의 99.5 백분위,  clip: 클리핑된 넓이의 비율
    sat: 눈에 띄는 넓이(위 1%)의 Oklab 채도,  csat: 같은 자리의 코드값 채도 (LUT 의 첫 어림에 쓴다)"""
    import cv2
    rgb = load(path)
    if rgb is None:
        return None
    h, w = rgb.shape[:2]
    if w > 640:
        rgb = cv2.resize(rgb, (640, max(2, int(round(h * 640 / w)))), interpolation=cv2.INTER_AREA)
    y = rgb @ LUMA
    rows = np.where(y.max(axis=1) > 0.012)[0]            # 레터박스는 뺀다
    cols = np.where(y.max(axis=0) > 0.012)[0]
    if rows.size >= 8 and cols.size >= 8:
        rgb = rgb[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        y = y[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    flat, px = y.ravel(), rgb.reshape(-1, 3)
    order = np.argsort(flat)
    n = flat.size
    a, b = max(1, int(n * 0.005)), max(2, int(n * 0.02))
    dark = px[order[:a]].mean(axis=0)
    black, band = float(flat[order[:a]].mean()), float(flat[order[a:b]].mean())
    mid = (flat > 0.06) & (flat < 0.97)
    if int(mid.sum()) > 200:
        sat = float(np.percentile(_oklab_chroma(px[mid]), 99.0))
        d = px[mid] - flat[mid][:, None]
        csat = float(np.percentile(np.sqrt(np.sum(d * d, axis=1)), 99.0))
    else:
        sat = csat = 0.0
    return dict(black=black, black_rgb=[float(v) for v in dark], black_ok=bool(band - black < 0.012),
                white=float(np.percentile(flat, 99.5)), clip=float((flat >= WHITE_CLIP).mean()), sat=sat, csat=csat)


def targets(rows: list[dict], tint_mode: str = "neutral", sat_quantile: float = 0.75) -> dict:
    """전체의 기준. black · white: 중앙값.  tint: 블랙의 색 (채널 − 밝기). neutral 이면 0, match 면 전체 중앙값.
    sat: 컷별 채도 최고값의 sat_quantile 분위 (그 위의 컷만 누른다)."""
    ok = [r for r in rows if r.get("black_ok")]
    tint = [0.0, 0.0, 0.0]
    if tint_mode == "match" and len(ok) >= 2:
        tint = [float(v) for v in np.median([np.asarray(r["black_rgb"]) - r["black"] for r in ok], axis=0)]
    seen = [float(v) for v in np.median([np.asarray(r["black_rgb"]) - r["black"] for r in ok], axis=0)] if len(ok) >= 2 else None
    return dict(black=float(np.median([r["black"] for r in ok])) if len(ok) >= 2 else None,
                white=float(np.median([r["white"] for r in rows])) if len(rows) >= 2 else None,
                tint=tint, tint_seen=seen,
                sat=float(np.quantile([r["sat"] for r in rows], sat_quantile)) if len(rows) >= 4 else None)


def plan(lv: dict, tg: dict, parts) -> dict:
    """이 컷에서 할 일. {db, dw, tint(채널별 목표 또는 None), rolloff(목표 화이트 또는 None), sat(목표 또는 None), why}"""
    why: list[str] = []
    db = dw = 0.0
    tint = rolloff = sat = None
    tb, tw = tg.get("black"), tg.get("white")
    if not lv["black_ok"]:
        if "levels" in parts or "tint" in parts:
            why.append("no_black")
    else:
        if "levels" in parts and tb is not None:
            d = tb - lv["black"]
            if abs(d) > BLACK_TOL:
                why.append("black_far")
            elif abs(d) > BLACK_DEAD:
                db = d
        if "tint" in parts:
            now = np.asarray(lv["black_rgb"]) - lv["black"]
            off = float(np.max(np.abs(now - np.asarray(tg["tint"]))))
            if off > TINT_TOL:
                why.append("tint_far")
            elif off > TINT_DEAD:
                tint = list(tg["tint"])
    if tw is not None:
        d = tw - lv["white"]
        if d < -WHITE_DEAD and "rolloff" in parts:
            # 기준보다 밝은 하이라이트는 미드톤을 건드리지 않고 롤오프로 내린다. 한 번에 너무 많이 내리지 않고,
            # 클리핑된 면은 회색으로 보이지 않게 ROLLOFF_CLIP_MIN 아래로는 내리지 않는다
            rolloff = max(tw, lv["white"] - ROLLOFF_MAX, ROLLOFF_CLIP_MIN if lv["white"] >= WHITE_CLIP else 0.0)
            if lv["white"] - rolloff <= WHITE_DEAD:
                rolloff = None
        elif "levels" in parts:
            if lv["white"] >= WHITE_CLIP:
                why.append("white_clip")              # 클리핑된 화이트는 얼마나 넘쳤는지 알 수 없다
            elif abs(d) > WHITE_TOL:
                why.append("white_far")
            elif abs(d) > WHITE_DEAD:
                dw = d
    if "sat" in parts and tg.get("sat") and lv["sat"] > tg["sat"] * SAT_OVER:
        sat = tg["sat"]
    return dict(db=db, dw=dw, tint=tint, rolloff=rolloff, sat=sat, why=why)


# ------------------------------------------------------------------ LUT 단계 찾기
def guess_ceil(white: float, target: float) -> int:
    """화이트를 target 으로 내리는 롤오프 단계의 첫 어림 (TRIM 이 화면 신호에서 동작한다고 볼 때)."""
    best, err = 1, 9.0
    for i, c in enumerate(finlut.CEILS):
        if c is None:
            continue
        k, span = c * (1 - finlut.WIDTH), c * finlut.WIDTH
        out = k + span * np.tanh((white - k) / span) if white > k else white
        if abs(out - target) < err:
            best, err = i, abs(out - target)
    return best


def guess_knee(csat: float, ratio: float) -> int:
    """코드값 채도 csat 를 ratio 배로 줄이는 채도 무릎 단계의 첫 어림."""
    best, err = 1, 9.0
    for i, k in enumerate(finlut.KNEES):
        if k is None:
            continue
        span = k * (finlut.SPAN - 1)
        out = k + span * np.tanh((csat - k) / span) if csat > k else csat
        if abs(out - csat * ratio) < err:
            best, err = i, abs(out - csat * ratio)
    return best


def next_index(tried: dict[int, float], target: float, n: int) -> int | None:
    """단계가 커질수록 값이 내려가는 관계에서, 지금까지 재 본 (단계 → 값)으로 다음에 재 볼 단계를 고른다.
    target 을 사이에 둔 두 단계가 있으면 그 사이를 비례로, 없으면 바깥으로 넓힌다. 더 볼 것이 없으면 None."""
    above = [i for i, v in tried.items() if v > target]          # 아직 덜 눌렀다
    below = [i for i, v in tried.items() if v <= target]         # 충분히 (또는 너무) 눌렀다
    lo = max(above) if above else 0
    hi = min(below) if below else n
    if hi - lo <= 1:
        return None
    if above and below:
        f = (tried[lo] - target) / max(tried[lo] - tried[hi], 1e-9)
        cand = int(round(lo + f * (hi - lo)))
    else:
        cand = (lo + hi + 1) // 2 if above else (lo + hi) // 2      # 한쪽만 알면 반씩 좁힌다
    cand = min(max(cand, lo + 1), hi - 1)
    return None if cand in tried else cand


def best_index(tried: dict[int, float], target: float, floor: float) -> int:
    """target 에 가장 가까우면서 floor 아래로는 내려가지 않는 단계 (지나치게 누른 것은 고르지 않는다)."""
    ok = {i: v for i, v in tried.items() if v >= floor} or tried
    return min(ok, key=lambda i: abs(ok[i] - target))


# ------------------------------------------------------------------ CDL 풀이
def solve_cdl(base: dict, off: dict, slo: dict, slope0: float, goal_rgb, goal_white) -> tuple[np.ndarray, float] | None:
    """Offset 을 PROBE_OFFSET, Slope 를 slope0·PROBE_SLOPE 만큼 움직였을 때의 스틸로 (ΔOffset[3], ΔSlope) 를 푼다.
    goal_rgb: 채널별 블랙의 목표 (None 이면 블랙은 맞추지 않는다),  goal_white: 화이트의 목표 (None 이면 맞추지 않는다).
    블랙은 채널마다 자기 Offset 에 반응한다고 본다 (어두운 곳에서는 채널이 서로 거의 섞이지 않는다)."""
    ds = slope0 * PROBE_SLOPE
    b0 = np.asarray(base["black_rgb"])
    a = (np.asarray(off["black_rgb"]) - b0) / PROBE_OFFSET          # 블랙 / Offset
    b = (np.asarray(slo["black_rgb"]) - b0) / ds                    # 블랙 / Slope
    wo = (off["white"] - base["white"]) / PROBE_OFFSET
    ws = (slo["white"] - base["white"]) / ds
    rows, rhs = [], []
    if goal_rgb is not None:
        if float(np.min(np.abs(a))) < 0.05:
            goal_rgb = None                                         # 블랙이 Offset 에 반응하지 않는다
        else:
            for c in range(3):
                r = [0.0, 0.0, 0.0, float(b[c])]
                r[c] = float(a[c])
                rows.append(r)
                rhs.append(float(goal_rgb[c] - b0[c]))
    if goal_white is not None:
        if abs(ws) < 0.05:
            goal_white = None
        else:
            rows.append([wo / 3, wo / 3, wo / 3, ws])
            rhs.append(float(goal_white - base["white"]))
    if not rows:
        return None
    A, y = np.asarray(rows), np.asarray(rhs)
    if goal_rgb is None:
        A = A[:, 3:]                                                # 화이트만: Slope 하나로
        sol = np.linalg.lstsq(A, y, rcond=None)[0]
        return np.zeros(3), float(sol[0])
    if goal_white is None:
        A = A[:, :3]                                                # 블랙만: Offset 으로
        sol = np.linalg.lstsq(A, y, rcond=None)[0]
        return sol.astype(float), 0.0
    sol = np.linalg.lstsq(A, y, rcond=None)[0]
    return sol[:3].astype(float), float(sol[3])


def clamp(slope: float, offset, slope0: float, offset0) -> tuple[float, list[float]]:
    """처음 값에서 한계 이상 벗어나지 않게."""
    o0 = np.asarray(offset0, np.float64)
    o = np.clip(np.asarray(offset, np.float64), o0 - MAX_OFFSET, o0 + MAX_OFFSET)
    return float(np.clip(slope, slope0 - MAX_SLOPE, slope0 + MAX_SLOPE)), [round(float(v), 5) for v in o]


def noise(path_a, path_b, block: int = 24) -> float | None:
    """이어진 두 프레임의 스틸에서 노이즈 · 그레인의 크기 (화면 신호의 표준편차).
    움직임이 섞인 블록은 차이가 크므로 블록별 표준편차 가운데 낮은 쪽(20%)을 쓴다."""
    a, b = load(path_a), load(path_b)
    if a is None or b is None or a.shape != b.shape:
        return None
    d = (a - b) @ LUMA
    h, w = d.shape
    h, w = h - h % block, w - w % block
    if h < block * 4 or w < block * 4:
        return None
    blk = d[:h, :w].reshape(h // block, block, w // block, block)
    sd = (blk - blk.mean(axis=(1, 3), keepdims=True)).std(axis=(1, 3)).ravel()
    return float(np.percentile(sd, 20) / np.sqrt(2.0))


def choose_grain(src: float, grains: list[float], target: float) -> int:
    """원래 노이즈 src 에 그레인 단계를 더했을 때 전체 질감이 target 에 가장 가까운 단계 (0 = 그레인 없음).
    서로 무관한 노이즈는 제곱으로 더해진다."""
    totals = [src] + [float(np.sqrt(src * src + g * g)) for g in grains]
    return int(np.argmin([abs(t - target) for t in totals]))
