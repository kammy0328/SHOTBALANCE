"""마지막 다듬기. 그레이딩이 끝난 화면(Resolve 가 내보낸 스틸)을 재서, 컷마다 조금씩 다른 것을 TRIM 노드의 LUT 로 맞춘다.

맞추는 것 (각각 켜고 끌 수 있다):
  levels    블랙 · 화이트 레벨      블랙은 어두운 쪽에만 거는 lift, 화이트는 밝은 쪽에만 거는 gain
  tint      블랙에 낀 색            채널별 lift (어두운 쪽만. 미드톤 · 하이라이트의 색은 그대로)
  contrast  미드톤 대비             밝기 0 · 1 을 고정한 대비 곡선. 같은 그룹 안에서만 맞춘다
  rolloff   하이라이트 롤오프       무릎 위만 누르는 곡선
  sat       채도 상한               색의 세기가 무릎을 넘는 곳만 누르는 곡선

CDL Offset 을 쓰지 않는 까닭: 노드가 로그 인코딩에서 동작하면 Offset 은 리니어의 곱셈, 곧 화면 전체의 노출이 되고
채널별로 주면 화이트밸런스가 바뀐다. 블랙만 고치려면 어두운 쪽에만 걸리는 곡선이어야 한다 (color/finlut.py).

TRIM 뒤에 무엇이 있는지(출력 변환, 그레인)는 알 수 없다. 그래서 값이 화면을 얼마나 움직이는지 식으로 구하지 않고,
값을 조금 움직인 스틸로 반응을 재서 풀고, 다시 재서 세 번까지 다가간다.

기준은 같은 그룹(3컷 이상) 안의 중앙값, 그룹이 없으면 타임라인 전체의 중앙값이다. 기준에서 조금 벗어난 컷만 고치고,
많이 다른 컷은 다른 장면으로 보고 그대로 둔 채 이유를 알려 준다.
"""
from __future__ import annotations

import numpy as np

from ..color import finlut

PARTS = ("levels", "tint", "contrast", "rolloff", "sat")

BLACK_TOL = 0.030         # 기준에서 이 안에 있는 블랙만 맞춘다 (화면 신호 0~1)
WHITE_TOL = 0.060
BLACK_DEAD = 0.002        # 이보다 작은 차이는 이미 맞은 것으로 본다
WHITE_DEAD = 0.004
WHITE_CLIP = 0.985        # 화이트가 이 위면 클리핑된 것으로 본다
ROLLOFF_MAX = 0.12        # 롤오프로 한 컷의 화이트를 내리는 양의 한계
ROLLOFF_CLIP_MIN = 0.94   # 클리핑된 하이라이트는 이 아래로 내리지 않는다
TINT_TOL = 0.020          # 이보다 큰 블랙의 색은 색 끼임이 아니라 어두운 곳의 조명색으로 본다
TINT_DEAD = 0.0015
CON_TOL = 0.30            # 대비: 기준과 30% 넘게 다르면 다른 장면으로 본다
CON_DEAD = 0.03           # 3% 안은 이미 맞은 것으로 본다
SAT_OVER = 1.04           # 상한을 이 배율 넘게 넘는 컷만 누른다
CON_SRC_MIN = 0.03        # 원본의 미드톤 폭이 이보다 좁으면 (평평한 화면) 대비를 견주지 않는다
GROUP_MIN = 3             # 그룹 기준을 쓰려면 잰 컷이 이만큼 있어야 한다
LUMA = np.array([0.2126, 0.7152, 0.0722])

# 반응을 재려고 움직여 보는 양 (finlut 의 단계 단위)
PROBE = dict(lift=20, gain=10, con=12)


def _oklab(rgb: np.ndarray) -> np.ndarray:
    """화면 신호(Rec.709 · sRGB 로 본다)의 Oklab (L, a, b)."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((np.maximum(rgb, 0) + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                  [0.2119034982, 0.6806995451, 0.1073969566],
                  [0.0883024619, 0.2817188376, 0.6299787005]])
    lms = np.cbrt(np.maximum(lin @ m.T, 0.0))
    L = 0.2104542553 * lms[..., 0] + 0.7936177850 * lms[..., 1] - 0.0040720468 * lms[..., 2]
    a = 1.9779984951 * lms[..., 0] - 2.4285922050 * lms[..., 1] + 0.4505937099 * lms[..., 2]
    b = 0.0259040371 * lms[..., 0] + 0.7827717662 * lms[..., 1] - 0.8086757660 * lms[..., 2]
    return np.stack([L, a, b], axis=-1)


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
    if img.dtype == np.uint16:
        scale = 65535.0
    elif img.dtype.kind == "f":
        scale = 1.0                                       # 32비트 float TIFF / EXR
    else:
        scale = 255.0
    return np.nan_to_num(img[:, :, 2::-1].astype(np.float64) / scale, nan=0.0, posinf=1.0, neginf=0.0)


def src_con(tile) -> float | None:
    """원본 프레임(ShotBalance 미리보기 로그)의 미드톤 폭. 그레이딩된 화면의 대비(con)를 이 값으로 나누면
    '그레이딩이 미드톤을 얼마나 세웠는가' 가 된다: 넓은 샷 · 클로즈업처럼 내용이 달라도 견줄 수 있다.
    화면이 거의 평평해서 믿을 수 없으면 None."""
    if tile is None:
        return None
    y = np.asarray(tile, np.float64)[..., :3] @ LUMA
    p25, p75 = np.percentile(y, (25, 75))
    w = float(p75 - p25)
    return w if w >= CON_SRC_MIN else None


def grade_con(m: dict) -> float | None:
    """그레이딩의 미드톤 대비 (화면의 미드톤 폭 / 원본의 미드톤 폭). 원본이 없으면 None."""
    s = m.get("src_con")
    return float(m["con"] / s) if s else None


def measure(rgb: np.ndarray) -> dict:
    """그레이딩된 화면에서 재는 값 (전부 화면 신호 0~1):
    black / black_rgb: 가장 어두운 0.5% 의 밝기와 채널별 값,  black_ok: 블랙이 면으로 깔려 있어 믿을 수 있는가
    white: 밝기의 99.5 백분위,  clip: 클리핑된 넓이의 비율,  mid: 밝기의 중앙값
    con: 미드톤 대비 (밝기의 75 − 25 백분위)
    sat: 눈에 띄는 넓이(위 1%)의 Oklab 채도,  sat_mid: 채도의 중앙값
    cast: 무채색에 가까운 넓이의 평균 Oklab (a, b). 화면 전체의 색 치우침"""
    import cv2
    h, w = rgb.shape[:2]
    # 그레인 · 노이즈가 블랙 · 화이트의 백분위를 흔들지 않게: 크면 평균으로 줄이고, 작으면 살짝 흐린다
    if w > 640:
        rgb = cv2.resize(rgb.astype(np.float32), (640, max(2, int(round(h * 640 / w)))), interpolation=cv2.INTER_AREA)
    else:
        rgb = cv2.GaussianBlur(rgb.astype(np.float32), (5, 5), 0)
    rgb = rgb.astype(np.float64)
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
    p25, p50, p75 = np.percentile(flat, (25, 50, 75))
    mid = (flat > 0.06) & (flat < 0.97)
    if int(mid.sum()) > 200:
        lab = _oklab(px[mid])
        ch = np.hypot(lab[:, 1], lab[:, 2])
        sat, sat_mid = float(np.percentile(ch, 99.0)), float(np.median(ch))
        d = px[mid] - flat[mid][:, None]
        csat = float(np.percentile(np.sqrt(np.sum(d * d, axis=1)), 99.0))
        grey = ch < np.percentile(ch, 30)
        cast = [float(np.mean(lab[grey, 1])), float(np.mean(lab[grey, 2]))]
    else:
        sat = sat_mid = csat = 0.0
        cast = [0.0, 0.0]
    return dict(black=black, black_rgb=[float(v) for v in dark], black_ok=bool(band - black < 0.012),
                white=float(np.percentile(flat, 99.5)), clip=float((flat >= WHITE_CLIP).mean()),
                mid=float(p50), con=float(p75 - p25), sat=sat, sat_mid=sat_mid, csat=csat, cast=cast)


def levels(path) -> dict | None:
    rgb = load(path)
    return None if rgb is None else measure(rgb)


# ------------------------------------------------------------------ 기준
def _target(rows: list[dict], tint_mode: str, sat_q: float) -> dict:
    ok = [r for r in rows if r.get("black_ok")]
    seen = [float(v) for v in np.median([np.asarray(r["black_rgb"]) - r["black"] for r in ok], axis=0)] if len(ok) >= 2 else None
    return dict(black=float(np.median([r["black"] for r in ok])) if len(ok) >= 2 else None,
                white=float(np.median([r["white"] for r in rows])) if len(rows) >= 2 else None,
                con=_con_target(rows),
                tint=(seen or [0.0, 0.0, 0.0]) if tint_mode == "match" else [0.0, 0.0, 0.0], tint_seen=seen,
                sat=float(np.quantile([r["sat"] for r in rows], sat_q)) if len(rows) >= 4 else None, n=len(rows))


def _con_target(rows: list[dict]) -> float | None:
    """그레이딩의 미드톤 대비(grade_con)의 중앙값. 원본과 견줄 수 있는 컷이 GROUP_MIN 개 이상일 때만."""
    g = [v for v in (grade_con(r) for r in rows) if v]
    return float(np.median(g)) if len(g) >= GROUP_MIN else None


FLOOR_TOL = 0.06          # 블랙 바닥 목표를 줬을 때 옮길 수 있는 한계 (화면 신호)


def targets(rows: list[dict], tint_mode: str = "neutral", sat_q: float = 0.75, floor: float | None = None) -> dict:
    """{"all": 전체 기준, "groups": {그룹 id: 그룹 기준}}. 대비는 그룹 안에서만 견준다 (장면마다 다른 것이 정상이다).
    채도 상한은 타임라인 전체에서 정한다 (튀는 컷을 누르는 것이 목적이다).
    floor: 블랙 바닥 목표 (화면 신호). 주면 컷끼리 맞추지 않고 모든 컷의 블랙을 이 값으로."""
    out = {"all": _target(rows, tint_mode, sat_q), "groups": {}}
    if floor is not None:
        out["all"]["black"], out["all"]["floor"] = float(floor), float(floor)
    out["all"]["con"] = None
    by: dict[str, list] = {}
    for r in rows:
        if r.get("group"):
            by.setdefault(r["group"], []).append(r)
    for gid, rs in by.items():
        if len(rs) >= GROUP_MIN:
            t = _target(rs, tint_mode, sat_q)
            t["sat"] = out["all"]["sat"]
            for f in ("black", "white", "tint_seen"):          # 그룹 안에서 정할 수 없는 것은 전체 기준을 쓴다
                if t[f] is None:
                    t[f] = out["all"][f]
            if tint_mode == "match" and t["tint_seen"] is not None:
                t["tint"] = list(t["tint_seen"])
            if floor is not None:
                t["black"], t["floor"] = float(floor), float(floor)
            out["groups"][gid] = t
    return out


def target_for(tg: dict, r: dict) -> dict:
    return tg["groups"].get(r.get("group")) or tg["all"]


def plan(lv: dict, tg: dict, parts, slack: float = 1.0) -> dict:
    """이 컷에서 할 일. 목표 값(없으면 None)과 맞추지 않는 이유.
    slack: '이미 맞은 것으로 보는 폭'의 배율. 이미 다듬은 컷은 2 로 준다 (다시 돌릴 때 기준이 조금 움직였다고
    또 고치지 않게)."""
    why: list[str] = []
    goal = dict(black=None, tint=None, white=None, con=None, rolloff=None, sat=None)
    tb, tw, tc = tg.get("black"), tg.get("white"), tg.get("con")
    if not lv["black_ok"]:
        if "levels" in parts or "tint" in parts:
            why.append("no_black")
    else:
        if "levels" in parts and tb is not None:
            d = tb - lv["black"]
            if abs(d) > (FLOOR_TOL if tg.get("floor") is not None else BLACK_TOL):
                why.append("black_far")
            elif abs(d) > BLACK_DEAD * slack:
                goal["black"] = tb
        if "tint" in parts:
            now = np.asarray(lv["black_rgb"]) - lv["black"]
            off = float(np.max(np.abs(now - np.asarray(tg["tint"]))))
            if off > TINT_TOL:
                why.append("tint_far")
            elif off > TINT_DEAD * slack:
                goal["tint"] = list(tg["tint"])
    if tw is not None:
        d = tw - lv["white"]
        if d < -WHITE_DEAD * slack and "rolloff" in parts:
            # 기준보다 밝은 하이라이트는 미드톤을 건드리지 않고 롤오프로 내린다. 한 번에 너무 많이 내리지 않고,
            # 클리핑된 면은 회색으로 보이지 않게 ROLLOFF_CLIP_MIN 아래로는 내리지 않는다
            r = max(tw, lv["white"] - ROLLOFF_MAX, ROLLOFF_CLIP_MIN if lv["white"] >= WHITE_CLIP else 0.0)
            if lv["white"] - r > WHITE_DEAD:
                goal["rolloff"] = r
        elif d > WHITE_DEAD * slack and "levels" in parts:
            if lv["white"] >= WHITE_CLIP:
                why.append("white_clip")
            elif d > WHITE_TOL:
                why.append("white_far")
            else:
                goal["white"] = tw
    if "contrast" in parts:
        if tc is None:
            why.append("no_group")
        elif not grade_con(lv):
            why.append("no_source")
        else:
            gc = grade_con(lv)
            rel = tc / gc - 1.0
            if abs(rel) > CON_TOL:
                why.append("con_far")
            elif abs(rel) > CON_DEAD * slack:
                goal["con"] = lv["con"] * tc / gc          # 화면에서 잴 미드톤 폭으로 바꿔 둔다
    if "sat" in parts and tg.get("sat") and lv["sat"] > tg["sat"] * (1 + (SAT_OVER - 1) * slack):
        goal["sat"] = tg["sat"]
    return dict(goal=goal, why=why)


def busy(goal: dict) -> bool:
    return any(v is not None for v in goal.values())


# ------------------------------------------------------------------ 이산 단계 찾기 (롤오프 · 채도 상한)
def guess_ceil(white: float, target: float) -> int:
    """화이트를 target 으로 내리는 롤오프 단계의 첫 어림 (노드가 화면 신호에서 동작한다고 볼 때)."""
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
    """단계가 커질수록 값이 내려가는 관계에서, 지금까지 재 본 (단계 → 값)으로 다음에 재 볼 단계를 고른다."""
    above = [i for i, v in tried.items() if v > target]
    below = [i for i, v in tried.items() if v <= target]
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
    ok = {i: v for i, v in tried.items() if v >= floor} or tried
    return min(ok, key=lambda i: abs(ok[i] - target))


# ------------------------------------------------------------------ 연속 값 풀기 (lift · gain · 대비)
def residual(now: dict, goal: dict, ref: dict | None = None) -> np.ndarray:
    """[블랙 R, G, B, 화이트, 대비] 의 남은 차이. 맞추지 않는 항목은 nan.
    ref 를 주면 맞추지 않는 항목은 ref(처음 잰 값)로 되돌아가야 할 차이를 넣고, 그 위치를 hold 로 돌려준다
    (residual_hold). 블랙의 색만 고칠 때 블랙의 높이는 처음 그대로 붙잡는다."""
    e = np.full(5, np.nan)
    if goal["black"] is not None or goal["tint"] is not None:
        base = ref if ref is not None else now
        lvl = goal["black"] if goal["black"] is not None else base["black"]
        tint = np.asarray(goal["tint"]) if goal["tint"] is not None else np.asarray(base["black_rgb"]) - base["black"]
        e[:3] = lvl + tint - np.asarray(now["black_rgb"])
    if goal["white"] is not None:
        e[3] = goal["white"] - now["white"]
    if goal["con"] is not None:
        e[4] = goal["con"] - now["con"]
    return e


def residual_hold(now: dict, ref: dict) -> np.ndarray:
    """처음 잰 값으로 되돌아가는 차이 (맞추지 않는 항목을 붙잡아 둘 때)."""
    return np.array([*(np.asarray(ref["black_rgb"]) - np.asarray(now["black_rgb"])), ref["white"] - now["white"], ref["con"] - now["con"]])


def jacobian(base: dict, probes: dict) -> np.ndarray:
    """(5 × 5) 화면 값 / 단계. 열: lift R, G, B, gain, 대비.
    lift 는 세 채널을 함께 움직인 스틸 하나로 잰다: 어두운 곳에서는 채널이 거의 섞이지 않는다고 보고
    채널마다 자기 lift 에만 반응하게 둔다. 화이트 · 대비에 미치는 영향은 세 채널에 고르게 나눈다."""
    def vec(m):
        return np.array([*m["black_rgb"], m["white"], m["con"]])
    b0 = vec(base)
    J = np.zeros((5, 5))
    if "lift" in probes:
        d = (vec(probes["lift"]) - b0) / PROBE["lift"]
        for c in range(3):
            J[c, c] = d[c]
            J[3:, c] = d[3:] / 3.0
    if "gain" in probes:
        J[:, 3] = (vec(probes["gain"]) - b0) / PROBE["gain"]
    if "con" in probes:
        J[:, 4] = (vec(probes["con"]) - b0) / PROBE["con"]
    return J


def vec(m: dict) -> np.ndarray:
    return np.array([*m["black_rgb"], m["white"], m["con"]], float)


def step_of(a: dict, b: dict) -> np.ndarray:
    """두 LUT 매개변수 사이의 단계 차이 [lift R, G, B, gain, 대비]."""
    qa, qb = finlut.norm(a), finlut.norm(b)
    return np.array([*(np.array(qb["lift"]) - np.array(qa["lift"])), qb["gain"] - qa["gain"], qb["con"] - qa["con"]], float)


def broyden(J: np.ndarray, dx: np.ndarray, dy: np.ndarray, free: list[int]) -> np.ndarray:
    """한 걸음 움직여 잰 결과로 반응(J)을 고친다 (할선법). 블랙이 0 근처에서 잘려 있으면 처음 잰 반응과 실제가 크게 다르다.
    고친 반응이 반대 방향이거나 너무 작아지면 그 열은 그대로 둔다."""
    d = np.zeros(5)
    d[free] = dx[free]
    n = float(d @ d)
    if n < 1e-9:
        return J
    J2 = J + np.outer(dy - J @ d, d) / n
    for f in free:
        if J2[f, f] * J[f, f] <= 0 or abs(J2[f, f]) < MIN_RESPONSE[f]:
            J2[:, f] = J[:, f]
    return J2


# 열이 제 항목을 이만큼(단계당) 움직여야 '반응한다'고 본다. 그보다 작으면 그 값으로는 맞출 수 없는 화면이다
MIN_RESPONSE = np.array([5e-5, 5e-5, 5e-5, 2e-5, 1e-4])


RANGE = np.array([finlut.LIFT_MAX, finlut.LIFT_MAX, finlut.LIFT_MAX, finlut.GAIN_MAX, finlut.CON_MAX], float)


def responsive(J: np.ndarray, free: list[int]) -> list[int]:
    """free 가운데 제 항목(lift → 그 채널의 블랙, gain → 화이트, 대비 → 대비)을 움직이는 열만."""
    return [f for f in free if abs(J[f, f]) >= MIN_RESPONSE[f]]


def solve(J: np.ndarray, e: np.ndarray, free: list[int], hold: np.ndarray | None = None) -> np.ndarray | None:
    """남은 차이 e (nan 은 맞추지 않음) 를 없애는 단계 변화. free: 움직여도 되는 열 (반응하는 것만 넘긴다).
    맞추지 않는 항목도 처음 값에 붙잡아 둔다 (hold: 처음 값으로 되돌아가는 차이. 블랙을 옮기다 대비가 따라 움직이지 않게)."""
    rows = [i for i in range(5) if np.isfinite(e[i]) or np.any(np.abs(J[i, free]) > 1e-6)]
    if not rows or not free:
        return None
    A = J[np.ix_(rows, free)]
    held = np.zeros(5) if hold is None else np.nan_to_num(hold, nan=0.0)
    y = np.where(np.isfinite(e[rows]), np.nan_to_num(e[rows], nan=0.0), held[rows])
    # 붙잡아 두는 항목의 무게: 블랙 · 화이트는 고치는 항목과 같은 단위라 0.5, 대비는 값이 커서 같은 뜻이 되게 맞춘다
    hw = np.array([0.5, 0.5, 0.5, 0.5, 0.15])
    w = np.where(np.isfinite(e[rows]), 1.0, hw[rows])
    if np.max(np.abs(A)) < 1e-6:
        return None
    lam = 1e-4 * float(np.max(np.abs(A))) ** 2
    Aw = A * w[:, None]
    x = np.linalg.solve(Aw.T @ Aw + lam * np.eye(len(free)), Aw.T @ (y * w))
    out = np.zeros(5)
    out[free] = x
    return out


def score(e: np.ndarray, now: dict) -> float:
    """남은 차이를 '이미 맞은 것으로 보는 폭' 단위로 합친 값 (작을수록 좋다)."""
    tol = np.array([TINT_DEAD, TINT_DEAD, TINT_DEAD, WHITE_DEAD, CON_DEAD * max(now["con"], 1e-3)])
    r = np.nan_to_num(np.abs(e) / tol, nan=0.0)
    return float(np.sqrt(np.sum(r * r)))


def drift(now: dict, ref: dict, goal: dict) -> float:
    """맞추지 않는 항목이 처음 값에서 벗어난 정도 (같은 단위). 좋은 값을 고를 때 함께 본다."""
    e = residual_hold(now, ref)
    keep = np.array([goal["black"] is None and goal["tint"] is None] * 3 + [goal["white"] is None, goal["con"] is None])
    tol = np.array([TINT_DEAD, TINT_DEAD, TINT_DEAD, WHITE_DEAD, CON_DEAD * max(ref["con"], 1e-3)])
    r = np.where(keep, np.abs(e) / tol, 0.0)
    return float(np.sqrt(np.sum(r * r)))


def damp(dx: np.ndarray) -> np.ndarray:
    """한 번에 움직이는 양을 범위의 절반까지로 (반응이 곧지 않은 곳에서 멀리 튀지 않게)."""
    lim = RANGE / 2.0
    k = float(np.max(np.abs(dx) / lim))
    return dx / k if k > 1.0 else dx


def apply_step(p: dict, dx: np.ndarray) -> dict:
    q = finlut.norm(p)
    return finlut.norm(dict(q, lift=[q["lift"][c] + dx[c] for c in range(3)], gain=q["gain"] + dx[3], con=q["con"] + dx[4]))


# ------------------------------------------------------------------ 그레인
def noise(path_a, path_b, block: int = 24) -> float | None:
    """이어진 두 프레임의 스틸에서 노이즈 · 그레인의 크기 (화면 신호의 표준편차)."""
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
    totals = [src] + [float(np.sqrt(src * src + g * g)) for g in grains]
    return int(np.argmin([abs(t - target) for t in totals]))


# ------------------------------------------------------------------ TRIM 노드의 위치 알아내기
PROBE_LUT = "SB_fin_probe.cube"


def probe_table(size: int = 33) -> np.ndarray:
    """코드값 0.7 위의 밝은 곳에만 더하는 LUT. 노드가 화면 신호에 있으면 화면의 밝은 곳이 함께 밝아지고,
    로그에 있으면 코드값 0.7 위는 화면에서 이미 하얗게 넘친 곳뿐이라 거의 아무것도 바뀌지 않는다."""
    ax = np.linspace(0.0, 1.0, size)
    b, g, r = np.meshgrid(ax, ax, ax, indexing="ij")
    code = np.stack([r, g, b], -1)
    y = code @ LUMA
    t = np.clip((y - 0.70) / 0.2, 0, 1)
    return np.clip(code + (0.08 * t * t * (3 - 2 * t))[..., None], 0, 1).astype(np.float32)


def detect(base_rgb: np.ndarray, probe_rgb: np.ndarray) -> str | None:
    """두 스틸(그대로, 프로브 LUT 를 건 것)로 TRIM 이 어디서 동작하는지: 'd'(화면 신호) · 'i'(로그) · None(판단할 수 없음)."""
    import cv2
    if base_rgb is None or probe_rgb is None or base_rgb.shape != probe_rgb.shape:
        return None
    h, w = base_rgb.shape[:2]
    k = 480 / max(w, 1)
    sz = (max(2, int(w * k)), max(2, int(h * k)))
    a = cv2.resize(base_rgb.astype(np.float32), sz, interpolation=cv2.INTER_AREA) @ LUMA
    b = cv2.resize(probe_rgb.astype(np.float32), sz, interpolation=cv2.INTER_AREA) @ LUMA
    bright = (a > 0.75) & (a < 0.97)              # 화면에서 밝지만 넘치지 않은 곳
    if bright.mean() < 0.01:
        return None                                # 밝은 곳이 거의 없는 화면: 다른 컷으로 다시 본다
    moved = np.abs(b - a) > 0.004
    return "d" if float(moved[bright].mean()) > 0.5 else "i"
