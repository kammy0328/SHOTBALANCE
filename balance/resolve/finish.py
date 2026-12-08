"""마지막 다듬기. 그레이딩이 끝난 화면(Resolve 가 내보낸 스틸)에서 블랙과 화이트 레벨을 재고,
컷마다 조금씩 다른 것을 TRIM 노드의 CDL 로 맞춘다.

TRIM 노드는 타임라인 색공간(로그)에서 동작하고 그 뒤에 출력 변환이 있어서, CDL 값이 화면의 레벨을 얼마나 움직이는지
식으로는 알 수 없다. 그래서 컷마다 Offset 과 Slope 를 조금씩 움직여 보고(스틸 두 장) 그 반응으로 필요한 값을 푼다.

모든 컷을 같은 값으로 끌고 가지 않는다. 블랙이 화면에 없는 컷이나, 원래 어두운 장면의 화이트는 맞출 대상이 아니다.
그래서 전체 중앙값에서 조금만 벗어난 컷만 고치고, 많이 다른 컷은 그대로 두고 알려 준다.
"""
from __future__ import annotations

import numpy as np

PROBE_OFFSET = 0.010      # 반응을 보려고 움직여 보는 양
PROBE_SLOPE = 0.030
BLACK_TOL = 0.030         # 중앙값에서 이 안에 있는 블랙만 맞춘다 (화면 신호 0~1)
WHITE_TOL = 0.060
BLACK_DEAD = 0.002        # 이보다 작은 차이는 이미 맞은 것으로 본다
WHITE_DEAD = 0.004
WHITE_CLIP = 0.985        # 화이트가 이 위면 클리핑된 것으로 보고 맞추지 않는다
MAX_OFFSET = 0.040        # 한 컷에 쓰는 보정의 한계
MAX_SLOPE = 0.120


def levels(path) -> dict | None:
    """스틸의 블랙 · 화이트 레벨 (0~1). black_ok: 블랙이 면으로 깔려 있어 믿을 수 있는가."""
    import cv2
    try:
        # cv2.imread 는 Windows 에서 한글이 들어간 경로를 읽지 못한다. 바이트로 읽어 풀어 준다
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    except (OSError, ValueError, cv2.error):
        img = None
    if img is None or img.ndim < 3:
        return None
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    h, w = img.shape[:2]
    if w > 640:
        img = cv2.resize(img, (640, max(2, int(round(h * 640 / w)))), interpolation=cv2.INTER_AREA)
    rgb = img[:, :, 2::-1].astype(np.float64) / scale
    y = rgb @ np.array([0.2126, 0.7152, 0.0722])
    rows = np.where(y.max(axis=1) > 0.012)[0]            # 레터박스는 뺀다
    cols = np.where(y.max(axis=0) > 0.012)[0]
    if rows.size >= 8 and cols.size >= 8:
        y = y[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    v = np.sort(y.ravel())
    n = v.size
    a, b = max(1, int(n * 0.005)), max(2, int(n * 0.02))
    black, band = float(v[:a].mean()), float(v[a:b].mean())
    return dict(black=black, white=float(np.percentile(v, 99.5)), black_ok=bool(band - black < 0.012))


def targets(rows: list[dict]) -> tuple[float | None, float | None]:
    """전체의 기준: 믿을 수 있는 블랙의 중앙값, 화이트의 중앙값."""
    bl = [r["black"] for r in rows if r.get("black_ok")]
    wh = [r["white"] for r in rows]
    return (float(np.median(bl)) if len(bl) >= 2 else None, float(np.median(wh)) if len(wh) >= 2 else None)


def wanted(lv: dict, tb: float | None, tw: float | None) -> tuple[float, float, list[str]]:
    """이 컷에서 움직일 블랙 · 화이트의 양과, 맞추지 않는 이유."""
    why: list[str] = []
    db = dw = 0.0
    if tb is not None:
        d = tb - lv["black"]
        if not lv["black_ok"]:
            why.append("no_black")
        elif abs(d) > BLACK_TOL:
            why.append("black_far")
        elif abs(d) > BLACK_DEAD:
            db = d
    if tw is not None:
        d = tw - lv["white"]
        if lv["white"] >= WHITE_CLIP:
            why.append("white_clip")                  # 클리핑된 화이트는 얼마나 넘쳤는지 알 수 없다
        elif abs(d) > WHITE_TOL:
            why.append("white_far")
        elif abs(d) > WHITE_DEAD:
            dw = d
    return db, dw, why


def response(base: dict, off: dict, slo: dict, slope0: float):
    """Offset 을 PROBE_OFFSET, Slope 를 slope0·PROBE_SLOPE 만큼 움직였을 때 레벨이 움직인 비율 (2×2). 반응이 없으면 None."""
    ds = slope0 * PROBE_SLOPE
    J = np.array([[(off["black"] - base["black"]) / PROBE_OFFSET, (slo["black"] - base["black"]) / ds],
                  [(off["white"] - base["white"]) / PROBE_OFFSET, (slo["white"] - base["white"]) / ds]])
    if abs(J[0, 0]) < 1e-3 and abs(J[1, 1]) < 1e-3:
        return None                                   # 움직여도 반응이 없다 (노드가 꺼져 있거나 클리핑)
    return J


def step(J, db: float | None, dw: float | None) -> tuple[float, float]:
    """블랙을 db, 화이트를 dw 만큼 움직이는 (ΔOffset, ΔSlope). None 은 '그쪽은 맞추지 않는다'.
    한쪽만 맞출 때는 그쪽에 잘 듣는 값 하나만 쓴다: 블랙은 Offset, 화이트는 Slope."""
    if db is not None and dw is not None and abs(np.linalg.det(J)) > 1e-4:
        d_off, d_slo = np.linalg.solve(J, np.array([db, dw]))
        return float(d_off), float(d_slo)
    if db is not None and abs(J[0, 0]) > 1e-3:
        return float(db / J[0, 0]), 0.0
    if dw is not None and abs(J[1, 1]) > 1e-3:
        return 0.0, float(dw / J[1, 1])
    return 0.0, 0.0


def clamp(slope: float, offset: float, slope0: float, offset0: float) -> tuple[float, float]:
    """처음 값에서 한계 이상 벗어나지 않게."""
    return (float(np.clip(slope, slope0 - MAX_SLOPE, slope0 + MAX_SLOPE)),
            float(np.clip(offset, offset0 - MAX_OFFSET, offset0 + MAX_OFFSET)))
