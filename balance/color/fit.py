"""Resolve 썸네일 맞추기. 같은 프레임을 ShotBalance 가 그린 그림(src)과 Resolve 가 그린 그림(dst)으로 견줘,
src → dst 로 가는 색 변환을 작은 3D LUT 로 구한다. 훑어보기(필름스트립)의 다른 프레임에 이 변환을 걸면
Resolve 에서 보이는 것에 가까운 그림이 된다 (그레이딩이 프레임마다 바뀌지 않는다고 볼 때).

픽셀마다 '이 색은 이 색이 된다' 는 식을 세우고, LUT 의 이웃 칸끼리 매끄럽게 이어지도록 붙잡아 최소제곱으로 푼다.
그림에 없는 색의 칸은 이웃에서 이어 받는다 (빈 칸이 튀지 않는다).
"""
from __future__ import annotations

import numpy as np

SIZE = 9
SMOOTH = 0.02


def strip_tile(path, n: int, k: int) -> np.ndarray | None:
    """가로로 n 장 붙인 필름스트립 JPEG 에서 k 번째 프레임 (RGB 0~1)."""
    import cv2
    try:
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    except (OSError, ValueError, cv2.error):
        return None
    if img is None or n < 1:
        return None
    w = img.shape[1] // n
    return img[:, k * w:(k + 1) * w, ::-1].astype(np.float32) / 255.0


def _weights(x: np.ndarray, size: int):
    """삼선형 보간의 꼭짓점 번호와 무게 (픽셀 수 × 8)."""
    n = size - 1
    f = np.clip(x, 0.0, 1.0) * n
    i0 = np.minimum(np.floor(f).astype(int), n - 1)
    t = f - i0
    idx, wt = [], []
    for db in (0, 1):
        for dg in (0, 1):
            for dr in (0, 1):
                ii = ((i0[:, 2] + db) * size + (i0[:, 1] + dg)) * size + (i0[:, 0] + dr)
                ww = (t[:, 0] if dr else 1 - t[:, 0]) * (t[:, 1] if dg else 1 - t[:, 1]) * (t[:, 2] if db else 1 - t[:, 2])
                idx.append(ii)
                wt.append(ww)
    return np.stack(idx, 1), np.stack(wt, 1)


def fit_lut(src: np.ndarray, dst: np.ndarray, size: int = SIZE) -> np.ndarray:
    """(size, size, size, 3), 축 순서 [B][G][R]. src · dst: RGB 0~1 (크기가 달라도 된다)."""
    import cv2
    h, w = src.shape[:2]
    dst = cv2.resize(np.asarray(dst, np.float32), (w, h), interpolation=cv2.INTER_AREA)
    src = cv2.GaussianBlur(np.asarray(src, np.float32), (3, 3), 0)       # JPEG 블록 · 노이즈를 조금 누른다
    dst = cv2.GaussianBlur(dst, (3, 3), 0)
    x, y = src.reshape(-1, 3).astype(np.float64), dst.reshape(-1, 3).astype(np.float64)
    if len(x) > 40000:
        pick = np.random.default_rng(0).choice(len(x), 40000, replace=False)
        x, y = x[pick], y[pick]
    m = size ** 3
    idx, wt = _weights(x, size)
    pair = (idx[:, :, None] * m + idx[:, None, :]).ravel()
    A = np.bincount(pair, weights=(wt[:, :, None] * wt[:, None, :]).ravel(), minlength=m * m).reshape(m, m)
    B = np.stack([np.bincount(idx.ravel(), weights=(wt * y[:, c:c + 1]).ravel(), minlength=m) for c in range(3)], 1)
    # 이웃 칸이 매끄럽게 이어지도록 (1차 차분), 그리고 아무 정보가 없는 칸은 '그대로 둠'에 아주 약하게 붙잡는다
    L = np.zeros((m, m))
    for axis_step in (1, size, size * size):
        for i in range(m):
            j = i + axis_step
            r = (i // axis_step) % size
            if r < size - 1 and j < m:
                L[i, i] += 1
                L[j, j] += 1
                L[i, j] -= 1
                L[j, i] -= 1
    ax = np.linspace(0.0, 1.0, size)
    b, g, r = np.meshgrid(ax, ax, ax, indexing="ij")
    ident = np.stack([r, g, b], -1).reshape(-1, 3)
    lam = SMOOTH * max(1.0, len(x) / m)
    eps = 1e-3 * lam
    sol = np.linalg.solve(A + lam * L + eps * np.eye(m), B + eps * ident)
    return np.clip(sol, 0.0, 1.0).reshape(size, size, size, 3).astype(np.float32)


def apply(table: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    from .lut import apply_table
    return apply_table(table, rgb)


def pack(table: np.ndarray) -> bytes:
    """LUT 파일: 크기 1바이트 + uint16 (R, G, B) × size³, 축 순서 [B][G][R]."""
    size = table.shape[0]
    return bytes([size]) + (np.clip(table, 0, 1) * 65535 + 0.5).astype("<u2").tobytes()
