"""암부 디테일. 필름 에뮬레이션 OFX(LOOK 노드)처럼 블랙 근처를 눌러 뭉개는 룩 앞(ADJ 노드)에서, 뭉치는 구간만 미리 펼친다.

방법
  1. 같은 프레임을 두 번 스틸로 뽑는다: LOOK(과 그 뒤의 TRIM)을 끈 것 = ADJ 에서 나가는 로그 신호 x,
     다 켠 것 = 최종 화면 y. 픽셀끼리 짝지어 이 룩의 밝기 곡선 y = f(x) 를 구한다 (구간마다 중앙값, 단조로).
  2. 펼칠 구간: 블랙 포인트 x0 (로그 밝기의 0.5 백분위) 부터, 룩을 지나 화면 밝기 SHADOW_TOP 이 되는 x1 까지.
     x0 아래와 x1 위는 그대로다 (블랙 포인트 · 미드톤 · 하이라이트 · 대비가 그대로).
  3. ADJ 곡선 g: 그 사이에서 블랙 바로 위를 k 배로 펼치고 x1 에서 원래대로 이어지는 단조 3차 곡선 (design).
     룩의 바닥은 완전히 평평해서 (f' ≈ 0) 원하는 화면 곡선의 역함수로는 풀 수 없다. 그래서 로그에서 직접 정하고
     f 로 결과를 예측해 보여 준다. 밝기에만 걸고 세 채널에 같은 양을 더한다 (로그에서는 색의 비율이 그대로).
"""
from __future__ import annotations

import hashlib

import numpy as np

N = 512                     # 곡선 표의 칸 수 (x 0~1)
SHADOW_TOP = 0.30           # 화면 밝기 이 아래를 암부로 본다 (기본). 이 위는 그대로
GAIN_MAX = 3.2              # 블랙 바로 위를 펼치는 배율의 상한 (노이즈를 너무 키우지 않게)
LUMA_OUT = np.array([0.2126, 0.7152, 0.0722])
STRENGTH = {"low": 0.35, "mid": 0.6, "high": 0.85}
SIZE = 33


def luma_in(code: np.ndarray) -> np.ndarray:
    """로그 신호(ADJ 노드에서 다루는 값)의 밝기: 세 채널의 평균 (DWG 의 휘도 계수는 음수가 섞여 있어 쓰지 않는다)."""
    return np.asarray(code, np.float64)[..., :3].mean(-1)


def fit_curve(x: np.ndarray, y: np.ndarray, bins: int = 96, min_px: int = 40) -> np.ndarray | None:
    """픽셀 짝 (x: 로그 밝기, y: 화면 밝기) → 곡선 표 f (N 칸, x = 0..1). 단조 증가로 맞춘다. 재료가 모자라면 None."""
    x, y = np.asarray(x, np.float64).ravel(), np.asarray(y, np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 2000:
        return None
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, bins - 1)
    cx, cy, w = [], [], []
    for i in range(bins):
        m = idx == i
        n = int(m.sum())
        if n >= min_px:
            cx.append(float(np.median(x[m])))
            cy.append(float(np.median(y[m])))
            w.append(n)
    if len(cx) < 6:
        return None
    cx, cy, w = np.array(cx), np.array(cy), np.array(w, float)
    cy = _isotonic(cy, w)
    grid = np.linspace(0.0, 1.0, N)
    f = np.interp(grid, cx, cy)                 # 양 끝 밖은 끝 값 (평평하게)
    return f + 1e-5 * grid                      # 거꾸로 풀 수 있게 아주 조금 기울인다


def _isotonic(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """무게를 준 단조 증가 회귀 (pool adjacent violators)."""
    vals, wts, cnt = [], [], []
    for v, ww in zip(y, w):
        vals.append(v); wts.append(ww); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2)); wts.append(w1 + w2); cnt.append(c1 + c2)
    return np.repeat(vals, cnt)


def _at(table: np.ndarray, x):
    return np.interp(x, np.linspace(0.0, 1.0, len(table)), table)


def x_at(f: np.ndarray, y: float) -> float:
    """f(x) = y 가 되는 x (f 는 단조)."""
    return float(np.interp(y, f, np.linspace(0.0, 1.0, len(f))))


CRUSH_OK = 0.6             # 블랙 바로 위의 기울기가 암부 평균 기울기의 이만큼 이상이면 뭉치지 않은 것으로 본다


def crush(f: np.ndarray, x0: float, x1: float) -> float:
    """블랙 바로 위(암부 구간의 처음 20%)에서 룩의 기울기 / 암부 전체의 평균 기울기. 작을수록 뭉친다 (0 이면 평평)."""
    if x1 - x0 < 0.03:
        return 1.0
    xa = x0 + 0.2 * (x1 - x0)
    sec = (_at(f, x1) - _at(f, x0)) / (x1 - x0)
    if sec <= 1e-6:
        return 1.0
    return float((_at(f, xa) - _at(f, x0)) / (xa - x0) / sec)


def design(f: np.ndarray, x0: float, x1: float, strength: float) -> tuple[np.ndarray, float]:
    """ADJ 곡선의 변화량 d (N 칸, g(x) = x + d(x)) 와 블랙 포인트에서 펼치는 배율 k.
    g 는 로그에서 x0 ~ x1 사이의 단조 3차 곡선: g(x0) = x0, g'(x0) = k (블랙 바로 위를 k 배로 펼친다),
    g(x1) = x1, g'(x1) = 1 (암부 끝에서 원래 곡선에 매끄럽게 이어진다). 펼친 만큼은 암부 위쪽(x1 가까이)에서
    조금 모은다: 그곳은 룩의 곡선이 이미 가팔라서 화면에서 덜 티가 난다. k ≤ 4 이면 뒤집히지 않는다.
    f 는 펼칠 구간을 정하고 결과를 예측하는 데만 쓴다."""
    grid = np.linspace(0.0, 1.0, N)
    d = np.zeros(N)
    if not (0.0 <= x0 < x1 <= 1.0) or x1 - x0 < 0.03 or strength <= 0:
        return d, 1.0
    c = crush(f, x0, x1)
    if c >= CRUSH_OK:
        return d, 1.0                                # 뭉치지 않았다: 펼칠 것이 없다
    k = float(min(1.0 + 2.4 * strength * (1.0 - c / CRUSH_OK), GAIN_MAX))      # 많이 뭉칠수록 많이 펼친다
    inside = (grid > x0) & (grid < x1)
    t = (grid[inside] - x0) / (x1 - x0)
    phi = (k - 1.0) * t**3 + (2.0 - 2.0 * k) * t**2 + k * t
    d[inside] = x0 + (x1 - x0) * phi - grid[inside]
    return d, k


def predict(f: np.ndarray, d: np.ndarray, x: np.ndarray) -> np.ndarray:
    """ADJ 에 d 를 걸었을 때 룩을 지난 화면 밝기의 변화량 (밝기만, 픽셀마다)."""
    grid = np.linspace(0.0, 1.0, len(f))
    xl = luma_in(x) if np.ndim(x) == 3 else np.asarray(x, np.float64)
    return np.interp(np.clip(xl + _at(d, xl), 0, 1), grid, f) - np.interp(xl, grid, f)


def table(d: np.ndarray, size: int = SIZE) -> np.ndarray:
    """ADJ 노드에 걸 3D LUT (size³ × 3, 축 순서 [B][G][R]): 밝기(세 채널 평균)에 따라 세 채널에 같은 양을 더한다."""
    ax = np.linspace(0.0, 1.0, size)
    b, g, r = np.meshgrid(ax, ax, ax, indexing="ij")
    code = np.stack([r, g, b], -1)
    return np.clip(code + _at(d, luma_in(code))[..., None], 0.0, 1.0).astype(np.float32)


def apply(d: np.ndarray, code: np.ndarray) -> np.ndarray:
    code = np.asarray(code, np.float64)
    return np.clip(code + _at(d, luma_in(code))[..., None], 0.0, 1.0)


def name(d: np.ndarray) -> str:
    q = np.round(np.asarray(d) * 1e4).astype(np.int32).tobytes()
    return f"SB_adj_{hashlib.sha1(q).hexdigest()[:12]}.cube"


def detail(y: np.ndarray, mask: np.ndarray) -> float:
    """mask 안의 국소 대비 (밝기에서 흐린 밝기를 뺀 것의 평균 크기)."""
    import cv2
    y = np.asarray(y, np.float32)
    hp = np.abs(y - cv2.GaussianBlur(y, (0, 0), 3))
    return float(hp[mask].mean()) if mask.any() else 0.0


def report(y_before: np.ndarray, y_after: np.ndarray, y0: float, top: float) -> dict:
    """적용 전후의 화면 밝기 (같은 프레임)로: 뭉친 넓이, 암부 디테일, 블랙 · 미드톤 · 하이라이트가 움직였는지."""
    shadow = (y_before > y0 - 0.005) & (y_before < min(top, y0 + 0.04))       # 뭉치는 깊은 암부 (블랙 포인트 위 4% 까지)
    above = y_before >= top + 0.05
    near = lambda y: float((y <= y0 + 0.008).mean())          # noqa: E731
    db, da = detail(y_before, shadow), detail(y_after, shadow)
    return dict(crushed_before=near(y_before), crushed_after=near(y_after),
                detail_before=db, detail_after=da, detail_x=(da / db) if db > 1e-6 else None,
                black_before=float(np.percentile(y_before, 0.5)), black_after=float(np.percentile(y_after, 0.5)),
                above_shift=float(np.median(y_after[above]) - np.median(y_before[above])) if above.sum() > 200 else 0.0,
                shadow_px=float(shadow.mean()))
