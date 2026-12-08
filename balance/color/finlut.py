"""마지막 다듬기용 LUT: 채도 상한과 하이라이트 롤오프.

TRIM 노드에 거는 3D LUT 하나에 두 가지를 담는다. 노드가 어떤 인코딩(타임라인 로그 또는 출력 변환 뒤의 화면 신호)에서
동작하는지는 알 수 없으므로, 어느 쪽에서도 뜻이 통하는 연산만 쓴다. 세기는 스틸로 재면서 정한다 (resolve/finish.py).

  · 하이라이트 롤오프 (ceil): 밝기 Y 가 무릎을 넘으면 tanh 로 눌러 ceil 에 부드럽게 닿게 한다. 세 채널에 같은 양을 더해
    (Y' − Y) 무릎 아래는 그대로 두고, 무릎 위에서도 채널 사이의 차이(색)는 지킨다.
  · 채도 상한 (knee): 밝기를 뺀 색 성분의 크기 c 가 무릎을 넘으면 tanh 로 눌러 한계(knee × SPAN)에 부드럽게 닿게 한다.
    밝기와 색 방향(색상)은 그대로 두고 크기만 줄인다. 무릎 아래의 색은 전혀 건드리지 않는다.

두 곡선 모두 무릎에서 기울기가 1 이라 꺾이는 자리가 보이지 않는다.
"""
from __future__ import annotations

import numpy as np

SIZE = 49                                  # 무릎 근처의 곡률을 담으려고 33 보다 촘촘하게
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float64)
SPAN = 1.7                                 # 채도 상한: 한계 = 무릎 × SPAN
WIDTH = 0.22                               # 롤오프: 무릎 = ceil × (1 − WIDTH)

# 단계 0 은 '쓰지 않음'. 채도 무릎은 고르게 줄어드는 등비, 롤오프 천장은 등차.
KNEES = (None,) + tuple(round(0.60 * 0.92 ** n, 4) for n in range(30))          # 0.60 … 0.053
# 천장은 낮은 값까지 둔다: 노드가 로그에서 동작하면 하이라이트의 코드값이 0.5 안팎이다
CEILS = (None,) + tuple(round(1.0 - 0.0125 * n, 4) for n in range(1, 53))        # 0.9875 … 0.35


def shoulder(code: np.ndarray, ceil: float) -> np.ndarray:
    y = code @ LUMA
    k = ceil * (1.0 - WIDTH)
    span = ceil - k
    y2 = np.where(y > k, k + span * np.tanh((y - k) / span), y)
    return code + (y2 - y)[..., None]


def limit_sat(code: np.ndarray, knee: float) -> np.ndarray:
    y = (code @ LUMA)[..., None]
    d = code - y
    c = np.sqrt(np.sum(d * d, axis=-1, keepdims=True))
    span = knee * (SPAN - 1.0)
    c2 = np.where(c > knee, knee + span * np.tanh((c - knee) / span), c)
    return y + d * (c2 / np.maximum(c, 1e-9))


def apply(code: np.ndarray, knee_i: int, ceil_i: int) -> np.ndarray:
    out = np.asarray(code, np.float64)
    if ceil_i:
        out = shoulder(out, CEILS[ceil_i])
    if knee_i:
        out = limit_sat(out, KNEES[knee_i])
    return out


def name(knee_i: int, ceil_i: int) -> str:
    return f"SB_fin_s{int(knee_i):02d}_h{int(ceil_i):02d}.cube"


def build(knee_i: int, ceil_i: int, size: int = SIZE) -> np.ndarray:
    """(size, size, size, 3) 테이블. 축 순서는 [B][G][R]."""
    ax = np.linspace(0.0, 1.0, size)
    b, g, r = np.meshgrid(ax, ax, ax, indexing="ij")
    return np.clip(apply(np.stack([r, g, b], axis=-1), knee_i, ceil_i), 0.0, 1.0).astype(np.float32)
