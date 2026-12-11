"""틴트(그린 ↔ 마젠타) 판정.

색온도는 눈으로 맞추기 쉽지만 틴트는 '정답' 이 잘 안 보인다. 두 가지 기준으로 잰다.

1. 피부: 사람 피부는 밝기 · 인종과 거의 상관없이 벡터스코프의 스킨 라인(약 123°) 근처에 모인다.
   색온도는 피부를 이 선을 따라(주황 ↔ 파랑) 움직이고, 선에서 벗어나게 하는 것은 주로 틴트다.
   그래서 피부가 선에서 몇 도 벗어났는지가 곧 틴트 오차다.
2. 무채색: 화면에서 가장 채도가 낮은 미드톤(회색 · 흰 벽 · 콘크리트) 이 그린이나 마젠타로 기울었는지.
   피부가 없을 때 쓴다. 조명 자체에 색이 있으면 둘 다 믿을 수 없다.

각도는 Rec.709 감마 2.4 로 인코딩한 Y'CbCr 에서 잰다 (벡터스코프와 같은 자리).
LOOK 전 값은 DWG 선형 피부색에 지금 EXPOSURE · 채도를 입혀 709 로 바꾼 것이고,
Resolve 화면 값은 Resolve 가 내보낸 스틸(출력)에서 잰 것이다.
"""
from __future__ import annotations

import math

import numpy as np

from .. import config
from .gamuts import EXPOSURE_W, matrix

SKIN_DEG = 123.0          # 스킨 라인 (Cb 축에서 반시계)
OK_BTN = 0.5              # 틴트 버튼 이 칸 안이면 '적정'
WARN_BTN = 1.5            # 이 칸 이상이면 카드에 표시
MAX_BTN = 8.0             # 한 번에 제안하는 최대 칸
LIGHT_BTN = 5.0           # 피부를 선에 올리는 데 (또는 무채색을 바로잡는 데) 이보다 많이 필요하면 WB 가 틀린 것이 아니라
                          # 의도한 조명 색이다 (LED 무대 등): 제안하지 않는다. 각도로 가르면 채도가 낮은 피부는
                          # 1칸에도 크게 돌아서 작은 WB 오차를 조명으로 잘못 본다
MIN_CHROMA = 0.02         # 피부 채도가 이보다 낮으면 각도를 믿을 수 없다 (거의 흑백)
NEUTRAL_MAX_SAT = 0.15    # 가장 무채색인 픽셀들의 채도(log2 비) 가 이보다 크면 화면에 무채색이 없다
SKIN_LUMA = 0.35          # 각도를 잴 때 피부 밝기를 이 선형값에 맞춘다 (인코딩 곡선 위치를 고정)

_M709 = matrix("dwg", "rec709")
_W = EXPOSURE_W.astype(np.float64)
# 각도 기준을 맞춰 보려고 쓰는 보통 피부 (709 감마 2.4 인코딩, 밝은 피부). 선형 DWG 로 바꿔 둔다
_CANON_709 = np.array([0.84, 0.64, 0.54]) ** 2.4
CANON_DWG = np.linalg.solve(_M709, _CANON_709)


def hue(code) -> tuple[float, float]:
    """709 인코딩 RGB → (각도[도], 채도). 벡터스코프와 같은 축."""
    r, g, b = (float(v) for v in code)
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb, cr = (b - y) / 1.8556, (r - y) / 1.5748
    return math.degrees(math.atan2(cr, cb)) % 360.0, math.hypot(cb, cr)


def tint_gain(t: float) -> np.ndarray:
    """틴트 버튼 t칸 (+ 마젠타) 의 채널 게인. ShotBalance 의 WB 와 같은 축 (wb_from_intent)."""
    k = config.WB_STEP
    return 2.0 ** np.array([0.5 * k * t, -k * t, 0.5 * k * t])


def pre_look(rgb_dwg, slope, offset, sat: float, dt: float = 0.0) -> tuple[float, float]:
    """LOOK 전 피부 각도: DWG 선형 피부색에 지금 EXPOSURE(+ 틴트 dt칸) · 채도를 입힌 뒤 709 로 본다."""
    lin = np.asarray(slope, np.float64) * np.asarray(rgb_dwg, np.float64) * tint_gain(dt) + np.asarray(offset, np.float64)
    lin = np.maximum(lin, 1e-6)
    lg = np.log2(lin)
    m = float(lg @ _W)
    lin = 2.0 ** (m + float(sat) * (lg - m))
    rec = np.maximum(_M709 @ lin, 1e-6)
    y = float(rec @ np.array([0.2126, 0.7152, 0.0722]))
    code = (rec * (SKIN_LUMA / max(y, 1e-6))) ** (1 / 2.4)
    return hue(code)


def sensitivity(rgb_dwg, slope, offset, sat: float) -> float:
    """틴트 1칸이 피부 각도를 몇 도 돌리는지 (보통 음수: 마젠타로 가면 각도가 줄어 빨강 쪽)."""
    a, _ = pre_look(rgb_dwg, slope, offset, sat, -0.5)
    b, _ = pre_look(rgb_dwg, slope, offset, sat, 0.5)
    d = ((b - a + 180.0) % 360.0) - 180.0
    return d if abs(d) > 1e-3 else -1.0


def ang_err(deg: float) -> float:
    """스킨 라인에서 벗어난 각도. + 는 노랑 · 그린 쪽, − 는 빨강 · 마젠타 쪽."""
    return ((deg - SKIN_DEG + 180.0) % 360.0) - 180.0


def solve_skin(rgb_dwg, slope, offset, sat: float) -> float | None:
    """LOOK 전 피부를 스킨 라인에 올리는 틴트 변화(칸). 뉴턴법 몇 번."""
    t = 0.0
    for _ in range(6):
        deg, ch = pre_look(rgb_dwg, slope, offset, sat, t)
        if ch < MIN_CHROMA:
            return None
        e = ang_err(deg)
        if abs(e) < 0.05:
            break
        s = sensitivity(rgb_dwg, slope * tint_gain(t), offset, sat)
        t = float(np.clip(t - e / s, -MAX_BTN * 2, MAX_BTN * 2))
    return t


def neutral(chroma_neutral, slope) -> float:
    """무채색 픽셀의 기울기를 틴트 칸으로 (+ 마젠타 쪽으로 기움). chroma_neutral 은 DWG 선형의 [log2 R/G, log2 B/G]."""
    s = np.log2(np.maximum(np.asarray(slope, np.float64), 1e-9))
    lr = float(chroma_neutral[0]) + s[0] - s[1]
    lb = float(chroma_neutral[1]) + s[2] - s[1]
    return ((lr + lb) / 2.0) / (1.5 * config.WB_STEP)


def verdict(t: float | None) -> str:
    """제안(칸, + 는 마젠타를 더하라) → 지금 화면의 판정."""
    if t is None:
        return "none"
    if abs(t) < OK_BTN:
        return "ok"
    return "green" if t > 0 else "magenta"
