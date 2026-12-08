"""마지막 다듬기용 LUT. TRIM 노드에 거는 3D LUT 하나에 다섯 가지를 담는다.

전부 '정해진 구간 밖은 건드리지 않는' 곡선이다. CDL 의 Offset · Slope 는 쓰지 않는다: 노드가 로그 인코딩에서 동작하면
Offset 은 화면 전체의 노출(채널별이면 화이트밸런스)을, Slope 는 미드톤까지 바꿔 버리기 때문이다.

순서                     하는 일                                         건드리는 구간
  1. lift (채널별)        블랙 레벨과 블랙에 낀 색                         어두운 쪽. 밝기 LIFT_TO 에서 0 이 된다
  2. contrast (밝기)      미드톤 대비. 0 과 1 은 고정, 기준 밝기(pv)에서 0   양 끝으로 갈수록 작아진다
                         기준은 컷의 밝기 중앙값에 둔다 (대비를 바꿔도 노출이 움직이지 않게)
  3. gain (밝기)          화이트 레벨 (올리기)                             밝은 쪽. 밝기 GAIN_FROM 아래는 0
  4. shoulder (밝기)      하이라이트 롤오프 (내리기)                       무릎 위
  5. limit_sat            채도 상한                                       색의 세기가 무릎을 넘는 곳

밝기에 거는 것(2~4)은 세 채널에 같은 양을 더해 채널 사이의 차이(색)를 지킨다.

곡선은 언제나 '화면에 가까운 신호'(u) 위에서 동작한다. TRIM 노드가 출력 변환 뒤(화면 신호)에 있으면 u = 코드값이고,
타임라인 색공간(DaVinci Intermediate 로그)에 있으면 코드값을 리니어로 풀고 표준적인 필름 톤 곡선으로 화면 쪽에 옮긴 값을
u 로 쓴 뒤 되돌린다 (enc = "i"). 그래서 '어두운 쪽', '밝은 쪽', '미드톤' 이 노드의 위치와 상관없이 화면에서 보는 것과
같은 자리를 가리킨다. 노드의 위치는 처음에 재서 알아낸다 (resolve/finish.py 의 detect). 남는 차이는 값을 재 보며 맞춘다.
"""
from __future__ import annotations

import numpy as np

SIZE = 41
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float64)
SPAN = 1.7                 # 채도 상한: 한계 = 무릎 × SPAN
WIDTH = 0.22               # 롤오프: 무릎 = 천장 × (1 − WIDTH)
LIFT_TO = 0.42             # lift 가 0 이 되는 밝기
PIVOT = 0.42               # 대비의 기준 밝기
GAIN_FROM = 0.40           # gain 이 시작되는 밝기

# 이산 단계 (파일 이름에 들어간다). 0 은 '쓰지 않음'.
KNEES = (None,) + tuple(round(0.60 * 0.92 ** n, 4) for n in range(30))          # 0.60 … 0.053
CEILS = (None,) + tuple(round(1.0 - 0.0125 * n, 4) for n in range(1, 53))        # 0.9875 … 0.35
LIFT_STEP = 0.0005         # 채널별 lift (코드값)
LIFT_MAX = 120             # ±0.06
GAIN_STEP = 0.002          # 화이트 gain
GAIN_MAX = 60              # ±0.12
CON_STEP = 0.005           # 대비
CON_MAX = 60               # ±0.30 (PIVOTS 안의 어느 기준에서도 곡선이 뒤집히지 않는다)

# 필름 페이드 (모든 컷에 같은 곡선. 화면에 가까운 신호 u 에서, 다른 다듬기 뒤에 건다)
FADE_STEP = 0.005          # 바닥 · 천장 한 단계 = 화면 0.5%
FADE_MAX = 16              # 바닥을 8% 까지 띄운다
CEIL_MAX = 14              # 화이트를 7% 까지 내린다 (93%)
DESAT_STEP = 0.05          # 섀도 채도 한 단계 = 5%
DESAT_MAX = 12             # 60% 까지
FADE_T = 0.45              # 이 밝기 위로는 바닥 · 베이스 색 · 섀도 채도가 걸리지 않는다
FADE_H = 0.60              # 이 밝기 위부터 천장으로 눌러 준다
TINTS = {-2: (-0.008, 0.002, 0.012), -1: (-0.004, 0.001, 0.006), 0: (0.0, 0.0, 0.0),        # 쿨(틸) · 중성 · 웜, 바닥이 1 일 때의 색
         1: (0.006, 0.002, -0.004), 2: (0.012, 0.004, -0.008)}
FADE_KEYS = ("fl", "ft", "fc", "fs")
PRESETS = {                # 바닥(단계), 베이스 색, 천장(단계), 섀도 채도(단계)
    "print": dict(fl=4, ft=-1, fc=8, fs=4),       # 약한 프린트: 바닥 +2%, 쿨, 화이트 96%, 섀도 채도 −20%
    "matte": dict(fl=8, ft=0, fc=10, fs=6),       # 매트: +4%, 중성, 95%, −30%
    "vintage": dict(fl=12, ft=1, fc=14, fs=8),    # 빈티지: +6%, 웜, 93%, −40%
}
PIVOTS = tuple(round(0.20 + 0.025 * n, 3) for n in range(21))                   # 대비의 기준 밝기 0.20 … 0.70
PV_DEFAULT = min(range(len(PIVOTS)), key=lambda i: abs(PIVOTS[i] - PIVOT))


def pivot_index(mid: float) -> int:
    """화면의 밝기 중앙값에 가장 가까운 대비 기준."""
    return min(range(len(PIVOTS)), key=lambda i: abs(PIVOTS[i] - float(mid)))


# ------------------------------------------------------------------ 인코딩
DI_CUT = 0.02740668


def _di_to_lin(code):
    code = np.asarray(code, np.float64)
    return np.where(code <= DI_CUT, code / 10.44426855, 2.0 ** (code / 0.07329248 - 7.0) - 0.0075)


def _lin_to_di(lin):
    lin = np.asarray(lin, np.float64)
    return np.where(lin <= 0.00262409, lin * 10.44426855, (np.log2(np.maximum(lin, 1e-9) + 0.0075) + 7.0) * 0.07329248)


def to_u(code, enc: str):
    """노드의 코드값 → 화면에 가까운 신호."""
    if enc != "i":
        return np.asarray(code, np.float64)
    lin = np.maximum(_di_to_lin(code), 0.0)
    return (1.6 * lin / (lin + 0.6)) ** (1 / 2.4)


def from_u(u, enc: str):
    if enc != "i":
        return np.asarray(u, np.float64)
    v = np.clip(np.asarray(u, np.float64), 0.0, 1.6 ** (1 / 2.4) - 1e-6) ** 2.4
    return _lin_to_di(0.6 * v / (1.6 - v))


U_MAX = 1.6 ** (1 / 2.4) - 1e-3       # u 의 상한 (로그의 코드값 1 근처)


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lift(code, rgb):
    """어두운 쪽에만 채널별로 더한다. 밝기가 LIFT_TO 이상인 곳은 그대로."""
    y = code @ LUMA
    w = 1.0 - _smooth(y / LIFT_TO)
    return code + w[..., None] * np.asarray(rgb, np.float64)


def contrast(code, k):
    """미드톤 대비. 밝기 0 · 1 · PIVOT 은 그대로, 그 사이를 벌리거나(k>0) 모은다."""
    y = code @ LUMA
    yc = np.clip(y, 0.0, 1.0)
    d = k * (yc - PIVOT) * 4.0 * yc * (1.0 - yc)
    return code + d[..., None]


def gain(code, h):
    """밝은 쪽에만 더한다 (h>0 이면 화이트를 올린다). 밝기 GAIN_FROM 아래는 그대로."""
    y = code @ LUMA
    w = _smooth((y - GAIN_FROM) / (1.0 - GAIN_FROM))
    return code + (h * w)[..., None]


def shoulder(code, ceil):
    y = code @ LUMA
    k = ceil * (1.0 - WIDTH)
    span = ceil - k
    y2 = np.where(y > k, k + span * np.tanh((y - k) / span), y)
    return code + (y2 - y)[..., None]


def limit_sat(code, knee):
    y = (code @ LUMA)[..., None]
    d = code - y
    c = np.sqrt(np.sum(d * d, axis=-1, keepdims=True))
    span = knee * (SPAN - 1.0)
    c2 = np.where(c > knee, knee + span * np.tanh((c - knee) / span), c)
    return y + d * (c2 / np.maximum(c, 1e-9))


# ------------------------------------------------------------------ 매개변수
def empty(enc: str = "d") -> dict:
    return dict(lift=[0, 0, 0], con=0, pv=PV_DEFAULT, gain=0, knee=0, ceil=0, enc=enc, fl=0, ft=0, fc=0, fs=0)


def has_fade(p: dict | None) -> bool:
    q = norm(p)
    return any(q[k] for k in FADE_KEYS)


def norm(p: dict | None) -> dict:
    """단계 값으로 정리한다 (범위 밖은 자른다)."""
    p = {**empty(), **(p or {})}
    c = lambda v, m: int(max(-m, min(m, int(round(v)))))      # noqa: E731
    con = c(p["con"], CON_MAX)
    pv = int(max(0, min(len(PIVOTS) - 1, int(p.get("pv", PV_DEFAULT))))) if con else PV_DEFAULT
    return dict(lift=[c(v, LIFT_MAX) for v in p["lift"]], con=con, pv=pv, gain=c(p["gain"], GAIN_MAX),
                knee=int(max(0, min(len(KNEES) - 1, p["knee"]))), ceil=int(max(0, min(len(CEILS) - 1, p["ceil"]))),
                enc="i" if p.get("enc") == "i" else "d",
                fl=int(max(0, min(FADE_MAX, int(p.get("fl", 0))))), ft=int(max(-2, min(2, int(p.get("ft", 0))))),
                fc=int(max(0, min(CEIL_MAX, int(p.get("fc", 0))))), fs=int(max(0, min(DESAT_MAX, int(p.get("fs", 0))))))


def is_identity(p: dict | None) -> bool:
    q = norm(p)
    return not any(q["lift"]) and not q["con"] and not q["gain"] and not q["knee"] and not q["ceil"] and not has_fade(q)


def _luma_op(code, enc, op):
    """밝기에만 거는 곡선: 밝기를 u 로 옮겨 곡선을 걸고 되돌린 만큼을 세 채널에 같이 더한다 (색은 그대로)."""
    y = code @ LUMA
    y2 = from_u(op(to_u(y, enc)), enc)
    return code + (y2 - y)[..., None]


def apply(code, p: dict) -> np.ndarray:
    """로그(enc i)에서는 블랙 근처에서 u 가 코드값에 비해 아주 가파르다. 그래서 lift 와 채도 상한은 코드값에서 직접
    걸고(어디에 걸지만 u 로 정한다), 밝기 곡선(대비 · gain · 롤오프)만 u 로 옮겨 계산한다. 3D LUT 로 옮겨도
    보간 오차가 작게 남는다."""
    q = norm(p)
    enc = q["enc"]
    out = np.asarray(code, np.float64)
    if any(q["lift"]):
        u = to_u(out @ LUMA, enc)
        w = 1.0 - _smooth(u / LIFT_TO)
        out = out + w[..., None] * (np.asarray(q["lift"], np.float64) * LIFT_STEP)
    if q["con"]:
        k, pv = q["con"] * CON_STEP, PIVOTS[q["pv"]]
        out = _luma_op(out, enc, lambda u: u + k * (np.clip(u, 0, 1) - pv) * 4.0 * np.clip(u, 0, 1) * (1.0 - np.clip(u, 0, 1)))
    if q["gain"]:
        h = q["gain"] * GAIN_STEP
        # 화면의 흰색(u = 1) 위, 로그에만 있는 초과 밝기는 그대로 둔다 (넘친 값이 되돌릴 수 없게 커지지 않게)
        out = _luma_op(out, enc, lambda u: np.minimum(
            u + h * _smooth((u - GAIN_FROM) / (1.0 - GAIN_FROM)) * (1.0 - _smooth((u - 1.0) / 0.2)), U_MAX))
    if q["ceil"]:
        c = CEILS[q["ceil"]]
        kk, span = c * (1.0 - WIDTH), c * WIDTH
        out = _luma_op(out, enc, lambda u: np.where(u > kk, kk + span * np.tanh((u - kk) / span), u))
    if q["knee"]:
        out = limit_sat(out, KNEES[q["knee"]])
    if has_fade(q):
        out = fade(out, q)
    return out


def fade(code, q: dict) -> np.ndarray:
    """필름 페이드. 채널마다 화면에 가까운 신호(u)로 옮겨서:
      1. 바닥: 어두운 곳을 띄운다. 밝기 FADE_T 위는 그대로 (Offset 처럼 전체를 올리지 않는다)
      2. 베이스 색: 띄운 바닥에 프린트 베이스의 옅은 색 (쿨/웜)
      3. 섀도 채도: 띄운 바닥의 색을 뺀다 (들뜬 블랙에 색이 남으면 비디오처럼 보인다)
      4. 천장: 밝기 FADE_H 위를 눌러 화이트가 100% 에 닿지 않게 (숄더)
    모두 단조이고 미드톤은 거의 그대로다."""
    enc = q["enc"]
    u = np.clip(to_u(np.asarray(code, np.float64), enc), 0.0, U_MAX)
    y = u @ LUMA
    w = 1.0 - _smooth(np.clip(y, 0, 1) / FADE_T)                    # 어두운 곳의 무게 (0 ~ 1)
    floor = q["fl"] * FADE_STEP
    if q["fs"]:
        k = 1.0 - q["fs"] * DESAT_STEP * w
        u = y[..., None] + (u - y[..., None]) * k[..., None]
    if floor:
        u = u + (floor * w)[..., None] + np.asarray(TINTS[q["ft"]]) * (q["fl"] / FADE_MAX * 2.0) * w[..., None]
    if q["fc"]:
        drop = q["fc"] * FADE_STEP                                    # y = 1 에서 이만큼 내린다
        yy = u @ LUMA
        s = _smooth((yy - FADE_H) / (1.0 - FADE_H))
        u = u - (drop * s * np.clip(yy, 0, 1) ** 2)[..., None]
    return from_u(np.clip(u, 0.0, U_MAX), enc)


def name(p: dict) -> str:
    q = norm(p)
    s = lambda v: f"{'m' if v < 0 else 'p'}{abs(v):02d}"       # noqa: E731
    pv = "" if q["pv"] == PV_DEFAULT else "v%02d" % q["pv"]          # (3.11 은 f-문자열 안에 같은 따옴표를 못 쓴다)
    fd = f"_f{q['fl']:02d}{'mzp'[0] if q['ft'] < 0 else ('p' if q['ft'] > 0 else 'z')}{abs(q['ft'])}{q['fc']:02d}{q['fs']:02d}" if has_fade(q) else ""
    return (f"SB_fin_{q['enc']}_l{s(q['lift'][0])}{s(q['lift'][1])}{s(q['lift'][2])}_c{s(q['con'])}{pv}{fd}_g{s(q['gain'])}"
            f"_r{q['ceil']:02d}_s{q['knee']:02d}.cube")


def build(p: dict, size: int = SIZE) -> np.ndarray:
    """(size, size, size, 3) 테이블. 축 순서는 [B][G][R]."""
    ax = np.linspace(0.0, 1.0, size)
    b, g, r = np.meshgrid(ax, ax, ax, indexing="ij")
    return np.clip(apply(np.stack([r, g, b], axis=-1), p), 0.0, 1.0).astype(np.float32)
