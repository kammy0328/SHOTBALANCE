"""노드 점검. EXPOSURE 노드에 시험 값을 잠깐 써 보고 Resolve 가 내보낸 스틸이 어떻게 변하는지로
노드 설정을 확인한다 (API 로는 노드의 Gamma · Lum Mix 설정을 읽을 수 없다).

스틸은 뒤쪽 노드와 출력 변환을 모두 거친 디스플레이 영상이라 정확한 게인을 재지는 못한다. 그래서
뚜렷한 경우만 판정한다:
  · 중립 ↔ +1 스톱에서 그림이 변하지 않는다            → 값이 그림에 반영되지 않는다
  · +1 스톱에 중간 톤이 2배가 아니라 3배 넘게 밝아진다    → 게인이 로그 코드에 걸렸다 (Gamma 가 Linear 가 아님)
  · R 만 올렸는데 G · B 가 내려간다                       → Lum Mix 가 0 이 아니다
실제 Resolve 에서 충분히 검증하지 못한 실험 기능이다. 결과 문구도 단정하지 않는다.
"""
from __future__ import annotations

import numpy as np

TESTS = (("neutral", (1.0, 1.0, 1.0)), ("gain", (2.0, 2.0, 2.0)), ("red", (1.5, 1.0, 1.0)))


def _load(path) -> np.ndarray | None:
    import cv2
    try:
        # cv2.imread 는 Windows 에서 한글이 들어간 경로를 읽지 못한다. 바이트로 읽어 풀어 준다
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    except (OSError, ValueError, cv2.error):
        img = None
    if img is None or img.ndim < 3:
        return None
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    img = cv2.resize(img[:, :, :3], (320, 180), interpolation=cv2.INTER_AREA).astype(np.float64) / scale
    return img[:, :, ::-1]                       # RGB


def judge(neutral, gain, red) -> dict:
    """{code, level, text}.  code: ok | no_effect | not_linear | lum_mix | unreadable"""
    a, b, c = _load(neutral), _load(gain), _load(red)
    if a is None or b is None or c is None:
        return dict(code="unreadable", level="warn", text="Resolve 가 스틸을 내보내지 않아 확인하지 못했습니다. 컬러 페이지를 열어 둔 상태에서 다시 해 보세요")
    d_gain = float(b.mean() - a.mean())
    if float(np.abs(b - a).mean()) < 0.004:
        return dict(code="no_effect", level="error", gain=round(d_gain, 4),
                    text="노드에 값을 써도 그림이 변하지 않습니다. 노드가 꺼져 있거나, 같은 라벨의 다른 노드이거나, 뒤쪽 노드가 덮고 있을 수 있습니다")
    if d_gain < 0:
        return dict(code="no_effect", level="error", gain=round(d_gain, 4), text="+1 스톱을 썼는데 그림이 어두워졌습니다. 노드 구성을 확인하세요")
    # 리니어 게인이면 +1 스톱은 모든 밝기에서 같은 배율(디스플레이 선형으로 약 2배)이다. 게인이 로그 코드에 걸리면
    # 중간 밝기가 4 스톱 넘게 뛴다. 출력 변환을 감마 2.4 로 어림해 중간 톤의 배율을 본다
    la, lb = a.mean(axis=2), b.mean(axis=2)
    mid = (la > 0.10) & (la < 0.40)
    ratio = float(np.median((lb[mid] / la[mid]) ** 2.4)) if int(mid.sum()) > 200 else 0.0
    if ratio > 3.0:
        return dict(code="not_linear", level="error", gain=round(d_gain, 4), ratio=round(ratio, 2),
                    text=f"+1 스톱을 썼는데 중간 톤이 약 {ratio:.0f}배 밝아집니다. 노드의 Gamma 가 Linear 가 아닌 것으로 보입니다 (노드 우클릭 → Gamma → Linear)")
    gb_a, gb_c = float(a[:, :, 1:].mean()), float(c[:, :, 1:].mean())
    if gb_a > 0.02 and gb_c / gb_a < 0.97:
        return dict(code="lum_mix", level="warn", gain=round(d_gain, 4),
                    text="R 만 올렸는데 G · B 가 내려갑니다. Lum Mix 가 0 이 아닌 것으로 보입니다 (프라이머리 휠 아래 Lum Mix 를 0 으로)")
    return dict(code="ok", level="ok", gain=round(d_gain, 4), text="값이 그림에 반영되고, Gamma · Lum Mix 설정에서 뚜렷한 문제는 보이지 않습니다")
