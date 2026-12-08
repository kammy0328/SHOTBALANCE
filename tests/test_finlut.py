"""마지막 다듬기 LUT: 무릎 아래는 전혀 건드리지 않고, 위에서는 밝기 · 색상을 지킨 채 부드럽게 누른다."""
import numpy as np

from balance.color import finlut, lut
from balance.resolve import finish as fin


def test_saturation_limiter_touches_only_strong_colour():
    rng = np.random.default_rng(0)
    x = rng.random((50000, 3))
    knee = finlut.KNEES[12]
    out = finlut.limit_sat(x, knee)
    y = x @ finlut.LUMA
    d, d2 = x - y[:, None], out - y[:, None]
    c, c2 = np.linalg.norm(d, axis=1), np.linalg.norm(d2, axis=1)
    weak = c <= knee
    assert np.allclose(out[weak], x[weak], atol=1e-12)                        # 무릎 아래는 그대로
    assert np.allclose(out @ finlut.LUMA, y, atol=1e-12)                      # 밝기는 그대로
    cos = np.sum(d * d2, axis=1) / np.maximum(c * c2, 1e-12)
    assert np.all(cos[c > 1e-6] > 1 - 1e-9)                                   # 색 방향(색상)은 그대로
    assert np.all(c2 <= knee * finlut.SPAN + 1e-9) and np.all(c2[~weak] < c[~weak])      # 한계를 넘지 않는다
    order = np.argsort(c)
    assert np.all(np.diff(c2[order]) >= -1e-12)                               # 센 색이 약한 색보다 약해지지 않는다 (순서 유지)


def test_shoulder_keeps_midtones_and_colour_difference():
    rng = np.random.default_rng(1)
    x = rng.random((50000, 3))
    ceil = finlut.CEILS[10]
    out = finlut.shoulder(x, ceil)
    y, y2 = x @ finlut.LUMA, out @ finlut.LUMA
    low = y <= ceil * (1 - finlut.WIDTH)
    assert np.allclose(out[low], x[low], atol=1e-12)                          # 무릎 아래는 그대로
    assert np.all(y2 <= ceil + 1e-9)                                          # 천장을 넘지 않는다
    assert np.allclose(out - y2[:, None], x - y[:, None], atol=1e-12)         # 채널 사이의 차이는 그대로
    order = np.argsort(y)
    assert np.all(np.diff(y2[order]) >= -1e-12)                               # 밝기 순서가 뒤집히지 않는다
    g = np.linspace(0, 1, 2001)[:, None] * np.ones(3)                         # 무릎에서 꺾이지 않는다: 기울기가 이어진다
    s = np.diff(finlut.shoulder(g, ceil)[:, 0]) * 2000
    assert np.max(np.abs(np.diff(s))) < 0.01


def test_cube_file_matches_the_formula():
    rng = np.random.default_rng(2)
    x = rng.random((30000, 3)) * 0.98
    for p in (dict(knee=8), dict(ceil=6), dict(knee=20, ceil=30), dict(lift=[30, -20, 10], con=40, gain=20)):
        got = lut.apply_table(finlut.build(p), x)
        assert np.max(np.abs(got - np.clip(finlut.apply(x, p), 0, 1))) < 0.008, p
    assert np.allclose(finlut.build(finlut.empty()), lut.apply_table(finlut.build(finlut.empty()), finlut.build(finlut.empty())), atol=1e-6)


def test_lift_gain_contrast_stay_in_their_range():
    """블랙의 색은 어두운 쪽에만, 화이트 gain 은 밝은 쪽에만 걸린다. 대비는 밝기 0 · 1 · 기준점을 움직이지 않는다.
    (CDL Offset 은 화면 전체를 움직인다: 이 곡선들은 그렇지 않다)"""
    rng = np.random.default_rng(4)
    x = rng.random((40000, 3))
    y = x @ finlut.LUMA
    out = finlut.lift(x, [0.02, -0.01, 0.015])
    assert np.allclose(out[y >= finlut.LIFT_TO], x[y >= finlut.LIFT_TO], atol=1e-12)          # 미드톤 · 하이라이트는 그대로
    dark = y < 0.02
    assert np.allclose(out[dark] - x[dark], [0.02, -0.01, 0.015], atol=2e-4)                  # 블랙에는 거의 그대로 더해진다
    out = finlut.gain(x, 0.05)
    assert np.allclose(out[y <= finlut.GAIN_FROM], x[y <= finlut.GAIN_FROM], atol=1e-12)
    for k in (-0.3, 0.3):
        g = np.array([[0.0] * 3, [finlut.PIVOT] * 3, [1.0] * 3])
        assert np.allclose(finlut.contrast(g, k), g, atol=1e-12)
        c = finlut.contrast(x, k)
        assert np.allclose(c - (c @ finlut.LUMA)[:, None], x - y[:, None], atol=1e-12)      # 색(채널 사이의 차이)은 그대로
        line = np.linspace(0, 1, 2001)[:, None] * np.ones(3)
        assert np.all(np.diff(finlut.contrast(line, k)[:, 0]) > 0)                              # 뒤집히지 않는다


def test_step_search_and_grain_choice():
    # 단계가 커질수록 값이 내려가는 함수에서 목표에 닿는 단계를 몇 번 안에 찾는다
    f = lambda i: 1.0 - 0.012 * max(0, i - 20)                # noqa: E731  (20단계까지는 아무 효과가 없다)
    for target in (0.9, 0.8, 0.7):
        tried, i = {}, 3
        for _ in range(7):
            tried[i] = f(i)
            i = fin.next_index(tried, target, 53)
            if i is None:
                break
        best = fin.best_index(tried, target, target - 0.03)
        assert abs(f(best) - target) <= 0.012, (target, tried)
    assert fin.choose_grain(0.010, [0.004, 0.008], 0.0101) == 0               # 이미 거친 컷에는 그레인을 얹지 않는다
    assert fin.choose_grain(0.002, [0.004, 0.008], 0.0085) == 2               # 깨끗한 컷에는 센 그레인
