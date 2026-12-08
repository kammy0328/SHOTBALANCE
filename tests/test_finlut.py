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
    for ki, ci in ((8, 0), (0, 6), (20, 30)):
        got = lut.apply_table(finlut.build(ki, ci), x)
        assert np.max(np.abs(got - np.clip(finlut.apply(x, ki, ci), 0, 1))) < 0.006
    assert np.allclose(finlut.build(0, 0), lut.apply_table(finlut.build(0, 0), finlut.build(0, 0)), atol=1e-6)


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
