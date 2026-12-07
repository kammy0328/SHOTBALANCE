"""컷 경계 맞춤: 앞 컷의 끝과 뒤 컷의 처음이 이어지도록 푼다."""
import numpy as np

from balance.analysis.match import ShotIn, match_group
from balance.analysis.measure import ANCHOR_KEYS, PCTS

SKIN = np.array([0.30, 0.20, 0.15])


def _stats(level: float) -> dict:
    st = {f"p{p}": level + (p - 50) / 25.0 for p in PCTS}
    for k in ANCHOR_KEYS:
        st.setdefault(k, level)
    st.update(chroma_mid=[0.3, -0.3], chroma_neutral=[0.05, -0.05], sat=0.5, sat_neutral=0.2, clip=0.0,
              black=[0.002] * 3, black_spread=0.0005)
    return st


def _face(gain, who="a", q=0.8):
    return dict(rgb=list(SKIN * gain), rgb_face=None, quality=q, n=800, clip=0.0, ident=who, emb=None, size=0.1,
                box=[0.4, 0.3, 0.2, 0.3], count=1)


def _shot(n, body, head=None, tail=None, who="a", fade=None, faces=True):
    """body/head/tail: 스킨의 배율 (채널별 가능). head/tail 을 따로 주면 컷 안에서 조명이 변한 것."""
    body = np.broadcast_to(np.asarray(body, float), (3,))
    head = body if head is None else np.broadcast_to(np.asarray(head, float), (3,))
    tail = body if tail is None else np.broadcast_to(np.asarray(tail, float), (3,))
    lv = lambda g: -4.0 + float(np.log2(np.mean(g)))                     # noqa: E731
    part = lambda g: dict(frame=0, stats=_stats(lv(g)), faces=[_face(g, who)] if faces else [])      # noqa: E731
    a = dict(version=7, space="logc4_awg4", stats=_stats(lv(body)), faces=[_face(body, who)] if faces else [],
             temporal=dict(kind="steady", spread=0.0, rep=lv(body)), head=part(head), tail=part(tail),
             fade=fade or {"in": 0, "out": 0}, source=dict(codec="prores", width=3840, height=2160, pix_fmt="yuv444p12le", bits=12, fps=24.0))
    return ShotIn(f"c{n}", n, a, name=f"A001C{n:03d}")


def _gain(r):
    return (2.0 ** r["exp"]) * np.asarray(r["wb"])


def test_boundaries_join_even_when_light_changes_inside_a_cut():
    # 1번 컷은 끝으로 가면서 1스톱 밝아진다. 2번 컷은 그 밝은 조명에서 시작한다 (카메라 노출은 0.5스톱 낮다).
    shots = [_shot(1, 1.0, tail=2.0), _shot(2, 2.0 * 2 ** -0.5), _shot(3, 2.0 * 2 ** -0.5 * 2 ** 0.3)]
    res, info = match_group(shots, "c1", mode="continuity")
    assert res["c1"]["method"] == "ref" and res["c2"]["method"] == "edge_skin" and res["c2"]["exp_conf"] == "high"
    # 경계에서 이어진다: 1번 끝의 스킨 = 보정한 2번 처음의 스킨
    assert np.allclose(_gain(res["c2"]) * SKIN * 2.0 * 2 ** -0.5, SKIN * 2.0, rtol=0.02)
    assert abs(res["c2"]["exp"] - 0.5) < 0.03 and abs(res["c3"]["exp"] - 0.2) < 0.03
    # 기준 맞춤은 컷 전체의 스킨을 같게 만들므로 2번을 1번의 본문(어두운 쪽)으로 끌어내린다
    ref, _ = match_group(shots, "c1", mode="reference")
    assert ref["c2"]["exp"] < -0.3


def test_fade_and_conflict_are_not_forced():
    shots = [_shot(1, 1.0), _shot(2, 1.0, fade={"in": 12, "out": 0}), _shot(3, 1.0),
             _shot(4, 8.0), _shot(5, 8.0 * 2 ** -0.4)]          # 3 → 4 사이에 조명이 3스톱 바뀐다
    res, _ = match_group(shots, "c1", mode="continuity")
    assert "fade_in" in res["c2"]["notes"]
    assert abs(res["c3"]["exp"]) < 0.05
    # 3스톱 차이를 전부 메우지 않는다 (한 경계만 크게 어긋나면 조명 변화로 본다)
    assert abs(res["c4"]["exp"]) < 0.5 and "edge_break" in res["c4"]["notes"] and "edge_break" in res["c3"]["notes"]
    assert abs((res["c5"]["exp"] - res["c4"]["exp"]) - 0.4) < 0.05


def test_no_shared_person_uses_scene_weakly_and_keeps_colour():
    shots = [_shot(1, 1.0), _shot(2, [1.6, 1.4, 1.1], who="b"), _shot(3, 1.0, faces=False)]
    res, _ = match_group(shots, "c1", mode="continuity")
    assert res["c2"]["method"] == "edge_scene" and res["c2"]["wb"] == [1.0, 1.0, 1.0] and not res["c2"]["wb_apply"]
    assert res["c2"]["exp"] < 0 and "edge_no_person" in res["c2"]["notes"]


def test_light_on_person_is_not_erased_but_camera_wb_is_fixed():
    warm = np.array([1.25, 1.0, 0.85])
    spot = _shot(2, warm)                       # 인물에만 웜톤 조명: 배경의 중성색은 기준과 같다
    cam = _shot(3, warm)                        # 카메라 WB 가 다른 컷: 배경도 같은 만큼 움직였다
    cam.analysis["stats"]["chroma_neutral"] = [0.05 + float(np.log2(1.25)), -0.05 + float(np.log2(0.85))]
    res, _ = match_group([_shot(1, 1.0), spot, cam], "c1", mode="reference")
    lw = lambda r: np.log2(np.asarray(r["wb"]))            # noqa: E731
    # 조명: 요구는 r−0.32 b+0.23 이지만 여유(0.08)까지만 움직인다
    assert "light_on_skin" in res["c2"]["notes"] and np.max(np.abs(lw(res["c2"])[[0, 2]] - lw(res["c2"])[1])) < 0.1
    # 카메라: 그대로 다 맞춘다
    d = lw(res["c3"])
    assert "light_on_skin" not in res["c3"]["notes"] and abs((d[0] - d[1]) + np.log2(1.25)) < 0.03 and abs((d[2] - d[1]) + np.log2(0.85)) < 0.03
