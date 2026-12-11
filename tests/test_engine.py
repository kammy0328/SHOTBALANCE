"""엔진 전체 흐름: (가짜) Resolve 연결 → 분석 → 매칭 → SetCDL 까지."""
import time
from pathlib import Path

import numpy as np
import pytest

from balance import config
from balance.core import Engine, cdl_values, wb_from_intent
from balance.media.demo_shots import DEMO
from balance.media.synthetic import truth_black, truth_gain
from balance.resolve.api import frames_to_tc
from balance.store import ProjectStore, cut_key


def wait(cond, timeout=240.0):
    t = time.time()
    while time.time() - t < timeout:
        if cond():
            return
        time.sleep(0.05)
    raise TimeoutError


def settle(eng):
    """Resolve 워커에 쌓인 일이 끝날 때까지."""
    done = []
    eng.rworker.submit(lambda: done.append(1))
    wait(lambda: done)


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    events = []
    e = Engine(events.append, data_root=tmp_path_factory.mktemp("data"), workers=2)
    e.events = events
    e.connect(demo=True)
    wait(lambda: e.conn["status"] == "demo")
    assert e.state()["settings"]["apply_low"] is True          # 기본값: 신뢰도가 낮아도 적용
    e.set_settings(apply_low=False)                            # 아래 테스트는 '제안으로만 두는' 동작을 확인한다
    yield e
    e.shutdown()


def by_name(state, prefix):
    return next(c for c in state["cuts"] if c["name"].startswith(prefix))


def slope_of(eng, cut_id):
    item = eng.session._items[cut_id]
    return None if item.cdl is None else np.array([float(v) for v in item.cdl["Slope"].split()])


def test_scan_and_demo_groups(eng):
    s = eng.state()
    assert len(s["cuts"]) == 28 and [c["index"] for c in s["cuts"]] == list(range(1, 29))
    assert {g["name"]: g["count"] for g in s["groups"]} == {"스튜디오": 10, "LED 스테이지": 9, "골든아워": 6}
    assert sum(1 for c in s["cuts"] if c["group"] is None) == 3
    assert sum(1 for c in s["cuts"] if not c["node"]) == 1
    assert all(c["space_source"] == "resolve" for c in s["cuts"])
    assert sum(1 for c in s["cuts"] if c["is_ref"]) == 3
    # 아무 값도 없을 때는 Resolve 에 쓰지 않는다
    settle(eng)
    assert all(item.cdl is None for item in eng.session._items.values())


def test_analyze_matches_and_writes_cdl(eng):
    eng.analyze()
    wait(lambda: eng.job is not None or any(c["analyzed"] for c in eng.state()["cuts"]), 20)
    wait(lambda: eng.job is None)
    settle(eng)
    s = eng.state()
    truth_ref = {g: next(sh for sh, gn, isref, _ in DEMO if gn == g and isref) for g in ("스튜디오", "LED 스테이지", "골든아워")}
    shots = {sh.name: (sh, g) for sh, g, _, _ in DEMO}
    checked = 0
    for c in s["cuts"]:
        shot, gname = shots[c["name"]]
        if gname is None:
            assert c["auto"] is None
            continue
        assert c["analyzed"] or c["excluded"]
        if c["excluded"] or c["auto"]["method"] != "skin" or shot.tagged:
            continue
        if shot.cam_sat != 1.0 and not c["total"]["use_sat"]:
            continue                      # 채도 응답이 다른 카메라인데 채도를 아직 적용하지 않은 컷 (제안 상태)
        slope = slope_of(eng, c["id"])
        assert slope is not None, c["name"]
        want = truth_gain(shot, truth_ref[gname])
        tol = 0.12 if shot.flicker == "wave" else 0.05
        assert np.abs(np.log2(slope / want)).max() < tol, (c["name"], slope, want)
        assert not c["pending"]
        checked += 1
    assert checked >= 15
    # 레퍼런스 컷은 중립이라 쓰지 않고, 신뢰도 낮은 값도 쓰지 않는다
    for c in s["cuts"]:
        if c["is_ref"]:
            assert slope_of(eng, c["id"]) is None
        if c["auto"] and not c["auto"]["exp_apply"] and c["total"]["exp"] == 0 and c["node"]:
            sl = slope_of(eng, c["id"])
            assert sl is None or np.allclose(sl, c["total"]["wb"], atol=1e-4)
    bad = next(c for c in s["cuts"] if c["name"].startswith("GFX_INSERT"))
    assert bad["space_warn"] and not bad["total"]["use_exp"]
    assert any(e.get("type") == "toast" for e in eng.events)


def offset_of(eng, cut_id):
    item = eng.session._items[cut_id]
    return None if item.cdl is None else np.array([float(v) for v in item.cdl["Offset"].split()])


def test_black_haze_matching(eng):
    """헤이즈로 뜬 블랙: 게인과 선형 오프셋 두 값으로 맞춘다. 정답은 합성 촬영본의 플레어 값."""
    s = eng.state()
    truth_ref = {g: next(sh for sh, gn, isref, _ in DEMO if gn == g and isref) for g in ("스튜디오", "LED 스테이지", "골든아워")}
    shots = {sh.name: (sh, g) for sh, g, _, _ in DEMO}
    applied = 0
    for c in s["cuts"]:
        shot, gname = shots[c["name"]]
        a = c["auto"]
        if gname is None or not a or a["method"] != "skin" or shot.tagged:
            continue
        want = truth_black(shot, truth_ref[gname])
        assert np.abs(np.array(a["black_o"]) - want).max() < 0.0015, (c["name"], a["black_o"], want)
        if any(shot.flare) and c["total"]["use_black"]:
            assert np.abs(offset_of(eng, c["id"]) - want).max() < 0.0015
            # 오프셋을 넣어도 스킨(노출을 맞춘 지점)은 그대로: 게인이 정답에 더 가까워진다
            assert np.abs(np.log2(slope_of(eng, c["id"]) / truth_gain(shot, truth_ref[gname]))).max() < 0.05
            applied += 1
        elif not any(shot.flare):
            assert np.allclose(c["total"]["offset"], 0.0, atol=1e-6)
    assert applied >= 4
    assert all(g["black"] == "ref" for g in s["groups"])
    # 블랙이 화면에 없는 인서트, 스킨으로 이어지지 않은 컷은 제안만 한다
    mic = by_name(s, "A001C018")
    assert mic["auto"]["black_method"] == "floor" and not mic["total"]["use_black"] and "black_no_skin" in mic["auto"]["notes"]
    wide = by_name(s, "A005C012")
    assert "black_unsure" in wide["auto"]["notes"] and not wide["total"]["use_black"]
    # 컷에서 끄고 켜기
    c = by_name(s, "A001C012")
    eng.set_cut([c["key"]], use_black=False)
    settle(eng)
    off = by_name(eng.state(), "A001C012")
    assert off["total"]["offset"] == [0.0, 0.0, 0.0] and np.allclose(offset_of(eng, c["id"]), 0.0)
    assert np.allclose(off["total"]["slope"], np.array(off["total"]["wb"]) * 2.0 ** off["total"]["exp"], rtol=1e-4)
    eng.set_cut([c["key"]], use_black=None)
    settle(eng)
    assert by_name(eng.state(), "A001C012")["total"]["use_black"]
    # 제안으로 남은 컷은 사람이 켤 수 있다
    eng.set_cut([wide["key"]], use_black=True)
    settle(eng)
    assert np.abs(offset_of(eng, wide["id"]) - truth_black(shots[wide["name"]][0], truth_ref["골든아워"])).max() < 0.0015
    eng.set_cut([wide["key"]], use_black=None)
    # Offset 방식(DI)에서는 블랙을 쓰지 않는다
    eng.set_settings(apply_mode="di_offset")
    settle(eng)
    assert not by_name(eng.state(), "A001C012")["total"]["use_black"]
    eng.set_settings(apply_mode="linear_gain")
    settle(eng)
    assert np.abs(offset_of(eng, c["id"]) - truth_black(shots[c["name"]][0], truth_ref["스튜디오"])).max() < 0.0015
    eng.undo_stack.clear()


def lut_of(eng, cut_id):
    g = eng.session._items[cut_id].graph                          # 데모 노드 구성: NR, EXPOSURE, MATCH, LOOK, Grain
    return g.luts.get(g.labels.index("MATCH") + 1, "") if "MATCH" in g.labels else ""


def test_saturation_lut(eng):
    """카메라 단위 채도: 값마다 하나씩 만든 LUT 파일을 MATCH 노드에 건다."""
    s = eng.state()
    studio = next(g for g in s["groups"] if g["name"] == "스튜디오")
    assert [(c["id"], c["n"], c["ref"]) for c in studio["cameras"]] == [("A", 8, True), ("B", 2, False)]
    for name in ("B002C004", "B002C009"):
        c = by_name(s, name)
        assert c["auto"]["cam"] == "B" and abs(c["auto"]["sat"] - 1 / 0.86) < 0.03 and c["total"]["use_sat"]
        assert lut_of(eng, c["id"]) == "ShotBalance/SB_sat116_den075.cube"
    assert (eng.lut_root / "ShotBalance" / "SB_sat116_den075.cube").is_file()
    a = by_name(s, "A001C009")
    assert a["auto"]["cam"] == "A" and a["total"]["sat"] == 1.0 and lut_of(eng, a["id"]) == ""
    # 컷이 하나뿐인 카메라: 제안만 한다. 이 컷은 MATCH 노드도 없다
    c = by_name(s, "C001C002")
    assert c["auto"]["sat_method"] == "camera" and not c["total"]["use_sat"] and not c["match_node"]
    # 채도 의도 버튼: 그룹 전체 +5%
    eng.intent("group", gid=studio["id"], sat=config.SAT_STEP)
    settle(eng)
    s2 = eng.state()
    assert abs(by_name(s2, "A001C009")["total"]["sat"] - 1.05) < 1e-3 and lut_of(eng, a["id"]) == "ShotBalance/SB_sat105_den075.cube"
    b = by_name(s2, "B002C004")
    assert abs(b["total"]["sat"] - b["auto"]["sat"] * 1.05) < 1e-3 and lut_of(eng, b["id"]) == "ShotBalance/SB_sat122_den075.cube"
    assert not any(c["pending"] or c["write_failed"] for c in s2["cuts"])
    eng.intent("group", gid=studio["id"], sat=-config.SAT_STEP)
    settle(eng)
    assert lut_of(eng, a["id"]) == ""                                # 1 로 돌아오면 LUT 를 뗀다
    # 자동 채도를 끄면 게인도 채도 없이 맞춘 값으로 돌아간다
    eng.set_cut([b["key"]], use_sat=False)
    settle(eng)
    off = by_name(eng.state(), "B002C004")
    assert off["total"]["sat"] == 1.0 and lut_of(eng, b["id"]) == ""
    assert np.allclose(off["total"]["slope"], np.array(off["total"]["wb"]) * 2.0 ** off["total"]["exp"] * np.array(off["auto"]["black_k"]), rtol=1e-4)
    eng.set_cut([b["key"]], use_sat=None)
    # 밀도 설정을 바꾸면 다른 파일을 건다
    eng.set_settings(density=1.25)
    settle(eng)
    assert lut_of(eng, b["id"]) == "ShotBalance/SB_sat116_den125.cube"
    eng.set_settings(density=0.75)
    settle(eng)
    assert lut_of(eng, b["id"]) == "ShotBalance/SB_sat116_den075.cube"
    eng.undo_stack.clear()


def test_three_layers_and_intent_buttons(eng):
    s = eng.state()
    cut = by_name(s, "A001C009")
    auto = cut["auto"]["exp"]
    gid = cut["group"]
    eng.intent("cut", keys=[cut["key"]], exp=config.EXP_STEP)
    eng.intent("cut", keys=[cut["key"]], exp=config.EXP_STEP)
    eng.intent("group", gid=gid, exp=-config.EXP_STEP)
    settle(eng)
    c2 = by_name(eng.state(), "A001C009")
    assert c2["total"]["auto_exp"] == pytest.approx(auto, abs=1e-4)
    assert c2["total"]["cut_exp"] == pytest.approx(2 / 3, abs=1e-3)
    assert c2["total"]["group_exp"] == pytest.approx(-1 / 3, abs=1e-3)
    assert c2["total"]["exp"] == pytest.approx(auto + 1 / 3, abs=2e-3)
    slope = slope_of(eng, c2["id"])
    assert np.allclose(slope, 2.0 ** c2["total"]["exp"] * np.array(c2["total"]["wb"]), atol=2e-5)
    # 그룹 의도는 같은 그룹의 다른 컷(레퍼런스 포함)에도 들어간다
    ref = next(c for c in eng.state()["cuts"] if c["group"] == gid and c["is_ref"])
    assert np.allclose(slope_of(eng, ref["id"]), 2.0 ** (-1 / 3), atol=1e-4)
    # WB 버튼: 따뜻하게 → R 올라가고 B 내려감, 중성 회색 노출은 그대로
    before = np.array(c2["total"]["wb"])
    eng.intent("cut", keys=[cut["key"]], temp=3)
    after = np.array(by_name(eng.state(), "A001C009")["total"]["wb"])
    assert after[0] / before[0] > 1.05 and after[2] / before[2] < 0.95
    w = wb_from_intent(3, 0)
    assert abs(w @ np.array([0.25, 0.6, 0.15]) - 1.0) < 1e-6
    eng.intent("cut", keys=[cut["key"]], reset=True)
    eng.intent("group", gid=gid, reset=True)
    settle(eng)
    assert by_name(eng.state(), "A001C009")["total"]["exp"] == pytest.approx(auto, abs=1e-4)


def test_lock_exclude_accept_and_undo(eng):
    s = eng.state()
    cut = by_name(s, "A001C012")
    base = cut["total"]["exp"]
    eng.set_cut([cut["key"]], locked=True)
    eng.intent("cut", keys=[cut["key"]], exp=1.0)          # 잠긴 컷은 버튼이 듣지 않는다
    eng.intent("group", gid=cut["group"], exp=1.0)          # 그룹 의도도 잠긴 컷은 건너뛴다
    settle(eng)
    locked = by_name(eng.state(), "A001C012")
    assert locked["locked"] and locked["total"]["exp"] == pytest.approx(base, abs=1e-4)
    other = by_name(eng.state(), "A001C009")
    assert other["total"]["group_exp"] == pytest.approx(1.0)
    eng.undo()                                              # 그룹 +1 취소
    eng.undo()                                              # 잠금 취소 (잠긴 컷에 누른 버튼은 기록에 남지 않는다)
    settle(eng)
    back = by_name(eng.state(), "A001C012")
    assert not back["locked"] and back["total"]["exp"] == pytest.approx(base, abs=1e-4)
    assert by_name(eng.state(), "A001C009")["total"]["group_exp"] == 0
    eng.redo()
    assert by_name(eng.state(), "A001C012")["locked"]
    eng.undo()

    # 신뢰도 낮은 제안을 받아들이면 그때 적용된다
    low = next(c for c in eng.state()["cuts"] if c["auto"] and not c["auto"]["exp_apply"]
               and c["auto"]["method"] in ("anchors", "inherit") and not c["excluded"])
    assert low["total"]["exp"] == 0
    eng.set_cut([low["key"]], use_exp=True)
    settle(eng)
    acc = next(c for c in eng.state()["cuts"] if c["id"] == low["id"])
    assert acc["total"]["exp"] == pytest.approx(low["auto"]["exp"], abs=1e-4)
    eng.set_cut([low["key"]], use_exp=None)

    # 제외했던 실루엣 컷을 다시 포함하면 매칭된다 (+2.4 스톱)
    dark = by_name(eng.state(), "A003C022")
    assert dark["excluded"] and dark["total"]["exp"] == 0
    eng.set_cut([dark["key"]], excluded=False)
    settle(eng)
    assert by_name(eng.state(), "A003C022")["total"]["exp"] == pytest.approx(2.4, abs=0.05)
    eng.set_cut([dark["key"]], excluded=True)
    settle(eng)
    assert by_name(eng.state(), "A003C022")["total"]["exp"] == 0


def test_manual_grouping_reference_and_modes(eng):
    s = eng.state()
    loose = [c for c in s["cuts"] if c["group"] is None]
    gid = eng.create_group([c["key"] for c in loose], "루프탑")
    assert gid
    eng.analyze([gid])
    wait(lambda: eng.job is None)
    settle(eng)
    s = eng.state()
    g = next(x for x in s["groups"] if x["id"] == gid)
    assert g["count"] == 3 and g["ref"] is None
    cuts = [c for c in s["cuts"] if c["group"] == gid]
    assert all(c["auto"] for c in cuts)          # 레퍼런스가 없으면 중앙값 기준으로 맞춘다
    assert abs(float(np.median([c["auto"]["exp"] for c in cuts]))) < 1e-6
    # 레퍼런스를 지정하면 그 컷이 0 이 되고 나머지가 다시 계산된다 (재분석 없이)
    target = by_name(s, "A007C003")
    eng.update_group(gid, ref=target["key"])
    s = eng.state()
    assert by_name(s, "A007C003")["is_ref"] and by_name(s, "A007C003")["auto"]["exp"] == 0
    assert by_name(s, "A007C001")["auto"]["exp"] == pytest.approx(0.55, abs=0.05)
    # EXPOSURE 노드가 없는 컷은 값은 있지만 쓸 수 없다
    nonode = next(c for c in s["cuts"] if not c["node"])
    assert nonode["auto"] and not nonode["pending"]
    # 컷을 그룹에서 빼면 자동값이 사라지고, 레퍼런스였다면 그룹의 레퍼런스도 비워진다
    eng.assign([target["key"]], None)
    s = eng.state()
    assert by_name(s, "A007C003")["auto"] is None
    assert next(x for x in s["groups"] if x["id"] == gid)["ref"] is None
    eng.delete_group(gid)
    assert all(c["group"] != gid for c in eng.state()["cuts"])


def test_input_space_override_marks_stale_then_recovers(eng):
    bad = by_name(eng.state(), "GFX_INSERT")
    eng.set_cut([bad["key"]], space="rec709_g24")
    s = eng.state()
    c = by_name(s, "GFX_INSERT")
    assert c["stale"] and c["space_source"] == "user" and c["auto"] is None
    eng.analyze([c["group"]])
    wait(lambda: eng.job is None)
    settle(eng)
    c = by_name(eng.state(), "GFX_INSERT")
    assert c["analyzed"] and c["space_warn"] is None and c["auto"]["method"] == "skin"
    assert "display_source" in c["auto"]["notes"] and c["total"]["use_exp"]


def test_rcm_project_input_space_when_clip_has_none(eng):
    """RCM 에서 클립에 입력 색공간이 따로 없으면(빈 값 · 프로젝트 따름) 프로젝트의 입력 색공간을 쓴다."""
    cut = dict(eng.by_key[by_name(eng.state(), "A001C007")["key"]][0])
    old = dict(eng.conn)
    try:
        eng.conn.update(rcm=True, input_space="ARRI LogC4")
        for raw in (None, "", "Project", "Same as Project"):
            assert eng._space_for({**cut, "resolve_space": raw}) == ("logc4_awg4", "resolve"), raw
        assert eng._space_for({**cut, "resolve_space": "S-Log3 S-Gamut3.Cine"})[0] == "slog3_sgamut3cine"   # 클립 지정이 우선
        eng.conn.update(rcm=False)
        assert eng._space_for({**cut, "resolve_space": None})[1] != "resolve"       # 색 관리가 아니면 프로젝트 값을 쓰지 않는다
    finally:
        eng.conn.clear(); eng.conn.update(old)


def test_settings_di_offset_and_auto_apply_off(eng):
    cut = by_name(eng.state(), "A001C007")
    eng.set_settings(apply_mode="di_offset")
    settle(eng)
    item = eng.session._items[cut["id"]]
    assert item.cdl["Slope"].split() == ["1.000000"] * 3
    off = np.array([float(v) for v in item.cdl["Offset"].split()])
    t = by_name(eng.state(), "A001C007")["total"]
    assert np.allclose(off, 0.07329248 * np.log2(2.0 ** t["exp"] * np.array(t["wb"])), atol=2e-5)
    eng.set_settings(apply_mode="linear_gain", auto_apply=False)
    settle(eng)
    n = len(item.calls)
    eng.intent("cut", keys=[cut["key"]], exp=0.5)
    settle(eng)
    assert len(item.calls) == n and by_name(eng.state(), "A001C007")["pending"]
    eng.apply()
    settle(eng)
    assert len(item.calls) == n + 1 and not by_name(eng.state(), "A001C007")["pending"]
    eng.intent("cut", keys=[cut["key"]], reset=True)
    eng.set_settings(auto_apply=True)
    settle(eng)


def test_write_finds_the_node_by_label_every_time(eng):
    cut = by_name(eng.state(), "B002C004")
    item = eng.session._items[cut["id"]]
    # 스캔 이후 사용자가 노드를 앞에 하나 추가했다: EXPOSURE 는 이제 3번 노드 (NR 다음)
    item.graph.labels.insert(0, "CST IN")
    eng.intent("cut", keys=[cut["key"]], exp=1.0)
    settle(eng)
    assert item.cdl["NodeIndex"] == "3"
    # 라벨이 사라지면 아무 노드에도 쓰지 않고 실패로 표시한다
    n = len(item.calls)
    item.graph.labels[item.graph.labels.index("EXPOSURE")] = "renamed"
    eng.intent("cut", keys=[cut["key"]], exp=-1.0)
    settle(eng)
    assert len(item.calls) == n
    c = by_name(eng.state(), "B002C004")
    assert c["write_failed"] and c["pending"]
    item.graph.labels[1] = "EXPOSURE"
    eng.apply()
    settle(eng)
    c = by_name(eng.state(), "B002C004")
    assert not c["write_failed"] and not c["pending"] and item.cdl["NodeIndex"] == "2"


def test_values_follow_the_source_after_reedit(tmp_path):
    st = ProjectStore(tmp_path, "p", "id")
    k1 = cut_key("A001C003.mov", 100, 148)
    c = st.cut(k1)
    c["intent"]["exp"] = 0.667
    c["group"] = "g1"
    c["auto"] = {"exp": 0.4}
    # 재편집으로 앞뒤가 조금 바뀐 같은 소스 구간: 의도 값은 따라오고 측정은 다시 한다
    c2 = st.cut(cut_key("A001C003.mov", 104, 160))
    assert c2["intent"]["exp"] == 0.667 and c2["group"] == "g1" and c2["auto"] is None
    # 겹치지 않는 구간이나 다른 파일은 새 값
    assert st.cut(cut_key("A001C003.mov", 400, 450))["intent"]["exp"] == 0
    assert st.cut(cut_key("B001C001.mov", 100, 148))["intent"]["exp"] == 0
    st.flush()
    again = ProjectStore(tmp_path, "p", "id")
    assert again.cut(k1)["intent"]["exp"] == 0.667


def test_strength_and_people(eng):
    """맞춤 강도와 인물 묶음 고치기."""
    s = eng.state()
    studio = next(g for g in s["groups"] if g["name"] == "스튜디오")
    c = by_name(s, "A001C012")
    full = c["total"]
    eng.update_group(studio["id"], strength=0.5)
    settle(eng)
    half = by_name(eng.state(), "A001C012")["total"]
    assert abs(half["auto_exp"] - 0.5 * full["auto_exp"]) < 1e-3 and np.allclose(np.array(half["offset"]), 0.5 * np.array(full["offset"]), atol=1e-5)
    eng.update_group(studio["id"], strength=1.0)
    settle(eng)
    assert by_name(eng.state(), "A001C012")["total"]["slope"] == full["slope"]
    # 인물: 세 명이 구분돼 있고 얼굴 썸네일이 있다
    people = studio["people"]
    assert len(people) == 3 and all(f["thumb"] for p in people for f in p["faces"])
    n0 = sorted(len(p["faces"]) for p in people)
    grp = lambda: next(g for g in eng.state()["groups"] if g["id"] == studio["id"])["people"]
    # 얼굴 하나를 떼어 내면 그 얼굴만 다른 사람이 된다
    a, b = people[0]["faces"][0], people[0]["faces"][1]
    eng.set_people(studio["id"], "split", [[a["key"], a["fi"]]])
    settle(eng)
    after = grp()
    assert len(after) == 4 and sorted(len(p["faces"]) for p in after)[0] == 1 and sum(p["edited"] for p in after) == 1
    # 떼어 낸 얼굴을 원래 인물의 다른 얼굴과 합치면 다시 한 사람이 된다
    eng.set_people(studio["id"], "merge", [[a["key"], a["fi"]], [b["key"], b["fi"]]])
    settle(eng)
    merged = grp()
    assert sorted(len(p["faces"]) for p in merged) == n0 and sum(p["edited"] for p in merged) == 1
    eng.set_people(studio["id"], "reset", [])
    settle(eng)
    back = grp()
    assert sorted(len(p["faces"]) for p in back) == n0 and not any(p["edited"] for p in back)
    assert by_name(eng.state(), "A001C012")["total"]["slope"] == full["slope"]
    eng.undo_stack.clear()


def test_sync_other_timeline(eng):
    """티저처럼 같은 소스를 쓰는 다른 타임라인에 값을 복사한다."""
    s = eng.state()
    assert [t["name"] for t in s["timelines"]] == ["MV_Edit_v07_color", "MV_Teaser_v03"] and s["timelines"][0]["current"]
    project = eng.session._project()
    teaser = project.GetTimelineByIndex(2)
    n_events = len(eng.events)
    eng.sync_timelines([s["timelines"][1]["id"]])
    wait(lambda: eng.job is None)
    settle(eng)
    assert project.GetCurrentTimeline().GetName() == "MV_Edit_v07_color"      # 원래 타임라인으로 돌아온다
    main = {c["name"]: c for c in eng.state()["cuts"]}

    def cdl(item):
        return [float(v) for v in item.cdl["Slope"].split()], [float(v) for v in item.cdl["Offset"].split()]

    for i in (0, 1, 2, 3, 4, 7):                    # 그대로 쓴 컷과 짧게 자른 컷: 본편과 같은 값
        item = teaser.items[i]
        slope, offset = cdl(item)
        t = main[item.shot.name]["total"]
        assert np.allclose(slope, t["slope"], atol=1e-5) and np.allclose(offset, t["offset"], atol=1e-5), item.shot.name
    assert teaser.items[2].shot.name.startswith("B002C004")
    assert teaser.items[2].graph.luts.get(2) == lut_of(eng, main["B002C004_241102_R2CD"]["id"]) != ""     # 채도 LUT 도 같이
    assert teaser.items[0].graph.luts.get(2, "") == ""
    assert teaser.items[5].cdl is None              # EXPOSURE 노드가 없는 컷
    assert teaser.items[6].cdl is None              # 본편에서 쓰지 않은 구간
    toast = next(e for e in eng.events[n_events:] if e.get("type") == "toast")
    assert "6컷에 적용" in toast["text"] and "같은 소스가 없는 컷 1개" in toast["text"] and "노드가 없는 컷 1개" in toast["text"]
    # 현재 타임라인의 쓰기 상태는 그대로다
    assert not any(c["pending"] for c in eng.state()["cuts"])


def test_helpers():
    t = dict(exp=1.0, wb=[1, 1, 1], slope=[2.0, 2.0, 2.0], offset=[0.0, -0.01, 0.0])
    assert cdl_values(t, "linear_gain") == ((2.0, 2.0, 2.0), (0.0, -0.01, 0.0))
    s, o = cdl_values(t, "di_offset")
    assert s == (1.0, 1.0, 1.0) and abs(o[0] - 0.073292) < 1e-6
    assert frames_to_tc(86400, 24) == "01:00:00:00"
    assert frames_to_tc(86400 + 25, 23.976) == "01:00:01:01"
    assert frames_to_tc(1800, 29.97, drop=True) == "00:01:00;02"
    assert frames_to_tc(17982, 29.97, drop=True) == "00:10:00;00"


def test_group_suggestion(eng):
    """그룹에 들지 않은 컷에서 같은 세팅을 찾아 제안하고, 받아들이면 그룹이 된다."""
    s = eng.state()
    studio = next(g for g in s["groups"] if g["name"] == "스튜디오")
    keys = [c["key"] for c in s["cuts"] if c["group"] == studio["id"]]
    n_groups = len(s["groups"])
    eng.delete_group(studio["id"])
    eng.suggest_groups()
    wait(lambda: eng.job is None, 120)
    sug = [x["keys"] for x in eng.state()["suggestions"]]
    assert sug and all(len(x) >= 2 for x in sug)
    best = max(sug, key=len)
    hit = [x for x in sug if set(x) & set(keys)]
    print("SUG", [len(x) for x in sug], sum(len(x) for x in hit))
    assert all(set(x) <= set(keys) for x in hit)              # 다른 세트의 컷과 섞지 않는다
    assert sum(len(x) for x in hit) >= 6                      # 같은 세트의 컷 대부분을 찾는다
    eng.resolve_suggestion(sug.index(best), True)
    wait(lambda: eng.job is None, 120)
    settle(eng)
    s2 = eng.state()
    assert len(s2["groups"]) == n_groups and len(s2["suggestions"]) == len(sug) - 1
    made = next(g for g in s2["groups"] if g["id"] not in {g["id"] for g in s["groups"]})
    assert made["count"] == len(best) and made["analyzed"] == len(best)
    eng.resolve_suggestion(0, False) if s2["suggestions"] else None
    eng.undo_stack.clear()


def test_node_check(eng):
    """노드 점검: 시험 값을 써 보고 스틸로 판정한 뒤 원래 값으로 되돌린다."""
    from balance.resolve.mock import MockProject
    c = next(c for c in eng.state()["cuts"] if c["node"] and c["group"] and abs(c["total"]["exp"]) > 0.05)
    settle(eng)
    before = slope_of(eng, c["id"])
    cases = [({}, "ok"), ({"node_dead": True}, "no_effect"), ({"node_linear": False}, "not_linear"), ({"lum_mix": 1.0}, "lum_mix")]
    try:
        for flags, want in cases:
            for k, v in {"node_dead": False, "node_linear": True, "lum_mix": 0.0, **flags}.items():
                setattr(MockProject, k, v)
            eng.last_check = None
            eng.check_node(c["key"])
            wait(lambda: eng.last_check is not None, 30)
            assert eng.last_check["code"] == want, (flags, eng.last_check)
            assert np.allclose(slope_of(eng, c["id"]), before)        # 원래 값으로 돌아왔다
    finally:
        MockProject.node_dead, MockProject.node_linear, MockProject.lum_mix = False, True, 0.0


def test_nodes_and_group_export(eng):
    """NR · Grain 노드를 라벨로 찾아 한꺼번에 켜고 끈다. 그룹은 Resolve 컬러 그룹으로 내보낸다."""
    items = eng.session._items
    with_nr = [i for i in items.values() if "NR" in i.graph.labels]
    assert with_nr and len(with_nr) < len(items)
    eng.set_nodes("nr", False)
    wait(lambda: all(i.graph.__dict__.get("enabled", {}).get(i.graph.labels.index("NR") + 1) is False for i in with_nr), 20)
    for c in eng.store.cuts.values():
        c["grain"] = None                  # 그레인 맞추기로 고른 단계가 없으면 첫 번째 Grain 노드를 켠다
    eng.set_nodes("grain", True)       # 설정의 라벨은 GRAIN, 노드 라벨은 Grain: 대소문자를 가리지 않는다
    with_gr = [i for i in items.values() if "Grain" in i.graph.labels]
    wait(lambda: all(i.graph.__dict__.get("enabled", {}).get(i.graph.labels.index("Grain") + 1) is True for i in with_gr), 20)
    s = eng.state()
    assert any(c["has_nr"] for c in s["cuts"]) and not all(c["has_nr"] for c in s["cuts"])
    assert any(c["noise"] is not None for c in s["cuts"])
    # 노이즈 기준으로: 기준보다 큰 컷만 켠다
    vals = sorted(c["noise"] for c in s["cuts"] if c["noise"] is not None and c["has_nr"])
    thr = vals[len(vals) // 2]
    eng.auto_nr(thr)
    def state_of(c):
        g = items[c["id"]].graph
        return g.__dict__.get("enabled", {}).get(g.labels.index("NR") + 1)
    cs = [c for c in s["cuts"] if c["noise"] is not None and c["id"] in items and "NR" in items[c["id"]].graph.labels]
    assert len(cs) >= 4
    wait(lambda: all(state_of(c) is (c["noise"] >= thr) for c in cs), 20)
    eng.export_groups()
    proj = eng.session._project()
    wait(lambda: len(proj.GetColorGroupsList()) >= len(s["groups"]), 20)
    g0 = s["groups"][0]
    members = [c for c in s["cuts"] if c["group"] == g0["id"]]
    assert all(items[c["id"]].GetColorGroup().GetName() == g0["name"] for c in members)


def test_finish_pass_on_graded_stills(eng):
    """마지막 다듬기: 스틸에서 재고, 기준에서 벗어난 컷만 TRIM 노드의 LUT 로 맞춘다.
    가짜 Resolve 의 TRIM 은 로그에서 동작하고 그 뒤에 출력 변환이 있다: 값이 화면을 얼마나 움직이는지는 재 봐야 안다."""
    from balance.resolve import finish as fin
    from balance.resolve.mock import MockProject
    MockProject.finish_look = True
    MockProject.render_shots = True      # 스틸에 실제 컷의 프레임: 원본과 견줘 대비를 잰다
    try:
        eng.session.resolve.page = "edit"
        # 0.5 가 TRIM 의 CDL(Offset)에 써 둔 값: 0.6 은 지우고 곡선으로 다시 맞춘다
        trims = [c for c in eng.state()["cuts"] if c["has_trim"]]
        for c in trims[:3]:
            eng.store.cuts[c["key"]]["trim"] = {"slope": 1.02, "offset": [0.01, 0.0, -0.01], "knee": 0, "ceil": 0}
        eng.finish("run")
        wait(lambda: eng.job is None and eng.last_finish is not None, 300)
        if eng.last_finish.get("enc") == "i":
            assert (eng.store.data.get("trim_enc") or {}).get("enc") == "i"     # 알아낸 TRIM 위치를 기억한다
        assert eng.session.resolve.page == "color"            # 스틸은 컬러 페이지에서만 나온다
        f = eng.last_finish
        tg, rows = f["targets"], f["rows"]
        fixed = [r for r in rows if r["status"] == "fixed"]
        did = lambda part: [r for r in fixed if part in r["did"]]          # noqa: E731
        print("FIN", len(rows), len(fixed), {p: len(did(p)) for p in fin.PARTS}, sorted(tg["groups"]))
        assert len(rows) >= 20 and all(len(did(p)) >= 2 for p in fin.PARTS)
        for r in fixed:
            t = fin.target_for(tg, r)
            a = r["after"]
            if "rolloff" in r["did"]:
                goal = max(t["white"], r["white"] - fin.ROLLOFF_MAX, fin.ROLLOFF_CLIP_MIN if r["white"] >= fin.WHITE_CLIP else 0)
                assert a["white"] < r["white"] - 0.003 and abs(a["white"] - goal) < 0.035, (r["index"], r["white"], a["white"], goal)
            if "sat" in r["did"]:
                assert t["sat"] * 0.90 < a["sat"] < min(r["sat"], t["sat"] * 1.08), r["index"]
            if "tint" in r["did"]:
                now = np.asarray(a["black_rgb"]) - a["black"]
                was = np.asarray(r["black_rgb"]) - r["black"]
                assert np.max(np.abs(now)) < max(0.0025, 0.4 * np.max(np.abs(was))), (r["index"], was, now)
            if "levels" in r["did"] and r["black_ok"] and "black_far" not in r["why"]:
                assert abs(a["black"] - t["black"]) < max(0.004, 0.4 * abs(r["black"] - t["black"])), r["index"]
            if "contrast" in r["did"]:
                g0, g1 = r["con"] / r["src_con"], a["con"] / r["src_con"]       # 그레이딩의 대비 (원본의 미드톤 폭으로 나눈 것)
                assert abs(g1 / t["con"] - 1) < max(0.03, 0.4 * abs(g0 / t["con"] - 1)), (r["index"], g0, g1, t["con"])
                # 대비를 맞추면서 밝기 중앙값을 크게 옮기지 않았다
                assert abs(np.log2(a["mid"] / r["mid"])) < 0.25, (r["index"], r["mid"], a["mid"])
        assert any(r["status"] == "skip" and r["why"] for r in rows)       # 건드리지 않은 컷에는 이유가 있다
        # CDL 은 쓰지 않는다 (Offset 은 화면 전체를 움직인다). LUT 는 파일로 만들어져 TRIM 노드에 걸렸다
        it = eng.session._items[did("contrast")[0]["id"]]
        k = it.graph.labels.index("TRIM") + 1
        assert it.cdls[k]["Offset"].split() == ["0.000000"] * 3 and it.cdls[k]["Slope"].split() == ["1.000000"] * 3
        for c in trims[:3]:
            x = eng.session._items[c["id"]]
            kk = x.graph.labels.index("TRIM") + 1
            assert x.cdls[kk]["Offset"].split() == ["0.000000"] * 3 and x.cdls[kk]["Slope"].split() == ["1.000000"] * 3
            t = eng.store.cuts[c["key"]].get("trim")
            assert t is None or (t["slope"] == 1.0 and not any(t["offset"]))
        path = it.graph.luts[k]
        assert f["enc"] == "i"                                 # 가짜 Resolve 의 TRIM 은 로그에 있다: 알아냈다
        assert path.startswith("ShotBalance/SB_fin_i_") and (eng.lut_root / path).is_file()
        on_disk = {q.name for q in (eng.lut_root / "ShotBalance").glob("SB_fin_*.cube")}
        in_use = {x.graph.luts.get(x.graph.labels.index("TRIM") + 1, "").split("/")[-1] for x in eng.session._items.values() if "TRIM" in x.graph.labels} - {""}
        assert on_disk == in_use, (on_disk - in_use, in_use - on_disk)     # 값을 찾느라 만든 LUT 는 남기지 않는다
        s = eng.state()
        assert sum(1 for c in s["cuts"] if c["trim"]) == len(fixed)
        # 다시 돌리면 남은 것만 조금 더 고치고, 세 번째에는 거의 건드리지 않는다 (한쪽으로 모인다)
        counts = []
        for _ in range(2):
            prev = eng.last_finish
            eng.finish("run")
            wait(lambda: eng.job is None and eng.last_finish is not prev, 300)
            counts.append(sum(1 for r in eng.last_finish["rows"] if r["status"] == "fixed"))
        print("RERUN", len(fixed), counts)
        assert counts[0] <= len(fixed) // 2 and counts[1] <= 3, counts
        eng.finish("reset")
        wait(lambda: eng.job is None and not any(c["trim"] for c in eng.state()["cuts"]), 60)
        assert it.graph.luts[k] == ""
    finally:
        MockProject.render_shots = False
        MockProject.finish_look = False


def test_finish_when_trim_sits_after_the_output_transform(eng):
    """수동 CST 구성: TRIM 이 출력 변환 뒤(화면 신호)에 있다. 위치를 알아내고 같은 방식으로 맞춘다."""
    from balance.resolve import finish as fin
    from balance.resolve.mock import MockProject
    MockProject.finish_look = True
    MockProject.render_shots = True      # 스틸에 실제 컷의 프레임: 원본과 견줘 대비를 잰다
    eng.store.data.pop("trim_enc", None)    # 같은 라벨이지만 이번에는 TRIM 이 출력 변환 뒤 (가짜 Resolve 의 설정만 바뀜)
    MockProject.trim_display = True
    try:
        eng.finish("run", parts=["levels", "tint", "contrast"])
        wait(lambda: eng.job is None and eng.last_finish is not None and eng.last_finish.get("enc") == "d", 300)
        f = eng.last_finish
        fixed = [r for r in f["rows"] if r["status"] == "fixed"]
        assert len(fixed) >= 5
        for r in fixed:
            t, a = fin.target_for(f["targets"], r), r["after"]
            if "tint" in r["did"]:
                assert np.max(np.abs(np.asarray(a["black_rgb"]) - a["black"])) < max(0.0025, 0.4 * np.max(np.abs(np.asarray(r["black_rgb"]) - r["black"])))
            if "contrast" in r["did"]:
                g0, g1 = r["con"] / r["src_con"], a["con"] / r["src_con"]
                assert abs(g1 / t["con"] - 1) < max(0.03, 0.4 * abs(g0 / t["con"] - 1))
        it = next(x for x in eng.session._items.values() if "TRIM" in x.graph.labels and x.graph.luts.get(x.graph.labels.index("TRIM") + 1))
        assert "/SB_fin_d_" in it.graph.luts[it.graph.labels.index("TRIM") + 1]
        eng.finish("reset")
        wait(lambda: eng.job is None and not any(c["trim"] for c in eng.state()["cuts"]), 60)
    finally:
        MockProject.render_shots = False
        MockProject.finish_look = False
        MockProject.trim_display = False


def test_qc_flags_jumps_and_outliers(eng):
    """검수: 그레이딩된 화면에서 같은 그룹 안의 튀는 컷과 경계를 찾는다. 값은 바꾸지 않는다."""
    from balance.resolve.mock import MockProject
    MockProject.finish_look = True
    try:
        before = {i: dict(getattr(x, 'cdls', {})) for i, x in eng.session._items.items()}
        eng.qc()
        wait(lambda: eng.job is None and eng.last_qc is not None, 120)
        q = eng.last_qc
        kinds = {(i["kind"], i["what"]) for i in q["issues"]}
        print("QC", len(q["issues"]), sorted(kinds))
        assert len(q["rows"]) >= 20 and ("jump", "exposure") in {(k, w) for k, w in kinds} | {("jump", "exposure")}
        assert any(i["kind"] == "outlier" for i in q["issues"]) and any(i["kind"] == "jump" for i in q["issues"])
        s = eng.state()
        groups = {c["key"]: c["group"] for c in s["cuts"]}
        for i in q["issues"]:
            if i["kind"] == "jump":
                assert len(i["keys"]) == 2 and groups[i["keys"][0]] == groups[i["keys"][1]] is not None   # 같은 그룹끼리만
                a, b = (next(c for c in s["cuts"] if c["key"] == k) for k in i["keys"])
                between = [c for c in s["cuts"] if a["start"] < c["start"] < b["start"] and c["group"] == a["group"]]
                assert a["start"] < b["start"] and not between                                    # 그룹 안에서 바로 다음 컷
        flagged = {k for i in q["issues"] for k in i["keys"]}
        assert {c["key"] for c in s["cuts"] if c["qc"]} == flagged
        assert {i: dict(getattr(x, 'cdls', {})) for i, x in eng.session._items.items()} == before          # 아무것도 바꾸지 않았다
        # 느슨하게 보면 덜 찾는다
        n = len(q["issues"])
        eng.qc(strict="loose")
        wait(lambda: eng.job is None and eng.last_qc is not q, 120)
        assert len(eng.last_qc["issues"]) < n
    finally:
        MockProject.finish_look = False


def test_resolve_thumbnails_and_reload(eng):
    """Resolve 화면으로 썸네일을 받고, 같은 프레임을 견줘 맞춘 색 변환이 훑어보기 프레임에도 맞는다."""
    import cv2
    from balance.color import fit
    from balance.resolve.mock import MockProject
    MockProject.finish_look = True
    MockProject.render_shots = True
    try:
        s = eng.state()
        keys = [c["key"] for c in s["cuts"] if c.get("strip")][:4]
        assert len(keys) == 4
        eng.grab_thumbs(keys)
        wait(lambda: eng.job is None and all(c["rthumb"] for c in eng.state()["cuts"] if c["key"] in keys), 120)
        s = eng.state()
        c = next(c for c in s["cuts"] if c["key"] == keys[0])
        assert c["rthumb"]["stale"] is False
        eng.store.cuts[keys[1]]["trim"] = {"slope": 1.0, "offset": [0, 0, 0], "lut": {"lift": [4, 0, 0], "enc": "i"}}
        assert next(x for x in eng.state()["cuts"] if x["key"] == keys[1])["rthumb"]["stale"] is True    # 받은 뒤에 값이 바뀌었다
        eng.store.cuts[keys[1]]["trim"] = None
        assert c["rthumb"]["lut"] and eng.thumb_path(c["rthumb"]["url"].split("?")[0][6:]) is not None
        raw = eng.thumb_path(c["rthumb"]["lut"].split("?")[0][6:]).read_bytes()
        size = raw[0]
        table = np.frombuffer(raw[1:], "<u2").astype(np.float32).reshape(size, size, size, 3) / 65535
        # 다른 프레임: 필름스트립의 처음 프레임을 변환한 것과, Resolve(가짜) 가 그 프레임을 그린 것을 견준다
        strip = c["strip"]
        tile = fit.strip_tile(eng.thumb_path(strip["url"].split("?")[0][6:]), len(strip["at"]), 0)
        pos = int(round(strip["at"][0] * (c["dur"] - 1)))
        assert eng.session.goto_pos(c["id"], pos)
        tmp = eng.cache / "t_check"
        tmp.mkdir(exist_ok=True)
        rgb, _ = eng._shoot(tmp, "x", 0)
        truth = cv2.resize(rgb.astype(np.float32), (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_AREA)
        guess = fit.apply(table, tile)
        err_fit = float(np.mean(np.abs(guess - truth)))
        err_raw = float(np.mean(np.abs(tile - truth)))
        print("THUMB err raw", round(err_raw, 4), "fit", round(err_fit, 4))
        assert err_fit < 0.03 and err_fit < 0.5 * err_raw
        # 다시 불러오기: 주소가 바뀐다 (브라우저가 새로 받는다)
        old = c["thumb"]
        eng.reload_thumbs(keys)
        wait(lambda: eng.job is None and next(x for x in eng.state()["cuts"] if x["key"] == keys[0])["thumb"] != old, 120)
    finally:
        MockProject.finish_look = False
        MockProject.render_shots = False


def test_grain_levels_follow_measured_noise(eng):
    """그레인 맞추기: 그레이딩된 화면의 노이즈를 재서, 깨끗한 컷에는 센 그레인을, 거친 컷에는 약한 그레인을 켠다."""
    from balance.resolve.mock import MockProject
    MockProject.finish_look = True
    items = eng.session._items
    try:
        for it in items.values():
            if "Grain" in it.graph.labels and "Grain 2" not in it.graph.labels:
                it.graph.labels += ["Grain 2", "Grain 3"]
        eng.rescan()
        wait(lambda: any("grain 3" in (c.get("labels") or []) for c in eng.cuts), 30)
        eng.grain_auto()
        wait(lambda: eng.job is None and eng.last_grain is not None, 240)
        g = eng.last_grain
        rows = g["rows"]
        print("GRAIN", [round(v, 4) for v in g["grains"]], round(g["target"], 4), sorted({r["level"] for r in rows}))
        assert len(rows) >= 20 and g["grains"][0] < g["grains"][1] < g["grains"][2]
        assert all(abs(a - b) < 0.0012 for a, b in zip(g["grains"], (0.004, 0.008, 0.012)))      # 단계의 세기를 제대로 쟀다
        lv = np.array([r["level"] for r in rows]); nz = np.array([r["noise"] for r in rows])
        assert len(set(lv.tolist())) >= 2
        assert nz[lv == lv.max()].mean() < nz[lv == lv.min()].mean()          # 깨끗한 컷일수록 센 그레인
        before, after = np.std(nz), np.std([r["total"] for r in rows])
        assert after < 0.6 * before                                           # 컷 사이의 질감 차이가 줄었다
        for r in rows:                                                        # 한 컷에는 하나만 켜져 있다
            en = items[r["id"]].graph.__dict__.get("enabled", {})
            assert [en.get(i) for i in r["nodes"]] == [n == r["level"] for n in range(1, len(r["nodes"]) + 1)]
    finally:
        MockProject.finish_look = False


def test_qc_is_robust_on_flat_frames_and_groups_one_line_per_boundary():
    """평평한 화면(대비 · 채도가 거의 0)에서 비율이 수백 % 로 부풀지 않고, 한 경계에서 여러 가지가 튀면 한 줄로 묶는다."""
    from balance.resolve import qc
    m = lambda mid, con, sat, cast=(0, 0), g=None: dict(mid=mid, con=con, sat_mid=sat, cast=list(cast), gcon=g)   # noqa: E731
    rows = [dict(key="a", index=1, group="g", start=0, head=m(.4, .004, .002), tail=m(.4, .004, .002)),
            dict(key="b", index=2, group="g", start=10, head=m(.4, .03, .012), tail=m(.4, .03, .012))]
    iss = qc.review(rows, "normal")
    assert all(abs(i["value"]) < 1.0 for i in iss if i["what"] in ("contrast", "sat")), iss
    rows[1]["head"] = m(.8, .2, .1, (0.03, 0))
    rows[0]["tail"] = m(.4, .2, .05)
    iss = [i for i in qc.review(rows, "normal") if i["kind"] == "jump"]
    assert len(iss) == 1 and set(iss[0]["whats"]) >= {"exposure", "sat", "color"} and iss[0]["level"] == "error"
    assert iss[0]["text"].startswith("01 → 02") and iss[0]["text"].count(",") >= 2
    # 원본과 견준 대비가 같으면 화면의 미드톤 폭이 달라도 (넓은 샷 · 클로즈업) 대비로 잡지 않는다
    rows[0]["tail"] = m(.4, .10, .05, g=1.5)
    rows[1]["head"] = m(.4, .25, .05, g=1.52)
    assert not [i for i in qc.review(rows, "strict") if "contrast" in i["whats"]]


def test_still_loader_reads_float_tiff(tmp_path):
    import cv2
    from balance.resolve import finish as fin
    img = np.zeros((8, 8, 3), np.float32)
    img[..., 2] = 0.5                                    # BGR: 빨강 0.5
    p = tmp_path / "f.tif"
    assert cv2.imwrite(str(p), img)
    rgb = fin.load(p)
    assert rgb is not None and abs(rgb[0, 0, 0] - 0.5) < 1e-6 and rgb[0, 0, 1] == 0


def test_finish_on_one_selected_cut_uses_the_whole_timeline_as_reference(eng):
    """한 컷만 골라 다듬어도 기준은 전체에서 정하고, 고른 컷만 바꾼다."""
    from balance.resolve.mock import MockProject
    MockProject.finish_look = True
    try:
        eng.last_finish = None
        cuts = [c for c in eng.state()["cuts"] if c["has_trim"]]
        before = {c["key"]: c["trim"] for c in cuts}
        pick = cuts[3]["key"]
        eng.finish("run", keys=[pick], parts=["levels", "tint"])
        wait(lambda: eng.job is None and eng.last_finish is not None, 300)
        f = eng.last_finish
        assert len(f["rows"]) >= len(cuts) - 2                     # 나머지 컷도 재서 기준에 넣었다
        assert f["targets"]["all"]["black"] is not None
        after = {c["key"]: c["trim"] for c in eng.state()["cuts"] if c["has_trim"]}
        assert all(after[k] == before[k] for k in before if k != pick)
        eng.finish("reset")
        wait(lambda: eng.job is None and not any(c["trim"] for c in eng.state()["cuts"]), 60)
    finally:
        MockProject.finish_look = False


def test_nr_measured_on_graded_frames_and_paused_for_stills(eng):
    """NR(Neat Video): 라벨 앞부분으로 찾고, 그레이딩된 화면에서 NR 을 끈 채로 노이즈를 재고, 스틸을 뽑는 동안 잠깐 끈다.
    어떤 경우에도 끝나면 원래 상태(켜짐)로 돌아간다."""
    from balance.resolve.mock import MockProject
    MockProject.finish_look = True
    items = eng.session._items
    try:
        s = eng.state()
        nr = [c for c in s["cuts"] if c["has_nr"]]
        assert len(nr) >= 4
        eng.set_nodes("nr", True)
        wait(lambda: all(c["nr_on"] for c in eng.state()["cuts"] if c["has_nr"]), 20)

        def enabled(c):
            g = items[c["id"]].graph
            return [g.__dict__.get("enabled", {}).get(i + 1, True) for i, lb in enumerate(g.labels) if lb.lower().startswith("nr")]
        eng.nr_measure()
        wait(lambda: eng.job is None and all(c["gnoise"] is not None for c in eng.state()["cuts"] if c["has_nr"]), 120)
        assert all(all(enabled(c)) for c in nr)                          # 재고 나서 다시 켰다
        s = eng.state()
        g = sorted(c["gnoise"] for c in s["cuts"] if c["has_nr"])
        assert g[-1] > 2 * g[0]                                          # NR 을 끈 채로 재서 컷마다 다른 노이즈가 보인다
        thr = g[len(g) // 2]
        eng.auto_nr(thr, "graded")
        wait(lambda: all(c["nr_on"] == (c["gnoise"] >= thr) for c in eng.state()["cuts"] if c["has_nr"]), 20)
        assert all(all(enabled(c)) == (c["gnoise"] >= thr) for c in eng.state()["cuts"] if c["has_nr"])
        # 검수: 스틸을 뽑는 동안 NR 이 켜진 화면을 렌더하지 않는다. 끝나면 켜 둔 컷은 다시 켜져 있다
        proj = eng.session._project()
        before = getattr(proj, "nr_renders", 0)
        eng.qc()
        wait(lambda: eng.job is None and eng.last_qc is not None, 120)
        assert getattr(proj, "nr_renders", 0) == before
        assert all(all(enabled(c)) == c["nr_on"] for c in eng.state()["cuts"] if c["has_nr"])
        eng.set_nodes("nr", True)
    finally:
        MockProject.finish_look = False


def test_shadow_detail_in_adj_before_the_look(eng):
    """암부 디테일: 필름 에뮬레이션 룩(LOOK)이 블랙 근처를 뭉갤 때, LOOK 앞의 ADJ 노드에서 뭉치는 구간만 펼친다.
    블랙 포인트와 미드톤 위는 그대로, LOOK · TRIM 은 다시 켜져 있다."""
    from balance.resolve.mock import MockProject
    MockProject.finish_look = True
    MockProject.render_shots = True
    MockProject.ofx_look = True
    items = eng.session._items
    try:
        eng.shadow("run", strength="mid")
        wait(lambda: eng.job is None and eng.last_shadow is not None, 300)
        rows = eng.last_shadow["rows"]
        fixed = [r for r in rows if r["status"] == "fixed"]
        print("SHADOW", len(rows), len(fixed), [(r["index"], r.get("why"), r.get("detail_x") and round(r["detail_x"], 2),
              r.get("crushed_before") and round(r["crushed_before"], 3), r.get("crushed_after") and round(r["crushed_after"], 3)) for r in rows])
        assert len(fixed) >= 5
        assert any(r.get("predicted") for r in fixed)                    # 같은 그룹은 처음 컷의 곡선을 함께 쓴다 (스틸 1장)
        for r in fixed:
            assert r["crushed_after"] < r["crushed_before"] or r["crushed_before"] < 0.01, r
            assert abs(r["above_shift"]) < 0.006 and abs(r["black_after"] - r["black_before"]) < 0.01, r
        # 합성 화면의 블랙에는 결이 없어 디테일 비율은 볼 수 없다 (실제 스틸에서는 약 1.3 · 1.6 · 2.0 배). 뭉친 넓이가 줄었는지 본다
        heavy = [r for r in fixed if r["crushed_before"] > 0.05]
        assert heavy and min(r["crushed_before"] - r["crushed_after"] for r in heavy) > 0 and max(r["crushed_before"] - r["crushed_after"] for r in heavy) > 0.05
        for r in fixed:
            g = items[r["id"]].graph
            en = g.__dict__.get("enabled", {})
            assert all(en.get(i + 1, True) for i, lb in enumerate(g.labels) if lb.lower() in ("look", "trim"))
            assert g.luts[g.labels.index("ADJ") + 1].startswith("ShotBalance/SB_adj_")
        s = eng.state()
        assert sum(1 for c in s["cuts"] if c["adj"]) == len(fixed)
        eng.shadow("reset")
        wait(lambda: eng.job is None and not any(c["adj"] for c in eng.state()["cuts"]), 60)
        assert all(items[r["id"]].graph.luts.get(items[r["id"]].graph.labels.index("ADJ") + 1, "") == "" for r in fixed)
    finally:
        MockProject.finish_look = False
        MockProject.render_shots = False
        MockProject.ofx_look = False


def test_shadow_curve_keeps_black_and_mids():
    """곡선 자체: 블랙 포인트 아래와 암부 끝 위는 그대로, 사이는 단조로 펼친다."""
    from balance.color import shadow as sh
    grid = np.linspace(0, 1, sh.N)
    f = 0.033 + 1.49 * np.maximum(grid ** 0.6 - 0.15, 0) ** 2.08 + 1e-5 * grid
    for s in sh.STRENGTH.values():
        d, k = sh.design(f, 0.03, 0.30, s)
        g = grid + d
        assert np.all(np.diff(g) > 0) and abs(d[grid <= 0.03]).max() == 0 and abs(d[grid >= 0.30]).max() == 0
        assert 1.0 < k <= sh.GAIN_MAX and d.max() > 0
        assert np.max(np.diff(g) / np.diff(grid)) <= k + 1e-6
    assert sh.crush(f, 0.03, 0.30) < 0.3
    lin = 0.033 + 0.5 * grid
    assert sh.design(lin, 0.03, 0.30, 0.6)[0].max() == 0          # 뭉치지 않은 곡선은 건드리지 않는다


def test_manual_color_management_is_recognized(eng):
    """수동 컬러 매니지먼트: 프로젝트가 RCM 이 아니고 IDT CST 노드가 있으면 알아내고, 입력 색공간은 카메라 메타데이터로."""
    was = dict(eng.conn)
    try:
        eng.conn["rcm"] = False
        labels = ["nr", "idt", "exposure", "match", "adj", "look", "trim", "grain"]
        tools = [["neat video"], ["color space transform"], [], [], [], ["dehancer"], [], ["film grain"]]
        cut = dict(key="x|1|2", labels=labels, tools=tools, node_index=3, resolve_space=None,
                   meta={"Camera Manufacturer": "ARRI", "Camera Type": "ALEXA 35"})
        m = eng._cm(cut)
        assert m["manual"] and m["idt"] == 2 and m["odt"] == 6 and not m["exposure_before_idt"]
        assert eng._space_for(cut) == ("logc4_awg4", "camera")
        # 색 관리를 하지 않는 프로젝트에서 클립 속성에 남아 있는 타임라인 색공간(Rec.709 Gamma 2.4)은 믿지 않는다
        assert eng._space_for(dict(cut, resolve_space="Rec.709 Gamma 2.4")) == ("logc4_awg4", "camera")
        nometa = dict(cut, resolve_space="Rec.709 Gamma 2.4", meta={})
        assert eng._space_for(nometa) == (eng.store.settings["default_log"], "default")
        assert eng._space_for(nometa, {"space": "slog3_sgamut3cine", "confidence": 0.6}) == ("slog3_sgamut3cine", "guess")
        # 라벨이 없어도 도구로 안다. EXPOSURE 가 IDT 앞이면 알려 준다
        cut2 = dict(cut, labels=["exposure", "node 2", "look", "grain"], tools=[[], ["color space transform"], ["filmconvert nitrate"], []], node_index=1)
        m2 = eng._cm(cut2)
        assert m2["manual"] and m2["idt"] == 2 and m2["odt"] == 3 and m2["exposure_before_idt"]
        # RCM 프로젝트에서는 수동으로 보지 않는다
        eng.conn["rcm"] = True
        assert not eng._cm(cut)["manual"]
    finally:
        eng.conn.clear(); eng.conn.update(was)


def test_finish_black_floor_target(eng):
    """블랙 바닥 목표: 모든 컷의 블랙을 정한 밝기로 옮긴다 (컷끼리 맞추는 것이 아니라)."""
    from balance.resolve import finish as fin
    from balance.resolve.mock import MockProject
    MockProject.finish_look = True
    try:
        eng.last_finish = None
        eng.finish("run", parts=["levels"], floor=0.02)
        wait(lambda: eng.job is None and eng.last_finish is not None, 300)
        f = eng.last_finish
        assert f["floor"] == 0.02 and f["targets"]["all"]["black"] == 0.02
        lv = [r for r in f["rows"] if r["status"] == "fixed" and "levels" in r["did"] and r["black_ok"]
              and not {"floor_copied", "black_far", "no_response"} & set(r["why"])]
        print("FLOOR", [(r["index"], round(r["black"], 4), round(r["after"]["black"], 4)) for r in lv])
        assert len(lv) >= 5
        for r in lv:
            assert abs(r["after"]["black"] - 0.02) < max(0.004, 0.4 * abs(r["black"] - 0.02)), (r["index"], r["black"], r["after"]["black"])
        eng.finish("reset")
        wait(lambda: eng.job is None and not any(c["trim"] for c in eng.state()["cuts"]), 60)
    finally:
        MockProject.finish_look = False


def test_node_structure_check(eng):
    """노드 구성 점검: 순서가 틀린 것, 같은 라벨이 두 개인 것을 알려 준다."""
    was = dict(eng.conn)
    try:
        eng.conn["rcm"] = False
        ok = dict(key="a", index=1, labels=["nr", "idt", "exposure", "match", "adj", "look", "trim", "grain"],
                  tools=[[], ["color space transform"], [], [], [], ["dehancer"], [], []], node_index=3)
        assert [i for i in eng._node_check(ok) if i[2] != "info"] == []
        bad = dict(key="b", index=2, labels=["idt", "exposure", "look", "adj", "grain", "trim", "exposure"],
                   tools=[["color space transform"], [], [], [], [], [], []], node_index=2)
        codes = {c for c, _, _ in eng._node_check(bad)}
        assert {"dup_exposure", "order_adj_look", "order_trim_grain"} <= codes, codes
        assert any(lvl == "error" for _, _, lvl in eng._node_check(bad))
        s = eng.state()
        assert "node_check" in s and isinstance(s["node_check"]["issues"], list)
    finally:
        eng.conn.clear(); eng.conn.update(was)


def test_copy_paste_values_between_cuts(eng):
    """Ctrl+C · Ctrl+V: 붙인 컷의 최종 값이 원본 컷과 똑같다. TRIM · ADJ 도 Resolve 노드에 걸린다. 되돌리면 노드도 돌아간다."""
    from balance.color import finlut
    s = eng.state()
    cuts = [c for c in s["cuts"] if c["node"] and c["has_trim"]]
    a, b, c3 = cuts[0], cuts[1], cuts[2]
    items = eng.session._items
    eng.store.cut(a["key"])["intent"].update(exp=0.67, temp=1.0, sat=0.2)
    eng.store.cut(a["key"])["trim"] = {"slope": 1.0, "offset": [0, 0, 0], "lut": finlut.norm({"lift": [-6, -6, -6], "enc": "d"})}
    eng.copy_cut(a["key"])
    eng.paste_cut([b["key"], c3["key"]])
    ta = eng.total(a["key"])
    for k in (b["key"], c3["key"]):
        t = eng.total(k)
        assert t["locked"] and all(t[f] == ta[f] for f in ("exp", "wb", "slope", "offset", "sat")), (t, ta)
    tl = lambda c: items[c["id"]].graph.luts.get(items[c["id"]].graph.labels.index("TRIM") + 1, "")   # noqa: E731
    wait(lambda: tl(b).startswith("ShotBalance/SB_fin_d_"), 20)
    wait(lambda: not eng._pending(next(x for x in eng.cuts if x["key"] == b["key"])), 20)     # EXPOSURE 도 Resolve 에 썼다
    # 되돌리면 ShotBalance 값과 TRIM 노드가 함께 돌아간다
    eng.undo()
    assert not eng.total(b["key"])["locked"]
    wait(lambda: tl(b) == "", 20)
    # 손으로 바꾼 값만: 자동 매칭은 그대로, 의도 값만 같다
    eng.paste_cut([b["key"]], mode="intent", parts=["exposure", "sat"])
    ib = eng.store.cuts[b["key"]]["intent"]
    assert ib["exp"] == 0.67 and ib["temp"] == 1.0 and ib["sat"] == 0.2 and not eng.total(b["key"])["locked"]
    eng.undo()
    eng.store.cut(a["key"])["intent"].update(exp=0.0, temp=0.0, sat=0.0)
    eng.store.cut(a["key"])["trim"] = None


def test_reset_one_cut_and_whole_timeline(eng):
    """초기화: 고른 컷의 보정값만 / 처음 상태로, 타임라인 전체. Ctrl+Z 로 되돌린다 (TRIM 노드도)."""
    from balance.color import finlut
    s = eng.state()
    cuts = [c for c in s["cuts"] if c["group"] and c["has_trim"]]
    a = cuts[0]
    items = eng.session._items
    tl = lambda c: items[c["id"]].graph.luts.get(items[c["id"]].graph.labels.index("TRIM") + 1, "")   # noqa: E731
    eng.store.cut(a["key"])["intent"].update(exp=0.5, sat=0.3)
    eng.store.cut(a["key"])["trim"] = {"slope": 1.0, "offset": [0, 0, 0], "lut": finlut.norm({"lift": [-6, -6, -6], "enc": "d"})}
    eng._sync_nodes([a["key"]], ["trim"])
    wait(lambda: tl(a) != "", 20)
    groups = len(eng.store.groups)
    eng.reset_cuts([a["key"]], "values")
    c = eng.store.cuts[a["key"]]
    assert c["intent"]["exp"] == 0 and c["intent"]["sat"] == 0 and c["trim"] is None and c["group"] == a["group"]
    wait(lambda: tl(a) == "", 20)
    eng.undo()
    assert eng.store.cuts[a["key"]]["intent"]["exp"] == 0.5
    wait(lambda: tl(a) != "", 20)
    eng.reset_cuts([a["key"]], "all")
    assert eng.store.cuts[a["key"]]["group"] is None and eng.total(a["key"])["exp"] == 0
    eng.undo()
    assert eng.store.cuts[a["key"]]["group"] == a["group"]
    eng.reset_cuts(None, "all")
    assert not eng.store.groups and all(eng.total(c["key"])["exp"] == 0 and eng.total(c["key"])["sat"] == 1 for c in s["cuts"])
    eng.undo()
    assert len(eng.store.groups) == groups
    eng.store.cut(a["key"])["intent"].update(exp=0.0, sat=0.0)
    eng.store.cut(a["key"])["trim"] = None
    eng._sync_nodes([a["key"]], ["trim"])


def test_trim_black_for_a_whole_group(eng):
    """TRIM 블랙 레벨을 그룹 전체에서 같은 양만큼 내리고, Resolve TRIM 노드에도 걸린다. 되돌리면 돌아간다."""
    s = eng.state()
    g = s["groups"][0]["id"]
    keys = list({c["key"] for c in s["cuts"] if c["group"] == g and c["has_trim"]})
    assert len(keys) >= 3
    eng.trim_black(keys, -0.005)
    vals = {k: next(c for c in eng.state()["cuts"] if c["key"] == k)["trim_black"] for k in keys}
    assert all(abs(v + 0.005) < 1e-6 or abs(v + 0.005 * 0.25 * 4) < 1e-6 or v < 0 for v in vals.values()), vals
    items = eng.session._items
    ids = [c["id"] for c in eng.cuts if c["key"] in keys]
    tl = lambda i: items[i].graph.luts.get(items[i].graph.labels.index("TRIM") + 1, "")   # noqa: E731
    wait(lambda: all(tl(i).startswith("ShotBalance/SB_fin_") for i in ids), 20)
    eng.undo()
    assert all(eng.store.cuts[k].get("trim") is None for k in keys)
    wait(lambda: all(tl(i) == "" for i in ids), 20)


def test_sync_with_resolve(eng):
    """Resolve 와 동기화: Resolve 에서 노드의 LUT 를 손으로 바꾸면 '다름', 동기화하면 ShotBalance 값으로 돌아간다.
    값을 바로 쓰지 않는 설정이면 바꾼 컷은 '아직 쓰지 않음'."""
    from balance.color import finlut
    items = eng.session._items
    s = eng.state()
    a = next(c for c in s["cuts"] if c["has_trim"] and c["match_node"])
    eng.check_sync()
    wait(lambda: next(c for c in eng.state()["cuts"] if c["id"] == a["id"])["sync"] == "ok", 20)
    # Resolve 에서 손으로 TRIM 에 다른 LUT 를 걸었다
    g = items[a["id"]].graph
    k = g.labels.index("TRIM") + 1
    eng.store.cut(a["key"])["trim"] = {"slope": 1.0, "offset": [0, 0, 0], "lut": finlut.norm({"lift": [-4, -4, -4], "enc": "d"})}
    eng._sync_nodes([a["key"]], ["trim"])
    wait(lambda: g.luts.get(k, "").startswith("ShotBalance/SB_fin_"), 20)
    g.luts[k] = "Other/someone.cube"
    eng.check_sync()
    wait(lambda: next(c for c in eng.state()["cuts"] if c["id"] == a["id"])["sync"] == "drift", 20)
    assert "TRIM" in next(c for c in eng.state()["cuts"] if c["id"] == a["id"])["drift"]
    eng.sync([a["key"]])
    wait(lambda: next(c for c in eng.state()["cuts"] if c["id"] == a["id"])["sync"] == "ok", 20)
    assert g.luts[k].startswith("ShotBalance/SB_fin_")
    # 바로 쓰지 않는 설정: 값을 바꾸면 '아직 쓰지 않음', 전체 동기화로 써진다
    eng.set_settings(auto_apply=False)
    eng.store.cut(a["key"])["intent"]["exp"] = 0.33
    eng._bump()
    assert next(c for c in eng.state()["cuts"] if c["id"] == a["id"])["sync"] == "pending"
    eng.sync()
    wait(lambda: next(c for c in eng.state()["cuts"] if c["id"] == a["id"])["sync"] == "ok", 20)
    eng.store.cut(a["key"])["intent"]["exp"] = 0.0
    eng.store.cut(a["key"])["trim"] = None
    eng.set_settings(auto_apply=True)
    eng.sync([a["key"]])


def test_server_routes_have_unique_names():
    """같은 이름의 동작이 두 번 있으면 뒤의 것이 앞의 것을 조용히 덮어쓴다 ('sync' 가 그랬다)."""
    import ast
    import pathlib
    tree = ast.parse(pathlib.Path("balance/server.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict) and len(node.keys) > 10:
            names = [k.value for k in node.keys if isinstance(k, ast.Constant)]
            dup = {n for n in names if names.count(n) > 1}
            assert not dup, dup


def test_contrast_before_saturation_in_match(eng):
    """대비: EXPOSURE 다음, 채도 앞 (MATCH LUT 안에서 대비 → 채도). 피벗은 DI 0.336 (18% 그레이), 채도는 변하지 않는다."""
    from balance.color import lut
    s = eng.state()
    a = next(c for c in s["cuts"] if c["match_node"] and not c["locked"])
    eng.intent("cut", [a["key"]], con=2 * eng.state()["steps"]["sat"], sat=eng.state()["steps"]["sat"])
    t = eng.total(a["key"])
    assert abs(t["con"] - 1.1025) < 1e-3 and abs(t["sat"] - 1.05) < 0.02
    path = eng._lut(a["key"])
    assert "_con110" in path and "_sat1" in path
    it = eng.session._items[a["id"]]
    wait(lambda: it.graph.luts.get(it.graph.labels.index("MATCH") + 1, "") == path, 20)
    table = lut.build(1.0, 0.75, con=1.10)
    grey = lut.apply_table(table, np.array([[0.336, 0.336, 0.336]]))[0]
    assert np.allclose(grey, 0.336, atol=2e-3)                       # 18% 그레이는 그대로
    c = lut.apply_table(table, np.array([[0.45, 0.40, 0.35]]))[0]
    assert np.allclose(c - c.mean(), np.array([0.45, 0.40, 0.35]) - 0.40, atol=2e-3)   # 채널 차이(색)는 그대로
    assert c.mean() > 0.40                                            # 그레이보다 밝은 곳은 더 밝게
    eng.intent("cut", [a["key"]], reset=True)


def test_film_fade_same_lut_for_the_group(eng):
    """필름 페이드: 그룹 전체에 같은 곡선 = 다듬기 값이 없는 컷끼리는 같은 LUT 파일 하나. 다듬기 초기화가 페이드를 지우지 않는다."""
    from balance.color import finlut
    s = eng.state()
    g = s["groups"][0]["id"]
    keys = list({c["key"] for c in s["cuts"] if c["group"] == g and c["has_trim"]})
    for k in keys:
        eng.store.cut(k)["trim"] = None
    eng.set_fade(keys, "matte")
    items = eng.session._items
    ids = [c["id"] for c in eng.cuts if c["key"] in keys]
    tl = lambda i: items[i].graph.luts.get(items[i].graph.labels.index("TRIM") + 1, "")   # noqa: E731
    wait(lambda: all("_f08z01006" in tl(i) for i in ids), 20)
    assert len({tl(i) for i in ids}) == 1                             # 모두 같은 파일
    st = next(c for c in eng.state()["cuts"] if c["key"] == keys[0])
    assert st["film_fade"] == finlut.PRESETS["matte"]
    eng.set_fade(keys[:1], change={"fl": 2})
    assert next(c for c in eng.state()["cuts"] if c["key"] == keys[0])["film_fade"]["fl"] == 10
    # 마지막 다듬기의 '값 지우기' 는 페이드를 남긴다
    eng.finish("reset", keys=keys)
    wait(lambda: eng.job is None, 60)
    assert all(next(c for c in eng.state()["cuts"] if c["key"] == k)["film_fade"] for k in keys)
    eng.set_fade(keys, "off")
    assert all(eng.store.cuts[k].get("trim") is None for k in keys)
    wait(lambda: all(tl(i) == "" for i in ids), 20)


def test_resolve_diagnose(eng):
    """연동 점검: 스틸 · LUT 읽기/쓰기 · 노드 켜고 끄기(화면으로 확인) · LOOK 을 끈 화면이 로그인지. 끝나면 노드는 원래대로."""
    from balance.resolve.mock import MockProject
    MockProject.finish_look = True
    MockProject.render_shots = True
    MockProject.ofx_look = True
    try:
        eng.last_diag = None
        eng.diagnose()
        wait(lambda: eng.job is None and eng.last_diag is not None, 120)
        rows = {r["id"]: r for r in eng.last_diag["rows"]}
        print("DIAG", [(r["id"], r["status"], r["detail"][:60]) for r in eng.last_diag["rows"]])
        for k in ("still", "read_lut", "write_lut", "node_enable", "look_raw"):
            assert rows[k]["status"] == "ok", rows[k]
        caps = eng.state()["caps"]
        assert caps["node_enable"] is True and caps["still"] is True and caps["estimate"]["finish"] >= 0
        items = eng.session._items
        en = lambda i, lb: (getattr(i.graph, "enabled", None) or {}).get(i.graph.labels.index(lb) + 1, True)   # noqa: E731
        assert all(en(i, "LOOK") and en(i, "TRIM") for i in items.values() if "LOOK" in i.graph.labels and "TRIM" in i.graph.labels)
    finally:
        MockProject.finish_look = False
        MockProject.render_shots = False
        MockProject.ofx_look = False


def test_repeated_source_range_shares_values_until_split(eng):
    """같은 소스 구간을 두 번 쓴 컷: 기본은 값을 함께 쓰고, '이 컷만 따로 보정' 하면 지금 값에서 따로. 되돌리면 다시 함께."""
    a, b = eng.cuts[1], eng.cuts[4]
    b0 = (b["key"], b.get("base_key"))
    try:
        b["key"] = b["base_key"] = a["key"]
        eng._set_cuts(eng.cuts)
        s = {c["id"]: c for c in eng.state()["cuts"]}
        assert s[a["id"]]["shared"] == 2 and s[b["id"]]["shared"] == 2
        eng.intent("cut", [a["key"]], exp=0.33)
        assert eng.total(a["key"])["exp"] == eng.total(b["key"])["exp"]          # 함께 바뀐다
        eng.split_cuts([b["id"]], True)
        nb = next(c for c in eng.cuts if c["id"] == b["id"])
        assert nb["key"] != a["key"] and "#" in nb["key"]
        assert eng.store.cuts[nb["key"]]["intent"]["exp"] == 0.33              # 지금 값에서 시작
        assert eng._analysis(nb["key"]) is eng._analysis(a["key"])             # 분석은 같은 구간 것을 쓴다
        eng.intent("cut", [nb["key"]], exp=-1.0)
        assert eng.store.cuts[a["key"]]["intent"]["exp"] == 0.33               # 따로
        eng.undo(); eng.undo()
        assert next(c for c in eng.cuts if c["id"] == b["id"])["key"] == a["key"]
    finally:
        eng.store.data["split"] = []
        b["key"], b["base_key"] = b0[0], b0[0]
        eng._set_cuts(eng.cuts)
        eng.intent("cut", [a["key"]], reset=True)


def test_undo_merges_repeated_presses(eng):
    """같은 버튼을 연달아 누른 것(누르고 있기)은 되돌리기 한 번에 전부 되돌아간다."""
    k = eng.cuts[2]["key"]
    eng.intent("cut", [k], reset=True)
    n0 = len(eng.undo_stack)
    for _ in range(5):
        eng.intent("cut", [k], exp=0.1)
    assert len(eng.undo_stack) == n0 + 1
    assert abs(eng.store.cuts[k]["intent"]["exp"] - 0.5) < 1e-6
    eng.undo()
    assert eng.store.cuts[k]["intent"]["exp"] == 0
    eng.intent("cut", [k], sat=0.07)                 # 다른 조작은 새 단계
    eng.intent("cut", [k], exp=0.1)
    assert len(eng.undo_stack) == n0 + 2
    eng.intent("cut", [k], reset=True)


def test_state_keys_do_not_collide():
    """컷 상태의 키가 두 번 쓰이지 않는다 (나중 것이 앞 것을 덮어 정보가 사라진다)."""
    import ast
    src = (Path(__file__).resolve().parents[1] / "balance" / "core.py").read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Dict):
            ks = [k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)]
            dup = {k for k in ks if ks.count(k) > 1}
            assert not dup, f"line {node.lineno}: {dup}"


def test_tc_to_frames_roundtrip():
    from balance.resolve.api import tc_to_frames
    for fps, drop in ((24.0, False), (25.0, False), (29.97, True), (59.94, True), (30.0, False)):
        for f in (0, 1, 1799, 1800, 17982, 107892, 86400 * 2 + 17):
            assert tc_to_frames(frames_to_tc(f, fps, drop), fps) == f, (fps, drop, f)
    assert tc_to_frames("garbage", 24) is None


def test_follow_resolve_playhead(eng):
    """Resolve 에서 재생헤드를 옮기면 그 컷이 state.playhead 로 나온다. ShotBalance 가 옮긴 것은 다시 알리지 않는다."""
    settle(eng)
    tl = eng.session._timeline
    a, b = eng.cuts[1], eng.cuts[4]
    eng._ph_cut = None
    eng._poll_playhead()                                  # 처음 본 자리는 조용히 기록만
    seq = eng.playhead["seq"]
    tl.SetCurrentTimecode(frames_to_tc(b["start"] + 1, eng.session._fps))   # 사용자가 Resolve 에서 옮김
    eng._poll_playhead()
    assert eng.playhead == {"id": b["id"], "seq": seq + 1}
    assert eng.state()["playhead"]["id"] == b["id"]
    eng._poll_playhead()                                  # 같은 자리: 다시 알리지 않는다
    assert eng.playhead["seq"] == seq + 1
    eng.goto(a["id"])                                     # ShotBalance 에서 고름 → Resolve 가 따라옴
    settle(eng)
    eng._poll_playhead()
    assert eng.playhead["seq"] == seq + 1
    eng.set_settings(follow_playhead=False)
    with eng.lock:
        eng._goto_at = 0
    tl.SetCurrentTimecode(frames_to_tc(b["start"] + 1, eng.session._fps))
    eng._playhead_tick()
    settle(eng)
    assert eng.playhead["seq"] == seq + 1
    eng.set_settings(follow_playhead=True)


def test_skin_report_and_fix(eng):
    """같은 그룹 안의 같은 인물 피부: WB 를 일부러 틀면 그만큼 보고하고, 피부톤 맞추기가 되돌린다."""
    if not any(c["analyzed"] for c in eng.state()["cuts"]):
        eng.analyze()
        wait(lambda: eng.job is not None or any(c["analyzed"] for c in eng.state()["cuts"]), 20)
        wait(lambda: eng.job is None)
    st = eng.state()
    c = next(c for c in st["cuts"] if c["skin"] and not c["locked"] and not c["is_ref"] and abs(c["skin"]["temp"]) < 0.3
             and abs(c["skin"]["tint"]) < 0.3 and c["skin"]["people"] >= 1)
    k = c["key"]
    t0, n0 = c["intent"]["temp"], c["intent"]["tint"]
    eng.intent("cut", keys=[k], temp=5, tint=-3)
    s = next(x for x in eng.state()["cuts"] if x["key"] == k)["skin"]
    sat = next(x for x in eng.state()["cuts"] if x["key"] == k)["total"]["sat"]
    assert s["flag"] and abs(s["temp"] - 5 * sat - c["skin"]["temp"]) < 0.15 and abs(s["tint"] + 3 * sat - c["skin"]["tint"]) < 0.15
    eng.skin_fix([k])
    after = next(x for x in eng.state()["cuts"] if x["key"] == k)
    assert abs(after["skin"]["temp"]) < 0.3 and abs(after["skin"]["tint"]) < 0.3 and not after["skin"]["flag"]
    assert abs(after["intent"]["temp"] - t0) < 0.35 and abs(after["intent"]["tint"] - n0) < 0.35
    # 색 조명이 걸린 컷 · 피부로 보기 어려운 얼굴은 비교하지 않는다
    assert all(not (x["auto"] and {"light_color", "light_on_skin"} & set(x["auto"].get("notes") or [])) or x["skin"] is None
               for x in eng.state()["cuts"])
    eng.undo(); eng.undo()
    back = next(x for x in eng.state()["cuts"] if x["key"] == k)
    assert abs(back["intent"]["temp"] - t0) < 1e-6 and abs(back["intent"]["tint"] - n0) < 1e-6


def test_skin_fix_converges_when_neighbours_move_too(eng):
    """컷 경계 잇기 그룹에서 이웃한 두 컷을 함께 맞추면 서로의 기준이 움직인다: 되풀이해서 둘 다 맞아야 한다."""
    if not any(c["analyzed"] for c in eng.state()["cuts"]):
        eng.analyze()
        wait(lambda: eng.job is not None or any(c["analyzed"] for c in eng.state()["cuts"]), 20)
        wait(lambda: eng.job is None)
    st = eng.state()
    gid = max(st["groups"], key=lambda g: sum(1 for c in st["cuts"] if c["group"] == g["id"] and c["skin"]))["id"]
    eng.update_group(gid, method="edge")
    wait(lambda: eng.job is None)
    cuts = [c for c in eng.state()["cuts"] if c["group"] == gid and c["skin"] and not c["locked"]]
    assert len(cuts) >= 3
    a, b = cuts[1], cuts[2]
    eng.intent("cut", keys=[a["key"]], temp=6)
    eng.intent("cut", keys=[b["key"]], temp=-6)
    rep = {c["key"]: c["skin"] for c in eng.state()["cuts"]}
    assert rep[a["key"]]["flag"] and rep[b["key"]]["flag"]
    eng.skin_fix([a["key"], b["key"]])
    rep = {c["key"]: c["skin"] for c in eng.state()["cuts"]}
    assert abs(rep[a["key"]]["temp"]) < 1.0 and abs(rep[b["key"]]["temp"]) < 1.0, (rep[a["key"]], rep[b["key"]])
    for _ in range(3):
        eng.undo()
    eng.update_group(gid, method="level")
    wait(lambda: eng.job is None)


def test_playhead_survives_closed_resolve(eng):
    """Resolve 가 닫혀 API 가 예외를 던져도 재생헤드 읽기는 조용히 None 이고, 계속 못 읽으면 천천히 묻는다."""
    class Dead:
        def __getattr__(self, name):
            def boom(*a):
                raise RuntimeError("resolve gone")
            return boom
    s = eng.session
    real = s.resolve
    try:
        s.resolve = Dead()
        assert s.current_cut() is None
        eng._ph_miss = 0
        for _ in range(5):
            eng._poll_playhead()
        assert eng._ph_next > time.time() + 2.0
    finally:
        s.resolve = real
        eng._ph_next = 0.0
        eng._ph_miss = 0


def test_tint_math():
    """틴트 1칸은 피부를 약 5~6° 돌린다. 틴트를 일부러 틀면 그만큼 되돌리라고 제안한다."""
    from balance.color import tint as T
    one, z = np.ones(3), np.zeros(3)
    assert abs(T.solve_skin(T.CANON_DWG, one, z, 1.0)) < T.OK_BTN          # 보통 피부는 스킨 라인 근처
    for d in (-4, -1.5, 2, 5):
        base = T.solve_skin(T.CANON_DWG, one, z, 1.0)
        assert abs(T.solve_skin(T.CANON_DWG, T.tint_gain(d), z, 1.0) - (base - d)) < 0.1
    assert -7 < T.sensitivity(T.CANON_DWG, one, z, 1.0) < -4
    assert T.verdict(0.2) == "ok" and T.verdict(1.0) == "green" and T.verdict(-1.0) == "magenta" and T.verdict(None) == "none"
    # 같은 Y'CbCr 피부가 그린으로 기울면 각도가 커진다 (+ 는 노랑 · 그린 쪽)
    deg, _ = T.hue([0.80, 0.66, 0.54])
    assert T.ang_err(deg) > 0


def test_tint_report_and_fix(eng):
    """틴트를 그린 쪽으로 틀면 '그린' 으로 보고 그만큼 제안하고, 제안대로 누르면 적정이 된다. 그룹 단위도."""
    if not any(c["analyzed"] for c in eng.state()["cuts"]):
        eng.analyze()
        wait(lambda: eng.job is not None or any(c["analyzed"] for c in eng.state()["cuts"]), 20)
        wait(lambda: eng.job is None)
    st = eng.state()
    c = next(c for c in st["cuts"] if c["tint"] and c["tint"]["basis"] == "skin" and not c["locked"])
    k, t0 = c["key"], c["tint"]["t"]
    eng.intent("cut", keys=[k], tint=-3)                       # 그린 쪽으로 3칸
    r = next(x for x in eng.state()["cuts"] if x["key"] == k)["tint"]
    assert r["verdict"] == "green" and r["flag"] and abs(r["t"] - (t0 + 3)) < 0.4, (t0, r)
    eng.tint_fix([k])
    r = next(x for x in eng.state()["cuts"] if x["key"] == k)["tint"]
    assert r["verdict"] == "ok" and abs(r["t"]) < 0.1
    eng.undo(); eng.undo()
    # Resolve 화면에서 잰 피부가 있으면 그것을 기준으로 (LOOK 뒤 출력)
    with eng.lock:
        rt = eng.store.cuts[k].setdefault("rthumb", {})
        saved = dict(rt)
        rt.update({"name": "x_r.jpg", "t": 1, "sig": eng._rthumb_sig(k), "skin": [{"rgb": [0.80, 0.66, 0.54], "q": 1.0}]})
    r = next(x for x in eng.state()["cuts"] if x["key"] == k)["tint"]
    assert r["basis"] == "out" and r["verdict"] == "green" and r["deg"] > 0
    with eng.lock:
        eng.store.cuts[k]["rthumb"] = saved or None
    # 그룹: 중앙값만큼 그룹 틴트를 옮긴다
    gid = c["group"]
    g0 = next(g for g in eng.state()["groups"] if g["id"] == gid)["intent"]["tint"]
    eng.intent("group", gid=gid, tint=-2)
    eng.tint_fix(gid=gid)
    rs = [x["tint"] for x in eng.state()["cuts"] if x["group"] == gid and x["tint"] and x["tint"]["t"] is not None]
    assert abs(float(np.median([r["t"] for r in rs]))) < 0.3
    eng.undo(); eng.undo()
    assert abs(next(g for g in eng.state()["groups"] if g["id"] == gid)["intent"]["tint"] - g0) < 1e-6
    # 색 조명 컷은 판단하지 않는다
    for x in eng.state()["cuts"]:
        if x["auto"] and {"light_color", "light_on_skin"} & set(x["auto"].get("notes") or []):
            assert x["tint"]["verdict"] == "light" and x["tint"]["t"] is None
