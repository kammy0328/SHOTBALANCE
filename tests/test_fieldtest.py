"""현장 테스트 도구: 편집 XML 읽기."""
from balance.fieldtest import parse_xmeml


def test_parse_xmeml(tmp_path):
    p = tmp_path / "e.xml"
    p.write_text('<xmeml version="4"><sequence><name>t</name><media><video><track>'
                 '<clipitem><in>0</in><out>59</out></clipitem><clipitem><in>59</in><out>96</out></clipitem>'
                 '<clipitem><in>96</in><out>96</out></clipitem></track><track><clipitem><in>5</in><out>9</out></clipitem></track>'
                 '</video></media></sequence></xmeml>', encoding="utf-8")
    assert parse_xmeml(str(p)) == [(0, 59), (59, 96)]          # 첫 트랙만, 길이 0 인 항목은 뺀다


def test_robust_step_ignores_motion():
    """조명 변화는 잡고, 화면이 움직인 것은 조명 변화로 보지 않는다."""
    import numpy as np
    from balance.analysis.measure import robust_step
    rng = np.random.default_rng(5)
    base = np.exp(rng.normal(0, 0.8, (27, 48))).astype(np.float32)
    img = np.kron(base, np.ones((10, 10), np.float32)) * 0.1                 # 270x480, 블록마다 밝기가 다른 화면
    assert abs(robust_step(img, img * 1.5) - np.log2(1.5)) < 0.01           # 전체 조명 변화
    assert robust_step(img, np.roll(img, 37, axis=1)) == 0.0                # 팬: 조명은 그대로
    lamp = np.ones_like(img)
    lamp[:, :300] = np.linspace(2.0, 1.2, 300)[None, :]                      # 한쪽 조명만 밝아짐
    assert robust_step(img, img * lamp) > 0.2


def test_face_skin_measure():
    """얼굴 전체에서 잰 스킨 값이 함께 나오고, 고르게 비춘 얼굴에서는 볼 패치와 같다."""
    import numpy as np
    from balance.analysis.clip import analyze_clip
    from balance.media.demo_shots import DEMO
    from balance.media.synthetic import SyntheticSource
    shot = DEMO[1][0]
    a, _ = analyze_clip(lambda: SyntheticSource(shot), 10, 40, lambda g: shot.space)
    f = a["faces"][0]
    assert f["rgb_face"] is not None
    w = np.array([0.25, 0.6, 0.15])
    assert abs(np.log2(np.dot(f["rgb_face"], w) / np.dot(f["rgb"], w))) < 0.25
