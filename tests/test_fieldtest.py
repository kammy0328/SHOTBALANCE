"""현장 테스트 도구: 편집 XML 읽기."""
from balance.fieldtest import parse_xmeml


def test_parse_xmeml(tmp_path):
    p = tmp_path / "e.xml"
    p.write_text('<xmeml version="4"><sequence><name>t</name><media><video><track>'
                 '<clipitem><in>0</in><out>59</out></clipitem><clipitem><in>59</in><out>96</out></clipitem>'
                 '<clipitem><in>96</in><out>96</out></clipitem></track><track><clipitem><in>5</in><out>9</out></clipitem></track>'
                 '</video></media></sequence></xmeml>', encoding="utf-8")
    assert parse_xmeml(str(p)) == [(0, 59), (59, 96)]          # 첫 트랙만, 길이 0 인 항목은 뺀다
