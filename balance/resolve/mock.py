"""Resolve 스크립팅 API 를 흉내 내는 가짜 객체 (데모 모드, 자동 테스트).

실제 API 와 같은 메서드 이름 · 반환 형태를 쓰므로, 앱은 진짜 Resolve 와 같은 코드 경로로 동작한다.
SetCDL 로 받은 값은 calls 에 쌓아 두어 테스트에서 확인할 수 있다.
"""
from __future__ import annotations

import os

from ..color import spaces
from ..media.demo_shots import DEMO, EDIT_ORDER
from ..media.synthetic import Shot

SCHEME = "synthetic://"
_SHOTS: dict[str, Shot] = {shot.name: shot for shot, *_ in DEMO}

_RESOLVE_NAMES = {
    "slog3_sgamut3cine": "S-Gamut3.Cine/S-Log3", "slog3_sgamut3": "S-Gamut3/S-Log3",
    "logc3_awg3": "ARRI LogC3", "logc4_awg4": "ARRI LogC4", "rec709_g24": "Rec.709 Gamma 2.4",
}


def shot_for(path: str) -> Shot | None:
    return _SHOTS.get(path[len(SCHEME):]) if path.startswith(SCHEME) else None


_CUBES: dict = {}


def _apply_cube(path: str, code):
    """.cube 파일을 읽어 삼선형 보간으로 적용한다 (테스트용)."""
    import numpy as np
    from ..color.lut import apply_table
    if path not in _CUBES:
        rows, size = [], 0
        with open(path, encoding="ascii") as f:
            for line in f:
                if line.startswith("LUT_3D_SIZE"):
                    size = int(line.split()[1])
                elif line[:1].isdigit() or line[:1] == "-":
                    rows.append([float(v) for v in line.split()])
        _CUBES[path] = np.asarray(rows, np.float32).reshape(size, size, size, 3)
    return apply_table(_CUBES[path], code)


class MockGraph:
    #: 진짜 Resolve 처럼, 목록을 새로 읽은 뒤에 알게 된 LUT 만 받는다 (None 이면 검사하지 않는다)
    known_luts: set | None = None

    def __init__(self, labels):
        self.labels = labels
        self.luts: dict[int, str] = {}

    def SetLUT(self, i, path):
        if not 1 <= i <= len(self.labels):
            return False
        if path and MockGraph.known_luts is not None and path not in MockGraph.known_luts:
            return False
        self.luts[i] = path
        return True

    def GetLUT(self, i):
        return self.luts.get(i, "")

    def GetNumNodes(self):
        return len(self.labels)

    def SetNodeEnabled(self, i, on):
        if not 1 <= i <= len(self.labels):
            return False
        self.__dict__.setdefault("enabled", {})[i] = bool(on)
        return True

    def GetNodeLabel(self, i):
        return self.labels[i - 1] if 1 <= i <= len(self.labels) else ""


class MockColorGroup:
    def __init__(self, name):
        self._name = name

    def GetName(self):
        return self._name


class MockMediaPoolItem:
    def __init__(self, shot: Shot):
        self.shot = shot

    def GetName(self):
        return self.shot.name

    def GetUniqueId(self):
        return f"mpi-{self.shot.name}"

    def GetClipProperty(self, name=None):
        tag = self.shot.tagged or self.shot.space
        props = {"Type": "Video", "File Path": SCHEME + self.shot.name, "File Name": self.shot.name + ".mov",
                 "FPS": f"{self.shot.fps:.3f}", "Frames": str(self.shot.n_frames), "Data Level": "Auto",
                 "Input Color Space": _RESOLVE_NAMES.get(tag, spaces.SPACES[tag].label), "Proxy Media Path": ""}
        return props if name is None else props.get(name, "")


class MockTimelineItem:
    def __init__(self, uid, shot, start, dur, src_in, group, labels, track=1):
        self.uid, self.shot, self.start, self.dur, self.src_in = uid, shot, start, dur, src_in
        self.group, self.graph, self.track = group, MockGraph(labels), track
        self.mpi = MockMediaPoolItem(shot)
        self.cdl: dict | None = None
        self.calls: list[dict] = []

    def GetName(self):
        return self.shot.name

    def GetUniqueId(self):
        return self.uid

    def GetStart(self, *_):
        return self.start

    def GetEnd(self, *_):
        return self.start + self.dur

    def GetDuration(self, *_):
        return self.dur

    def GetLeftOffset(self, *_):
        return self.src_in

    def GetSourceStartFrame(self):
        return self.src_in

    def GetSourceEndFrame(self):
        return self.src_in + self.dur

    def GetMediaPoolItem(self):
        return self.mpi

    def GetClipEnabled(self):
        return True

    def GetClipColor(self):
        return ""

    def GetColorGroup(self):
        return self.group

    def AssignToColorGroup(self, group):
        self.group = group
        return True

    def GetNodeGraph(self, *args):
        if args and args[0] == 0:
            return False                 # 실제 API 도 0 을 주면 False 를 돌려준다
        return self.graph

    def SetCDL(self, cdl):
        idx = int(cdl.get("NodeIndex", 0))
        if not 1 <= idx <= self.graph.GetNumNodes():
            return False
        self.cdl = dict(cdl)
        self.__dict__.setdefault("cdls", {})[idx] = dict(cdl)
        self.calls.append(dict(cdl))
        return True


class MockTimeline:
    def __init__(self, name, items, fps=24.0, start_frame=86400):
        self.name, self.items, self.fps, self.start_frame = name, items, fps, start_frame
        self.playhead = None

    def GetName(self):
        return self.name

    def GetUniqueId(self):
        return f"tl-{self.name}"

    def GetSetting(self, key=None):
        return {"timelineFrameRate": str(self.fps), "timelineDropFrameTimecode": "0"}.get(key, "")

    def GetStartFrame(self):
        return self.start_frame

    def GetTrackCount(self, kind):
        return 1 if kind == "video" else 0

    def GetIsTrackEnabled(self, kind, idx):
        return True

    def GetItemListInTrack(self, kind, idx):
        return list(self.items) if kind == "video" and idx == 1 else []

    def GetCurrentTimecode(self):
        if self.playhead:
            return self.playhead
        f = self.start_frame
        b = int(round(self.fps))
        return f"{f // b // 3600:02d}:{f // b // 60 % 60:02d}:{f // b % 60:02d}:{f % b:02d}"

    def SetCurrentTimecode(self, tc):
        self.playhead = tc
        try:
            hh, mm, ss, ff = (int(v) for v in tc.replace(";", ":").split(":"))
        except ValueError:
            return False
        self.frame = ((hh * 60 + mm) * 60 + ss) * int(round(self.fps)) + ff
        for it in self.items:
            if it.GetStart() <= self.frame < it.GetStart() + it.GetDuration():
                self.current_item = it
        return True


class MockProject:
    def __init__(self, name, timeline, settings, others=(), lut_root=None):
        self.name, self.timeline, self.settings = name, timeline, settings
        self.timelines = [timeline, *others]
        self.lut_root = lut_root
        MockGraph.known_luts = set() if lut_root is not None else None

    def GetColorGroupsList(self):
        return list(self.__dict__.setdefault("color_groups", []))

    def AddColorGroup(self, name):
        g = MockColorGroup(name)
        self.__dict__.setdefault("color_groups", []).append(g)
        return g

    def RefreshLUTList(self):
        if self.lut_root is not None:
            import os
            MockGraph.known_luts = {os.path.relpath(os.path.join(d, f), self.lut_root).replace("\\", "/")
                                    for d, _, fs in os.walk(self.lut_root) for f in fs if f.endswith(".cube")}
        return True

    def GetTimelineCount(self):
        return len(self.timelines)

    # 노드 점검용: 재생헤드에 있는 클립의 CDL 을 흉내 내 스틸을 만든다
    node_linear, lum_mix, node_dead = True, 0.0, False
    finish_look = os.environ.get("BALANCE_DEMO_LOOK") == "1"      # 데모에서 마지막 다듬기를 눈으로 볼 때
    render_shots = os.environ.get("BALANCE_DEMO_LOOK") == "1"     # 스틸에 실제 컷의 프레임을 그린다
    trim_display = False                                          # TRIM 노드가 출력 변환 뒤에 있는 구성
    ofx_look = False                                              # LOOK 노드가 필름 에뮬레이션 OFX 처럼 출력 변환까지 하는 구성

    def ExportCurrentFrameAsStill(self, path):
        """재생헤드 프레임을 그려 내보낸다. 노드 순서: EXPOSURE(리니어 게인) → 룩 → TRIM(CDL, LUT) → 출력 변환 → 그레인.
        finish_look 이 켜져 있으면 컷마다 블랙 · 화이트 · 블랙의 색 · 채도 · 하이라이트 · 노이즈가 조금씩 다르다."""
        import cv2
        import numpy as np
        item = getattr(self.timeline, "current_item", None)
        frame = int(getattr(self.timeline, "frame", 0))
        graph = getattr(item, "graph", None)
        labels = [lb.lower() for lb in getattr(graph, "labels", [])]
        cdls = getattr(item, "cdls", None) or {}

        def node(name):
            return cdls.get(labels.index(name) + 1, {}) if name in labels else {}

        def vec(cdl, key, default):
            return np.array([float(v) for v in cdl.get(key, default).split()])

        cdl = node("exposure") if labels else (getattr(item, "cdl", None) or {})
        trim = node("trim")
        look = bool(getattr(self, "finish_look", False))
        seed = sum(ord(ch) for ch in str(getattr(item, "uid", "")))
        slope = vec(cdl, "Slope", "1 1 1")
        if self.node_dead:
            slope = np.ones(3)
        peak = (0.5, 0.5, 0.75, 1.5)[seed % 4] if look else 1.0           # 하이라이트가 유난히 센 컷
        shot = getattr(item, "shot", None)
        if self.render_shots and shot is not None:
            # 실제 컷의 프레임을 그린다 (데모 · 썸네일 테스트). 노출 노드의 게인은 아래에서 곱한다
            from ..media.synthetic import SyntheticSource
            src_frame = int(getattr(item, "src_in", 0)) + max(0, frame - int(item.GetStart()))
            code0 = SyntheticSource(shot).read(src_frame, 480)
            x = np.maximum(spaces.to_dwg_linear(code0, shot.tagged or shot.space), 0.0)
        else:
            x = np.linspace(0.0, 1.0, 320)[None, :, None] ** 2.2 * 0.9 * peak * np.ones((180, 1, 3)) * np.array([1.0, 0.8, 0.7])
        if look and not (self.render_shots and shot is not None):
            # 아래쪽 띠: 채도가 높은 색 네 가지. 컷마다 세기가 다르다 (LED · 의상)
            satk = (0.5, 0.8, 1.0, 1.6, 2.4)[seed % 5]
            base = np.array([[0.30, 0.05, 0.05], [0.05, 0.08, 0.40], [0.30, 0.04, 0.30], [0.05, 0.30, 0.08]])
            for n, col in enumerate(base):
                g = col.mean()
                x[130:, n * 80:(n + 1) * 80] = np.maximum(g + (col - g) * satk, 0.002)
        log = lambda v: np.clip(0.0754 * np.log2(v + 0.0075) + 0.5327, 0, 1)        # noqa: E731
        if self.node_linear:
            y = x * slope
            if self.lum_mix:                         # 휘도를 지키도록 다른 채널을 내린다
                w = np.array([0.2126, 0.7152, 0.0722])
                m = slope.min()                      # 세 채널을 함께 올린 몫은 그대로, 채널 차이만 보정한다
                y = y * (1 - self.lum_mix + self.lum_mix * m * (x @ w)[..., None] / np.maximum((y @ w)[..., None], 1e-6))
            code = log(y)
        else:
            code = np.clip(log(x) * slope, 0, 1)
        if look:
            lift, crush = (seed % 5) * 0.004, 1.0 + (seed % 3 - 1) * 0.02
            cast = np.array([[0, 0, 0], [0.004, 0, 0], [0, 0, 0.005], [-0.002, 0.003, 0]], float)[(seed // 2) % 4]
            con = (1.0, 0.88, 1.12, 1.0)[(seed // 3) % 4]                      # 컷마다 다른 미드톤 대비
            code = 0.45 + (code - 0.45) * con
            code = code * crush + lift + cast
        enabled_ = getattr(graph, "enabled", None) or {}
        on = lambda name: name in labels and enabled_.get(labels.index(name) + 1, True)      # noqa: E731
        if self.ofx_look:
            adj = graph.luts.get(labels.index("adj") + 1, "") if "adj" in labels else ""
            if adj and self.lut_root is not None:
                code = _apply_cube(os.path.join(str(self.lut_root), adj), np.clip(code, 0, 1))
            if on("look"):
                # 필름 에뮬레이션: 바닥(화면 3.3%)이 평평하게 눌리고 위로 갈수록 가팔라진다 (사용자의 OFX 를 재서 흉내 냄)
                lin = np.maximum(2.0 ** ((code - 0.5327) / 0.0754) - 0.0075, 0)
                base = np.clip(lin / (lin + 0.6) * 1.6, 0, 1.6) ** (1 / 2.4)
                img = 0.033 + 1.49 * np.maximum(base - 0.15, 0) ** 2.08
            else:
                img = code                                              # LOOK 을 끄면 로그가 그대로 나온다
            lut_t = graph.luts.get(labels.index("trim") + 1, "") if "trim" in labels else ""
            if on("trim") and lut_t and self.lut_root is not None:
                img = _apply_cube(os.path.join(str(self.lut_root), lut_t), np.clip(img, 0, 1))
            if look:
                var = (0.002 + (seed % 4) * 0.002) ** 2
                rng = np.random.default_rng(seed * 100003 + frame)
                img = img + rng.normal(0.0, np.sqrt(var), img.shape[:2])[..., None]
            out = (np.clip(img, 0, 1)[:, :, ::-1] * 65535 + 0.5).astype(np.uint16)
            return bool(cv2.imencode(os.path.splitext(str(path))[1] or ".png", out)[1].tofile(str(path)) is None)
        lut_path = graph.luts.get(labels.index("trim") + 1, "") if "trim" in labels else ""
        cube = os.path.join(str(self.lut_root), lut_path) if lut_path and self.lut_root is not None else None
        if not self.trim_display:
            code = np.clip(code * vec(trim, "Slope", "1 1 1") + vec(trim, "Offset", "0 0 0"), 0, 1)      # TRIM 의 CDL (타임라인 로그)
            if cube:
                code = _apply_cube(cube, code)                                                          # TRIM 의 LUT
        lin = 2.0 ** ((code - 0.5327) / 0.0754) - 0.0075
        img = np.clip(np.maximum(lin, 0) / (np.maximum(lin, 0) + 0.6) * 1.6, 0, 1) ** (1 / 2.4)
        if self.trim_display:                                   # 수동 CST 구성: TRIM 이 출력 변환 뒤에 있다
            img = np.clip(img * vec(trim, "Slope", "1 1 1") + vec(trim, "Offset", "0 0 0"), 0, 1)
            if cube:
                img = _apply_cube(cube, img)
        if look:
            # 원본 노이즈 + 켜져 있는 그레인 노드 (라벨이 grain 으로 시작. 뒤에 있는 노드일수록 세다)
            enabled = getattr(graph, "enabled", None) or {}
            grains = [i + 1 for i, lb in enumerate(labels) if lb.startswith("grain")]
            var = (0.002 + (seed % 4) * 0.002) ** 2
            if any(enabled.get(i + 1, True) for i, lb in enumerate(labels) if lb.startswith("nr")):
                var *= 0.1                                   # NR (Neat Video) 이 켜져 있으면 원본 노이즈가 준다
                self.nr_renders = getattr(self, "nr_renders", 0) + 1
            for k, idx in enumerate(grains):
                if enabled.get(idx, True):
                    var += (0.004 * (k + 1)) ** 2
            rng = np.random.default_rng(seed * 100003 + frame)
            img = img + rng.normal(0.0, np.sqrt(var), img.shape[:2])[..., None]
        out = (np.clip(img, 0, 1)[:, :, ::-1] * 65535 + 0.5).astype(np.uint16)
        return bool(cv2.imencode(os.path.splitext(str(path))[1] or ".png", out)[1].tofile(str(path)) is None)

    def GetTimelineByIndex(self, i):
        return self.timelines[i - 1] if 1 <= i <= len(self.timelines) else None

    def SetCurrentTimeline(self, tl):
        if tl not in self.timelines:
            return False
        self.timeline = tl
        return True

    def GetName(self):
        return self.name

    def GetUniqueId(self):
        return f"prj-{self.name}"

    def GetCurrentTimeline(self):
        return self.timeline

    def GetSetting(self, key=None):
        return self.settings.get(key, "")


class _PM:
    def __init__(self, project):
        self.project = project

    def GetCurrentProject(self):
        return self.project


class MockResolve:
    def __init__(self, project):
        self.project = project
        self.page = "edit"

    def GetCurrentPage(self):
        return self.page

    def OpenPage(self, name):
        self.page = name
        return True

    def GetProductName(self):
        return "DaVinci Resolve Studio (데모)"

    def GetVersion(self):
        return [20, 2, 0, 0, ""]

    def GetVersionString(self):
        return "20.2"

    def GetProjectManager(self):
        return _PM(self.project)


def demo_resolve(lut_root=None) -> MockResolve:
    """28컷짜리 데모 타임라인. 한 컷은 일부러 EXPOSURE 노드 없이, 한 컷은 MATCH 노드 없이 둔다."""
    groups: dict[str, MockColorGroup] = {}
    items = []
    pos = 86400
    for n, k in enumerate(EDIT_ORDER):
        shot, gname, _isref, dur = DEMO[k]
        grp = groups.setdefault(gname, MockColorGroup(gname)) if gname else None
        labels = ["NR", "EXPOSURE", "MATCH", "ADJ", "LOOK", "TRIM", "Grain"]
        if shot.name == "A007C006_241105_R1AB":
            labels = ["MATCH", "LOOK", "Grain"]
        elif shot.name == "C001C002_241104_A35X":
            labels = ["NR", "EXPOSURE", "LOOK"]
        items.append(MockTimelineItem(f"ti-{n + 1:03d}", shot, pos, dur, 10, grp, labels))
        pos += dur
    tl = MockTimeline("MV_Edit_v07_color", items)
    prj = MockProject("데모 프로젝트", tl, {
        "colorScienceMode": "davinciYRGBColorManagedv2", "colorSpaceTimeline": "DaVinci WG/Intermediate",
        "timelineFrameRate": "24"}, others=[_teaser()], lut_root=lut_root)
    return MockResolve(prj)


def _teaser() -> MockTimeline:
    """같은 소스를 쓰는 티저 타임라인: 그대로 쓴 컷, 짧게 자른 컷, 본편에 없는 구간, 노드 없는 컷."""
    plan = [(1, 10, None), (2, 14, 12), (4, 10, None), (11, 16, 10), (20, 10, 20), (19, 10, None), (3, 60, 8), (15, 10, None)]
    items, pos = [], 86400
    for n, (k, src_in, dur) in enumerate(plan):
        shot, _g, _r, full = DEMO[k]
        dur = dur or full
        labels = ["EXPOSURE", "MATCH", "LOOK"] if n != 5 else ["LOOK"]
        items.append(MockTimelineItem(f"tz-{n + 1:03d}", shot, pos, dur, src_in, None, labels))
        pos += dur
    return MockTimeline("MV_Teaser_v03", items)


def demo_refs() -> dict[str, str]:
    """데모에서 미리 지정해 두는 그룹별 레퍼런스 (그룹 이름 → 클립 이름)."""
    return {g: shot.name for shot, g, isref, _ in DEMO if isref and g}
