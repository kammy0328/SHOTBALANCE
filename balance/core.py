"""앱의 상태와 동작을 한곳에서 관리한다 (UI · 서버와 분리된 엔진)."""
from __future__ import annotations

import hashlib
from contextlib import ExitStack, contextmanager
import json
import os
import queue
import threading
import time
import uuid
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import numpy as np

from . import APP_NAME, __version__, config
from .analysis import encoding
from .analysis.clip import ANALYSIS_VERSION, Cancelled, analyze_clip
from .analysis.faces import MODEL_URLS, SFACE, YUNET, FaceEngine
from .analysis.match import ShotIn, match_group
from .color import curves, lut, preview, spaces
from .color import tint as tintm
from .color.gamuts import EXPOSURE_W
from .media.decode import RAW_EXT, DecodeError, VideoSource
from .media.synthetic import SyntheticSource
from .resolve import luts, mock
from .resolve.api import ResolveError, ResolveSession, load_resolve
from .store import ProjectStore, new_cut, new_intent

UNDO_DEPTH = 60


PLAYHEAD_POLL = 0.7        # Resolve 재생헤드를 읽는 간격 (초)
PLAYHEAD_SLOW = 4.0        # 재생헤드 아래 컷을 못 읽는 동안 · Resolve 가 느릴 때의 간격
TINT_FACE_SCORE = 0.75     # Resolve 스틸에서 틴트를 잴 얼굴의 최소 검출 점수
SKIN_MIN_Q = 0.25          # 피부톤 비교에 쓰는 얼굴의 최소 품질 (매칭과 같은 기준)
SKIN_FLAG = 2.0            # 같은 인물 피부가 WB 버튼 이만큼 다르면 카드에 표시
SKIN_MIN_FIX = 0.5         # 이보다 작은 차이는 맞추지 않는다 (얼굴 측정의 흔들림)
SKIN_PASSES = 6            # 피부톤 맞추기에서 여러 컷을 서로 맞출 때 되풀이하는 횟수


class Worker(threading.Thread):
    """작업을 순서대로 처리하는 단일 스레드. Resolve 호출은 전부 여기서 한다."""

    def __init__(self, name: str):
        super().__init__(name=name, daemon=True)
        self.q: queue.Queue = queue.Queue()
        self.start()

    def submit(self, fn: Callable, *args) -> None:
        self.q.put((fn, args))

    def run(self) -> None:
        while True:
            fn, args = self.q.get()
            if fn is None:
                return
            try:
                fn(*args)
            except Exception as e:  # noqa: BLE001
                print(f"[{self.name}] {type(e).__name__}: {e}")

    def stop(self) -> None:
        self.q.put((None, ()))


def wb_from_intent(temp: float, tint: float) -> np.ndarray:
    """의도 버튼(따뜻하게/차갑게, 그린/마젠타) → 중성 회색의 노출을 보존하는 채널 게인."""
    k = config.WB_STEP
    wb = np.array([2.0 ** (k * temp + 0.5 * k * tint), 2.0 ** (-k * tint), 2.0 ** (-k * temp + 0.5 * k * tint)])
    return wb / float(wb @ EXPOSURE_W.astype(np.float64))


def cdl_values(total: dict, mode: str) -> tuple[tuple, tuple]:
    """(Slope, Offset). linear_gain 은 Gamma=Linear 노드의 Gain 과 Offset, di_offset 은 DI 노드의 Offset."""
    if mode == "di_offset":
        gain = (2.0 ** total["exp"]) * np.asarray(total["wb"], np.float64)
        off = curves.DI_C * np.log2(np.maximum(gain, 1e-6))
        return (1.0, 1.0, 1.0), tuple(round(float(v), 6) for v in off)
    return tuple(round(float(v), 6) for v in total["slope"]), tuple(round(float(v), 6) for v in total["offset"])


class Engine:
    def __init__(self, notify: Callable[[dict], None] | None = None, data_root: Path | None = None,
                 workers: int | None = None):
        self._notify = notify or (lambda e: None)
        self.lock = threading.RLock()
        self.root = Path(data_root) if data_root else config.data_dir()
        self.cache = (Path(data_root) / "cache") if data_root else config.cache_dir()
        (self.cache / "thumbs").mkdir(parents=True, exist_ok=True)
        self.session: ResolveSession | None = None
        self.store: ProjectStore | None = None
        self.cuts: list[dict] = []
        self.by_key: dict[str, list[dict]] = {}
        self.conn: dict = {"status": "disconnected", "message": "", "demo": False}
        self.job: dict | None = None
        self.suggestions: list[list[str]] = []     # 그룹 제안 (저장하지 않는다)
        self.last_check: dict | None = None
        self.last_finish: dict | None = None       # 마지막 다듬기 결과 (저장하지 않는다)
        self.last_grain: dict | None = None        # 그레인 맞추기 결과 (저장하지 않는다)
        self.last_qc: dict | None = None           # 검수 결과 (저장하지 않는다)
        self.last_shadow: dict | None = None       # 암부 디테일 결과 (저장하지 않는다)
        self.clipboard: dict | None = None         # 복사한 컷의 값 (Ctrl+C)
        self.drift: dict[str, list[str]] = {}      # Resolve 에서 읽어 보니 ShotBalance 와 다른 노드 {컷 id: [노드…]}
        self.last_diag: dict | None = None         # 연동 점검 결과
        self.drift_at = 0.0
        self.thumb_epoch = 0                       # 썸네일 다시 불러오기: 브라우저 캐시를 버리게 한다
        self.version = 0
        self.undo_stack: list[dict] = []
        self.redo_stack: list[dict] = []
        self.quick: dict[str, str] = {}
        self.failed_writes: set[str] = set()
        self.timelines: list[dict] = []
        self.lut_root: Path = luts.master_dir()
        self.lut_error: str | None = None
        self.failed_luts: set[str] = set()
        self.faces = FaceEngine(config.model_dirs())
        self.rworker = Worker("resolve")
        self.n_workers = workers or int(np.clip((os.cpu_count() or 4) // 2, 1, 4))
        self._flush_timer: threading.Timer | None = None
        self._apply_pending = False
        # Resolve 재생헤드 따라가기: 재생헤드 아래 컷이 바뀌면 UI 가 그 컷을 고른다
        self.has_viewer: Callable[[], bool] = lambda: True     # 서버가 UI 가 붙어 있는지 알려 준다
        self.playhead = {"id": None, "seq": 0}
        self._ph_cut: str | None = None            # 마지막으로 본 재생헤드 아래 컷 (None: 다음 번은 조용히 기록만)
        self._goto_cut: str | None = None          # ShotBalance 가 재생헤드를 옮겨 놓은 컷
        self._goto_at = 0.0
        self._ph_miss = 0
        self._ph_next = 0.0
        self._tint_cache: dict[str, tuple] = {}
        self._ph_stop = threading.Event()
        threading.Thread(target=self._playhead_loop, name="playhead", daemon=True).start()

    # ============================================================ 이벤트/저장
    def _bump(self, save: bool = True) -> None:
        with self.lock:
            self.version += 1
            v = self.version
            if self.job is not None:
                self._ph_cut = None                 # 작업이 재생헤드를 옮긴다: 끝난 뒤 그 자리는 사용자가 고른 것이 아니다
            if save and self.store is not None:
                self.store.touch()
                if self._flush_timer is not None:
                    self._flush_timer.cancel()
                self._flush_timer = threading.Timer(0.6, self._flush)
                self._flush_timer.daemon = True
                self._flush_timer.start()
        self._notify({"type": "state", "version": v})

    def _flush(self) -> None:
        with self.lock:
            if self.store is not None:
                self.store.flush()

    def _toast(self, text: str, level: str = "info") -> None:
        self._notify({"type": "toast", "level": level, "text": text})

    UNDO_MERGE_SECS = 1.5

    def _push_undo(self, tag: str | None = None) -> None:
        """되돌리기 지점을 만든다. tag 가 같은 조작이 UNDO_MERGE_SECS 안에 이어지면 (버튼을 누르고 있거나 연달아 누름)
        한 단계로 묶는다: Ctrl+Z 한 번에 그 조작 전체가 되돌려진다."""
        if self.store is None:
            return
        now = time.time()
        last_tag, last_at = getattr(self, "_undo_tag", None), getattr(self, "_undo_at", 0.0)
        self._undo_tag, self._undo_at = tag, now
        if tag is not None and tag == last_tag and now - last_at < self.UNDO_MERGE_SECS and self.undo_stack:
            self.redo_stack.clear()
            return
        self.undo_stack.append(self.store.snapshot())
        del self.undo_stack[:-UNDO_DEPTH]
        self.redo_stack.clear()

    # ================================================================ 연결
    def connect(self, demo: bool = False) -> None:
        with self.lock:
            self.conn = {"status": "connecting", "message": "", "demo": demo}
        self._bump(save=False)
        self.rworker.submit(self._connect, demo)

    def _connect(self, demo: bool) -> None:
        try:
            lut_root = (self.root / "demo" / "LUT") if demo else luts.master_dir()
            resolve = mock.demo_resolve(lut_root) if demo else load_resolve()
            session = ResolveSession(resolve)
            info = session.describe()
            store = ProjectStore((self.root / "demo") if demo else (self.root / "projects"), info["project"], info["project_id"])
            session.match_label = store.settings["match_label"]
            cuts = session.scan(store.settings["node_label"])
            timelines = session.timelines()
        except ResolveError as e:
            with self.lock:
                self.conn = {"status": "error", "message": str(e), "demo": demo}
            self._bump(save=False)
            return
        except Exception as e:  # noqa: BLE001
            with self.lock:
                self.conn = {"status": "error", "message": f"연결 중 오류: {type(e).__name__}: {e}", "demo": demo}
            self._bump(save=False)
            return
        with self.lock:
            self._flush()
            self.session, self.store = session, store
            self.lut_root, self.lut_error = lut_root, None
            self.failed_luts.clear()
            self.timelines = timelines
            self.conn = {"status": "demo" if demo else "connected", "message": "", "demo": demo, **info}
            self.undo_stack.clear()
            self.redo_stack.clear()
            self.quick.clear()
            self.failed_writes.clear()
            self._set_cuts(cuts)
            if demo and not store.groups:
                self._import_groups("resolve")
                refs = mock.demo_refs()
                for g in store.groups.values():
                    name = refs.get(g["name"])
                    g["ref"] = next((c["key"] for c in self.cuts if c["name"] == name), None)
                dark = next((c["key"] for c in self.cuts if c["name"].startswith("A003C022")), None)
                if dark:                                  # 의도된 실루엣 컷은 미리 제외해 둔다
                    store.cut(dark)["excluded"] = True
        self._bump()
        self._start_quick_thumbs()
        self._schedule_apply()

    def rescan(self) -> None:
        self.rworker.submit(self._rescan)

    def _rescan(self) -> None:
        if self.session is None or self.store is None:
            return
        try:
            info = self.session.describe()
            if info["project_id"] != self.conn.get("project_id"):
                self._connect(bool(self.conn.get("demo")))      # 다른 프로젝트가 열렸다: 처음부터 다시
                return
            self.session.match_label = self.store.settings["match_label"]
            cuts = self.session.scan(self.store.settings["node_label"])
            timelines = self.session.timelines()
        except ResolveError as e:
            self._toast(str(e), "error")
            return
        with self.lock:
            self.conn.update(info)
            self.timelines = timelines
            self._set_cuts(cuts)
            self.drift = {}
        self._bump()
        self._start_quick_thumbs()
        self._schedule_apply()
        self.check_sync()                                   # Resolve 에 걸린 LUT 가 ShotBalance 와 같은지

    def _set_cuts(self, cuts: list[dict]) -> None:
        for c in cuts:
            path = c["src_path"]
            if path.startswith(mock.SCHEME):
                c["media_ok"], c["media_note"] = True, None
                continue
            ext = os.path.splitext(path)[1].lower()
            if "[" in os.path.basename(path) or "%" in os.path.basename(path):
                c["media_ok"], c["media_note"] = False, "이미지 시퀀스는 아직 직접 읽지 못합니다"
            elif os.path.isfile(path) and ext not in RAW_EXT:
                c["media_ok"], c["media_note"] = True, None
            elif c.get("proxy_path") and os.path.isfile(c["proxy_path"]):
                c["media_ok"], c["media_note"] = True, "프록시로 분석"
                c["src_path"] = c["proxy_path"]
            elif ext in RAW_EXT:
                c["media_ok"], c["media_note"] = False, f"{RAW_EXT[ext]}: 프록시를 연결하면 분석됩니다"
            else:
                c["media_ok"], c["media_note"] = False, "원본 파일을 찾을 수 없습니다"
        # 같은 소스 구간을 여러 번 쓴 컷은 기본으로 값을 함께 쓴다. '따로 보정' 한 컷만 자기 키(…#id)를 쓴다
        split = set(self.store.data.get("split") or [])
        for c in cuts:
            base = c.get("base_key") or c["key"].split("#", 1)[0]
            c["base_key"] = base
            c["key"] = f"{base}#{hashlib.sha1(c['id'].encode()).hexdigest()[:6]}" if c["id"] in split else base
        self.cuts = cuts
        self.by_key = {}
        for c in cuts:
            self.by_key.setdefault(c["key"], []).append(c)
            self.store.cut(c["key"])
        # 그룹의 레퍼런스가 이 타임라인에 없으면 그대로 두되, 매칭 때는 중앙값으로 처리된다

    # ============================================================ 색공간
    # 필름 에뮬레이션 · 출력 변환을 하는 OFX 로 보는 도구 이름 (GetToolsInNode 가 돌려주는 이름의 일부, 소문자)
    _LOOK_TOOLS = ("film", "dehancer", "filmconvert", "cineprint", "genesis", "kodak", "fuji", "print", "emulation",
                   "look", "colourlab", "colorlab", "ravengrade")

    def _cm(self, cut: dict) -> dict:
        """수동 컬러 매니지먼트 구성을 알아낸다 (프로젝트가 RCM 이 아니고, 노드에 Color Space Transform 이 있거나
        라벨이 IDT · CST 인 노드가 있을 때). idt: 입력 변환 노드, odt: 화면으로 내보내는 노드 (출력 CST 나 필름 룩 OFX)."""
        labels, tools = cut.get("labels") or [], cut.get("tools") or []
        st = self.store.settings if self.store else config.DEFAULT_SETTINGS
        cst = [i + 1 for i, t in enumerate(tools) if any("color space transform" in x or "colour space transform" in x for x in t)]
        named = [i + 1 for i, lb in enumerate(labels) if lb.startswith(("idt", "cst", "input cst", "dwg", "in cst"))]
        idt = (cst or named or [None])[0]
        look = st["look_label"].strip().lower()
        odt_named = [i + 1 for i, lb in enumerate(labels) if lb.startswith(("odt", "out cst", "output", look))]
        odt_tool = [i + 1 for i, t in enumerate(tools) if any(any(k in x for k in self._LOOK_TOOLS) for x in t)]
        odt_cst = [i for i in cst if idt is not None and i > idt]
        odt = ((odt_cst or odt_named or odt_tool) or [None])[-1] if idt is not None else None
        manual = idt is not None and not self.conn.get("rcm")
        exp = cut.get("node_index")
        return dict(manual=manual, idt=idt, odt=odt, by="tool" if cst else ("label" if named else None),
                    exposure_before_idt=bool(manual and exp is not None and exp < idt))

    # 노드의 순서 (앞에서 뒤로). 컷에 있는 것끼리만 순서를 본다
    ROLE_ORDER = ("nr", "idt", "exposure", "match", "adj", "look", "trim", "grain")
    ROLE_NAME = {"nr": "NR", "idt": "IDT (CST)", "exposure": "EXPOSURE", "match": "MATCH", "adj": "ADJ", "look": "LOOK",
                 "trim": "TRIM", "grain": "Grain"}

    def _roles(self, cut: dict) -> dict:
        """컷의 노드 중 ShotBalance 가 다루는 것의 번호 {역할: [번호…]}."""
        st = self.store.settings
        labels = cut.get("labels") or []
        exact = lambda name: [i + 1 for i, lb in enumerate(labels) if lb == st[name].strip().lower()]      # noqa: E731
        prefix = lambda name: [i + 1 for i, lb in enumerate(labels) if lb.startswith(st[name].strip().lower())]  # noqa: E731
        cm = self._cm(cut)
        look = prefix("look_label") or ([cm["odt"]] if cm["manual"] and cm["odt"] else [])
        return dict(nr=prefix("nr_label"), idt=[cm["idt"]] if cm["idt"] else [], exposure=exact("node_label"),
                    match=exact("match_label"), adj=exact("adj_label"), look=look, trim=exact("trim_label"),
                    grain=prefix("grain_label"))

    def _node_check(self, cut: dict) -> list[tuple[str, str, str]]:
        """노드 구성의 문제 (코드, 설명, warn|error). 권장 순서: NR → IDT → EXPOSURE → MATCH → ADJ → LOOK → TRIM → Grain."""
        r = self._roles(cut)
        out: list[tuple[str, str, str]] = []
        name = self.ROLE_NAME
        for role in ("exposure", "match", "adj", "trim"):
            if len(r[role]) > 1:
                out.append((f"dup_{role}", f"라벨이 {name[role]} 인 노드가 {len(r[role])}개 있습니다. 하나만 두세요 (값은 첫 번째에만 씁니다)", "error"))
        first = {k: (v[0] if k != "grain" else min(v)) for k, v in r.items() if v}
        last = {k: max(v) for k, v in r.items() if v}
        present = [k for k in self.ROLE_ORDER if k in first]
        for i, a in enumerate(present):
            for b in present[i + 1:]:
                if last[a] > first[b] and not (a == "look" and b == "trim" and first["trim"] > first["look"]):
                    lvl = "error" if (a, b) in (("idt", "exposure"), ("adj", "look"), ("look", "trim"), ("exposure", "match"),
                                                 ("match", "adj")) else "warn"
                    if a == "nr" and b == "idt":
                        msg = "NR 이 IDT 뒤에 있습니다. Neat Video 는 보통 카메라 원본(IDT 앞)에서 거는 것이 노이즈를 잘 잡습니다"
                    elif a == "idt" and b == "exposure":
                        msg = "EXPOSURE 가 IDT 앞(카메라 로그)에 있습니다. 노출 계산은 IDT 뒤(DWG/Intermediate)를 가정합니다: IDT 뒤로 옮기세요"
                    elif a == "adj" and b == "look":
                        msg = "ADJ 가 LOOK 뒤에 있습니다. 암부 디테일은 LOOK 앞에서 걸어야 합니다"
                    elif a == "look" and b == "trim":
                        msg = "TRIM 이 LOOK 앞에 있습니다. TRIM 은 LOOK 뒤, Grain 바로 앞에 두세요"
                    elif b == "grain":
                        msg = f"Grain 이 {name[a]} 앞에 있습니다. Grain 은 맨 뒤에 두세요"
                    else:
                        msg = f"{name[b]} 가 {name[a]} 앞에 있습니다. 순서: {' → '.join(name[k] for k in present)}"
                    out.append((f"order_{a}_{b}", msg, lvl))
        if r["adj"] and not r["look"]:
            out.append(("adj_no_look", "ADJ 는 있는데 LOOK 노드가 없습니다. 필름 룩 OFX 노드의 라벨을 LOOK 으로 바꾸세요", "warn"))
        if r["look"] and not r["adj"]:
            out.append(("look_no_adj", "LOOK 바로 앞에 ADJ 노드를 만들면 암부 디테일을 쓸 수 있습니다", "info"))
        if self.conn.get("rcm") and r["idt"]:
            out.append(("rcm_and_cst", "프로젝트가 DaVinci 컬러 매니지먼트(RCM)인데 노드에 CST 가 있습니다. 입력 변환이 두 번 걸리지 않는지 확인하세요", "warn"))
        return out

    def _node_summary(self) -> dict:
        """타임라인 전체의 노드 구성 문제를 문제별로 묶는다."""
        by: dict[str, dict] = {}
        for c in self.cuts:
            for code, text, lvl in self._node_check(c):
                it = by.setdefault(code, dict(code=code, text=text, level=lvl, cuts=[], keys=[]))
                it["cuts"].append(c["index"])
                it["keys"].append(c["key"])
        order = {"error": 0, "warn": 1, "info": 2}
        return dict(issues=sorted(by.values(), key=lambda i: (order[i["level"]], -len(i["cuts"]))),
                    labels={k: self.ROLE_NAME[k] for k in self.ROLE_ORDER} | {
                        "nr": self.store.settings["nr_label"], "exposure": self.store.settings["node_label"],
                        "match": self.store.settings["match_label"], "adj": self.store.settings["adj_label"],
                        "look": self.store.settings["look_label"], "trim": self.store.settings["trim_label"],
                        "grain": self.store.settings["grain_label"]},
                    manual=any(self._cm(c)["manual"] for c in self.cuts), rcm=bool(self.conn.get("rcm")))

    def _space_for(self, cut: dict, guess: dict | None = None) -> tuple[str, str]:
        st = self.store.settings
        user = self.store.cuts.get(cut["key"], {}).get("space")
        if user in spaces.SPACES:
            return user, "user"
        managed = bool(self.conn.get("rcm") or self.conn.get("aces"))
        # 색 관리를 하지 않는 프로젝트(DaVinci YRGB, 수동 CST)에서는 클립의 'Input Color Space' 를 Resolve 가 쓰지 않는다.
        # 그런데도 타임라인 색공간(예: Rec.709 Gamma 2.4)이 그대로 들어 있어 믿으면 안 된다
        sid = spaces.from_resolve_name(cut.get("resolve_space")) if managed else None
        if not managed:
            # 클립 메타데이터(감마 메모 · 카메라 기종)로 정한다. IDT 노드의 CST 설정은 API 로 읽을 수 없다
            cam, _why = spaces.from_camera(cut.get("meta"))
            if cam:
                return cam, "camera"
            if guess and guess.get("space") and guess.get("confidence", 0) >= 0.5:
                return guess["space"], "guess"
            return st["default_log"], "default"
        if sid is None and self.conn.get("rcm"):
            # 클립에 따로 정한 값이 없거나('프로젝트 설정 따름', 빈 값) 모르는 이름이면 프로젝트의 입력 색공간을 따른다
            sid = spaces.from_resolve_name(self.conn.get("input_space"))
        if sid:
            return sid, "resolve"
        if guess and guess.get("space") and guess.get("confidence", 0) >= 0.75:
            return guess["space"], "guess"
        return st["default_log"], "default"

    def _analysis(self, key: str) -> dict | None:
        e = self.store.analysis.get(key)
        return e.get("a") if e else None

    def _is_stale(self, key: str) -> bool:
        a = self._analysis(key)
        if a is None:
            return False
        cut = self.by_key.get(key, [None])[0]
        if cut is None:
            return False
        if a.get("version") != ANALYSIS_VERSION or a.get("space") != self._space_for(cut, a.get("guess"))[0]:
            return True
        # 인물 인식 모델이 바뀌면 임베딩을 서로 비교할 수 없다
        return a.get("detector") == "yunet" and a.get("recognizer") not in (None, self.faces.recognizer)

    # ============================================================ 소스
    def _open(self, cut: dict):
        shot = mock.shot_for(cut["src_path"])
        if shot is not None:
            return SyntheticSource(shot)
        return VideoSource(cut["src_path"], cut.get("data_level"))

    def _thumb_name(self, key: str, kind: str = "") -> str:
        """kind: "" 대표 프레임, "q" 분석 전 임시, "h" 컷의 첫 프레임, "t" 컷의 끝 프레임."""
        return hashlib.sha1(key.encode("utf-8")).hexdigest()[:18] + (f"_{kind}" if kind else "") + ".jpg"

    def _start_quick_thumbs(self) -> None:
        with self.lock:
            keys = [k for k, cs in self.by_key.items()
                    if cs[0]["media_ok"] and k not in self.quick and not (self.store.analysis.get(k, {}).get("thumb"))]
        if keys:
            threading.Thread(target=self._quick_thumbs, args=(keys,), daemon=True, name="thumbs").start()

    def _quick_thumbs(self, keys: list[str]) -> None:
        def one(key):
            cut = self.by_key.get(key, [None])[0]
            if cut is None:
                return
            try:
                with self._open(cut) as src:
                    _, code = src.read_fast((cut["src_in"] + cut["src_out"]) // 2, cut["src_in"], 480)
                lin = spaces.to_dwg_linear(code, self._space_for(cut)[0])
                name = self._thumb_name(key, "q")
                (self.cache / "thumbs" / name).write_bytes(preview.thumb_jpeg(lin))
                with self.lock:
                    self.quick[key] = name
            except Exception:  # noqa: BLE001
                return
        last = time.time()
        with ThreadPoolExecutor(max_workers=min(2, self.n_workers), thread_name_prefix="thumb") as ex:
            for _ in ex.map(one, keys):
                if time.time() - last > 0.25:
                    last = time.time()
                    self._bump(save=False)
        self._bump(save=False)

    # ============================================================== 합계
    def _use_flags(self, c: dict) -> tuple[bool, bool, bool, bool]:
        """(노출, WB, 블랙, 채도) 자동값을 쓸지."""
        auto, st = c.get("auto"), self.store.settings
        if not auto or c.get("excluded") or auto.get("method") in ("none", "excluded"):
            return False, False, False, False
        # 신뢰도가 낮은 값도 쓰는 설정. 다만 한계를 넘어 잘린 값은 입력 색공간이 틀렸을 가능성이 커서 쓰지 않는다
        low = bool(st["apply_low"]) and "clamped" not in (auto.get("notes") or [])
        use_exp = c["use_exp"] if c.get("use_exp") is not None else (auto["exp_apply"] or low)
        has_wb = auto.get("wb_method") not in ("none", None)
        use_wb = c["use_wb"] if c.get("use_wb") is not None else (auto["wb_apply"] or (low and has_wb))
        has_black = auto.get("black_method") in ("ref", "floor")
        use_black = c["use_black"] if c.get("use_black") is not None else (auto.get("black_apply") or low)
        # 블랙은 노출을 맞춘 상태를 전제로 한 값이고, 선형 Offset 으로만 정확하게 쓸 수 있다
        use_black = bool(use_black and has_black and use_exp and st["black_enabled"] and st["apply_mode"] == "linear_gain")
        has_sat = auto.get("sat_method") in ("ref", "camera")
        use_sat = c["use_sat"] if c.get("use_sat") is not None else (auto.get("sat_apply") or low)
        use_sat = bool(use_sat and has_sat and use_exp and st["sat_enabled"])
        return bool(use_exp), bool(use_wb and st["wb_enabled"] and has_wb), use_black, use_sat

    def total(self, key: str) -> dict:
        """컷에 최종으로 들어가는 값.
        EXPOSURE 노드:  L' = slope · L + offset  (선형).  slope = 의도 게인 · 자동 게인, offset = 의도 게인 · 블랙 오프셋
        MATCH 노드:     채도 sat (밀도는 설정값)."""
        c = self.store.cuts.get(key) or new_cut()
        if c.get("locked") and c.get("frozen"):
            f = c["frozen"]
            slope = f.get("slope") or [round(float(v) * 2.0 ** f["exp"], 6) for v in f["wb"]]
            return dict(exp=f["exp"], wb=list(f["wb"]), slope=list(slope), offset=list(f.get("offset") or [0.0, 0.0, 0.0]),
                        black=f.get("black", 0.0), sat=f.get("sat", 1.0), con=f.get("con", 1.0), auto_exp=0.0, group_exp=0.0, cut_exp=0.0,
                        use_exp=False, use_wb=False, use_black=False, use_sat=False, locked=True)
        g = self.store.groups.get(c.get("group") or "")
        gi = g["intent"] if g else new_intent()
        ci = c["intent"]
        use_exp, use_wb, use_black, use_sat = self._use_flags(c)
        auto = c.get("auto") or {}
        # 맞춤 강도: 자동값을 얼마나 적용할지. 1 이면 기준 컷과 같게, 0.5 면 차이를 절반만 줄인다
        # (컷마다 다른 조명을 일부러 남기는 작품용). 게인은 스톱 단위로, 오프셋은 선형으로 줄인다
        k = float(g.get("strength", 1.0)) if g else 1.0
        a_exp = k * float(auto.get("exp", 0.0)) if use_exp else 0.0
        a_wb = np.asarray(auto.get("wb", [1, 1, 1]), np.float64) ** k if use_wb else np.ones(3)
        wb = a_wb * wb_from_intent(gi["temp"] + ci["temp"], gi["tint"] + ci["tint"])
        exp = a_exp + gi["exp"] + ci["exp"]
        slope = (2.0 ** exp) * wb
        offset = np.zeros(3)
        if use_black:
            slope = slope * np.asarray(auto.get("black_k", [1, 1, 1]), np.float64) ** k
            offset = (2.0 ** (gi["exp"] + ci["exp"])) * k * np.asarray(auto.get("black_o", [0, 0, 0]), np.float64)
        sat = 2.0 ** (gi.get("sat", 0.0) + ci.get("sat", 0.0))
        if use_sat:
            sat *= float(auto.get("sat", 1.0)) ** k
            if use_wb:                                # 채도를 넣으면 스킨이 제자리에 남도록 게인을 조금 옮긴다
                slope = slope * np.asarray(auto.get("sat_k", [1, 1, 1]), np.float64) ** k
        sat = float(np.clip(sat, lut.SAT_MIN, lut.SAT_MAX))
        con = float(np.clip(2.0 ** (gi.get("con", 0.0) + ci.get("con", 0.0)), lut.CON_MIN, lut.CON_MAX))
        return dict(exp=round(exp, 4), wb=[round(float(v), 5) for v in wb], con=round(con, 4),
                    slope=[round(float(v), 6) for v in slope], offset=[round(float(v), 6) for v in offset],
                    black=round(k * float(auto.get("black", 0.0)), 5) if use_black else 0.0, sat=round(sat, 4),
                    auto_exp=round(a_exp, 4), group_exp=round(gi["exp"], 4), cut_exp=round(ci["exp"], 4),
                    use_exp=use_exp, use_wb=use_wb, use_black=use_black, use_sat=use_sat, locked=False)

    def _cdl(self, key: str) -> tuple:
        return cdl_values(self.total(key), self.store.settings["apply_mode"])

    def _lut(self, key: str) -> str:
        """MATCH 노드에 걸 LUT 의 경로 (Resolve LUT 폴더 기준). 채도가 1 이면 빈 문자열 = LUT 없음."""
        t = self.total(key)
        return "" if lut.is_identity(t["sat"], t["con"]) else luts.rel_path(t["sat"], self.store.settings["density"], t["con"])

    # ====================================================== Resolve 에 쓰기
    def _written(self) -> dict:
        w = self.store.data.setdefault("written", {})
        return w.setdefault(self.conn.get("timeline_id", "?"), {})

    def _written_lut(self) -> dict:
        w = self.store.data.setdefault("written_lut", {})
        return w.setdefault(self.conn.get("timeline_id", "?"), {})

    def _pending(self, cut: dict) -> bool:
        if cut.get("match_index") is not None and self._written_lut().get(cut["id"], "") != self._lut(cut["key"]):
            return True
        if cut.get("node_index") is None:
            return False
        want = [list(v) for v in self._cdl(cut["key"])]
        have = self._written().get(cut["id"])
        if have is None:
            return want != [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]
        return have != want

    def _schedule_apply(self, force: bool = False) -> None:
        with self.lock:
            if self.store is None or self.session is None:
                return
            if not (self.store.settings["auto_apply"] or force):
                return
            if self._apply_pending and not force:
                return
            self._apply_pending = True
        self.rworker.submit(self._apply, force)

    def apply(self, force: bool = False) -> None:
        """Resolve 에 값 쓰기. force 면 이미 쓴 값도 전부 다시 쓴다."""
        with self.lock:
            self._apply_pending = True
        self.rworker.submit(self._apply, True, force)

    def _apply(self, manual: bool = False, rewrite: bool = False, only: set | None = None) -> None:
        with self.lock:
            self._apply_pending = False
            if self.store is None or self.session is None:
                return
            todo, todo_lut = [], []
            for cut in self.cuts:
                if only is not None and cut["key"] not in only:
                    continue
                if cut.get("node_index") is not None:
                    cdl = self._cdl(cut["key"])
                    have = self._written().get(cut["id"])
                    want = [list(v) for v in cdl]
                    if rewrite or (have != want and not (have is None and want == [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])):
                        todo.append((cut, cdl))
                if cut.get("match_index") is not None:
                    path = self._lut(cut["key"])
                    if rewrite or self._written_lut().get(cut["id"], "") != path:
                        todo_lut.append((cut, path))
            density, match_label = self.store.settings["density"], self.store.settings["match_label"]
        ok = fail = 0
        for cut, (slope, offset) in todo:
            done = self.session.write_cdl(cut["id"], self.store.settings["node_label"], slope, offset)
            with self.lock:
                if done:
                    self._written()[cut["id"]] = [list(slope), list(offset)]
                    self.failed_writes.discard(cut["id"])
                    ok += 1
                else:
                    self.failed_writes.add(cut["id"])
                    fail += 1
        ok_lut, fail_lut = self._write_luts(todo_lut, density, match_label, self._written_lut())
        if todo or todo_lut:
            self._bump()
        if fail or fail_lut:
            self._toast(f"{fail + fail_lut}컷은 Resolve 가 값을 받지 않았습니다. 노드 구성을 확인하세요.", "error")
        elif manual and (ok or ok_lut):
            self._toast(f"{len({c['id'] for c, _ in todo} | {c['id'] for c, _ in todo_lut})}컷에 적용했습니다")
        elif manual and not todo and not todo_lut:
            self._toast("이미 모두 적용돼 있습니다")

    def _write_luts(self, todo: list, density: float, label: str, written: dict, items: dict | None = None) -> tuple[int, int]:
        """(컷, LUT 경로) 목록을 MATCH 노드에 건다. LUT 파일이 없으면 만들고 Resolve 에 목록을 다시 읽힌다."""
        if not todo:
            return 0, 0
        created = False
        try:
            for path in {p for _, p in todo if p}:
                sat, con = lut.parse_name(path)
                created = luts.ensure(self.lut_root, sat, density, con)[1] or created
            self.lut_error = None
        except OSError as e:
            if self.lut_error is None:
                self._toast(f"LUT 폴더에 쓸 수 없어 채도 값은 적용하지 못했습니다: {self.lut_root}", "error")
            self.lut_error = f"{type(e).__name__}: {e}"
            with self.lock:
                self.failed_luts.update(c["id"] for c, p in todo if p)
            return 0, 0
        if created:
            self.session.refresh_luts()
        ok = fail = 0
        for cut, path in todo:
            done = self.session.write_lut(cut["id"], label, path, item=(items or {}).get(cut["id"]))
            with self.lock:
                if done:
                    written[cut["id"]] = path
                    self.failed_luts.discard(cut["id"])
                    ok += 1
                else:
                    self.failed_luts.add(cut["id"])
                    fail += 1
        return ok, fail

    def goto(self, cut_id: str, at_start: bool = False) -> None:
        """재생헤드를 컷 가운데로, at_start 면 컷이 시작하는 프레임(경계)으로."""
        if self.session is not None and self.store is not None and self.store.settings["follow_selection"]:
            self._goto_cut, self._goto_at = cut_id, time.time()
            self.rworker.submit(self.session.goto, cut_id, at_start)

    # ============================================================ Resolve 재생헤드 따라가기
    def _playhead_loop(self) -> None:
        while not self._ph_stop.wait(PLAYHEAD_POLL):
            try:
                self._playhead_tick()
            except Exception as e:  # noqa: BLE001
                print(f"[playhead] {type(e).__name__}: {e}")

    def _playhead_tick(self) -> None:
        with self.lock:
            if self.session is None or self.store is None or not self.store.settings.get("follow_playhead", True):
                return
            if self.job is not None or self.conn.get("status") not in ("connected", "demo"):
                self._ph_cut = None                 # 작업이 재생헤드를 옮긴다: 끝난 뒤 그 자리는 고른 것으로 치지 않는다
                return
            if not self.rworker.q.empty() or time.time() - self._goto_at < 1.0 or not self.has_viewer():
                return
            # 재생헤드 아래 컷을 못 읽는 동안(Resolve 가 닫힘 · 다른 타임라인 · 컷 사이 빈 곳)은 천천히 묻는다
            if time.time() < self._ph_next:
                return
        self.rworker.submit(self._poll_playhead)

    def _poll_playhead(self) -> None:
        t0 = time.time()
        cid = self.session.current_cut() if self.session is not None else None
        with self.lock:
            self._ph_miss = 0 if cid is not None else self._ph_miss + 1
            # 못 읽는 일이 이어지거나 한 번 묻는 데 오래 걸리면 (Resolve 가 바쁨) 간격을 늘린다
            slow = self._ph_miss >= 5 or time.time() - t0 > 0.3
            self._ph_next = time.time() + (PLAYHEAD_SLOW if slow else 0.0)
            if cid is None or self.job is not None or cid == self._ph_cut:
                return
            first, self._ph_cut = self._ph_cut is None, cid
            if first or cid == self._goto_cut or not any(c["id"] == cid for c in self.cuts):
                return
            self._goto_cut = None
            self.playhead = {"id": cid, "seq": self.playhead["seq"] + 1}
        self._bump(save=False)

    # ============================================================ 노드 점검
    def check_node(self, key: str) -> None:
        """고른 컷의 노드에 시험 값을 잠깐 써 보고 스틸로 노드 설정을 확인한다 (실험 기능). 끝나면 원래 값으로 되돌린다."""
        with self.lock:
            cut = self.by_key.get(key, [None])[0]
            if self.session is None or self.store is None or cut is None or self.job is not None:
                return
            if cut.get("node_index") is None:
                self._toast(f"{self.store.settings['node_label']} 노드가 없는 컷입니다", "warn")
                return
            label = self.store.settings["node_label"]
            have = self._written().get(cut["id"]) or [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]
        self._toast("노드를 점검합니다. 뷰어가 잠깐 밝아졌다가 돌아옵니다")

        def run():
            from .resolve import check
            tmp = self.cache / "check"
            tmp.mkdir(parents=True, exist_ok=True)
            paths = {}
            try:
                self.session.open_color_page()
                self.session.goto(cut["id"])
                for name, slope in check.TESTS:
                    if not self.session.write_cdl(cut["id"], label, slope, (0.0, 0.0, 0.0)):
                        break
                    time.sleep(0.0 if self.conn.get("demo") else 0.5)        # 뷰어가 다시 그릴 시간
                    p = tmp / f"{name}.png"
                    p.unlink(missing_ok=True)
                    self.session.export_still(p)
                    paths[name] = p
            finally:
                self.session.write_cdl(cut["id"], label, have[0], have[1])    # 무슨 일이 있어도 원래 값으로
            res = check.judge(*(paths.get(n, tmp / "missing") for n, _ in check.TESTS))
            self.last_check = {"key": key, **res}
            self._bump(save=False)
            self._toast(f"{cut['index']:02d}번 컷 노드 점검: {res['text']}", res["level"])

        self.rworker.submit(run)

    # ========================================================= NR 노드
    def _nr_index(self, cut: dict, live: bool = False) -> list[int]:
        """라벨이 NR 라벨로 시작하는 노드 번호 (NR, NR 2, nr_neat …). live 면 지금 Resolve 의 노드에서 (켜고 끌 때)."""
        return self._live_idx(cut, self.store.settings["nr_label"], prefix=True, live=live)

    def _live_idx(self, cut: dict, label: str, prefix: bool = True, live: bool = True) -> list[int]:
        """라벨로 노드 번호를 찾는다. live 면 Resolve 에서 지금 라벨을 읽는다: 스캔한 뒤에 노드를 넣거나 빼도
        엉뚱한 노드를 켜고 끄지 않게. 읽지 못하면 스캔해 둔 라벨로."""
        want = label.strip().lower()
        labels = None
        if live and self.session is not None:
            try:
                labels = self.session.node_labels(cut["id"])
            except Exception:  # noqa: BLE001
                labels = None
        if labels is None:
            labels = cut.get("labels") or []
        return [i + 1 for i, lb in enumerate(labels) if (lb.startswith(want) if prefix else lb == want)]

    def _nr_state(self, key: str) -> bool:
        """ShotBalance 가 마지막으로 정한 NR 상태. 정한 적이 없으면 켜져 있다고 본다 (Resolve 의 노드는 기본으로 켜져 있다).
        Resolve API 에는 노드가 켜져 있는지 읽는 함수가 없다."""
        v = self.store.cuts.get(key, {}).get("nr")
        return True if v is None else bool(v)

    @contextmanager
    def _nr_paused(self, cut: dict, force: bool = False):
        """스틸을 뽑는 동안 NR 노드를 잠깐 끈다 (Neat Video 는 프레임마다 렌더가 오래 걸린다). 끝나면 원래대로."""
        idx = self._nr_index(cut, live=True) if (force or self.store.settings.get("nr_off_stills", True)) else []
        if not idx or not self._nr_state(cut["key"]):
            yield
            return
        for i in idx:
            self.session.set_node_enabled(cut["id"], i, False)
        try:
            yield
        finally:
            for i in idx:
                self.session.set_node_enabled(cut["id"], i, True)

    def _noise_at(self, cut: dict, tmp: Path, wait: float) -> float | None:
        """컷 가운데의 이어진 두 프레임을 스틸로 뽑아 노이즈 (화면 신호의 표준편차)."""
        from .resolve import finish as fin
        out = []
        for tag, off in (("n0", 0), ("n1", 1)):
            if not self.session.goto_frame(cut["id"], off):
                return None
            _, p = self._shoot(tmp, tag, wait)
            if p is None:
                return None
            out.append(p)
        return fin.noise(*out)

    def nr_measure(self, keys=None) -> None:
        """NR 을 켤지 정하려고 그레이딩된 화면의 노이즈를 잰다 (NR 은 끈 채로, 컷당 스틸 2장).
        원본에서 잰 노이즈와 달리 섀도를 들어 올리거나 대비를 세워 커진 노이즈까지 잡힌다."""
        with self.lock:
            if self.session is None or self.store is None or self.job is not None:
                if self.job is not None and self.store is not None:
                    self._toast("다른 작업이 끝난 뒤에 다시 눌러 주세요", "warn")
                return
            cuts = [c for c in self.cuts if self._nr_index(c) and (keys is None or c["key"] in keys)]
            if not cuts:
                self._toast(f"라벨이 {self.store.settings['nr_label']} (으)로 시작하는 노드가 있는 컷이 없습니다", "warn")
                return
            self.job = {"kind": "nr", "total": len(cuts), "done": 0, "active": [], "cancel": False, "groups": [], "started": time.time()}
        self._bump(save=False)
        wait = 0.0 if self.conn.get("demo") else 0.5
        tmp = self.cache / "nr"
        tmp.mkdir(parents=True, exist_ok=True)

        def run():
            n = 0
            try:
                self.session.open_color_page()
                for c in cuts:
                    if self.job["cancel"]:
                        return
                    with self._nr_paused(c, force=True):
                        nz = self._noise_at(c, tmp, wait)
                    if nz is None and n == 0 and c is cuts[0]:
                        raise RuntimeError("Resolve 가 스틸을 내보내지 않습니다. 컬러 페이지가 열려 있는지 확인하세요")
                    if nz is not None:
                        with self.lock:
                            self.store.cuts[c["key"]]["gnoise"] = float(nz)
                        n += 1
                    self.job["done"] += 1
                    self._bump(save=False)
                self._toast(f"NR 을 끈 그레이딩 화면에서 {n}컷의 노이즈를 쟀습니다. 기준을 정해 적용하세요", "ok")
            except Exception as e:  # noqa: BLE001
                self._toast(f"노이즈를 재지 못했습니다: {e}", "error")
            finally:
                with self.lock:
                    self.job = None
                self._bump()

        self.rworker.submit(run)

    # ========================================================= 암부 디테일 (ADJ)
    def shadow(self, action: str = "run", keys=None, strength: str = "mid", top: float = 0.30) -> None:
        """룩(LOOK 노드, 필름 에뮬레이션 OFX 등)이 블랙 근처를 뭉개는 만큼을 ADJ 노드에서 미리 펼친다 (color/shadow.py).
        컷마다 같은 프레임을 LOOK · TRIM 을 끈 채로(= ADJ 에서 나가는 로그) 한 장, 다 켠 채로 한 장 뽑아 룩의 곡선을 재고,
        블랙 포인트와 화면 밝기 top 위는 그대로 둔 채 그 사이만 펼치는 LUT 를 ADJ 에 건다. 건 뒤에 한 장 더 뽑아 확인한다.
        action: run = 재고 건다, reset = ADJ 에 건 LUT 를 뗀다."""
        from .color import shadow as sh
        from .resolve import finish as fin
        s_val = sh.STRENGTH.get(strength, sh.STRENGTH["mid"])
        top = float(min(max(top, 0.12), 0.45))
        with self.lock:
            if self.session is None or self.store is None or self.job is not None:
                if self.job is not None and self.store is not None:
                    self._toast("다른 작업이 끝난 뒤에 다시 눌러 주세요", "warn")
                return
            adj = self.store.settings["adj_label"].strip().lower()
            look = self.store.settings["look_label"].strip().lower()
            trim = self.store.settings["trim_label"].strip().lower()
            cuts = [c for c in self.cuts if adj in (c.get("labels") or []) and (keys is None or c["key"] in keys)]
            if action == "reset":
                cuts = [c for c in cuts if self.store.cuts.get(c["key"], {}).get("adj")]
            if not cuts:
                self._toast(f"라벨이 {self.store.settings['adj_label']} 인 노드가 있는 컷이 없습니다. {self.store.settings['look_label']} 노드 바로 앞에 만들어 주세요"
                            if action != "reset" else "ADJ 에 건 값이 없습니다", "warn")
                return
            self.job = {"kind": "shadow", "total": len(cuts), "done": 0, "active": [], "cancel": False, "groups": [], "started": time.time()}
        self._bump(save=False)
        label = self.store.settings["adj_label"]
        wait = 0.0 if self.conn.get("demo") else 0.5
        tmp = self.cache / "shadow"
        tmp.mkdir(parents=True, exist_ok=True)
        created: set[str] = set()

        def idx_of(c, pre):
            return self._live_idx(c, pre, prefix=pre != trim)

        def set_lut(c, rel) -> bool:
            if self.session.write_lut(c["id"], label, rel):
                return True
            self.session.refresh_luts()
            return self.session.write_lut(c["id"], label, rel)

        def step():
            self.job["done"] += 1
            self._bump(save=False)

        group_of = {c["id"]: self.store.cuts.get(c["key"], {}).get("group") for c in cuts}
        curves: dict[str, np.ndarray] = {}

        def run():
            rows = []
            try:
                self.session.open_color_page()
                if action == "reset":
                    for c in cuts:
                        set_lut(c, "")
                        with self.lock:
                            self.store.cuts[c["key"]]["adj"] = None
                        step()
                    self.last_shadow = None
                    self._toast(f"{label} 노드의 암부 LUT 를 {len(cuts)}컷에서 뗐습니다", "ok")
                    return
                for c in cuts:
                    if self.job["cancel"]:
                        break
                    r = dict(key=c["key"], id=c["id"], index=c["index"], status="skip", why=None)
                    rows.append(r)
                    looks, trims = idx_of(c, look), idx_of(c, trim)
                    if not looks:
                        r["why"] = "no_look"
                        step()
                        continue
                    if not self.session.goto(c["id"]):
                        step()
                        continue
                    gkey = group_of.get(c["id"]) or f"cut:{c['id']}"
                    cached = curves.get(gkey)                  # 같은 그룹은 룩이 같다: 처음 컷에서 잰 곡선을 함께 쓴다
                    yb = ya = None
                    with ExitStack() as hold:
                        hold.enter_context(self._nr_paused(c))
                        set_lut(c, "")
                        # 1) LOOK · TRIM 을 끈 화면 = ADJ 에서 나가는 로그 신호. 무슨 일이 있어도 다시 켠다
                        try:
                            for i in looks + trims:
                                self.session.set_node_enabled(c["id"], i, False)
                            xa, _ = self._shoot(tmp, "x", wait)
                        finally:
                            for i in looks + trims:
                                self.session.set_node_enabled(c["id"], i, True)
                        if cached is None:
                            ya, _ = self._shoot(tmp, "y", wait)
                        if xa is None or (cached is None and (ya is None or xa.shape != ya.shape)):
                            if not rows[:-1] and c is cuts[0]:
                                raise RuntimeError("Resolve 가 스틸을 내보내지 않습니다. 컬러 페이지가 열려 있는지 확인하세요")
                            r["why"] = "no_still"
                            step()
                            continue
                        xs = self._small(xa)
                        xl = sh.luma_in(xs)
                        grid_n = np.linspace(0.0, 1.0, sh.N)
                        if cached is None:
                            yl = self._small(ya) @ sh.LUMA_OUT
                            if float(np.mean(np.abs(xl - yl))) < 0.004:
                                r["why"] = "look_off_failed"        # LOOK 을 꺼도 화면이 같다: 끄기가 안 된다 (Resolve 19 미만)
                                step()
                                continue
                            f = sh.fit_curve(xl, yl)
                            if f is None:
                                r["why"] = "no_curve"
                                step()
                                continue
                        else:
                            f = cached
                            yl = np.interp(xl, grid_n, f)              # 이 컷의 화면 = 그룹의 룩 곡선으로 (스틸 한 장 아낀다)
                        x0 = float(np.percentile(xl, 0.2))          # 가장 어두운 곳(블랙 포인트)은 그대로 둔다
                        x1 = sh.x_at(f, top)
                        d, k = sh.design(f, x0, x1, s_val)
                        y0 = float(np.percentile(yl, 0.5))
                        r["crush"] = sh.crush(f, x0, x1)
                        if r["crush"] >= sh.CRUSH_OK:
                            r["why"] = "no_crush"                # 이 컷은 룩이 블랙을 뭉개지 않는다
                            step()
                            continue
                        if not np.any(d) or float(((yl > y0 - 0.005) & (yl < top)).mean()) < 0.02:
                            r["why"] = "no_shadow"
                            step()
                            continue
                        rel = luts.ensure_adj(self.lut_root, d, created)
                        self.session.refresh_luts()
                        if not set_lut(c, rel):
                            r["why"] = "write_failed"
                            step()
                            continue
                        if cached is None:
                            yb, _ = self._shoot(tmp, "z", wait)     # 그룹의 처음 컷은 건 뒤에 한 장 더 뽑아 확인한다
                    if cached is None:
                        if yb is None or yb.shape != ya.shape:
                            set_lut(c, "")
                            r["why"] = "no_still"
                            step()
                            continue
                        rep = sh.report(yl, self._small(yb) @ sh.LUMA_OUT, y0, top)
                        if abs(rep["above_shift"]) > 0.01:
                            set_lut(c, "")                   # 미드톤이 움직였다 (노드 순서가 다르다): 걸지 않는다
                            r.update(why="moved_mids", **rep)
                            step()
                            continue
                        curves[gkey] = f
                    else:
                        rep = sh.report(yl, np.interp(np.clip(xl + np.interp(xl, grid_n, d), 0, 1), grid_n, f), y0, top)
                        r["predicted"] = True                     # 그룹의 곡선으로 계산한 값 (확인 스틸 없이)
                    grid = np.linspace(0, 1, 9)
                    r.update(status="fixed", k=k, x0=x0, x1=x1, lut=rel, curve=[round(float(v), 4) for v in np.interp(grid, np.linspace(0, 1, len(f)), f)], **rep)
                    with self.lock:
                        self.store.cuts[c["key"]]["adj"] = dict(lut=rel, k=k, strength=strength, top=top)
                    step()
                self.last_shadow = dict(rows=rows, strength=strength, top=top)
                done = [r for r in rows if r["status"] == "fixed"]
                if done:
                    gain = np.median([r["detail_x"] for r in done if r.get("detail_x")]) if any(r.get("detail_x") for r in done) else 1.0
                    self._toast(f"암부 디테일: {len(done)}컷에 걸었습니다. 뭉친 넓이 {np.mean([r['crushed_before'] for r in done]) * 100:.0f}% → "
                                f"{np.mean([r['crushed_after'] for r in done]) * 100:.0f}%, 암부 디테일 ×{gain:.2f}", "ok")
                else:
                    self._toast("암부 디테일: 건 컷이 없습니다. 표에서 이유를 확인하세요", "warn")
            except Exception as e:  # noqa: BLE001
                self._toast(f"암부 디테일을 끝내지 못했습니다: {e}", "error")
            finally:
                with self.lock:
                    used = {c.get("adj", {}).get("lut", "").split("/")[-1] for c in self.store.cuts.values() if c.get("adj")}
                if luts.drop_unused_finish(self.lut_root, created, used):
                    self.session.refresh_luts()
                with self.lock:
                    self.job = None
                self._bump()

        self.rworker.submit(run)

    @staticmethod
    def _small(rgb, width: int = 640):
        import cv2
        h, w = rgb.shape[:2]
        if w <= width:
            return rgb
        return cv2.resize(rgb.astype(np.float32), (width, max(2, int(round(h * width / w)))), interpolation=cv2.INTER_AREA).astype(np.float64)

    # ========================================================= 마지막 다듬기
    @staticmethod
    def _trim_state(t) -> dict:
        """컷에 저장해 둔 TRIM 값. slope · offset 은 예전 버전이 CDL 에 쓴 값(그대로 둔다), lut 은 finlut 의 매개변수."""
        from .color import finlut
        if isinstance(t, dict):
            lp = t.get("lut") if isinstance(t.get("lut"), dict) else dict(knee=int(t.get("knee", 0)), ceil=int(t.get("ceil", 0)))
            return dict(slope=float(t.get("slope", 1.0)), offset=[float(v) for v in t.get("offset", [0, 0, 0])], lut=finlut.norm(lp))
        if isinstance(t, (list, tuple)) and len(t) == 2:
            return dict(slope=float(t[0]), offset=[float(t[1])] * 3, lut=finlut.empty())
        return dict(slope=1.0, offset=[0.0, 0.0, 0.0], lut=finlut.empty())

    def _shoot(self, tmp: Path, tag: str, wait: float):
        """재생헤드 프레임을 스틸로 뽑아 (RGB 0~1, 경로) 를 돌려준다. 못 뽑으면 (None, None)."""
        from .resolve import finish as fin
        time.sleep(wait)
        for ext in (".tif", ".png"):
            p = tmp / f"{tag}{ext}"
            p.unlink(missing_ok=True)
            if self.session.export_still(p) or p.is_file():
                rgb = fin.load(p)
                if rgb is not None:
                    return rgb, p
        return None, None

    def finish(self, action: str = "run", keys=None, parts=None, tint: str = "neutral", sat_top: float = 0.25,
               floor: float | None = None) -> None:
        """그레이딩이 끝난 화면을 스틸로 재서 TRIM 노드의 LUT 로 맞춘다 (resolve/finish.py, color/finlut.py).
        action: run = 재고 맞춘다, measure = 재기만 한다, reset = TRIM 에 쓴 값을 지운다.
        parts: 맞출 것.  tint: neutral = 블랙을 무채색으로, match = 전체의 블랙 색에 맞춘다.
        sat_top: 채도가 가장 높은 컷 중 얼마(비율)를 누를 것인가."""
        from .resolve import finish as fin
        from .color import finlut
        parts = [p for p in (parts or fin.PARTS) if p in fin.PARTS]
        if floor is not None:
            floor = float(min(max(floor, 0.0), 0.08))          # 블랙 바닥 목표 (화면 신호 0~8%)
            if "levels" not in parts:
                parts.append("levels")
        sat_q = float(min(max(1.0 - float(sat_top), 0.3), 0.95))
        with self.lock:
            if self.session is None or self.store is None or self.job is not None:
                if self.job is not None and self.store is not None:
                    self._toast("다른 작업이 끝난 뒤에 다시 눌러 주세요", "warn")
                return
            label = self.store.settings["trim_label"]
            want = label.strip().lower()
            cuts = [c for c in self.cuts if want in (c.get("labels") or []) and (keys is None or c["key"] in keys)]
            if not cuts:
                self._toast(f"라벨이 {label} 인 노드가 있는 컷이 없습니다. Grain 바로 앞에 {label} 노드를 만들고, 방금 만들었다면 위쪽의 새로고침을 누르세요", "warn")
                return
            if action == "reset":
                cuts = [c for c in cuts if self.store.cuts.get(c["key"], {}).get("trim")]
            fix_keys = set(keys) if keys is not None else None
            if fix_keys is not None and action != "reset":
                # 고른 컷만 맞출 때도 기준은 전체에서 정한다. 지난번에 잰 값이 없는 컷이 많으면 그 컷들도 재기만 한다
                have = {r["key"] for r in (self.last_finish or {}).get("rows", [])}
                others = [c for c in self.cuts if want in (c.get("labels") or []) and c["key"] not in fix_keys]
                missing = [c for c in others if c["key"] not in have]
                if len(missing) * 2 > len(others):
                    cuts = sorted(cuts + missing, key=lambda c: c["index"])
            group_of = {c["id"]: self.store.cuts.get(c["key"], {}).get("group") for c in cuts}
            self.job = {"kind": "finish", "total": len(cuts) * (1 if action != "run" else 2), "done": 0, "active": [],
                        "cancel": False, "groups": [], "started": time.time()}
        self._bump(save=False)
        wait = 0.0 if self.conn.get("demo") else 0.5              # 뷰어가 다시 그릴 시간
        tmp = self.cache / "finish"
        tmp.mkdir(parents=True, exist_ok=True)
        enc_box = {"enc": {"display": "d", "log": "i"}.get(self.store.settings.get("trim_space", "auto"))}
        if enc_box["enc"] is None:
            # 수동 컬러 매니지먼트: TRIM 이 출력 변환(출력 CST · 필름 룩 OFX) 뒤면 화면 신호, IDT 와 그 사이면 타임라인 로그
            votes = []
            for c in cuts:
                m = self._cm(c)
                t = (c.get("labels") or []).index(want) + 1 if want in (c.get("labels") or []) else None
                if m["manual"] and m["odt"] and t:
                    votes.append("d" if t > m["odt"] else ("i" if t > m["idt"] else None))
            votes = [v for v in votes if v]
            if votes and votes.count(votes[0]) == len(votes):
                enc_box["enc"] = votes[0]
        # 지난번에 시험 LUT 로 알아낸 위치: 노드 구성(라벨 순서)이 그대로면 다시 재지 않는다
        # 노드 라벨 순서 + 프로젝트의 색 관리 (RCM 이 켜지거나 타임라인 색공간이 바뀌면 같은 라벨이라도 위치의 뜻이 달라진다)
        layout = hashlib.sha1(json.dumps([sorted({"|".join(c.get("labels") or []) for c in cuts}), self.conn.get("science", ""),
                                          self.conn.get("timeline_space", ""), self.store.settings.get("trim_space", "auto")]).encode()).hexdigest()[:12]
        if enc_box["enc"] is None:
            mem = (self.store.data.get("trim_enc") or {})
            if mem.get("layout") == layout and mem.get("enc") in ("d", "i"):
                enc_box["enc"] = mem["enc"]

        def state_of(c):
            st = self._trim_state(self.store.cuts.get(c["key"], {}).get("trim"))
            if enc_box["enc"] and st["lut"]["enc"] != enc_box["enc"]:
                # 노드 위치가 바뀌었다: 예전 곡선은 뜻이 달라진다 (페이드는 위치와 상관없이 같은 뜻이라 남긴다)
                st["lut"] = {**finlut.empty(enc_box["enc"]), **{k: st["lut"][k] for k in finlut.FADE_KEYS}}
            if action == "run":
                # 0.5 는 블랙을 CDL(Offset · Slope)로 맞췄다. 로그 노드의 Offset 은 화면 전체를 움직이므로 지우고
                # 어두운 쪽에만 걸리는 곡선으로 다시 맞춘다
                st["slope"], st["offset"] = 1.0, [0.0, 0.0, 0.0]
            return st

        # 컷마다 잴 프레임: 필름스트립에서 컷 가운데에 가장 가까운 프레임 (원본과 같은 프레임을 견줘 대비를 잰다)
        frames: dict[str, tuple] = {}
        for c in cuts:
            entry = self.store.analysis.get(c["key"]) or {}
            strip = ((entry.get("a") or {}).get("strip")) or []
            sp = self.thumb_path(entry["thumb_s"]) if entry.get("thumb_s") else None
            if strip and sp is not None:
                kk = min(range(len(strip)), key=lambda i: abs(strip[i] - 0.5))
                dur = max(1, int(c.get("dur") or 1))
                frames[c["id"]] = (int(round(strip[kk] * (dur - 1))), sp, len(strip), kk)

        def go(c) -> bool:
            f = frames.get(c["id"])
            return self.session.goto_pos(c["id"], f[0]) if f else self.session.goto(c["id"])

        def source_con(c):
            f = frames.get(c["id"])
            if not f:
                return None
            from .color import fit
            return fin.src_con(fit.strip_tile(f[1], f[2], f[3]))

        # 고른 컷만 다듬을 때: 고르지 않은 컷은 지난번에 잰 값을 기준에 함께 넣는다 (두세 컷끼리 기준을 정하지 않게)
        prev_rows = []
        if keys is not None and self.last_finish:
            mine = {c["key"] for c in cuts}
            live = {c["key"]: c for c in self.cuts}
            prev_rows = [dict(r, group=self.store.cuts.get(r["key"], {}).get("group")) for r in self.last_finish.get("rows", [])
                         if r["key"] not in mine and r["key"] in live]
        made: set[str] = set()
        created: set[str] = set()
        legacy = 0

        def write(c, st) -> bool:
            ok = self.session.write_cdl(c["id"], label, (st["slope"],) * 3, tuple(st["offset"]))
            rel = luts.ensure_finish(self.lut_root, st["lut"], created)
            if rel and rel not in made:
                made.add(rel)
                self.session.refresh_luts()               # 새로 만든 LUT 를 Resolve 가 알게 한다
            if self.session.write_lut(c["id"], label, rel):
                return ok
            # 걸리지 않았다: LUT 목록을 다시 읽고 한 번 더 (Resolve 가 아직 파일을 모를 수 있다)
            self.session.refresh_luts()
            return self.session.write_lut(c["id"], label, rel) and ok

        def shoot(tag="a"):
            rgb, _ = self._shoot(tmp, tag, wait)
            return None if rgb is None else fin.measure(rgb)

        def step():
            self.job["done"] += 1
            self._bump(save=False)

        def search(c, st, key, table_n, first, value_of, target, floor):
            """LUT 의 이산 단계(st['lut'][key])를 바꿔 가며 value_of(측정) 가 target 에 닿는 단계를 찾는다."""
            tried: dict[int, float] = {}
            shots: dict[int, dict] = {}
            i = first
            for _ in range(7):
                lv = shoot("s") if write(c, {**st, "lut": {**st["lut"], key: i}}) else None
                if lv is None:
                    break
                tried[i], shots[i] = value_of(lv), lv
                if floor <= tried[i] <= target * 1.005 + 1e-4:
                    break
                i = fin.next_index(tried, target, table_n)
                if i is None:
                    break
            if not tried:
                return st["lut"][key], None
            best = fin.best_index(tried, target, floor)
            return best, shots[best]

        def run():
            nonlocal legacy
            rows: list[dict] = []
            try:
                self.session.open_color_page()
                if action == "reset":
                    for c in cuts:
                        # 다듬기 값만 지우고 필름 페이드는 남긴다
                        old = self._trim_state(self.store.cuts.get(c["key"], {}).get("trim"))
                        keep = {**self._trim_state(None), "lut": finlut.norm({**finlut.empty(old["lut"]["enc"]),
                                                                              **{k: old["lut"][k] for k in finlut.FADE_KEYS}})}
                        write(c, keep)
                        with self.lock:
                            self.store.cuts[c["key"]]["trim"] = keep if finlut.has_fade(keep["lut"]) else None
                        step()
                    self.last_finish = None
                    self._toast(f"{label} 노드에 쓴 값을 {len(cuts)}컷에서 지웠습니다", "ok")
                    return
                # 0) TRIM 노드가 화면 신호(출력 변환 뒤)에 있는지 로그(타임라인 색공간)에 있는지 알아낸다
                if enc_box["enc"] is None and action != "measure":
                    probe = self.lut_root / luts.SUBDIR / fin.PROBE_LUT
                    probe.parent.mkdir(parents=True, exist_ok=True)
                    probe.write_text(lut.cube_text(fin.probe_table(), "ShotBalance probe"), encoding="ascii")
                    self.session.refresh_luts()
                    try:
                        for c in cuts[:8]:
                            if not go(c):
                                continue
                            nrp = ExitStack()
                            nrp.enter_context(self._nr_paused(c))
                            st = self._trim_state(self.store.cuts.get(c["key"], {}).get("trim"))
                            self.session.write_cdl(c["id"], label, (st["slope"],) * 3, tuple(st["offset"]))
                            self.session.write_lut(c["id"], label, "")
                            a, _ = self._shoot(tmp, "e0", wait)
                            self.session.write_lut(c["id"], label, f"{luts.SUBDIR}/{fin.PROBE_LUT}")
                            try:
                                b, _ = self._shoot(tmp, "e1", wait)
                            finally:                       # 프로브 LUT 를 건 채로 두지 않는다 (파일은 곧 지운다)
                                self.session.write_lut(c["id"], label, luts.ensure_finish(self.lut_root, st["lut"]))
                                nrp.close()
                            got = fin.detect(a, b)
                            if got:
                                enc_box["enc"] = got
                                with self.lock:
                                    self.store.data["trim_enc"] = {"enc": got, "layout": layout}
                                break
                    finally:
                        probe.unlink(missing_ok=True)
                    if enc_box["enc"] is None:
                        enc_box["enc"] = "i"
                        self._toast(f"{label} 노드의 위치를 알아내지 못해 타임라인 색공간(로그)에 있다고 보고 진행합니다", "warn")
                # 1) 모든 컷을 지금 상태로 잰다
                for c in cuts:
                    if self.job["cancel"]:
                        return
                    if not go(c):
                        step()
                        continue                           # 타임라인에서 사라진 컷
                    st_now = state_of(c)
                    old = self._trim_state(self.store.cuts.get(c["key"], {}).get("trim"))
                    if action == "run" and (old["slope"] != 1.0 or any(old["offset"])):
                        legacy += 1
                        with self.lock:                     # 예전 CDL 값을 지운 것을 기록 (맞추지 않고 넘어가도)
                            self.store.cuts[c["key"]]["trim"] = None if finlut.is_identity(st_now["lut"]) else st_now
                    write(c, st_now)
                    with self._nr_paused(c):
                        lv = shoot()
                    if lv is None and not rows and c is cuts[0]:
                        raise RuntimeError("Resolve 가 스틸을 내보내지 않습니다. 컬러 페이지가 열려 있는지, 뷰어에 그림이 보이는지 확인하세요")
                    if lv is not None:
                        rows.append(dict(key=c["key"], id=c["id"], index=c["index"], group=group_of.get(c["id"]),
                                         **lv, src_con=source_con(c), status="same", why=[], did=[]))
                    step()
                tg = fin.targets(rows + prev_rows, tint, sat_q, floor)
                by = {c["id"]: c for c in cuts}
                changed = 0
                # 2) 기준에서 벗어난 컷만 맞춘다
                for r in rows:
                    if self.job["cancel"]:
                        break
                    c = by[r["id"]]
                    if fix_keys is not None and r["key"] not in fix_keys:
                        r["status"] = "ref"
                        step()                             # 기준을 정하려고 재기만 한 컷
                        continue
                    st0 = state_of(c)
                    todo = fin.plan(r, fin.target_for(tg, r), parts, 1.0 if finlut.is_identity(st0["lut"]) else 2.0)
                    goal, r["why"] = todo["goal"], todo["why"]
                    if st0["lut"]["ceil"]:
                        goal["rolloff"] = None             # 이미 롤오프를 건 컷은 다시 돌려도 더 누르지 않는다
                        goal["white"] = None               # 일부러 내린 화이트를 다시 올리지 않는다
                    if action != "run" or not fin.busy(goal):
                        r["status"] = "skip" if r["why"] else "same"
                        if action == "run":
                            step()
                        continue
                    st, now = {**st0, "lut": dict(st0["lut"])}, r
                    go(c)
                    nrp = ExitStack()
                    nrp.enter_context(self._nr_paused(c))
                    try:
                        # 2-1) 하이라이트 롤오프: 기준보다 밝은 화이트를 미드톤은 그대로 두고 내린다
                        if goal["rolloff"] is not None:
                            first = fin.guess_ceil(min(now["white"], 1.0), goal["rolloff"])
                            i, lv = search(c, st, "ceil", len(finlut.CEILS), first, lambda m: m["white"],
                                           goal["rolloff"], goal["rolloff"] - fin.WHITE_TOL / 2)
                            if lv is not None and lv["white"] < now["white"] - fin.WHITE_DEAD / 2:
                                st["lut"]["ceil"], now = i, lv
                                r["did"].append("rolloff")
                            else:
                                r["why"].append("no_response")
                        # 2-2) 채도 상한
                        if goal["sat"] is not None:
                            write(c, st)
                            first = fin.guess_knee(max(now["csat"], 1e-3), goal["sat"] / max(now["sat"], 1e-6))
                            i, lv = search(c, st, "knee", len(finlut.KNEES), first, lambda m: m["sat"],
                                           goal["sat"], goal["sat"] * 0.93)
                            if lv is not None and lv["sat"] < now["sat"] * 0.995:
                                st["lut"]["knee"], now = i, lv
                                r["did"].append("sat")
                            else:
                                r["why"].append("no_response")
                        # 2-3) 블랙 레벨 · 블랙 색 (어두운 쪽 lift), 화이트 (밝은 쪽 gain), 대비: 반응을 재서 함께 푼다
                        cont = {k: goal[k] for k in ("black", "tint", "white", "con")}
                        if any(v is not None for v in cont.values()):
                            free = ([0, 1, 2] if (cont["black"] is not None or cont["tint"] is not None) else []) \
                                + ([3] if cont["white"] is not None else []) + ([4] if cont["con"] is not None else [])
                            # 대비를 바꾸면 블랙 · 화이트 근처도 조금 따라 움직인다. 그 끝을 처음 자리에 붙잡아 두도록
                            # lift · gain 도 함께 움직이게 둔다 (맞추는 항목은 아니다)
                            holds = []
                            if cont["con"] is not None:
                                holds = ([0, 1, 2] if now["black_ok"] and 0 not in free else []) \
                                    + ([3] if now["white"] < fin.WHITE_CLIP and 3 not in free else [])
                            probes = {}
                            if cont["con"] is not None and not st["lut"]["con"]:
                                # 대비는 이 컷의 밝기 중앙값을 기준으로 바꾼다: 노출(미드톤의 높이)이 움직이지 않는다
                                st = {**st, "lut": {**st["lut"], "pv": finlut.pivot_index(now["mid"])}}
                            write(c, st)
                            for key, cols in (("lift", (0, 1, 2)), ("gain", (3,)), ("con", (4,))):
                                if not any(k in free + holds for k in cols):
                                    continue
                                q = dict(st["lut"])
                                q[key] = [v + fin.PROBE["lift"] for v in q["lift"]] if key == "lift" else q[key] + fin.PROBE[key]
                                write(c, {**st, "lut": q})
                                m = shoot("p")
                                if m is not None:
                                    probes[key] = m
                            J = fin.jacobian(now, probes)
                            asked = free
                            free = fin.responsive(J, free)
                            if len(free) < len(asked):
                                r["why"].append("no_response")
                            if free:
                                free = sorted(free + fin.responsive(J, holds))
                            moved = False
                            start = (st, now)
                            ref = now                                  # 맞추지 않는 항목은 이 값에 붙잡아 둔다
                            cgoal = {**goal, "rolloff": None, "sat": None}
                            best = (fin.score(fin.residual(now, cgoal, ref), now), st, now)
                            for n in range(6):
                                e = fin.residual(now, cgoal, ref)
                                done = (np.nan_to_num(np.abs(e[:3]), nan=0).max() <= fin.TINT_DEAD
                                        and np.nan_to_num(abs(e[3]), nan=0) <= fin.WHITE_DEAD
                                        and (not np.isfinite(e[4]) or abs(e[4]) <= fin.CON_DEAD * max(now["con"], 1e-3)))
                                if n and done:
                                    break
                                hold = fin.residual_hold(now, ref)
                                dx = fin.solve(J, e, free, hold) if free else None
                                # 한 번에 범위를 넘는 값이 필요하다면 그 곡선으로는 맞출 수 없는 화면이다 (반응이 너무 약하다).
                                # 끝까지 밀어붙이지 않고 그 항목을 빼고 다시 푼다
                                while dx is not None and n == 0:
                                    # 범위를 조금 넘는 것은 범위 끝까지만 맞춘다 (반쯤이라도 낫다). 몇 배를 넘으면 반응을 잘못 잰 것이다
                                    over = [f for f in free if abs(dx[f]) > 3 * fin.RANGE[f] and f not in holds]
                                    held_over = [f for f in free if abs(dx[f]) > fin.RANGE[f] and f in holds]
                                    if held_over:              # 붙잡는 데 범위를 넘게 써야 하면 붙잡기를 포기한다
                                        free = [f for f in free if f not in held_over]
                                        dx = fin.solve(J, e, free, hold) if free else None
                                        continue
                                    if not over:
                                        break
                                    free = [f for f in free if f not in over]
                                    if "no_response" not in r["why"]:
                                        r["why"].append("no_response")
                                    dx = fin.solve(J, e, free, hold) if free else None
                                if dx is None:
                                    break
                                dx = fin.damp(dx)
                                trial = {**st, "lut": fin.apply_step(st["lut"], dx)}
                                if trial["lut"] == st["lut"]:
                                    break                      # 한 단계보다 작은 차이: 더 갈 수 없다
                                if not write(c, trial):
                                    break                      # 걸리지 않은 값으로 재면 엉뚱한 반응을 배운다
                                got = shoot("d")
                                if got is None:
                                    break
                                J = fin.broyden(J, fin.step_of(st["lut"], trial["lut"]), fin.vec(got) - fin.vec(now), free)
                                st, now, moved = trial, got, True
                                sc = fin.score(fin.residual(now, cgoal, ref), now) + fin.drift(now, ref, cgoal)
                                if sc < best[0]:
                                    best = (sc, st, now)
                            if moved and best[1] is not st:
                                st, now = best[1], best[2]             # 마지막 값보다 앞서 잰 값이 더 맞았다
                                write(c, st)
                            moved = moved and best[1] is not start[0]
                            if moved:
                                lifted, gained, con_ok = bool({0, 1, 2} & set(free) - set(holds)), 3 in free and 3 not in holds, 4 in free
                                r["did"] += [p for p, on in (("levels", (cont["black"] is not None and lifted) or (cont["white"] is not None and gained)),
                                                             ("tint", cont["tint"] is not None and lifted),
                                                             ("contrast", cont["con"] is not None and con_ok)) if on]
                            elif "no_response" not in r["why"]:
                                r["why"].append("no_response")
                    except Exception:
                        write(c, st0)                          # 시험 값은 남기지 않는다
                        raise
                    finally:
                        nrp.close()
                    if not r["did"]:
                        write(c, st0)
                        r["status"] = "skip"
                        step()
                        continue
                    if not write(c, st):
                        write(c, st0)
                        r["why"].append("write_failed")
                        r["did"] = []
                        r["status"] = "skip"
                        step()
                        continue
                    with self.lock:
                        self.store.cuts[c["key"]]["trim"] = st
                    r.update(status="fixed", after={k: now[k] for k in ("black", "black_rgb", "white", "con", "sat", "mid")}, trim=st)
                    changed += 1
                    step()
                # 블랙 바닥 목표: 화면에 블랙이 없는 컷(밝은 컷)은 잴 수 없다. 같은 룩이니 다른 컷이 블랙을 옮긴 만큼(lift 의 중앙값)을
                # 그대로 걸어 바닥을 함께 옮긴다
                if floor is not None and action == "run" and not self.job["cancel"]:
                    moved = [float(np.mean(r["trim"]["lut"]["lift"]) - np.mean(self._trim_state(None)["lut"]["lift"]))
                             for r in rows if r["status"] == "fixed" and "levels" in r["did"] and r.get("trim")]
                    if len(moved) >= 2:
                        lift = int(round(float(np.median(moved))))
                        for r in rows:
                            if "no_black" in r["why"] and "levels" not in r["did"] and (fix_keys is None or r["key"] in fix_keys):
                                c = by[r["id"]]
                                st = state_of(c)
                                st = {**st, "lut": finlut.norm({**st["lut"], "lift": [v + lift for v in st["lut"]["lift"]]})}
                                if write(c, st):
                                    with self.lock:
                                        self.store.cuts[c["key"]]["trim"] = st
                                    r.update(status="fixed", trim=st)
                                    r["did"].append("levels")
                                    r["why"] = [w for w in r["why"] if w != "no_black"] + ["floor_copied"]
                                    changed += 1
                self.last_finish = dict(targets=tg, rows=rows + prev_rows, action=action, floor=floor, parts=parts, tint=tint, sat_top=sat_top,
                                        enc=enc_box["enc"])
                if action == "run":
                    skipped = sum(1 for r in rows if r["status"] == "skip")
                    self._toast(f"마지막 다듬기: {'고른 ' + str(len(fix_keys)) + '컷 중 ' if fix_keys is not None else ''}{changed}컷을 맞췄습니다" + (f", {skipped}컷은 그대로 뒀습니다" if skipped else "")
                                + (f". 0.5 가 CDL(Offset)에 쓴 값은 {legacy}컷에서 지웠습니다" if legacy else ""), "ok")
                else:
                    self._toast(f"{len(rows)}컷을 쟀습니다", "ok")
            except Exception as e:  # noqa: BLE001
                self._toast(f"마지막 다듬기를 끝내지 못했습니다: {e}", "error")
            finally:
                with self.lock:
                    used = {finlut.name(self._trim_state(c.get("trim"))["lut"]) for c in self.store.cuts.values() if c.get("trim")}
                # 값을 찾느라 만든 LUT 를 지운 뒤에 작업이 끝났다고 알린다
                if luts.drop_unused_finish(self.lut_root, created, used):
                    self.session.refresh_luts()
                with self.lock:
                    self.job = None
                self._bump()

        self.rworker.submit(run)

    # ================================================================ 검수
    def qc(self, keys=None, strict: str = "normal") -> None:
        """그레이딩이 끝난 화면을 컷의 처음 · 끝에서 스틸로 재서, 튀는 컷과 경계를 찾는다 (resolve/qc.py).
        값은 바꾸지 않는다."""
        from .resolve import qc as qcm
        with self.lock:
            if self.session is None or self.store is None or self.job is not None:
                if self.job is not None and self.store is not None:
                    self._toast("다른 작업이 끝난 뒤에 다시 눌러 주세요", "warn")
                return
            cuts = [c for c in self.cuts if keys is None or c["key"] in keys]
            if len(cuts) < 2:
                self._toast("검수할 컷이 두 개 이상 있어야 합니다")
                return
            info = {c["id"]: dict(group=self.store.cuts.get(c["key"], {}).get("group"), track=c.get("track", 1)) for c in cuts}
            self.job = {"kind": "qc", "total": len(cuts), "done": 0, "active": [], "cancel": False, "groups": [], "started": time.time()}
        self._bump(save=False)
        wait = 0.0 if self.conn.get("demo") else 0.5
        tmp = self.cache / "qc"
        tmp.mkdir(parents=True, exist_ok=True)

        def run():
            from .resolve import finish as fin
            rows = []
            nrp = ExitStack()                              # 오류가 나도 NR 을 끈 채로 두지 않는다
            try:
                self.session.open_color_page()
                for c in cuts:
                    if self.job["cancel"]:
                        return
                    got = {}
                    entry = self.store.analysis.get(c["key"]) or {}
                    nrp.enter_context(self._nr_paused(c))
                    for tag, pos, src in (("head", qcm.EDGE_IN, "thumb_h"), ("tail", -1 - qcm.EDGE_IN, "thumb_t")):
                        if self.session.goto_pos(c["id"], pos):
                            rgb, _ = self._shoot(tmp, tag, wait)
                            if rgb is not None:
                                m = fin.measure(rgb)
                                # 원본의 같은 자리(첫 · 끝 프레임)와 견준 대비: 내용이 다른 컷끼리도 견줄 수 있다
                                sp = self.thumb_path(entry[src]) if entry.get(src) else None
                                sc = fin.src_con(fin.load(sp)) if sp is not None else None
                                m["gcon"] = (m["con"] / sc) if sc else None
                                got[tag] = m
                    nrp.close()
                    if not got and not rows and c is cuts[0]:
                        raise RuntimeError("Resolve 가 스틸을 내보내지 않습니다. 컬러 페이지가 열려 있는지 확인하세요")
                    if got:
                        rows.append(dict(key=c["key"], id=c["id"], index=c["index"], start=c.get("start", 0), **info[c["id"]], **got))
                    self.job["done"] += 1
                    self._bump(save=False)
                issues = qcm.review(rows, strict)
                self.last_qc = dict(rows=rows, issues=issues, strict=strict, at=time.time())
                n = len({k for i in issues for k in i["keys"]})
                self._toast(f"검수: {len(issues)}건, {n}컷을 표시했습니다" if issues else "검수: 튀는 컷을 찾지 못했습니다", "warn" if issues else "ok")
            except Exception as e:  # noqa: BLE001
                self._toast(f"검수를 끝내지 못했습니다: {e}", "error")
            finally:
                nrp.close()
                with self.lock:
                    self.job = None
                self._bump()

        self.rworker.submit(run)

    # ============================================================ 썸네일 다시 불러오기
    def reload_thumbs(self, keys=None) -> None:
        """썸네일을 다시 불러온다. 브라우저가 들고 있는 그림을 버리게 하고, 파일이 없어진 컷은 다시 분석하고,
        Resolve 화면으로 받아 둔 컷은 Resolve 에서 다시 받는다."""
        with self.lock:
            if self.store is None or self.job is not None:
                if self.job is not None and self.store is not None:
                    self._toast("다른 작업이 끝난 뒤에 다시 눌러 주세요", "warn")
                return
            self.thumb_epoch += 1
            ks = [k for k in self.by_key if keys is None or k in keys]
            gone = []
            for k in ks:
                entry = self.store.analysis.get(k) or {}
                names = [entry.get(f) for f in ("thumb", "thumb_h", "thumb_t", "thumb_s")]
                if self.by_key[k][0]["media_ok"] and (not entry or any(n and self.thumb_path(n) is None for n in names)):
                    gone.append(k)
            for k in gone:
                self.store.analysis.pop(k, None)
        self._bump(save=False)
        if gone:
            self._toast(f"썸네일 파일이 없는 {len(gone)}컷을 다시 분석합니다")
            self.analyze_all()
        else:
            self._toast("썸네일을 다시 불러왔습니다", "ok")

    def _rthumb_sig(self, key: str) -> str:
        """Resolve 화면 썸네일이 무엇을 보고 받은 것인가: ShotBalance 가 Resolve 에 쓸 값(노출 · 채도 · TRIM).
        이 값이 바뀌면 받아 둔 그림은 오래된 것이다."""
        from .color import finlut
        t = self.store.cuts.get(key, {}).get("trim")
        a = self.store.cuts.get(key, {}).get("adj")
        return json.dumps([[[round(float(x), 5) for x in v] for v in self._cdl(key)], self._lut(key),
                           finlut.name(self._trim_state(t)["lut"]) if t else "", (a or {}).get("lut", "")])

    # ============================================================ Resolve 썸네일
    def grab_thumbs(self, keys=None) -> None:
        """Resolve 의 그레이딩된 화면을 컷마다 스틸로 받아 썸네일로 쓴다. 훑어보기(필름스트립)는 같은 프레임의 ShotBalance
        그림과 Resolve 그림을 견줘 맞춘 색 변환(작은 3D LUT)을 거쳐 보여 준다 (color/fit.py)."""
        from .color import fit
        with self.lock:
            if self.session is None or self.store is None or self.job is not None:
                if self.job is not None and self.store is not None:
                    self._toast("다른 작업이 끝난 뒤에 다시 눌러 주세요", "warn")
                return
            cuts = [c for c in self.cuts if (keys is None or c["key"] in keys) and c.get("id") in self.session._items]
            if not cuts:
                return
            self.job = {"kind": "thumbs", "total": len(cuts), "done": 0, "active": [], "cancel": False, "groups": [], "started": time.time()}
        self._bump(save=False)
        wait = 0.0 if self.conn.get("demo") else 0.4
        tmp = self.cache / "rthumb"
        tmp.mkdir(parents=True, exist_ok=True)
        tdir = self.cache / "thumbs"
        tdir.mkdir(parents=True, exist_ok=True)

        def run():
            import cv2
            n = 0
            try:
                self.session.open_color_page()
                for c in cuts:
                    if self.job["cancel"]:
                        return
                    k = c["key"]
                    entry = self.store.analysis.get(k) or {}
                    a = (entry.get("a") or {}) if entry else {}
                    strip = a.get("strip") or []
                    # 필름스트립에 있는 프레임 가운데 컷 가운데에 가장 가까운 것을 받는다 (같은 프레임끼리 견주려고)
                    dur = max(1, int(c.get("duration") or c.get("dur") or 1))
                    kk = min(range(len(strip)), key=lambda i: abs(strip[i] - 0.5)) if strip else None
                    pos = int(round(strip[kk] * (dur - 1))) if kk is not None else dur // 2
                    if not self.session.goto_pos(c["id"], pos):
                        self.job["done"] += 1
                        continue
                    rgb, _ = self._shoot(tmp, "t", wait)
                    if rgb is None:
                        if n == 0 and c is cuts[0]:
                            raise RuntimeError("Resolve 가 스틸을 내보내지 않습니다. 컬러 페이지가 열려 있는지 확인하세요")
                        self.job["done"] += 1
                        continue
                    h, w = rgb.shape[:2]
                    small = cv2.resize(rgb.astype(np.float32), (480, max(2, int(round(h * 480 / w)))), interpolation=cv2.INTER_AREA)
                    name = f"{hashlib.sha1(k.encode()).hexdigest()[:18]}_r.jpg"
                    ok, buf = cv2.imencode(".jpg", (np.clip(small, 0, 1)[:, :, ::-1] * 255 + 0.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])
                    if ok:
                        (tdir / name).write_bytes(buf.tobytes())
                    table = None
                    sname = entry.get("thumb_s")
                    if kk is not None and sname and (tdir / sname).is_file():
                        tile = fit.strip_tile(tdir / sname, len(strip), kk)
                        if tile is not None:
                            table = fit.fit_lut(tile, small)
                    lname = None
                    if table is not None:
                        lname = name.replace("_r.jpg", "_r.lut")
                        (tdir / lname).write_bytes(fit.pack(table))
                    skin = self._still_skin(rgb)
                    with self.lock:
                        self.store.cuts[k]["rthumb"] = {"name": name, "t": int(time.time()), "lut": lname, "sig": self._rthumb_sig(k),
                                                        "skin": skin}
                    n += 1
                    self.job["done"] += 1
                    self._bump(save=False)
                self._toast(f"Resolve 화면으로 썸네일 {n}개를 불러왔습니다", "ok")
            except Exception as e:  # noqa: BLE001
                self._toast(f"썸네일을 불러오지 못했습니다: {e}", "error")
            finally:
                with self.lock:
                    self.job = None
                self._bump()

        self.rworker.submit(run)

    # ========================================================== 그레인 맞추기
    def grain_auto(self, target_q: float = 0.85) -> None:
        """컷마다 그레이딩된 화면의 노이즈를 재서, 전체 질감이 비슷해지도록 그레인 노드를 골라 켠다.
        그레인 노드: 라벨이 설정의 그레인 라벨로 시작하는 노드들 (Grain, Grain 2, Grain 3 …). 뒤에 있는 것일수록 센 것으로 둔다.
        한 컷에는 그중 하나만 켜거나 전부 끈다. API 로는 그레인의 양 자체를 바꿀 수 없어서, 세기가 다른 노드를 미리 만들어 두고 고른다."""
        from .resolve import finish as fin
        with self.lock:
            if self.session is None or self.store is None or self.job is not None:
                if self.job is not None and self.store is not None:
                    self._toast("다른 작업이 끝난 뒤에 다시 눌러 주세요", "warn")
                return
            label = self.store.settings["grain_label"].strip().lower()
            cuts = [(c, [i + 1 for i, lb in enumerate(c.get("labels") or []) if lb.startswith(label)]) for c in self.cuts]
            cuts = [(c, idx) for c, idx in cuts if idx]
            if not cuts:
                self._toast(f"라벨이 {self.store.settings['grain_label']} (으)로 시작하는 노드가 있는 컷이 없습니다", "warn")
                return
            levels = max(len(idx) for _, idx in cuts)
            self.job = {"kind": "grain", "total": len(cuts) + 3 * levels, "done": 0, "active": [], "cancel": False,
                        "groups": [], "started": time.time()}
        self._bump(save=False)
        wait = 0.0 if self.conn.get("demo") else 0.5
        tmp = self.cache / "finish"
        tmp.mkdir(parents=True, exist_ok=True)

        def set_level(c, idx, k) -> None:
            for n, i in enumerate(idx, 1):
                self.session.set_node_enabled(c["id"], i, n == k)

        def measure(c) -> float | None:
            out = []
            for tag, off in (("n0", 0), ("n1", 1)):
                if not self.session.goto_frame(c["id"], off):
                    return None
                time.sleep(wait)
                p = tmp / f"{tag}.tif"
                p.unlink(missing_ok=True)
                if not self.session.export_still(p):
                    p = tmp / f"{tag}.png"
                    p.unlink(missing_ok=True)
                    self.session.export_still(p)
                out.append(p)
            return fin.noise(*out)

        def step():
            self.job["done"] += 1
            self._bump(save=False)

        def run():
            rows = []
            try:
                self.session.open_color_page()
                # 노드 번호는 지금 Resolve 에서 다시 읽는다 (스캔한 뒤에 노드를 넣거나 뺐을 수 있다)
                cuts[:] = [(c, self._live_idx(c, label) or idx) for c, idx in cuts]
                # 1) 그레인을 모두 끄고 컷마다 원래 노이즈를 잰다
                for c, idx in cuts:
                    if self.job["cancel"]:
                        return
                    set_level(c, idx, 0)
                    nz = measure(c)
                    if nz is None and not rows and c is cuts[0][0]:
                        raise RuntimeError("Resolve 가 스틸을 내보내지 않습니다. 컬러 페이지가 열려 있는지 확인하세요")
                    if nz is not None:
                        rows.append(dict(key=c["key"], id=c["id"], index=c["index"], noise=nz, nodes=idx))
                    step()
                if len(rows) < 2:
                    raise RuntimeError("노이즈를 잴 수 있는 컷이 부족합니다")
                # 2) 그레인 단계마다 세기를 잰다: 가장 깨끗한 컷 세 개에서 켜 보고, 늘어난 만큼을 그 단계의 세기로 본다
                by = {c["id"]: c for c, _ in cuts}
                calib = sorted((r for r in rows if len(r["nodes"]) == levels), key=lambda r: r["noise"])[:3]
                grains: list[float] = []
                for k in range(1, levels + 1):
                    got = []
                    for r in calib:
                        set_level(by[r["id"]], r["nodes"], k)
                        t = measure(by[r["id"]])
                        if t is not None and t > r["noise"]:
                            got.append(float(np.sqrt(t * t - r["noise"] ** 2)))
                        step()
                    grains.append(float(np.median(got)) if got else 0.0)
                    for r in calib:
                        set_level(by[r["id"]], r["nodes"], 0)
                if not any(grains):
                    raise RuntimeError("그레인 노드를 켜도 화면이 변하지 않습니다 (Resolve 19 이상이 필요합니다)")
                # 3) 목표: 원래 노이즈가 많은 편인 컷의 질감. 그런 컷은 그대로 두고, 깨끗한 컷을 그쪽으로 끌어올린다
                target = float(np.quantile([r["noise"] for r in rows], target_q))
                for r in rows:
                    k = fin.choose_grain(r["noise"], grains[:len(r["nodes"])], target)
                    set_level(by[r["id"]], r["nodes"], k)
                    r["level"] = k
                    r["total"] = float(np.sqrt(r["noise"] ** 2 + (grains[k - 1] ** 2 if k else 0.0)))
                    with self.lock:
                        self.store.cuts[r["key"]]["grain"] = k
                        self.store.cuts[r["key"]]["grain_on"] = k > 0
                self.last_grain = dict(target=target, grains=grains, rows=rows)
                used = sorted({r["level"] for r in rows})
                self._toast(f"그레인: {len(rows)}컷에 단계 {', '.join(str(u) if u else '없음' for u in used)} 을(를) 나눠 켰습니다", "ok")
            except Exception as e:  # noqa: BLE001
                self._toast(f"그레인을 맞추지 못했습니다: {e}", "error")
            finally:
                with self.lock:
                    self.job = None
                self._bump()

        self.rworker.submit(run)

    # ======================================================= 노드 일괄 관리
    def set_nodes(self, which: str, enabled: bool, keys=None) -> None:
        """NR · Grain 노드를 모든 컷(또는 고른 컷)에서 켜거나 끈다. which: 'nr' | 'grain'"""
        with self.lock:
            if self.session is None or self.store is None or which not in ("nr", "grain"):
                return
            label = self.store.settings[f"{which}_label"]
            ids = None if keys is None else [c["id"] for k in keys for c in self.by_key.get(k, [])]

        def run():
            if which == "grain":
                # 그레인: 켤 때 그레인 맞추기로 고른 단계가 있으면 그 노드만 켠다 (Grain, Grain 2 … 를 한꺼번에 켜지 않는다)
                gl = label.strip().lower()
                done = missing = 0
                for c in self.cuts:
                    if ids is not None and c["id"] not in ids:
                        continue
                    idx = self._live_idx(c, gl)
                    if not idx:
                        missing += 1
                        continue
                    level = (self.store.cuts.get(c["key"]) or {}).get("grain")
                    pick = int(level) if level else 1               # 고른 단계가 없으면 첫 번째(가장 약한) 것만
                    ok = [self.session.set_node_enabled(c["id"], i, bool(enabled) and n == pick)
                          for n, i in enumerate(idx, 1)]
                    if all(ok):
                        done += 1
                        with self.lock:
                            self.store.cuts[c["key"]]["grain_on"] = bool(enabled)
                word = "켰습니다" if enabled else "껐습니다"
                if not done:
                    self._toast(f"라벨이 {label} (으)로 시작하는 노드를 찾지 못했습니다 (Resolve 19 이상 필요)", "warn")
                else:
                    self._toast(f"{label} 노드를 {done}컷에서 {word}", "ok")
                self._bump()
                return
            done, missing = self.session.set_nodes_enabled(label, enabled, ids)
            if which == "nr" and done:
                with self.lock:
                    for c in self.cuts:
                        if (ids is None or c["id"] in ids) and self._nr_index(c):
                            self.store.cuts[c["key"]]["nr"] = bool(enabled)
            word = "켰습니다" if enabled else "껐습니다"
            self._bump()
            if not done:
                self._toast(f"라벨이 {label} 인 노드를 찾지 못했습니다. 설정에서 라벨을 확인하세요 (Resolve 19 이상 필요)", "warn")
            else:
                self._toast(f"{label} 노드를 {done}컷에서 {word}" + (f" ({missing}컷에는 노드가 없음)" if missing else ""), "ok")

        self.rworker.submit(run)

    def auto_nr(self, threshold: float, basis: str = "source") -> None:
        """잰 노이즈가 threshold 이상인 컷만 NR 노드를 켜고 나머지는 끈다 (잰 컷만).
        basis: graded = 그레이딩된 화면에서 잰 값 (nr_measure), source = 원본을 분석해 잰 값."""
        with self.lock:
            if self.session is None or self.store is None:
                return
            label = self.store.settings["nr_label"]
            on, off, decided = [], [], {}
            for k, cuts in self.by_key.items():
                if basis == "graded":
                    nz = self.store.cuts.get(k, {}).get("gnoise")
                else:
                    a = self._analysis(k)
                    nz = (a or {}).get("stats", {}).get("noise")
                if nz is None:
                    continue
                (on if nz >= threshold else off).extend(c["id"] for c in cuts)
                decided[k] = bool(nz >= threshold)

        def run():
            a, _ = self.session.set_nodes_enabled(label, True, on) if on else (0, 0)
            b, _ = self.session.set_nodes_enabled(label, False, off) if off else (0, 0)
            with self.lock:                                   # Resolve 에 쓴 뒤에 기록한다
                for k, v in decided.items():
                    self.store.cuts[k]["nr"] = v
            self._bump()
            if not (a or b):
                self._toast(f"라벨이 {label} 인 노드를 찾지 못했거나 분석된 컷이 없습니다", "warn")
            else:
                self._toast(f"{label}: 노이즈가 많은 {a}컷은 켜고 {b}컷은 껐습니다", "ok")

        self.rworker.submit(run)

    def analyze_all(self) -> None:
        """그룹과 상관없이 읽을 수 있는 모든 컷을 분석한다 (노이즈 측정 · 훑어보기용)."""
        with self.lock:
            if self.store is None or self.job is not None:
                return
            targets = [k for k in self.by_key if self.by_key[k][0]["media_ok"] and (self._analysis(k) is None or self._is_stale(k))]
            if not targets:
                self._toast("모든 컷이 이미 분석돼 있습니다")
                return
            self.job = {"kind": "analyze", "total": len(targets), "done": 0, "active": [], "cancel": False,
                        "groups": [], "started": time.time()}
        self._bump(save=False)

        def run():
            try:
                with ThreadPoolExecutor(max_workers=self.n_workers, thread_name_prefix="analyze") as ex:
                    for f in as_completed([ex.submit(self._analyze_key, k) for k in targets]):
                        f.result()
            finally:
                with self.lock:
                    self.job = None
                self._bump()

        threading.Thread(target=run, daemon=True, name="analyze-all").start()

    def export_groups(self) -> None:
        """ShotBalance 그룹을 Resolve 의 컬러 그룹으로 내보낸다."""
        with self.lock:
            if self.session is None or self.store is None:
                return
            groups = {g["name"]: [c["id"] for k in self._group_keys(gid) for c in self.by_key.get(k, [])]
                      for gid, g in self.store.groups.items()}
            groups = {n: ids for n, ids in groups.items() if ids}
        if not groups:
            self._toast("내보낼 그룹이 없습니다")
            return

        def run():
            ng, nc = self.session.export_groups(groups)
            if nc:
                self._toast(f"Resolve 컬러 그룹 {ng}개에 {nc}컷을 넣었습니다", "ok")
            else:
                self._toast("Resolve 에 그룹을 만들지 못했습니다 (Resolve 19 이상에서 됩니다)", "warn")

        self.rworker.submit(run)

    # ================================================================ 인물
    def _people(self, gid: str) -> list[dict]:
        """그룹에서 구분한 인물과, 각 인물로 묶인 얼굴들 (얼굴이 많은 인물부터)."""
        out: dict[int, dict] = {}
        for k in self._group_keys(gid):
            c, entry = self.store.cuts[k], self.store.analysis.get(k) or {}
            labels = c.get("people") or {}
            for fi, g in (c.get("auto") or {}).get("people", []):
                name = entry.get(f"thumb_f{fi}")
                p = out.setdefault(g, {"id": g, "faces": [], "edited": False})
                p["faces"].append({"key": k, "fi": fi, "index": self._order(k),
                                   "thumb": f"thumb/{name}?v={entry.get('t', 0)}" if name else None})
                p["edited"] = p["edited"] or str(fi) in labels
        return sorted(out.values(), key=lambda p: -len(p["faces"]))

    def set_people(self, gid: str, action: str, faces: list) -> None:
        """그룹 안의 인물 묶음을 사람이 고친다. faces: [[컷 키, 얼굴 번호], …]
        merge: 고른 얼굴들이 속한 인물을 모두 한 사람으로.  split: 고른 얼굴을 각각 다른 사람으로 떼어 낸다.
        reset: 이 그룹에서 사람이 고친 것을 모두 지운다."""
        with self.lock:
            if self.store is None or gid not in self.store.groups:
                return
            keys = self._group_keys(gid)
            picked = [(str(k), int(n)) for k, n in faces if str(k) in keys]
            self._push_undo()
            if action == "reset":
                for k in keys:
                    self.store.cuts[k]["people"] = {}
            elif action == "split":
                for k, n in picked:
                    self.store.cuts[k].setdefault("people", {})[str(n)] = "solo:" + uuid.uuid4().hex[:8]
            elif action == "merge" and picked:
                def who(k, n):
                    return next((g for fi, g in (self.store.cuts[k].get("auto") or {}).get("people", []) if fi == n), None)
                gids = {who(k, n) for k, n in picked} - {None}
                members = [(k, fi) for k in keys for fi, g in (self.store.cuts[k].get("auto") or {}).get("people", [])
                           if g in gids] + picked
                old = [self.store.cuts[k].get("people", {}).get(str(n), "") for k, n in members]
                label = next((v for v in old if v.startswith("p:")), "p:" + uuid.uuid4().hex[:8])
                for k, n in members:
                    self.store.cuts[k].setdefault("people", {})[str(n)] = label
            else:
                return
            self._rematch({gid})
        self._bump()
        self._schedule_apply()

    # ======================================================== 다른 타임라인
    def sync_timelines(self, ids: list[str]) -> None:
        """같은 소스를 쓰는 다른 타임라인(티저, 다른 버전)에 지금 값을 그대로 쓴다.
        값은 새로 계산하지 않는다: 이 타임라인에서 정한 값을 소스 구간이 겹치는 컷에 복사한다."""
        with self.lock:
            ids = [t for t in ids if t != self.conn.get("timeline_id") and any(x["id"] == t for x in self.timelines)]
            if self.store is None or self.session is None or self.job is not None or not ids:
                return
            self.job = {"kind": "sync", "total": len(ids), "done": 0, "active": [], "cancel": False}
        self._bump(save=False)
        self.rworker.submit(self._sync_timelines, ids)

    def _sync_timelines(self, ids: list[str]) -> None:
        job, label = self.job, self.store.settings["node_label"]
        report: list[tuple[str, dict | None]] = []
        try:
            for tid in ids:
                if job["cancel"]:
                    break
                name = next((t["name"] for t in self.timelines if t["id"] == tid), tid)
                got = self.session.open_timeline(tid, label)
                if got is None:
                    report.append((name, None))
                    continue
                cuts, items = got
                n = dict(ok=0, miss=0, nonode=0, fail=0)
                todo_lut = []
                with self.lock:
                    written = self.store.data.setdefault("written", {}).setdefault(tid, {})
                    written_lut = self.store.data.setdefault("written_lut", {}).setdefault(tid, {})
                    density, match_label = self.store.settings["density"], self.store.settings["match_label"]
                for cut in cuts:
                    with self.lock:
                        key = self.store.find(cut["key"])
                        cdl = self._cdl(key) if key is not None else None
                        if key is not None and cut.get("match_index") is not None:
                            todo_lut.append((cut, self._lut(key)))
                    if cdl is None:
                        n["miss"] += 1
                    elif cut["node_index"] is None:
                        n["nonode"] += 1
                    elif self.session.write_cdl(cut["id"], label, cdl[0], cdl[1], item=items[cut["id"]]):
                        written[cut["id"]] = [list(cdl[0]), list(cdl[1])]
                        n["ok"] += 1
                    else:
                        n["fail"] += 1
                n["fail"] += self._write_luts(todo_lut, density, match_label, written_lut, items)[1]
                report.append((name, n))
                with self.lock:
                    job["done"] += 1
                self._bump(save=False)
        finally:
            try:
                self.session.restore_timeline()
            except Exception:  # noqa: BLE001
                pass
            with self.lock:
                self.job = None
            self._bump()
        for name, n in report:
            if n is None:
                self._toast(f"{name}: 타임라인을 열지 못했습니다", "error")
                continue
            msg = f"{name}: {n['ok']}컷에 적용"
            if n["miss"]:
                msg += f", 같은 소스가 없는 컷 {n['miss']}개"
            if n["nonode"]:
                msg += f", 노드가 없는 컷 {n['nonode']}개"
            if n["fail"]:
                msg += f", Resolve 가 받지 않은 컷 {n['fail']}개"
            self._toast(msg, "warn" if (n["fail"] or n["nonode"]) else "ok")

    # ================================================================ 그룹
    def _order(self, key: str) -> int:
        cs = self.by_key.get(key)
        return cs[0]["index"] if cs else 10 ** 9

    def _group_keys(self, gid: str) -> list[str]:
        ks = [k for k, c in self.store.cuts.items() if c.get("group") == gid and k in self.by_key]
        return sorted(ks, key=self._order)

    def _new_group(self, name: str | None = None) -> str:
        d = self.store.data
        n = d["next_group"]
        d["next_group"] = n + 1
        gid = f"g{n}"
        self.store.groups[gid] = {"id": gid, "name": name or f"그룹 {n}",
                                  "color": config.GROUP_COLORS[(n - 1) % len(config.GROUP_COLORS)],
                                  "mode": "reference", "ref": None, "intent": new_intent()}
        d["group_order"].append(gid)
        return gid

    def create_group(self, keys: list[str], name: str | None = None) -> str | None:
        with self.lock:
            if self.store is None:
                return None
            self._push_undo()
            gid = self._new_group(name)
            touched = self._move(keys, gid)
            self._rematch(touched | {gid})
        self._bump()
        self._schedule_apply()
        return gid

    def _move(self, keys: list[str], gid: str | None) -> set[str]:
        touched: set[str] = set()
        for k in keys:
            if k not in self.by_key:
                continue
            c = self.store.cut(k)
            old = c.get("group")
            if old == gid:
                continue
            if old and old in self.store.groups:
                touched.add(old)
                if self.store.groups[old].get("ref") == k:
                    self.store.groups[old]["ref"] = None
            c["group"] = gid
            c["auto"] = None
            if gid:
                touched.add(gid)
        return touched

    def assign(self, keys: list[str], gid: str | None) -> None:
        with self.lock:
            if self.store is None or (gid and gid not in self.store.groups):
                return
            self._push_undo()
            self._rematch(self._move(keys, gid))
        self._bump()
        self._schedule_apply()

    def update_group(self, gid: str, name=None, mode=None, ref=..., color=None, strength=None, method=None) -> None:
        with self.lock:
            g = self.store.groups.get(gid) if self.store else None
            if g is None:
                return
            self._push_undo()
            rematch = False
            if name is not None and str(name).strip():
                g["name"] = str(name).strip()[:40]
            if color is not None:
                g["color"] = str(color)
            if strength is not None:
                g["strength"] = round(float(np.clip(float(strength), 0.0, 1.0)), 2)
            if method in ("level", "edge") and method != g.get("method", "level"):
                g["method"], rematch = method, True
            if mode in ("reference", "median") and mode != g["mode"]:
                g["mode"], rematch = mode, True
            if ref is not ... and ref != g.get("ref"):
                if ref is None or self.store.cuts.get(ref, {}).get("group") == gid:
                    g["ref"], rematch = ref, True
                    if ref is not None:
                        g["mode"] = "reference"
            if rematch:
                self._rematch({gid})
        self._bump()
        self._schedule_apply()

    def delete_group(self, gid: str) -> None:
        with self.lock:
            if self.store is None or gid not in self.store.groups:
                return
            self._push_undo()
            for c in self.store.cuts.values():
                if c.get("group") == gid:
                    c["group"], c["auto"] = None, None
            del self.store.groups[gid]
            self.store.data["group_order"] = [g for g in self.store.data["group_order"] if g != gid]
        self._bump()
        self._schedule_apply()

    def import_groups(self, source: str = "resolve") -> None:
        with self.lock:
            if self.store is None:
                return
            self._push_undo()
            n = self._import_groups(source)
        self._bump()
        self._schedule_apply()
        self._toast(f"Resolve 에서 그룹 {n}개를 가져왔습니다" if n else "가져올 그룹이 없습니다")

    def _import_groups(self, source: str) -> int:
        field = "resolve_group" if source == "resolve" else "clip_color"
        names: dict[str, list[str]] = {}
        for c in self.cuts:
            if c.get(field):
                names.setdefault(c[field], []).append(c["key"])
        by_name = {g["name"]: gid for gid, g in self.store.groups.items()}
        touched: set[str] = set()
        for name, keys in names.items():
            gid = by_name.get(name) or self._new_group(name)
            touched |= self._move(keys, gid)
        self._rematch(touched)
        return len(names)

    # ================================================================ 매칭
    def _rematch(self, gids) -> None:
        for gid in gids:
            g = self.store.groups.get(gid)
            if g is None:
                continue
            keys = self._group_keys(gid)
            shots = []
            for k in keys:
                a = self._analysis(k)
                if a is not None and self._is_stale(k):
                    a = None
                if a is not None:
                    labels = self.store.cuts[k].get("people") or {}
                    a = {**a, "faces": [{**f, "fi": n, **({"ident": labels[str(n)]} if str(n) in labels else {})}
                                        for n, f in enumerate(a.get("faces", []))]}
                shots.append(ShotIn(k, self._order(k), a, excluded=bool(self.store.cuts[k].get("excluded")),
                                    name=self.by_key[k][0]["src_name"]))
            if not any(s.analysis is not None for s in shots):
                continue
            # 맞추는 방식: level = 그룹 전체를 기준과 같게, edge = 앞 컷의 끝과 뒤 컷의 처음을 잇는다
            res, info = match_group(shots, g.get("ref"), "continuity" if g.get("method") == "edge" else g.get("mode", "reference"))
            for k in keys:
                self.store.cuts[k]["auto"] = res[k] if (self._analysis(k) is not None and not self._is_stale(k)) else None
            g["info"] = info

    def analyze(self, gids: list[str] | None = None, force: bool = False) -> None:
        with self.lock:
            if self.store is None or self.job is not None:
                return
            groups = [g for g in (gids or list(self.store.groups)) if g in self.store.groups]
            targets, seen = [], set()
            for gid in groups:
                for k in self._group_keys(gid):
                    cut = self.by_key[k][0]
                    if k in seen or not cut["media_ok"]:
                        continue                      # 제외한 컷도 측정은 해 둔다 (다시 포함하면 바로 매칭)
                    seen.add(k)
                    entry = self.store.analysis.get(k)
                    if force or entry is None or entry.get("a") is None or self._is_stale(k):
                        targets.append(k)
            if not groups:
                self._toast("먼저 컷을 그룹으로 묶어 주세요")
                return
            self._push_undo()
            self.job = {"kind": "analyze", "total": len(targets), "done": 0, "active": [], "cancel": False,
                        "groups": groups, "started": time.time()}
        self._bump(save=False)
        threading.Thread(target=self._run_analysis, args=(targets, groups), daemon=True, name="analysis").start()

    def cancel(self) -> None:
        with self.lock:
            if self.job is not None:
                self.job["cancel"] = True
        self._bump(save=False)

    def _analyze_key(self, key: str) -> None:
        job = self.job
        cut = self.by_key.get(key, [None])[0]
        if cut is None or job is None or job["cancel"]:
            return
        with self.lock:
            job["active"].append(key)
        self._bump(save=False)
        try:
            a, thumbs = analyze_clip(lambda: self._open(cut), cut["src_in"], cut["src_out"],
                                     lambda g: self._space_for(cut, g)[0], self.faces, name=cut["src_name"],
                                     cancel=lambda: job["cancel"])
            entry = {"a": a, "t": int(time.time())}
            with self.lock:
                if key in self.store.cuts:
                    self.store.cuts[key]["people"] = {}       # 얼굴 번호가 새로 매겨지므로 사람이 고친 것은 지운다
            for kind, data in thumbs.items():
                name = self._thumb_name(key, kind)
                (self.cache / "thumbs" / name).write_bytes(data)
                entry["thumb" + ("_" + kind if kind else "")] = name
        except Cancelled:
            entry = None
        except DecodeError as e:
            entry = {"a": None, "error": str(e)}
        except Exception as e:  # noqa: BLE001
            entry = {"a": None, "error": f"분석 오류: {type(e).__name__}: {str(e)[:120]}"}
        with self.lock:
            if entry is not None:
                self.store.analysis[key] = entry
                self.store.touch(analysis=True)
            job["active"].remove(key)
            job["done"] += 1
        self._bump(save=False)

    def _run_analysis(self, targets: list[str], groups: list[str]) -> None:
        job = self.job
        if targets:
            with ThreadPoolExecutor(max_workers=self.n_workers, thread_name_prefix="analyze") as ex:
                for f in as_completed([ex.submit(self._analyze_key, k) for k in targets]):
                    f.result()
        with self.lock:
            cancelled = job["cancel"]
            errors = n_flag = 0
            try:
                self._rematch(groups)
                errors = sum(1 for k in targets if self.store.analysis.get(k, {}).get("error"))
                n_flag = sum(1 for g in groups for k in self._group_keys(g)
                             if (self.store.cuts[k].get("auto") or {}).get("exp_conf") == "low")
            except Exception as e:  # noqa: BLE001  매칭이 실패해도 작업 표시는 반드시 내린다
                self.job = None
                self._bump()
                self._toast(f"매칭 중 오류가 났습니다: {type(e).__name__}: {str(e)[:120]}", "error")
                raise
            # 쓰기를 먼저 걸고 작업 표시를 내린다: 작업이 끝난 것을 본 쪽(화면 · 다음 작업)이 쓰기가 줄에 서기 전에
            # Resolve 상태를 읽으면 아직 안 쓴 값을 '동기화 필요' 로 본다 (느린 PC 에서 드러나던 틈)
            self._schedule_apply()
            self.job = None
        self._bump()
        if cancelled:
            self._toast("분석을 멈췄습니다. 끝난 컷까지만 반영했습니다")
        else:
            msg = "매칭을 마쳤습니다"
            if n_flag:
                msg += f". 확인이 필요한 컷이 {n_flag}개 있습니다"
            if errors:
                msg += f". 읽지 못한 컷이 {errors}개 있습니다"
            self._toast(msg, "warn" if (n_flag or errors) else "ok")

    # ============================================================ 그룹 제안
    def suggest_groups(self) -> None:
        """그룹에 들지 않은 컷을 측정하고, 같은 세팅으로 보이는 컷끼리 묶어 제안한다. 묶는 것은 사람이 정한다."""
        with self.lock:
            if self.store is None or self.job is not None:
                return
            free = [k for k in self.by_key if not self.store.cuts[k].get("group") and self.by_key[k][0]["media_ok"]]
            targets = [k for k in free if self._analysis(k) is None or self._is_stale(k)]
            if len(free) < 2:
                self._toast("그룹에 들지 않은 컷이 두 개 이상 있어야 합니다")
                return
            self.job = {"kind": "suggest", "total": len(targets), "done": 0, "active": [], "cancel": False,
                        "groups": [], "started": time.time()}
        self._bump(save=False)
        threading.Thread(target=self._run_suggest, args=(free, targets), daemon=True, name="suggest").start()

    def _run_suggest(self, free: list[str], targets: list[str]) -> None:
        from .analysis.suggest import suggest
        job = self.job
        try:
            if targets:
                with ThreadPoolExecutor(max_workers=self.n_workers, thread_name_prefix="analyze") as ex:
                    for f in as_completed([ex.submit(self._analyze_key, k) for k in targets]):
                        f.result()
            with self.lock:
                items = [(k, self._order(k), self._analysis(k)) for k in free
                         if k in self.store.cuts and not self.store.cuts[k].get("group") and self._analysis(k) is not None]
                self.suggestions = [] if job["cancel"] else suggest(items)
                n = len(self.suggestions)
        finally:
            with self.lock:
                self.job = None
            self._bump()
        if not job["cancel"]:
            self._toast(f"같은 세팅으로 보이는 묶음 {n}개를 찾았습니다. 확인하고 묶어 주세요" if n else
                        "같은 세팅으로 보이는 컷을 찾지 못했습니다", "ok" if n else "info")

    def resolve_suggestion(self, index: int, accept: bool) -> None:
        with self.lock:
            if not 0 <= index < len(self.suggestions):
                return
            keys = [k for k in self.suggestions.pop(index) if k in self.store.cuts and not self.store.cuts[k].get("group")]
        if accept and len(keys) >= 2:
            self.create_group(keys)
            self.analyze()
        else:
            self._bump(save=False)

    def _suggestions(self) -> list[dict]:
        out = []
        for keys in self.suggestions:
            keys = [k for k in keys if k in self.by_key and not self.store.cuts[k].get("group")]
            if len(keys) >= 2:
                out.append({"keys": keys})
            else:
                out.append({"keys": []})
        return out

    # ================================================================ 의도
    def intent(self, scope: str, keys: list[str] | None = None, gid: str | None = None,
               exp: float = 0.0, temp: float = 0.0, tint: float = 0.0, sat: float = 0.0, reset: bool = False,
               con: float = 0.0) -> None:
        with self.lock:
            if self.store is None:
                return
            targets = []
            if scope == "group":
                g = self.store.groups.get(gid or "")
                if g is not None:
                    targets.append(g["intent"])
            else:
                for k in keys or []:
                    c = self.store.cuts.get(k)
                    if c is not None and k in self.by_key and not c.get("locked"):
                        targets.append(c["intent"])
            if not targets:
                return
            fields = "".join(n for n, v in (("e", exp), ("t", temp), ("n", tint), ("s", sat), ("c", con)) if v)
            self._push_undo(None if reset else f"intent|{scope}|{gid}|{','.join(sorted(keys or []))}|{fields}")
            for it in targets:
                if reset:
                    it.update(new_intent())
                else:
                    it["exp"] = round(float(np.clip(it["exp"] + exp, -6, 6)), 4)
                    it["temp"] = round(float(np.clip(it["temp"] + temp, -40, 40)), 3)
                    it["tint"] = round(float(np.clip(it["tint"] + tint, -40, 40)), 3)
                    it["sat"] = round(float(np.clip(it.get("sat", 0.0) + sat, -1.3, 0.85)), 5)
                    it["con"] = round(float(np.clip(it.get("con", 0.0) + con, -1.0, 1.0)), 5)
        self._bump()
        self._schedule_apply()

    # ============================================================ 틴트 판정
    def _still_skin(self, rgb: np.ndarray) -> list | None:
        """Resolve 가 내보낸 스틸(출력, 709 인코딩)에서 얼굴을 찾아 볼 · 이마 피부색을 잰다. 틴트 판정의 'Resolve 화면' 기준."""
        try:
            if not self.faces.available:
                return None
            from .analysis.measure import sample_skin
            img = np.clip(rgb, 0, 1).astype(np.float32)
            bgr = (img[:, :, ::-1] * 255 + 0.5).astype(np.uint8)
            out = []
            for f in self.faces.detect(bgr):
                if f["score"] < TINT_FACE_SCORE:
                    continue
                sk = sample_skin(img, f["lm"], None, f["score"])
                if sk is None or sk["quality"] < 0.3:
                    continue
                out.append({"rgb": [round(float(v), 5) for v in sk["rgb"]], "q": round(float(sk["quality"]), 3)})
            out.sort(key=lambda d: -d["q"])
            return out[:6] or None
        except Exception as e:  # noqa: BLE001  틴트 판정을 못 해도 썸네일은 받는다
            print(f"[tint] 스틸 피부 측정 실패: {type(e).__name__}: {e}")
            return None

    def _tint(self, k: str) -> dict | None:
        """컷의 틴트 판정과 제안 (틴트 버튼 칸, + 는 마젠타를 더하라).
        피부가 있으면 피부(최신 Resolve 화면이 있으면 그 출력, 없으면 LOOK 전 계산), 없으면 무채색으로."""
        c = self.store.cuts.get(k)
        a = self._analysis(k)
        if c is None or a is None or self._is_stale(k):
            return None
        t = self.total(k)
        rt = c.get("rthumb") or {}
        fresh = bool(rt.get("skin")) and rt.get("sig") == self._rthumb_sig(k)
        sig = (tuple(round(float(v), 5) for v in t["slope"]), tuple(round(float(v), 5) for v in t["offset"]),
               round(float(t["sat"]), 4), rt.get("t") if fresh else None, id(a), tuple((c.get("auto") or {}).get("notes") or ()))
        hit = self._tint_cache.get(k)
        if hit and hit[0] == sig:
            return hit[1]
        slope, off, sat = np.asarray(t["slope"], np.float64), np.asarray(t["offset"], np.float64), float(t["sat"])
        notes = set((c.get("auto") or {}).get("notes") or [])
        light = bool({"light_color", "light_on_skin"} & notes)
        faces = [f for f in (a.get("faces") or [])
                 if f.get("quality", 0) >= SKIN_MIN_Q and f.get("clip", 0) < 0.4 and all(v > 0 for v in (f.get("rgb") or [0]))]
        # LOOK 전 피부: 얼굴마다 스킨 라인에 올리는 틴트를 구해 품질로 가중 평균
        pre, w_pre, degs = [], [], []
        for f in faces:
            rgb = np.asarray(f["rgb"], np.float64)
            deg, ch = tintm.pre_look(rgb, slope, off, sat)
            if ch < tintm.MIN_CHROMA:
                continue
            x = tintm.solve_skin(rgb, slope, off, sat)
            if x is None:
                continue
            pre.append(x)
            w_pre.append(float(f["quality"]))
            degs.append(tintm.ang_err(deg))
        skin_pre = float(np.average(pre, weights=w_pre)) if pre else None
        deg_pre = float(np.average(degs, weights=w_pre)) if pre else None
        # Resolve 화면(출력) 피부: 각도 차이를 LOOK 전 기울기로 칸으로 바꾼다 (LOOK 이 색상을 크게 돌리지 않는다고 보고)
        skin_out = deg_out = None
        if fresh:
            ss = [(tintm.hue(d["rgb"]), d["q"]) for d in rt["skin"]]
            ss = [((deg, ch), q) for (deg, ch), q in ss if ch >= tintm.MIN_CHROMA]
            if ss:
                deg_out = float(np.average([tintm.ang_err(deg) for (deg, _), _ in ss], weights=[q for _, q in ss]))
                ref = np.asarray(faces[0]["rgb"], np.float64) if faces else tintm.CANON_DWG
                skin_out = -deg_out / tintm.sensitivity(ref, slope, off, sat)
        # 무채색: 화면에서 가장 채도가 낮은 미드톤이 정말 무채색에 가까울 때만
        neu = None
        st = (a.get("head") or {}).get("stats") or {}
        if st.get("chroma_neutral") is not None and float(st.get("sat_neutral", 9)) <= tintm.NEUTRAL_MAX_SAT:
            neu = -float(tintm.neutral(st["chroma_neutral"], slope))
        # 피부가 스킨 라인에서 아주 멀거나 무채색이 크게 기운 것은 WB 가 틀린 것이 아니라 의도한 조명 색이다 (LED 무대 등)
        main = skin_out if skin_out is not None else skin_pre if skin_pre is not None else neu
        if main is not None and abs(main) > tintm.LIGHT_BTN:
            light = True
        if light:
            basis, sug = "light", None
        elif skin_out is not None:
            basis, sug = "out", skin_out
        elif skin_pre is not None:
            basis, sug = "skin", skin_pre
        elif neu is not None:
            basis, sug = "neutral", neu
        else:
            basis, sug = None, None
        if sug is not None:
            sug = float(np.clip(sug, -tintm.MAX_BTN, tintm.MAX_BTN))
        skin_s = skin_out if skin_out is not None else skin_pre
        conflict = bool(skin_s is not None and neu is not None and abs(skin_s) >= 1.0 and abs(neu) >= 1.0
                        and np.sign(skin_s) != np.sign(neu))
        rep = dict(t=None if sug is None else round(sug, 2), basis=basis, verdict=tintm.verdict(sug) if basis != "light" else "light",
                   flag=bool(sug is not None and abs(sug) >= tintm.WARN_BTN),
                   deg=None if (deg_out if basis == "out" else deg_pre) is None else round(deg_out if basis == "out" else deg_pre, 1),
                   skin_pre=None if skin_pre is None else round(skin_pre, 2), skin_out=None if skin_out is None else round(skin_out, 2),
                   neutral=None if neu is None else round(neu, 2), faces=len(pre) or (len(rt.get("skin") or []) if fresh else 0),
                   conflict=conflict)
        self._tint_cache[k] = (sig, rep)
        return rep

    def tint_fix(self, keys: list[str] | None = None, gid: str | None = None) -> None:
        """틴트 제안대로. gid 를 주면 그룹 틴트를 그룹 안 컷 제안의 중앙값만큼 (매칭된 관계는 그대로),
        아니면 고른 컷마다 자기 제안만큼 옮긴다."""
        with self.lock:
            if self.store is None:
                return
            if gid:
                keys = [k for k in self._group_keys(gid) if not self.store.cuts[k].get("excluded")]
            reps = {k: self._tint(k) for k in (keys or []) if k in self.by_key}
            reps = {k: r for k, r in reps.items() if r and r["t"] is not None and not self.store.cuts[k].get("locked")}
            if not reps:
                self._toast("틴트를 판단할 수 있는 컷이 없습니다 (얼굴이나 무채색이 있어야 하고, 색 조명 컷은 판단하지 않습니다)")
                return
            if gid:
                d = float(np.median([r["t"] for r in reps.values()]))
                if abs(d) < tintm.OK_BTN / 2:
                    self._toast("그룹 틴트는 이미 적정입니다")
                    return
                self._push_undo()
                g = self.store.groups[gid]["intent"]
                g["tint"] = round(float(np.clip(g["tint"] + d, -40, 40)), 2)
                msg = f"그룹 틴트를 {'마젠타' if d > 0 else '그린'} 쪽으로 {abs(d):.1f}칸 옮겼습니다 ({len(reps)}컷의 중앙값)"
            else:
                todo = {k: r for k, r in reps.items() if abs(r["t"]) >= tintm.OK_BTN / 2}
                if not todo:
                    self._toast("틴트는 이미 적정입니다")
                    return
                self._push_undo()
                for k, r in todo.items():
                    it = self.store.cuts[k]["intent"]
                    it["tint"] = round(float(np.clip(it["tint"] + r["t"], -40, 40)), 2)
                msg = (f"틴트를 {'마젠타' if next(iter(todo.values()))['t'] > 0 else '그린'} 쪽으로 {abs(next(iter(todo.values()))['t']):.1f}칸 옮겼습니다"
                       if len(todo) == 1 else f"{len(todo)}컷의 틴트를 제안대로 옮겼습니다")
        self._toast(msg)
        self._bump()
        self._schedule_apply()

    # ============================================================ 같은 인물 피부톤
    def _skin_face(self, k: str, faces: list, fi: int, t: dict) -> tuple | None:
        """얼굴 하나의 피부색이 EXPOSURE · 채도를 지난 뒤 어디에 있는지: (따뜻함, 마젠타 [WB 버튼 칸], 밝기 [스톱])."""
        if fi >= len(faces):
            return None
        f = faces[fi]
        rgb = np.asarray(f.get("rgb") or [0, 0, 0], np.float64)
        if f.get("quality", 0) < SKIN_MIN_Q or np.any(rgb <= 0) or f.get("clip", 0) >= 0.4:
            return None
        rg, bg = np.log2(rgb[0] / rgb[1]), np.log2(rgb[2] / rgb[1])
        if not (-0.2 <= rg <= 1.8 and -2.0 <= bg <= 0.4):        # 피부로 보기 어려운 색 (잘못 찾은 얼굴, 그래픽)
            return None
        lin = np.maximum(np.asarray(t["slope"], np.float64) * rgb + np.asarray(t["offset"], np.float64), 1e-6)
        lg = np.log2(lin)
        m = float(lg @ EXPOSURE_W.astype(np.float64))
        lg = m + float(t["sat"]) * (lg - m)                      # 채도는 휘도를 두고 색도만 늘린다 (MATCH 노드)
        k_ = config.WB_STEP
        return ((lg[0] - lg[2]) / (2 * k_), ((lg[0] + lg[2]) / 2 - lg[1]) / (1.5 * k_),
                float(np.log2(max(float(lin @ EXPOSURE_W.astype(np.float64)), 1e-9))))

    def _skin_report(self, gids: set | None = None) -> dict[str, dict]:
        """그룹 안에서 같은 인물의 피부가 다른 컷과 얼마나 다른지 (컷 키 → 보고).
        전체를 같게: 기준 컷에 그 인물이 있으면 기준 컷과, 없으면 다른 컷들의 중앙값과.
        컷 경계 잇기: 그 인물이 나오는 바로 앞 · 뒤 컷과 (조명이 계속 변하는 그룹이라 멀리 있는 컷과 비교하지 않는다)."""
        out: dict[str, dict] = {}
        for gid, g in self.store.groups.items():
            if gids is not None and gid not in gids:
                continue
            keys = self._group_keys(gid)
            rows: dict[str, dict] = {}
            for k in keys:
                c = self.store.cuts.get(k) or {}
                ppl = (c.get("auto") or {}).get("people") or []
                a = self._analysis(k)
                # 피부에 색 조명이 걸린 컷은 피부색이 조명색이다: 비교하지 않는다 (매칭도 그 컷의 스킨을 믿지 않는다)
                if not ppl or a is None or self._is_stale(k) or c.get("excluded") or \
                        {"light_color", "light_on_skin"} & set((c.get("auto") or {}).get("notes") or []):
                    continue
                t = self.total(k)
                faces = a.get("faces") or []
                for fi, pid in ppl:
                    v = self._skin_face(k, faces, int(fi), t)
                    if v is not None and pid not in rows.setdefault(k, {}):
                        rows[k][pid] = v
            order = [k for k in keys if rows.get(k)]
            edge = g.get("method") == "edge"
            ref = g.get("ref") if not edge and g.get("ref") in rows else None
            for i, k in enumerate(order):
                if k == ref:
                    continue
                ds, basis = [], set()
                for pid, v in rows[k].items():
                    if edge:
                        refs = [rows[o][pid] for o in (next((o for o in reversed(order[:i]) if pid in rows[o]), None),
                                                       next((o for o in order[i + 1:] if pid in rows[o]), None)) if o]
                        b = "edge"
                    elif ref is not None and pid in rows[ref]:
                        refs, b = [rows[ref][pid]], "ref"
                    else:
                        refs, b = [rows[o][pid] for o in order if o != k and pid in rows[o]], "median"
                    if not refs:
                        continue
                    med = np.median(np.asarray(refs, np.float64), axis=0)
                    ds.append(np.asarray(v, np.float64) - med)
                    basis.add(b)
                if not ds:
                    continue
                d = np.mean(ds, axis=0)
                out[k] = dict(temp=round(float(d[0]), 2), tint=round(float(d[1]), 2), exp=round(float(d[2]), 3),
                              people=len(ds), basis=sorted(basis)[0] if len(basis) == 1 else "mixed",
                              flag=bool(max(abs(d[0]), abs(d[1])) >= SKIN_FLAG))
        return out

    def skin_fix(self, keys: list[str]) -> None:
        """피부톤 맞추기: 고른 컷의 WB(따뜻함 · 마젠타)를 같은 인물의 다른 컷 쪽으로 차이만큼 옮긴다. 밝기는 두고 색만."""
        with self.lock:
            if self.store is None:
                return
            rep = self._skin_report()
            todo = [(k, rep[k]) for k in keys if k in rep and k in self.by_key and not self.store.cuts[k].get("locked")]
            todo = [(k, r) for k, r in todo if max(abs(r["temp"]), abs(r["tint"])) >= SKIN_MIN_FIX]
            if not todo:
                self._toast("맞출 피부톤 차이가 없습니다 (같은 그룹에 같은 인물이 나오는 컷이 있어야 합니다)")
                return
            self._push_undo()
            # 한 번에 여러 컷을 맞추면 서로의 기준이 같이 움직인다 (중앙값 · 앞뒤 컷 비교). 타임라인 순서로 한 컷씩
            # 맞추고 보고를 다시 만드는 것을 몇 번 되풀이한다 (가우스-자이델). 기준 컷과 비교하는 컷은 한 번에 끝난다
            order = sorted({k for k, _ in todo}, key=self._order)
            gids = {self.store.cuts[k].get("group") for k in order}
            for _ in range(SKIN_PASSES):
                moved = 0.0
                for k in order:
                    r = self._skin_report(gids).get(k)
                    if r is None or max(abs(r["temp"]), abs(r["tint"])) < 0.05:
                        continue
                    it = self.store.cuts[k]["intent"]
                    sat = max(float(self.total(k)["sat"]), 0.3)      # 채도 뒤에서 잰 차이라 채도만큼 나눠야 그만큼 움직인다
                    it["temp"] = round(float(np.clip(it["temp"] - r["temp"] / sat, -40, 40)), 2)
                    it["tint"] = round(float(np.clip(it["tint"] - r["tint"] / sat, -40, 40)), 2)
                    moved = max(moved, abs(r["temp"]), abs(r["tint"]))
                if moved < SKIN_MIN_FIX:
                    break
            n = len(todo)
        self._toast(f"{n}컷의 피부톤을 같은 인물의 다른 컷에 맞췄습니다")
        self._bump()
        self._schedule_apply()

    def set_cut(self, keys: list[str], locked=None, excluded=None, use_exp=..., use_wb=..., use_black=...,
                use_sat=..., space=...) -> None:
        with self.lock:
            if self.store is None:
                return
            self._push_undo()
            regroup: set[str] = set()
            for k in keys:
                if k not in self.by_key:
                    continue
                c = self.store.cut(k)
                if locked is not None and bool(locked) != bool(c.get("locked")):
                    if locked:
                        t = self.total(k)
                        c["frozen"] = {"exp": t["exp"], "wb": t["wb"], "slope": t["slope"], "offset": t["offset"],
                                       "black": t["black"], "sat": t["sat"], "con": t["con"]}
                    else:
                        c["frozen"] = None
                    c["locked"] = bool(locked)
                if excluded is not None and bool(excluded) != bool(c.get("excluded")):
                    c["excluded"] = bool(excluded)
                    if c.get("group"):
                        regroup.add(c["group"])
                if use_exp is not ...:
                    c["use_exp"] = None if use_exp is None else bool(use_exp)
                if use_wb is not ...:
                    c["use_wb"] = None if use_wb is None else bool(use_wb)
                if use_black is not ...:
                    c["use_black"] = None if use_black is None else bool(use_black)
                if use_sat is not ...:
                    c["use_sat"] = None if use_sat is None else bool(use_sat)
                if space is not ...:
                    c["space"] = space if space in spaces.SPACES else None
                    if c.get("group"):
                        regroup.add(c["group"])
                    self.quick.pop(k, None)
            self._rematch(regroup)
        self._bump()
        self._start_quick_thumbs()
        self._schedule_apply()

    def set_settings(self, **kw) -> None:
        with self.lock:
            if self.store is None:
                return
            st = self.store.settings
            rescan = False
            for k, v in kw.items():
                if k not in config.DEFAULT_SETTINGS:
                    continue
                if k in ("node_label", "match_label", "nr_label", "grain_label", "trim_label", "adj_label", "look_label"):
                    v = str(v).strip()[:40] or config.DEFAULT_SETTINGS[k]
                    rescan = rescan or v != st[k]
                elif k == "density":
                    try:
                        v = lut.quantize(1.0, float(v))[1]
                    except (TypeError, ValueError):
                        continue
                elif k == "apply_mode":
                    if v not in ("linear_gain", "di_offset"):
                        continue
                elif k == "trim_space":
                    if v not in ("auto", "display", "log"):
                        continue
                elif k in ("default_log", "default_display"):
                    if v not in spaces.SPACES:
                        continue
                else:
                    v = bool(v)
                st[k] = v
            if "default_log" in kw:
                self._rematch(list(self.store.groups))
        self._bump()
        if rescan:
            self.rescan()
        else:
            self._schedule_apply()

    # ========================================================== 되돌리기
    # ============================================================ 복사 · 붙여넣기
    PASTE_PARTS = ("exposure", "sat", "trim", "adj", "nodes")

    def copy_cut(self, key: str) -> None:
        """컷의 값을 복사해 둔다 (그 순간의 값). 붙여넣기는 paste_cut."""
        with self.lock:
            if self.store is None or key not in self.by_key:
                return
            c = self.store.cut(key)
            cut = self.by_key[key][0]
            t = self.total(key)
            self.clipboard = dict(
                key=key, index=cut["index"], name=cut["name"],
                frozen={"exp": t["exp"], "wb": t["wb"], "slope": t["slope"], "offset": t["offset"], "black": t["black"], "sat": t["sat"], "con": t["con"]},
                intent=dict(c["intent"]), use={k: c.get(k) for k in ("use_exp", "use_wb", "use_black", "use_sat")},
                trim=json.loads(json.dumps(c.get("trim"))) if c.get("trim") else None,
                adj=dict(c["adj"]) if c.get("adj") else None,
                grain=c.get("grain"), nr=(self._nr_state(key) if self._nr_index(cut) else None))
        self._toast(f"{cut['index']:02d}번 컷의 값을 복사했습니다. 다른 컷을 고르고 Ctrl+V 로 붙여 넣으세요")
        self._bump(save=False)

    def paste_cut(self, keys, mode: str = "result", parts=None) -> None:
        """복사한 값을 붙여 넣는다.
        mode: result = 최종 값을 그대로 (노출 · 화이트밸런스 · 블랙 · 채도가 원본 컷과 똑같다. 붙인 컷은 잠겨 자동 매칭이 바꾸지 않는다.
              잠금을 풀면 자동값으로 돌아간다), intent = 손으로 바꾼 값(밝게 · 따뜻하게 · 채도)만 (자동 매칭은 그대로).
        parts: exposure · sat · trim(마지막 다듬기) · adj(암부 디테일) · nodes(NR · 그레인 켜짐)."""
        cb = self.clipboard
        parts = [p for p in (parts or ("exposure", "sat", "trim", "adj")) if p in self.PASTE_PARTS]
        with self.lock:
            if self.store is None or cb is None:
                if cb is None:
                    self._toast("먼저 컷을 고르고 Ctrl+C 로 복사하세요", "warn")
                return
            if self.job is not None:
                self._toast("다른 작업이 끝난 뒤에 다시 눌러 주세요", "warn")
                return
            keys = [k for k in (keys or []) if k in self.by_key and k != cb["key"]]
            if not keys:
                self._toast("붙여 넣을 다른 컷을 고르세요", "warn")
                return
            self._push_undo()
            nodes_todo = []
            for k in keys:
                c = self.store.cut(k)
                if mode == "intent":
                    if "exposure" in parts:
                        for f in ("exp", "temp", "tint"):
                            c["intent"][f] = cb["intent"][f]
                        for f in ("use_exp", "use_wb", "use_black"):
                            c[f] = cb["use"][f]
                    if "sat" in parts:
                        c["intent"]["sat"] = cb["intent"]["sat"]
                        c["intent"]["con"] = cb["intent"].get("con", 0.0)
                        c["use_sat"] = cb["use"]["use_sat"]
                elif "exposure" in parts or "sat" in parts:
                    now = self.total(k)
                    fz = {"exp": now["exp"], "wb": now["wb"], "slope": now["slope"], "offset": now["offset"],
                          "black": now["black"], "sat": now["sat"], "con": now["con"]}
                    if "exposure" in parts:
                        fz.update({f: cb["frozen"][f] for f in ("exp", "wb", "slope", "offset", "black")})
                    if "sat" in parts:
                        fz["sat"] = cb["frozen"]["sat"]
                        fz["con"] = cb["frozen"].get("con", 1.0)
                    c["frozen"], c["locked"] = json.loads(json.dumps(fz)), True
                if "trim" in parts:
                    c["trim"] = json.loads(json.dumps(cb["trim"])) if cb["trim"] else None
                if "adj" in parts:
                    c["adj"] = dict(cb["adj"]) if cb["adj"] else None
                if "nodes" in parts:
                    if cb["grain"] is not None:
                        c["grain"] = cb["grain"]
                    if cb["nr"] is not None:
                        c["nr"] = cb["nr"]
                nodes_todo.append(k)
        self._bump()
        self._schedule_apply()                                 # EXPOSURE · MATCH 는 값 쓰기로
        self._sync_nodes(nodes_todo, [p for p in parts if p in ("trim", "adj", "nodes")])
        what = {"result": "값을 그대로", "intent": "손으로 바꾼 값을"}[mode if mode in ("result", "intent") else "result"]
        self._toast(f"{cb['index']:02d}번 컷의 {what} {len(keys)}컷에 붙여 넣었습니다"
                    + (" (붙인 컷은 잠겼습니다. 잠금을 풀면 자동값으로 돌아갑니다)" if mode == "result" and {"exposure", "sat"} & set(parts) else ""), "ok")

    def _trim_enc(self, cut: dict) -> str:
        """TRIM 노드가 화면 신호(d, 출력 변환 · LOOK 뒤)에 있는지 로그(i)에 있는지: 설정 → 노드 순서 → 지난 다듬기 → 화면 신호."""
        sp = self.store.settings.get("trim_space", "auto")
        if sp in ("display", "log"):
            return "d" if sp == "display" else "i"
        m = self._cm(cut)
        t = self._live_idx(cut, self.store.settings["trim_label"], prefix=False, live=False)
        if m["manual"] and m["odt"] and t:
            return "d" if t[0] > m["odt"] else "i"
        look = self._live_idx(cut, self.store.settings["look_label"], live=False)
        if look and t:
            return "d" if t[0] > look[0] else "i"
        return (self.last_finish or {}).get("enc") or "d"

    def set_fade(self, keys, fade=None, change: dict | None = None) -> None:
        """필름 페이드를 TRIM 노드에 건다 (모든 고른 컷에 같은 곡선. 스틸을 재지 않는다).
        fade: 프리셋 이름(print · matte · vintage), 값 {fl, ft, fc, fs}, 'off' 또는 None(끄기).
        change: 지금 값에 더할 것 {fl: +1 …} (세부 조정)."""
        from .color import finlut
        with self.lock:
            if self.store is None or not keys:
                return
            label = self.store.settings["trim_label"].strip().lower()
            ks = [k for k in keys if k in self.by_key and any(label in (c.get("labels") or []) for c in self.by_key[k])]
            if not ks:
                self._toast(f"라벨이 {self.store.settings['trim_label']} 인 노드가 있는 컷이 없습니다. LOOK 뒤, Grain 앞에 만들어 주세요", "warn")
                return
            if isinstance(fade, str) and fade in finlut.PRESETS:
                base = dict(finlut.PRESETS[fade])
            elif isinstance(fade, dict):
                base = {k: int(fade.get(k, 0)) for k in finlut.FADE_KEYS}
            else:
                base = None if change else {k: 0 for k in finlut.FADE_KEYS}
            self._push_undo(f"fade|{','.join(sorted(ks))}|{','.join(sorted(change))}" if change else None)
            for k in ks:
                c = self.store.cut(k)
                st = self._trim_state(c.get("trim"))
                if not c.get("trim"):
                    st["lut"] = finlut.empty(self._trim_enc(self.by_key[k][0]))
                cur = {f: st["lut"][f] for f in finlut.FADE_KEYS}
                new = dict(base) if base is not None else cur
                for f, d in (change or {}).items():
                    if f in finlut.FADE_KEYS:
                        new[f] = (cur[f] if base is None else new[f]) + int(d)
                st["lut"] = finlut.norm({**st["lut"], **new})
                plain = finlut.is_identity(st["lut"]) and st["slope"] == 1.0 and not any(st["offset"])
                c["trim"] = None if plain else st
        self._bump()
        self._sync_nodes(ks, ["trim"])

    def trim_black(self, keys, delta: float) -> None:
        """TRIM 노드의 블랙 레벨을 손으로 올리고 내린다 (어두운 쪽에만 걸리는 곡선. 미드톤은 그대로).
        delta: 화면 신호에서의 양 (0.0025 = 0.25%). 컷마다 지금 값에 더한다 (그룹 전체면 모든 컷에 같은 양)."""
        from .color import finlut
        with self.lock:
            if self.store is None or not keys:
                return
            label = self.store.settings["trim_label"].strip().lower()
            ks = [k for k in keys if k in self.by_key and any(label in (c.get("labels") or []) for c in self.by_key[k])]
            if not ks:
                self._toast(f"라벨이 {self.store.settings['trim_label']} 인 노드가 있는 컷이 없습니다", "warn")
                return
            self._push_undo(f"tb|{','.join(sorted(ks))}")
            capped = 0
            for k in ks:
                c = self.store.cut(k)
                st = self._trim_state(c.get("trim"))
                if finlut.is_identity(st["lut"]) and not c.get("trim"):
                    st["lut"] = finlut.empty(self._trim_enc(self.by_key[k][0]))
                # 화면 신호(d)에서는 lift 한 단계 = LIFT_STEP. 로그(i)에서는 블랙 근처의 화면 변화가 대략 4배 작다
                step = finlut.LIFT_STEP * (1.0 if st["lut"]["enc"] == "d" else 0.25)
                n = int(round(delta / step))
                new = [v + n for v in st["lut"]["lift"]]
                if any(abs(v) > finlut.LIFT_MAX for v in new):
                    capped += 1
                st["lut"] = finlut.norm({**st["lut"], "lift": new})
                c["trim"] = None if finlut.is_identity(st["lut"]) and st["slope"] == 1.0 and not any(st["offset"]) else st
        self._bump()
        self._sync_nodes(ks, ["trim"])
        if capped:
            self._toast(f"{capped}컷은 블랙을 더 옮길 수 없습니다 (범위 끝)", "warn")

    # ============================================================ Resolve 연동 점검
    def diagnose(self, key: str | None = None) -> None:
        """지금 Resolve 에서 ShotBalance 가 쓰는 API 가 실제로 되는지 한 컷으로 시험한다. 값은 바꾸지 않는다 (끝나면 원래대로).
        스틸 내보내기 · 걸린 LUT 읽기 · LUT 쓰고 읽기 · 노드 켜고 끄기(화면으로 확인) · LOOK 을 끈 화면이 로그인지 ·
        노드 안 도구 이름 · 스틸 한 장에 걸리는 시간."""
        from .resolve import finish as fin
        with self.lock:
            if self.session is None or self.store is None:
                return
            if self.job is not None:
                self._toast("다른 작업이 끝난 뒤에 다시 눌러 주세요", "warn")
                return
            st = self.store.settings
            pool = [c for c in self.cuts if key is None or c["key"] == key]
            if not pool:
                return
            look_l = st["look_label"].strip().lower()
            # 노드가 가장 많이 갖춰진 컷으로 시험한다
            def score(c):
                lb = c.get("labels") or []
                return (any(x.startswith(look_l) for x in lb), c.get("match_index") is not None, len(lb))
            cut = max(pool, key=score)
            self.job = {"kind": "diag", "total": 6, "done": 0, "active": [], "cancel": False, "groups": [], "started": time.time()}
        self._bump(save=False)
        wait = 0.0 if self.conn.get("demo") else 0.5
        tmp = self.cache / "diag"
        tmp.mkdir(parents=True, exist_ok=True)

        def run():
            rows, caps = [], {}

            def add(cid, name, status, detail, affects):
                rows.append(dict(id=cid, name=name, status=status, detail=detail, affects=affects))
                self.job["done"] = min(self.job["total"], self.job["done"] + 1)
                self._bump(save=False)

            try:
                self.session.open_color_page()
                self.session.goto(cut["id"])
                # 1) 스틸
                t0 = time.time()
                a, _ = self._shoot(tmp, "a", wait)
                secs = time.time() - t0
                caps["still"] = a is not None
                add("still", "스틸 내보내기", "ok" if a is not None else "fail",
                    f"{a.shape[1]}×{a.shape[0]}, 한 장 {secs:.1f}초" if a is not None else "ExportCurrentFrameAsStill 이 파일을 만들지 않습니다. 컬러 페이지가 열려 있는지 확인하세요",
                    "마지막 다듬기 · 검수 · 암부 디테일 · Resolve 화면 썸네일 · NR 판단 · 그레인 맞추기")
                caps["still_secs"] = round(secs, 2)
                # 2) 걸린 LUT 읽기
                labels = [st["match_label"], st["trim_label"], st["adj_label"]]
                got = {lb: self.session.read_lut(cut["id"], lb) for lb in labels}
                have = {lb: v for lb, v in got.items() if v is not None}
                present = [lb for lb in labels if lb.strip().lower() in (cut.get("labels") or [])]
                caps["read_lut"] = bool(have) if present else None
                add("read_lut", "노드에 걸린 LUT 읽기", "ok" if have else ("warn" if not present else "fail"),
                    (", ".join(f"{k}: {v or '없음'}" for k, v in have.items()) if have else
                     ("이 컷에 MATCH · TRIM · ADJ 노드가 없어 시험하지 못했습니다" if not present else "GetLUT 이 값을 돌려주지 않습니다 (이 버전에서 지원하지 않음)")),
                    "Resolve 와 동기화 (다른 값 찾기)")
                # 3) LUT 쓰고 다시 읽기 (같은 값을 다시 쓴다)
                if have:
                    lb, v = next(iter(have.items()))
                    ok = self.session.write_lut(cut["id"], lb, v or "")
                    back = self.session.read_lut(cut["id"], lb)
                    caps["write_lut"] = bool(ok) and (back or "") == (v or "")
                    add("write_lut", "LUT 걸기", "ok" if caps["write_lut"] else "fail",
                        f"{lb} 노드에 걸고 다시 읽음" if caps["write_lut"] else f"{lb} 노드에 건 LUT 가 다시 읽히지 않습니다",
                        "채도 · 대비 · 마지막 다듬기 · 암부 디테일 · 페이드")
                else:
                    add("write_lut", "LUT 걸기", "warn", "읽기가 안 되어 시험하지 못했습니다", "채도 · 대비 · 마지막 다듬기 · 암부 디테일 · 페이드")
                # 4) 노드 켜고 끄기: LOOK (없으면 Grain · NR) 을 끄고 화면이 바뀌는지 본다
                cand = [(st["look_label"], True), (st["grain_label"], True), (st["nr_label"], True)]
                node_lb, idx = None, []
                for lb, pre in cand:
                    idx = self._live_idx(cut, lb, prefix=pre)
                    if idx:
                        node_lb = lb
                        break
                if not idx or a is None:
                    caps["node_enable"] = None
                    add("node_enable", "노드 켜고 끄기", "warn", "LOOK · Grain · NR 노드가 없거나 스틸이 안 되어 시험하지 못했습니다",
                        "NR · Grain 버튼 · NR 판단 · 그레인 맞추기 · 암부 디테일")
                    add("look_raw", "LOOK 을 끈 화면", "warn", "시험하지 못했습니다", "암부 디테일")
                else:
                    try:
                        oks = [self.session.set_node_enabled(cut["id"], i, False) for i in idx]
                        b, _ = self._shoot(tmp, "b", wait)
                    finally:
                        for i in idx:
                            self.session.set_node_enabled(cut["id"], i, True)
                    c2, _ = self._shoot(tmp, "c", wait)
                    sa, sb = fin.measure(a), (fin.measure(b) if b is not None else None)
                    moved = b is not None and float(np.mean(np.abs(self._small(a) - self._small(b)))) > 0.003
                    back_ok = c2 is not None and float(np.mean(np.abs(self._small(a) - self._small(c2)))) < 0.01
                    caps["node_enable"] = bool(all(oks) and moved and back_ok)
                    add("node_enable", "노드 켜고 끄기", "ok" if caps["node_enable"] else "fail",
                        f"{node_lb} 노드를 끄니 화면이 바뀌고, 다시 켜니 돌아옴" if caps["node_enable"] else
                        ("SetNodeEnabled 를 지원하지 않습니다 (Resolve 19 이상 필요)" if not all(oks) else
                         ("꺼도 화면이 그대로입니다" if not moved else "다시 켰는데 화면이 처음과 다릅니다")),
                        "NR · Grain 버튼 · NR 판단 · 그레인 맞추기 · 암부 디테일")
                    # 5) LOOK 을 끈 화면이 로그 신호인지 (암부 디테일의 전제)
                    if node_lb == st["look_label"] and sb is not None:
                        logish = 0.22 < sb["mid"] < 0.6 and sb["con"] < sa["con"]
                        caps["look_raw"] = bool(logish)
                        add("look_raw", "LOOK 을 끈 화면", "ok" if logish else "warn",
                            f"로그로 보입니다 (중앙값 {sb['mid']:.2f}, 대비 {sb['con']:.2f} < 룩 {sa['con']:.2f})" if logish else
                            f"로그로 보이지 않습니다 (중앙값 {sb['mid']:.2f}). 프로젝트가 색 관리(RCM)라 출력 변환이 다시 걸리거나, LOOK 이 출력 변환을 하지 않는 구성일 수 있습니다",
                            "암부 디테일")
                    else:
                        caps["look_raw"] = None
                        add("look_raw", "LOOK 을 끈 화면", "warn", f"{st['look_label']} 노드가 없어 시험하지 못했습니다", "암부 디테일")
                # 6) 노드 안 도구 이름
                tools = [t for t in (cut.get("tools") or []) if t]
                caps["tools"] = bool(tools)
                add("tools", "노드 안 도구 읽기", "ok" if tools else "warn",
                    ", ".join(sorted({x for t in tools for x in t}))[:120] if tools else "GetToolsInNode 가 비어 있습니다: 수동 컬러 매니지먼트는 노드 라벨(IDT · CST)로만 알아봅니다",
                    "수동 컬러 매니지먼트 인식")
                per = max(caps.get("still_secs", 0.5), 0.05)
                caps["estimate"] = {"finish": round(per * 8, 1), "qc": round(per * 2, 1), "shadow": round(per * 3, 1)}
                with self.lock:
                    self.store.data["caps"] = dict(caps, version=self.conn.get("resolve_version", ""), at=int(time.time()))
                    self.last_diag = dict(rows=rows, cut=cut["index"], version=self.conn.get("resolve_version", ""), caps=caps)
                bad = [r for r in rows if r["status"] == "fail"]
                self._toast("Resolve 연동 점검: " + ("모두 됩니다" if not bad else f"{len(bad)}가지가 안 됩니다. 결과를 확인하세요"), "ok" if not bad else "warn")
            except Exception as e:  # noqa: BLE001
                self._toast(f"연동 점검을 끝내지 못했습니다: {e}", "error")
            finally:
                with self.lock:
                    self.job = None
                self._bump()

        self.rworker.submit(run)

    def caps(self) -> dict:
        """연동 점검 결과 (Resolve 버전이 바뀌면 버린다)."""
        c = (self.store.data.get("caps") if self.store else None) or {}
        if c and c.get("version") != self.conn.get("resolve_version", ""):
            return {}
        return c

    # ============================================================ Resolve 와 동기화
    def _expected_luts(self, cut: dict) -> dict:
        """이 컷의 노드에 걸려 있어야 할 LUT {노드 라벨: 상대 경로 (없으면 '')}."""
        from .color import finlut
        st = self.store.settings
        c = self.store.cuts.get(cut["key"]) or {}
        labels = cut.get("labels") or []
        out = {}
        if cut.get("match_index") is not None:
            out[st["match_label"]] = self._lut(cut["key"])
        if st["trim_label"].strip().lower() in labels:
            t = self._trim_state(c.get("trim"))
            out[st["trim_label"]] = "" if finlut.is_identity(t["lut"]) else f"{luts.SUBDIR}/{finlut.name(t['lut'])}"
        if st["adj_label"].strip().lower() in labels:
            out[st["adj_label"]] = (c.get("adj") or {}).get("lut", "")
        return out

    def check_sync(self, keys=None) -> None:
        """Resolve 의 노드에 걸린 LUT 를 읽어 ShotBalance 의 값과 견준다 (MATCH · TRIM · ADJ). EXPOSURE 의 CDL 은
        Resolve API 로 읽을 수 없어 ShotBalance 가 마지막으로 쓴 값과만 견준다 (_pending)."""
        if self.session is None or self.store is None:
            return

        def run():
            with self.lock:
                cuts = [c for c in self.cuts if keys is None or c["key"] in keys]
                want = {c["id"]: self._expected_luts(c) for c in cuts}
            found: dict[str, list[str]] = {}
            norm = lambda v: (v or "").replace("\\", "/").strip("/").lower()      # noqa: E731
            for c in cuts:
                for label, rel in want[c["id"]].items():
                    got = self.session.read_lut(c["id"], label)
                    if got is None:
                        continue                               # 읽을 수 없는 버전: 모른다
                    if not (norm(got) == norm(rel) or (rel and norm(got).endswith(norm(rel)))):
                        found.setdefault(c["id"], []).append(label)
            with self.lock:
                if keys is None:
                    self.drift = found
                else:
                    ids = {c["id"] for c in cuts}
                    self.drift = {k: v for k, v in self.drift.items() if k not in ids} | found
                self.drift_at = time.time()
            self._bump(save=False)

        self.rworker.submit(run)

    def _sync_state(self, cut: dict) -> str:
        """ok = Resolve 와 같다, pending = ShotBalance 에서 바꾼 값을 아직 쓰지 않았다, drift = Resolve 에서 읽어 보니 다르다."""
        if cut["id"] in self.failed_writes or cut["id"] in self.failed_luts or self._pending(cut):
            return "pending"
        return "drift" if cut["id"] in self.drift else "ok"

    def sync(self, keys=None) -> None:
        """ShotBalance 의 값을 Resolve 에 다시 쓴다 (EXPOSURE · MATCH · TRIM · ADJ · NR · 그레인). keys 가 없으면 다른 컷 전부.
        Resolve 에서 손으로 바꾼 것을 ShotBalance 의 값으로 되돌린다."""
        with self.lock:
            if self.store is None or self.session is None:
                return
            if keys is None:
                ks = {c["key"] for c in self.cuts if self._sync_state(c) != "ok"}
                if not ks:
                    self._toast("이미 Resolve 와 같습니다", "ok")
                    self.check_sync()
                    return
            else:
                ks = {k for k in keys if k in self.by_key}
        self.rworker.submit(self._apply, False, True, ks)
        self._sync_nodes(sorted(ks), ["trim", "adj", "nodes"])
        self.check_sync(sorted(ks))
        self._toast(f"{len(ks)}컷을 Resolve 와 동기화합니다", "ok")

    def split_cuts(self, ids, on: bool = True) -> None:
        """같은 소스 구간을 여러 번 쓴 컷 가운데 고른 컷만 따로 보정한다 (on) / 다시 같은 값을 쓴다 (off).
        따로 보정을 시작하면 지금 값에서 출발한다."""
        with self.lock:
            if self.store is None:
                return
            ids = [i for i in (ids or []) if any(c["id"] == i for c in self.cuts)]
            if not ids:
                return
            self._push_undo()
            split = set(self.store.data.get("split") or [])
            split = (split | set(ids)) if on else (split - set(ids))
            self.store.data["split"] = sorted(split)
            before = {c["id"]: c["key"] for c in self.cuts}
            self._set_cuts(self.cuts)
            moved = [c for c in self.cuts if before.get(c["id"]) != c["key"]]
            for c in moved:
                g = self.store.cuts.get(c["base_key"], {}).get("group")
                if on and g and not self.store.cuts[c["key"]].get("group"):
                    self.store.cuts[c["key"]]["group"] = g
        self._bump()
        self._schedule_apply()
        self._sync_nodes(sorted({c["key"] for c in moved}), ["trim", "adj"])
        self._toast(f"{len(moved)}컷을 " + ("따로 보정합니다 (지금 값에서 시작)" if on else "같은 소스 구간의 다른 컷과 다시 같은 값으로 묶었습니다"), "ok")

    def reset_cuts(self, keys=None, level: str = "values") -> None:
        """초기화. keys 가 없으면 타임라인 전체.
        level: values = 보정값만 (손으로 바꾼 값 · 잠금 · 붙여넣은 값 · 마지막 다듬기(TRIM) · 암부 디테일(ADJ)). 그룹과 자동 매칭은 그대로.
               all    = 처음 상태로 (위에 더해 그룹에서 빼고 자동값을 지운다. 타임라인 전체면 그룹도 지운다).
        Resolve 의 EXPOSURE · MATCH · TRIM · ADJ 노드에도 바로 쓴다. Ctrl+Z 로 되돌릴 수 있다 (노드도 함께)."""
        with self.lock:
            if self.store is None:
                return
            if self.job is not None:
                self._toast("다른 작업이 끝난 뒤에 다시 눌러 주세요", "warn")
                return
            whole = keys is None
            ks = [k for k in (self.by_key if whole else keys) if k in self.by_key]
            if not ks:
                return
            self._push_undo()
            regroup: set[str] = set()
            for k in ks:
                c = self.store.cut(k)
                c["intent"] = new_intent()
                c["locked"], c["frozen"] = False, None
                for f in ("use_exp", "use_wb", "use_black", "use_sat"):
                    c[f] = None
                c["trim"], c["adj"] = None, None
                if level == "all":
                    c["excluded"] = False
                    if c.get("group"):
                        regroup.add(c["group"])
            if level == "all":
                if whole:
                    for c in self.store.cuts.values():
                        c["group"], c["auto"] = None, None
                    self.store.groups.clear()
                    self.store.data["group_order"] = []
                    regroup = set()
                else:
                    regroup |= self._move(ks, None)
                for gid in list(regroup):
                    if gid in self.store.groups and not self._group_keys(gid):
                        del self.store.groups[gid]
                        self.store.data["group_order"] = [g for g in self.store.data["group_order"] if g != gid]
                        regroup.discard(gid)
                self._rematch([g for g in regroup if g in self.store.groups])
            if whole:
                for g in self.store.groups.values():          # 그룹 전체에 준 밝게 · 따뜻하게 · 채도도
                    g["intent"] = new_intent()
                self.last_finish = self.last_shadow = None
        self._bump()
        self._schedule_apply()
        self._sync_nodes(ks, ["trim", "adj"])
        what = "타임라인 전체" if whole else f"{len(ks)}컷"
        self._toast(f"{what}을(를) " + ("처음 상태로 되돌렸습니다" if level == "all" else "보정값만 초기화했습니다") + ". Ctrl+Z 로 되돌릴 수 있습니다", "ok")

    def _sync_nodes(self, keys, parts) -> None:
        """ShotBalance 가 기억하는 TRIM · ADJ · NR · 그레인 상태를 Resolve 노드에 그대로 쓴다 (붙여넣기 · 되돌리기 뒤)."""
        if self.session is None or self.store is None or not keys or not parts:
            return
        st = self.store.settings
        from .color import finlut

        def run():
            for k in keys:
                c = self.store.cuts.get(k) or {}
                for cut in self.by_key.get(k, []):
                    labels = cut.get("labels") or []
                    if "trim" in parts and st["trim_label"].strip().lower() in labels:
                        t = self._trim_state(c.get("trim"))
                        self.session.write_cdl(cut["id"], st["trim_label"], (t["slope"],) * 3, tuple(t["offset"]))
                        rel = luts.ensure_finish(self.lut_root, t["lut"]) if not finlut.is_identity(t["lut"]) else ""
                        if not self.session.write_lut(cut["id"], st["trim_label"], rel):
                            self.session.refresh_luts()
                            self.session.write_lut(cut["id"], st["trim_label"], rel)
                    if "adj" in parts and st["adj_label"].strip().lower() in labels:
                        rel = (c.get("adj") or {}).get("lut", "")
                        if rel and not (self.lut_root / rel).is_file():
                            rel = ""                              # 파일이 없어졌다 (다시 걸어야 한다)
                        if not self.session.write_lut(cut["id"], st["adj_label"], rel):
                            self.session.refresh_luts()
                            self.session.write_lut(cut["id"], st["adj_label"], rel)
                    if "nodes" in parts:
                        if c.get("nr") is not None:
                            for i in self._nr_index(cut, live=True):
                                self.session.set_node_enabled(cut["id"], i, bool(c["nr"]))
                        if c.get("grain") is not None:
                            idx = self._live_idx(cut, st["grain_label"])
                            for n, i in enumerate(idx, 1):
                                self.session.set_node_enabled(cut["id"], i, n == int(c["grain"]))
            self._bump(save=False)

        self.rworker.submit(run)

    def undo(self) -> None:
        self._history(self.undo_stack, self.redo_stack)

    def redo(self) -> None:
        self._history(self.redo_stack, self.undo_stack)

    def _history(self, src: list, dst: list) -> None:
        with self.lock:
            if self.store is None or not src or self.job is not None:
                return
            self._undo_tag = None                           # 되돌린 뒤의 조작은 새 단계로
            before = {k: json.dumps([v.get("trim"), v.get("adj"), v.get("nr"), v.get("grain")], sort_keys=True)
                      for k, v in self.store.cuts.items()}
            dst.append(self.store.snapshot())
            self.store.restore(src.pop())
            self._set_cuts(self.cuts)                         # '따로 보정' 이 되돌려졌으면 키도 돌아간다
            changed = [k for k, v in self.store.cuts.items()
                       if json.dumps([v.get("trim"), v.get("adj"), v.get("nr"), v.get("grain")], sort_keys=True) != before.get(k)]
        self._bump()
        self._schedule_apply()
        self._sync_nodes(changed, ["trim", "adj", "nodes"])         # 되돌린 TRIM · ADJ · 노드 상태도 Resolve 에

    # ============================================================== 모델
    def download_models(self, hq: bool = False) -> None:
        """hq: 고정밀 인물 인식 모델(ArcFace, 비상업 라이선스)을 받는다."""
        with self.lock:
            if self.job is not None:
                return
            self.job = {"kind": "models", "total": 100 if hq else 2, "done": 0, "active": [], "cancel": False}
        self._bump(save=False)
        threading.Thread(target=self._download_hq if hq else self._download_models, daemon=True, name="models").start()

    def _download_hq(self) -> None:
        from .analysis.faces import fetch_arcface
        err = None

        def progress(got: int, total: int) -> None:
            pct = int(95 * got / total) if total else 0
            if pct != self.job["done"]:
                with self.lock:
                    self.job["done"] = pct
                self._bump(save=False)
        try:
            fetch_arcface(config.data_dir() / "models", progress)
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:80]}"
        with self.lock:
            self.job = None
            self.faces = FaceEngine(config.model_dirs())
            if err is None:
                self._rematch(set(self.store.groups) if self.store else set())
        self._bump(save=False)
        self._toast("고정밀 모델을 받지 못했습니다 (" + err + ")" if err else
                    "고정밀 인물 인식 모델을 준비했습니다. 자동 매칭을 다시 누르면 이 모델로 분석합니다", "error" if err else "ok")

    def _download_models(self) -> None:
        dest = config.data_dir() / "models"
        dest.mkdir(parents=True, exist_ok=True)
        err = None
        for name in (YUNET, SFACE):
            url, sha = MODEL_URLS[name]
            try:
                if not (dest / name).is_file():
                    data = urllib.request.urlopen(url, timeout=120).read()
                    if hashlib.sha256(data).hexdigest() != sha:
                        raise ValueError("체크섬이 맞지 않습니다")
                    (dest / name).write_bytes(data)
            except Exception as e:  # noqa: BLE001
                err = f"{name}: {type(e).__name__}"
                break
            with self.lock:
                self.job["done"] += 1
            self._bump(save=False)
        with self.lock:
            self.job = None
            self.faces = FaceEngine(config.model_dirs())
        self._bump(save=False)
        self._toast("얼굴 모델을 받지 못했습니다 (" + err + ")" if err else "얼굴 모델을 준비했습니다", "error" if err else "ok")

    # ================================================================ 상태
    def _post_lut(self, key: str) -> str | None:
        """ShotBalance 썸네일에 겹칠 TRIM 의 근사 (블랙 레벨 · 다듬기 · 필름 페이드). 화면 신호로 계산한 17³ LUT 파일의 주소.
        TRIM 이 로그에 있어도 화면 신호로 본다 (썸네일은 원래 근사다)."""
        from .color import finlut, fit
        t = (self.store.cuts.get(key) or {}).get("trim")
        if not t:
            return None
        q = finlut.norm({**self._trim_state(t)["lut"], "enc": "d"})
        if finlut.is_identity(q):
            return None
        name = "post_" + finlut.name(q)[:-5] + ".lut"
        path = self.cache / "thumbs" / name
        if not path.is_file():
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(fit.pack(finlut.build(q, 17)))
                os.replace(tmp, path)
            except OSError:
                return None
        return f"thumb/{name}"

    def thumb_path(self, name: str) -> Path | None:
        p = self.cache / "thumbs" / os.path.basename(name)
        return p if p.is_file() else None

    def state(self) -> dict:
        with self.lock:
            base = {"version": self.version, "app": {"name": APP_NAME, "version": __version__},
                    "conn": dict(self.conn), "job": None, "groups": [], "cuts": [], "settings": {},
                    "timelines": [dict(t) for t in self.timelines],
                    "spaces": spaces.options(), "can_undo": False, "can_redo": False,
                    "models": {"detector": self.faces.detector_ready, "recognizer": self.faces.recognizer_ready,
                               "hq": self.faces.hq_ready},
                    "steps": {"exp": config.EXP_STEP, "exp_fine": config.EXP_STEP_FINE,
                              "exp_coarse": config.EXP_STEP_COARSE, "wb": config.WB_STEP, "sat": config.SAT_STEP},
                    "densities": list(lut.DENSITIES), "lut_error": self.lut_error,
                    "suggestions": self._suggestions() if self.store is not None else [],
                    "finish": self.last_finish, "grain": self.last_grain, "qc": self.last_qc, "shadow": self.last_shadow,
                    "node_check": self._node_summary(),
                    "diag": self.last_diag, "caps": self.caps(),
                    "clipboard": ({k: self.clipboard[k] for k in ("key", "index", "name")} | {
                        "has_trim": bool(self.clipboard["trim"]), "has_adj": bool(self.clipboard["adj"])}) if self.clipboard else None,
                    "thumb_epoch": self.thumb_epoch, "playhead": dict(self.playhead)}
            if self.job is not None:
                j = self.job
                base["job"] = {"kind": j["kind"], "total": j["total"], "done": j["done"],
                               "active": list(j["active"]), "cancel": j["cancel"]}
            if self.store is None:
                return base
            st = self.store
            base["settings"] = dict(st.settings)
            base["can_undo"], base["can_redo"] = bool(self.undo_stack), bool(self.redo_stack)
            active = set(self.job["active"]) if self.job else set()
            skin = self._skin_report()
            counts: dict[str, dict] = {}
            for cut in self.cuts:
                k = cut["key"]
                c = st.cuts.get(k) or new_cut()
                entry = st.analysis.get(k) or {}
                a = entry.get("a")
                stale = self._is_stale(k) if a is not None else False
                sid, ssrc = self._space_for(cut, a.get("guess") if a else None)
                t = self.total(k)
                thumb = entry.get("thumb") or self.quick.get(k)
                gid = c.get("group") if c.get("group") in st.groups else None
                g = st.groups.get(gid) if gid else None
                warn = encoding.check_assignment(a["space"], a["guess"], a.get("signal")) if (a and not stale) else None
                auto = c.get("auto")
                item = {
                    "id": cut["id"], "key": k, "index": cut["index"], "name": cut["name"], "track": cut["track"],
                    "start": cut["start"], "dur": cut["dur"], "fps": cut["fps"], "group": gid,
                    "thumb": f"thumb/{thumb}?v={entry.get('t', 0) if entry.get('thumb') else 'q'}.{self.thumb_epoch}" if thumb else None,
                    "rthumb": ({"url": f"thumb/{c['rthumb']['name']}?v={c['rthumb'].get('t', 0)}.{self.thumb_epoch}",
                                "lut": f"thumb/{c['rthumb']['lut']}?v={c['rthumb'].get('t', 0)}" if c["rthumb"].get("lut") else None,
                                "stale": c["rthumb"].get("sig") != (sig_now := self._rthumb_sig(k)),
                                "now": hashlib.sha1(sig_now.encode()).hexdigest()[:10]}
                               if c.get("rthumb") else None),
                    "qc": [i for i in (self.last_qc or {}).get("issues", []) if k in i["keys"]],
                    "thumb_head": f"thumb/{entry['thumb_h']}?v={entry.get('t', 0)}" if entry.get("thumb_h") else None,
                    "thumb_tail": f"thumb/{entry['thumb_t']}?v={entry.get('t', 0)}" if entry.get("thumb_t") else None,
                    "edge": (a.get("edges") if a and not stale else None),
                    "fade": (a.get("fade") if a and not stale else None),
                    "noise": (a.get("stats", {}).get("noise") if a and not stale else None),
                    "labels": cut.get("labels") or [],
                    "has_trim": st.settings["trim_label"].strip().lower() in (cut.get("labels") or []),
                    "has_adj": st.settings["adj_label"].strip().lower() in (cut.get("labels") or []),
                    "cm": (lambda m: m if m["manual"] else None)(self._cm(cut)),
                    "camera": spaces.from_camera(cut.get("meta"))[1] or None,
                    "adj": c.get("adj"),
                    "skin": skin.get(k),
                    "tint": self._tint(k),
                    "sync": self._sync_state(cut), "drift": self.drift.get(cut["id"]),
                    "post": self._post_lut(k),
                    "split": "#" in k,
                    "shared": sum(1 for x in self.by_key.get(k, [])),
                    "film_fade": (lambda q: {f: q[f] for f in ("fl", "ft", "fc", "fs")} if any(q[f] for f in ("fl", "ft", "fc", "fs")) else None)(
                        self._trim_state(c.get("trim"))["lut"]) if c.get("trim") else None,
                    "trim_black": (lambda t: round(float(np.mean(t["lut"]["lift"])) * 0.0005 * (1.0 if t["lut"]["enc"] == "d" else 0.25), 5)
                                   )(self._trim_state(c.get("trim"))) if c.get("trim") else 0.0,
                    "trim": c.get("trim"),
                    "has_nr": bool(self._nr_index(cut)),
                    "nr_on": self._nr_state(k) if self._nr_index(cut) else None,
                    "gnoise": c.get("gnoise"),
                    "grain_on": (c.get("grain_on") is not False) and c.get("grain") != 0,
                    "has_grain": any(lb.startswith(st.settings["grain_label"].strip().lower()) for lb in (cut.get("labels") or [])),
                    "strip": ({"url": f"thumb/{entry['thumb_s']}?v={entry.get('t', 0)}.{self.thumb_epoch}", "at": a.get("strip") or []}
                              if a and entry.get("thumb_s") and a.get("strip") else None),
                    "media_ok": cut["media_ok"], "media_note": cut.get("media_note") or entry.get("error"),
                    "node": cut.get("node_index") is not None, "match_node": cut.get("match_index") is not None,
                    "retimed": bool(cut.get("retimed")),
                    "space": sid, "space_label": spaces.SPACES[sid].label, "space_source": ssrc, "space_warn": warn,
                    "space_raw": cut.get("resolve_space") or "",
                    "analyzed": a is not None and not stale, "stale": stale, "busy": k in active,
                    "error": entry.get("error"),
                    "kind": a["temporal"]["kind"] if a else None, "faces": len(a["faces"]) if a else 0,
                    "detector": a.get("detector") if a else None,
                    "auto": auto, "intent": dict(c["intent"]), "locked": bool(c.get("locked")),
                    "excluded": bool(c.get("excluded")), "use_exp": c.get("use_exp"), "use_wb": c.get("use_wb"),
                    "use_black": c.get("use_black"), "use_sat": c.get("use_sat"),
                    "space_user": c.get("space"), "total": t, "is_ref": bool(g and g.get("ref") == k),
                    "pending": self._pending(cut),
                    "write_failed": cut["id"] in self.failed_writes or cut["id"] in self.failed_luts,
                }
                base["cuts"].append(item)
                if gid:
                    n = counts.setdefault(gid, {"count": 0, "analyzed": 0, "flagged": 0, "busy": 0})
                    n["count"] += 1
                    n["analyzed"] += int(item["analyzed"] or item["excluded"])
                    n["busy"] += int(item["busy"])
                    n["flagged"] += int(bool(auto and auto.get("exp_conf") == "low" and not item["excluded"]) or bool(warn))
            for gid in st.data["group_order"]:
                g = st.groups.get(gid)
                if g is None:
                    continue
                n = counts.get(gid, {"count": 0, "analyzed": 0, "flagged": 0, "busy": 0})
                info = g.get("info") or {}
                base["groups"].append({"id": gid, "name": g["name"], "color": g["color"], "mode": g["mode"],
                                       "ref": g.get("ref"), "intent": dict(g["intent"]), **n,
                                       "strength": float(g.get("strength", 1.0)), "method": g.get("method", "level"),
                                       "identities": info.get("identities", 0), "ref_used": info.get("ref"),
                               "black": info.get("black"), "cameras": info.get("cameras", []),
                               "cameras_by": info.get("cameras_by"), "people": self._people(gid),
                                       "bridge": info.get("bridge")})
            return base

    def shutdown(self) -> None:
        self._ph_stop.set()
        with self.lock:
            if self.job is not None:
                self.job["cancel"] = True
            if self._flush_timer is not None:
                self._flush_timer.cancel()
            self._flush()
        self.rworker.stop()
