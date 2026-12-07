"""실제 영상으로 분석을 돌려 보는 현장 테스트 (Resolve 없이).

    ShotBalance.exe --fieldtest <색보정 전 영상> <편집 XML> [색보정 마스터] --out <결과 폴더>

편집 XML(xmeml)의 컷 목록대로 색보정 전 영상을 분석하고, 색보정 마스터가 있으면 같은 컷을 마스터에서도
잰다. 마스터는 사람이 이미 맞춰 놓은 결과이므로, 같은 인물의 스킨이 컷 사이에서 얼마나 벌어져 있었고
(앱이 고쳐야 할 양) 사람은 그것을 얼마나 남겼는지를 비교할 수 있다.
결과는 report.json 과 썸네일을 묶은 zip 하나다. 영상 자체는 담지 않는다.
"""
from __future__ import annotations

import json
import time
import traceback
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import __version__, config
from .analysis.clip import analyze_clip
from .analysis.faces import FaceEngine
from .media.decode import VideoSource

MASTER_SPACE = "rec709_g24"


def parse_xmeml(path: str) -> list[tuple[int, int]]:
    """첫 비디오 트랙의 컷: (소스 in, 소스 out) 프레임."""
    seq = ET.parse(path).getroot().find(".//sequence")
    track = seq.find("./media/video/track")
    cuts = []
    for c in track.findall("clipitem"):
        a, b = int(c.findtext("in")), int(c.findtext("out"))
        if b > a:
            cuts.append((a, b))
    return cuts


def _change_series(path: str, start: int, count: int) -> np.ndarray:
    """프레임 사이의 화면 변화량 (컷에서 크게 튄다). 그레이딩이 달라도 튀는 위치는 같다."""
    src = VideoSource(path)
    try:
        end = min(src.info.n_frames, start + count)
        prev, out = None, []
        for i in range(max(0, start), end):
            f = src.read(i, 96).mean(axis=2)
            out.append(0.0 if prev is None else float(np.abs(f - prev).mean()))
            prev = f
    finally:
        src.close()
    v = np.asarray(out)
    # 컷만 남긴다: 앞뒤 프레임보다 세 배 넘게 튀고, 전체 중앙값의 네 배를 넘는 프레임
    med = float(np.median(v)) + 1e-6
    cut = np.zeros(len(v))
    for i in range(1, len(v) - 1):
        if v[i] > 4 * med and v[i] > 3 * max(v[i - 1], v[i + 1]):
            cut[i] = 1.0
    return cut


def find_offset(baked: str, master: str, cuts: list[tuple[int, int]], lag: int = 48) -> tuple[int, float]:
    """마스터가 색보정 전 영상과 몇 프레임 어긋나 있는지와, 그 판단의 뚜렷함(0..1).
    앞쪽 구간의 화면 변화량을 두 영상에서 각각 구해 가장 잘 겹치는 어긋남을 찾는다."""
    n = min(max(cuts[min(len(cuts) - 1, 6)][0] + 12, 96), 360)       # 컷 경계 여섯 곳쯤 들어가는 길이
    b = _change_series(baked, 0, n)
    m = _change_series(master, 0, n + lag)
    scores = {}
    for d in range(-lag, lag + 1):
        i0, j0 = max(0, -d), max(0, d)
        k = min(len(b) - i0, len(m) - j0)
        if k > 24:
            scores[d] = float(np.dot(b[i0:i0 + k], m[j0:j0 + k]))       # 겹치는 컷의 수
    if not scores or max(scores.values()) < 2:
        return 0, 0.0
    best = max(scores, key=lambda d: (scores[d], -abs(d)))
    rest = sorted(v for d, v in scores.items() if abs(d - best) > 1)
    return best, round(1.0 - (rest[-1] if rest else 0.0) / (scores[best] or 1.0), 3)


def run(baked: str, xml: str, master: str | None, out_dir: str, spaces: tuple = ("logc4_awg4",),
        workers: int = 3, hq: bool = False) -> str:
    out = Path(out_dir)
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    progress = out / "progress.txt"

    def say(text: str) -> None:
        with open(progress, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')}  {text}\n")

    say(f"ShotBalance {__version__} 현장 테스트 시작")
    cuts = parse_xmeml(xml)
    if hq:
        try:
            from .analysis.faces import fetch_arcface
            say("고정밀 인물 인식 모델 확인 (없으면 약 290MB 를 받습니다)")
            fetch_arcface(config.data_dir() / "models")
        except Exception as e:  # noqa: BLE001
            say(f"고정밀 모델을 받지 못했습니다: {type(e).__name__}: {e}")
    engine = FaceEngine(config.model_dirs())
    report: dict = {"version": __version__, "baked": baked, "master": master, "xml": xml, "spaces": list(spaces),
                    "n_cuts": len(cuts), "cuts": [], "errors": []}
    probe = VideoSource(baked)
    report["baked_info"] = {k: v for k, v in vars(probe.info).items() if k != "tags"}
    probe.close()
    offset = 0
    if master:
        try:
            probe = VideoSource(master)
            report["master_info"] = {k: v for k, v in vars(probe.info).items() if k != "tags"}
            probe.close()
            offset, sure = find_offset(baked, master, cuts)
            report["master_offset"], report["master_offset_sure"] = offset, sure
            say(f"마스터 어긋남 {offset} 프레임 (뚜렷함 {sure})")
        except Exception as e:  # noqa: BLE001
            report["errors"].append(f"master: {type(e).__name__}: {e}")
            master = None
    report["recognizer"] = engine.recognizer
    say(f"컷 {len(cuts)}개, 얼굴 모델 {'있음' if engine.available else '없음'}, 인물 인식 {engine.recognizer}")

    def one(i: int) -> dict:
        a, b = cuts[i]
        row: dict = {"i": i + 1, "in": a, "out": b, "baked": {}, "master": None}
        t0 = time.time()
        for n, sp in enumerate(spaces):
            try:
                an, thumbs = analyze_clip(lambda: VideoSource(baked), a, b, lambda g, sp=sp: sp, engine, name=f"cut{i + 1:03d}")
                row["baked"][sp] = an
                if n == 0:
                    for kind, data in thumbs.items():
                        (out / "thumbs" / f"{i + 1:03d}{'_' + kind if kind else ''}.jpg").write_bytes(data)
            except Exception as e:  # noqa: BLE001
                row["baked"][sp] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-600:]}
        if master:
            try:
                an, thumbs = analyze_clip(lambda: VideoSource(master), a + offset, b + offset, lambda g: MASTER_SPACE,
                                          engine, name=f"cut{i + 1:03d}")
                row["master"] = an
                (out / "thumbs" / f"{i + 1:03d}_m.jpg").write_bytes(thumbs[""])
            except Exception as e:  # noqa: BLE001
                row["master"] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-600:]}
        row["sec"] = round(time.time() - t0, 2)
        return row

    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(one, range(len(cuts))):
            report["cuts"].append(row)
            done += 1
            if done % 5 == 0 or done == len(cuts):
                say(f"{done}/{len(cuts)} 컷  ({time.time() - t0:.0f}초)")
    report["seconds"] = round(time.time() - t0, 1)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    zpath = out / "ShotBalance_fieldtest.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out / "report.json", "report.json")
        for p in sorted((out / "thumbs").glob("*.jpg")):
            z.write(p, f"thumbs/{p.name}")
    say(f"끝. 결과: {zpath}")
    return str(zpath)
