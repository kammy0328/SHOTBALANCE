"""컷 하나를 분석해 매칭에 필요한 측정값을 만든다."""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..color import preview, spaces
from . import encoding, measure, temporal
from ..color.gamuts import EXPOSURE_W, weighted
from .faces import VERIFY_MIN, FaceEngine, same_threshold, similarity

#: 측정 방식이 바뀌면 올린다. 캐시된 분석 결과가 무효가 된다.
ANALYSIS_VERSION = 8

STAT_SIDE = 480        # 통계용 프레임 긴 변
FACE_SIDE = 1280       # 얼굴·스킨 측정용 프레임 긴 변
FULL_SIDE = 4096       # 인물 구분용 얼굴을 잘라 올 프레임 긴 변 (UHD 는 원본 그대로)
MAX_REP = 3            # 스킨을 재는 대표 프레임 수
MAX_FACES = 8          # 프레임당 다루는 얼굴 수
FADE_DROP = 2.0        # 컷의 처음/끝이 본문보다 이만큼(스톱) 어두우면 페이드로 본다
FADE_BACK = 0.75       # 페이드가 끝났다고 보는 지점 (본문 대비 스톱)
STRIP_FRAMES = 12      # 훑어보기용 필름스트립 프레임 수
STRIP_W = 192


class Cancelled(Exception):
    pass


def _face_jpeg(bgr: np.ndarray, box) -> bytes | None:
    """인물 확인용 얼굴 썸네일 (72px)."""
    import cv2
    x, y, bw, bh = (float(v) for v in box)
    h, w = bgr.shape[:2]
    side = 1.35 * max(bw, bh)
    cx, cy = x + bw / 2, y + bh / 2
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    ok, buf = cv2.imencode(".jpg", cv2.resize(bgr[y0:y1, x0:x1], (72, 72), interpolation=cv2.INTER_AREA),
                           [cv2.IMWRITE_JPEG_QUALITY, 82])
    return buf.tobytes() if ok else None


MIN_EMBED_IOD = 18.0       # 원본 해상도에서 눈 사이가 이보다 좁은 얼굴은 인물 구분에 쓰지 않는다 (픽셀)


def _embed_face(engine, code_full: np.ndarray, space: str, det: dict, k: float):
    """det: 줄인 화면에서 찾은 얼굴, k: 원본/줄인 화면의 배율."""
    lm = np.asarray(det["lm"], np.float32) * k
    if float(np.linalg.norm(lm[1] - lm[0])) < MIN_EMBED_IOD:
        return None
    x, y, bw, bh = (float(v) * k for v in det["box"])
    h, w = code_full.shape[:2]
    x0, y0 = int(max(0, x - 0.5 * bw)), int(max(0, y - 0.5 * bh))
    x1, y1 = int(min(w, x + 1.5 * bw)), int(min(h, y + 1.5 * bh))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return None
    bgr = preview.detector_image(spaces.to_dwg_linear(code_full[y0:y1, x0:x1], space))
    row = np.zeros(15, np.float32)
    row[:4] = (x - x0, y - y0, bw, bh)
    row[4:14] = (lm - np.array([x0, y0], np.float32)).reshape(-1)
    row[14] = det["score"]
    probe = dict(row=row, scale=1.0)
    emb = engine.embed(bgr, probe)
    det["enorm"] = probe.get("enorm")
    return emb


def _cluster(obs: list[dict]) -> list[dict]:
    """대표 프레임들에서 얻은 얼굴 관측을 컷 안의 인물 단위로 묶는다.
    같은 프레임의 두 얼굴은 다른 사람이다. 다른 프레임의 얼굴은 닮았거나, 같은 자리에 있으면서 아주 다르지 않으면 같은 사람이다."""
    obs = _dedupe(obs)
    groups: list[list[dict]] = []
    for o in sorted(obs, key=lambda x: -x["quality"]):
        best, best_s = None, 0.0
        for g in groups:
            if o.get("frame") is not None and any(m.get("frame") == o["frame"] for m in g):
                continue
            s = max(similarity(o, m) for m in g)
            near = max(_box_iou(o["box"], m["box"]) for m in g) > 0.3
            if o.get("ident") is None and (o.get("emb") is None or all(m.get("emb") is None for m in g)):
                s = 1.0 if near else 0.0                     # 임베딩이 없으면 화면 위치로 묶는다
            elif o.get("ident") is None:
                s = 1.0 if (s >= same_threshold(o) or (near and s >= 0.15)) else 0.0
            if s > best_s:
                best, best_s = g, s
        if best is not None and best_s >= 0.5:
            best.append(o)
        else:
            groups.append([o])
    out = []
    for g in groups:
        w = np.array([m["quality"] * m["n"] for m in g], np.float64)
        w = w / w.sum()
        logs = np.log2(np.maximum(np.array([m["rgb"] for m in g], np.float64), 1e-6))
        rgb = 2.0 ** (logs * w[:, None]).sum(axis=0)
        spread = float(np.ptp(logs.mean(axis=1))) if len(g) > 1 else 0.0
        embs = [m["emb"] for m in g if m.get("emb") is not None]
        emb = None
        if embs:
            e = np.mean(np.asarray(embs, np.float32), axis=0)
            emb = (e / max(float(np.linalg.norm(e)), 1e-9)).tolist()
        q = float(np.mean([m["quality"] for m in g])) * (1.0 if spread < 0.15 else 0.8)
        wf = [(m["rgb_face"], m["quality"]) for m in g if m.get("rgb_face")]
        rgb_face = None
        if wf:
            ww = np.array([q_ for _, q_ in wf], np.float64)
            lf = np.log2(np.maximum(np.array([r_ for r_, _ in wf], np.float64), 1e-6))
            rgb_face = [float(v) for v in 2.0 ** ((lf * (ww / ww.sum())[:, None]).sum(axis=0))]
        out.append(dict(_crop=g[0].get("_crop"), rgb=[float(v) for v in rgb], rgb_face=rgb_face, quality=round(q, 3), n=int(sum(m["n"] for m in g)),
                        count=len(g), emb=emb, ident=g[0].get("ident"),
                        enorm=round(float(np.mean([m["enorm"] for m in g if m.get("enorm")])), 2) if any(m.get("enorm") for m in g) else None,
                        redet=round(float(np.mean([m["redet"] for m in g if m.get("redet") is not None])), 2) if any(m.get("redet") is not None for m in g) else None,
                        size=float(np.median([m["size"] for m in g])),
                        box=[float(v) for v in g[0]["box"]], clip=float(np.mean([m["clip"] for m in g]))))
    out.sort(key=lambda c: -(c["size"] * c["quality"]))
    return out


def _dedupe(obs: list[dict]) -> list[dict]:
    """같은 프레임에서 한 얼굴을 두 번 검출한 것을 하나로 줄인다 (큰 클로즈업에서 얼굴 안에 작은 얼굴이 또 잡힌다).
    상자가 크게 겹치거나, 고정밀 임베딩이 다른 사람일 수 없을 만큼 닮았으면 같은 얼굴이다."""
    from .faces import ARC_DUP
    keep: list[dict] = []
    for o in sorted(obs, key=lambda x: -x["quality"]):
        dup = False
        for m in keep:
            if o.get("frame") is None or m.get("frame") != o["frame"] or o.get("ident") is not None:
                continue
            a, b = o["box"], m["box"]
            iw = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
            ih = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
            inside = max(0.0, iw) * max(0.0, ih) / max(min(a[2] * a[3], b[2] * b[3]), 1e-9)
            arc = o.get("emb") is not None and m.get("emb") is not None and len(o["emb"]) == 512 == len(m["emb"])
            if inside > 0.6 or (arc and similarity(o, m) >= ARC_DUP):
                dup = True
                break
        if not dup:
            keep.append(o)
    return keep


def _box_iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def analyze_clip(open_source: Callable, src_in: int, src_out: int,
                 resolve_space: Callable[[dict], str], engine: FaceEngine | None = None,
                 name: str = "", cancel: Callable[[], bool] | None = None) -> dict:
    """측정 결과(dict, JSON 으로 저장 가능)와 썸네일 JPEG 들을 돌려준다.
    썸네일: {"": 대표 프레임, "h": 컷의 첫 프레임, "t": 컷의 끝 프레임}

    open_source()            → VideoSource 또는 같은 인터페이스의 객체
    resolve_space(추정결과)  → 이 컷에 쓸 입력 색공간 id
    """
    def check():
        if cancel is not None and cancel():
            raise Cancelled()

    src = open_source()
    try:
        n_total = src.info.n_frames or (src_out - src_in)
        if src.info.n_frames:
            src_out = min(src_out, src.info.n_frames)
            src_in = min(src_in, max(src_out - 1, 0))
        want_sparse, burst = temporal.sample_plan(src_in, src_out)
        fast = hasattr(src, "read_fast")
        codes: dict[int, np.ndarray] = {}
        sparse: list[int] = []
        for i in sorted(set(want_sparse) | set(burst)):
            check()
            if i in burst or not fast:
                codes[i] = src.read(i, STAT_SIDE)
                if i in want_sparse:
                    sparse.append(i)
                continue
            j, code = src.read_fast(i, src_in, STAT_SIDE)     # 롱GOP 는 근처 키프레임으로 대신한다
            if src_in <= j < src_out and j not in codes:
                codes[j] = code
                sparse.append(j)
        burst = [i for i in burst if i not in sparse]
        if not sparse:                                         # 아주 짧은 컷
            sparse, burst = burst[:1], burst[1:]
        order = sorted(codes)

        # 1) 신호 통계 → 입력 색공간 추정 → 사용할 색공간 결정
        sigs = [measure.signal_stats(codes[i]) for i in order]
        nz = [v for v in (measure.noise_level(codes[a], codes[b]) for a, b in zip(order, order[1:]) if b - a == 1) if v is not None]
        noise = float(np.median(nz)) if nz else None
        sig = encoding.merge_signal(sigs)
        g = encoding.guess(sig, src.info, name)
        space = resolve_space(g)

        # 2) 프레임별 선형 통계 → 시간 분류
        stats: dict[int, dict] = {}
        lins: dict[int, np.ndarray] = {}
        for i in order:
            lin = spaces.to_dwg_linear(codes[i], space)
            stats[i] = measure.frame_stats(lin, codes[i])
            lins[i] = lin
        # 조명 변화: 가까운 프레임 쌍(3프레임 이내)마다 움직임을 걸러 낸 변화량을 구해 이어 붙인다.
        # 짧은 컷은 연속 구간이 따로 없으므로 읽은 프레임 전체에서 가까운 쌍을 찾는다
        light = [0.0]
        for a, b in zip(order, order[1:]):
            if b - a <= 3:
                light.append(light[-1] + measure.robust_step(weighted(lins[a], EXPOSURE_W), weighted(lins[b], EXPOSURE_W)))
        # 페이드 인/아웃: 컷의 처음이나 끝이 본문보다 훨씬 어두우면 그 구간은 측정에서 뺀다
        last = max(src_in, src_out - 1)
        edge_code: dict[int, np.ndarray] = {}
        for idx in (src_in, last):
            check()
            # 끝 프레임은 정확히 그 프레임을 읽는다 (롱GOP 에서는 조금 느리지만, 가까운 키프레임으로 대신하면
            # 페이드 아웃과 컷 경계를 잘못 잰다)
            edge_code[idx] = codes[idx] if idx in codes else src.read(idx, STAT_SIDE)
            if idx not in stats:
                lins[idx] = spaces.to_dwg_linear(edge_code[idx], space)
                stats[idx] = measure.frame_stats(lins[idx], edge_code[idx])
        body = float(np.median([stats[i]["level"] for i in sparse]))
        seq = sorted(stats)
        fade = {"in": 0, "out": 0}
        head_i, tail_i = src_in, last
        def is_fade(edge: int, step: int) -> bool:
            """어두운 처음/끝이 페이드인지 스트로브의 어두운 순간인지 가린다: 페이드는 몇 프레임에 걸쳐 차츰 밝아진다."""
            lv = [stats[edge]["level"]]
            for k in (2, 4):
                j = edge + step * k
                if not src_in <= j <= last:
                    return False                      # 페이드라기엔 너무 짧은 컷
                if j not in stats:
                    check()
                    code = src.read(j, STAT_SIDE)
                    lin = spaces.to_dwg_linear(code, space)
                    lv.append(measure.frame_stats(lin, code)["level"])
                else:
                    lv.append(stats[j]["level"])
            return lv[1] < body - 1.0 and lv[0] <= lv[1] + 0.3 and lv[1] <= lv[2] + 0.3

        if stats[src_in]["level"] < body - FADE_DROP:
            head_i = next((i for i in seq if stats[i]["level"] >= body - FADE_BACK), seq[-1])
            if is_fade(src_in, 1):
                fade["in"] = int(head_i - src_in)
        if stats[last]["level"] < body - FADE_DROP:
            tail_i = next((i for i in reversed(seq) if stats[i]["level"] >= body - FADE_BACK), seq[0])
            if is_fade(last, -1):
                fade["out"] = int(last - tail_i)
        if tail_i < head_i:
            head_i = tail_i = seq[len(seq) // 2]
        if head_i != src_in or tail_i != last:
            keep = [i for i in sparse if head_i <= i <= tail_i]
            if keep:
                sparse = keep
                burst = [i for i in burst if head_i <= i <= tail_i]
                kept = [i for i in order if head_i <= i <= tail_i]
                light = [0.0]
                for a, b in zip(kept, kept[1:]):
                    if b - a <= 3:
                        light.append(light[-1] + measure.robust_step(weighted(lins[a], EXPOSURE_W), weighted(lins[b], EXPOSURE_W)))
        tmp = temporal.classify(sparse, [stats[i]["level"] for i in sparse],
                                burst, [stats[i]["level"] for i in burst], burst_light=light)
        rep = temporal.pick_spread(tmp["rep_frames"], MAX_REP)
        offs = {i: tmp["rep"] - stats[i]["level"] for i in rep}
        merged = measure.merge_stats([stats[i] for i in rep], [offs[i] for i in rep])

        # 3) 썸네일: 컷 가운데에 가장 가까운 대표 프레임, 대표 레벨로 보정
        mid = (src_in + src_out) // 2
        ti = min(rep, key=lambda i: abs(i - mid))
        thumbs = {"": preview.thumb_jpeg(lins[ti] * np.float32(2.0 ** offs[ti]))}

        # 3-1) 컷의 첫 프레임과 끝 프레임 (경계 리뷰용). 찍힌 그대로 둔다: 대표 레벨로 옮기지 않는다
        edges = {}
        for tag, idx in (("h", src_in), ("t", last)):
            thumbs[tag] = preview.thumb_jpeg(lins[idx])
            edges[tag] = round(float(stats[idx]["level"] - tmp["rep"]), 3)

        # 3-2) 훑어보기용 필름스트립: 읽어 둔 프레임을 시간순으로 고르게 (찍힌 그대로)
        strip_idx = temporal.pick_spread(sorted(lins), STRIP_FRAMES)
        if len(strip_idx) >= 3:
            hh = max(2, int(round(lins[strip_idx[0]].shape[0] * STRIP_W / lins[strip_idx[0]].shape[1])))
            import cv2
            tiles = [cv2.resize(lins[i], (STRIP_W, hh), interpolation=cv2.INTER_AREA) for i in strip_idx]
            thumbs["s"] = preview.thumb_jpeg(np.hstack(tiles), width=STRIP_W * len(tiles))
        strip = [round((i - src_in) / max(1, last - src_in), 4) for i in strip_idx] if len(strip_idx) >= 3 else []
        head_stats = measure.merge_stats([stats[head_i]], [0.0])
        tail_stats = measure.merge_stats([stats[tail_i]], [0.0])
        del codes

        # 4) 얼굴 · 스킨
        obs: list[dict] = []
        floors: list[tuple[list, float]] = []
        bgs: list[tuple[list, float]] = []
        detector = "none"
        rejected: list[float] = []

        def observe(i: int, gain: float, into: list, scene: bool) -> None:
            """프레임 i 의 얼굴 · 스킨을 재서 into 에 더한다. gain: 대표 레벨로 옮기는 배율 (경계 프레임은 1)."""
            nonlocal detector
            check()
            code_hi = src.read(i, FACE_SIDE)
            lin_hi = spaces.to_dwg_linear(code_hi, space)
            clipped, _ = measure.clip_mask(code_hi)
            h, w = lin_hi.shape[:2]
            rows, cols = measure.content_slice(code_hi)
            if scene:
                # 블랙 플로어는 해상도가 높을수록 작은 그늘까지 잡힌다 (와이드 샷에서 덜 뜬다)
                fl, sp = measure.floor_stats(lin_hi[rows, cols])
                floors.append(([v * gain for v in fl], sp * gain))
            hints = src.face_hints(i, (h, w))
            boxes: list = []
            if hints is not None:
                detector = "hint"
                boxes = [f["box"] for f in hints[:MAX_FACES]]
                view = preview.detector_image(lin_hi)
                for f in hints[:MAX_FACES]:
                    sk = measure.sample_skin(lin_hi, f["lm"], clipped, f.get("score", 0.99))
                    if sk is None:
                        continue
                    into.append(dict(_crop=_face_jpeg(view, f["box"]), rgb=[v * gain for v in sk["rgb"]], quality=sk["quality"], n=sk["n"],
                                     rgb_face=[v * gain for v in sk["rgb_face"]] if sk["rgb_face"] else None, frame=i,
                                     clip=sk["clip"], ident=f.get("ident"), emb=None, size=sk["iod"] / w,
                                     box=[f["box"][0] / w, f["box"][1] / h, f["box"][2] / w, f["box"][3] / h]))
            elif engine is not None and engine.available:
                detector = "yunet"
                bgr = preview.detector_image(lin_hi)
                dets = sorted(engine.detect(bgr), key=lambda d: -(d["box"][2] * d["box"][3] * d["score"]))[:MAX_FACES]
                boxes = [d["box"] for d in dets]
                code_full = None
                for d in dets:
                    sk = measure.sample_skin(lin_hi, d["lm"], clipped, d["score"])
                    if sk is None or sk["quality"] < 0.12:
                        continue
                    # 손 · 뒤통수 같은 것이 얼굴로 잡히는 일이 있다. 상자 주변만 떼어 다시 검출해 확인한다
                    again = engine.verify(bgr, d["box"])
                    if again is not None and again < VERIFY_MIN:
                        rejected.append(round(again, 2))
                        continue
                    # 인물 구분용 임베딩은 원본 해상도에서 얼굴만 잘라, 그 얼굴에 노출을 맞춰서 뽑는다.
                    # 줄인 화면의 작은 얼굴이나 어두운 얼굴에서 뽑으면 서로 다른 사람이 비슷하게 나온다.
                    if code_full is None:
                        code_full = src.read(i, FULL_SIDE) if max(src.info.width, src.info.height) > FACE_SIDE else code_hi
                    emb = _embed_face(engine, code_full, space, d, code_full.shape[1] / w)
                    into.append(dict(_crop=_face_jpeg(bgr, d["box"]), rgb=[v * gain for v in sk["rgb"]], quality=sk["quality"], n=sk["n"],
                                     rgb_face=[v * gain for v in sk["rgb_face"]] if sk["rgb_face"] else None, frame=i,
                                     clip=sk["clip"], ident=None, emb=emb, enorm=d.get("enorm"), redet=again, size=sk["iod"] / w,
                                     box=[d["box"][0] / w, d["box"][1] / h, d["box"][2] / w, d["box"][3] / h]))
            if scene:
                bg = measure.background_chroma(lin_hi[rows, cols], clipped[rows, cols],
                                               [(b[0] - cols.start, b[1] - rows.start, b[2], b[3]) for b in boxes])
                if bg is not None:
                    bgs.append(bg)

        for i in rep:
            observe(i, float(2.0 ** offs[i]), obs, True)

        # 4-1) 컷의 처음과 끝 (페이드가 있으면 페이드 바깥). 찍힌 그대로 잰다: 앞뒤 컷과 이어지는지를 보는 데 쓴다
        def edge(i: int, st: dict) -> dict:
            got: list[dict] = []
            observe(i, 1.0, got, False)
            fs = _cluster(got)
            for f in fs:
                f.pop("_crop", None)
            return dict(frame=int(i - src_in), stats=st, faces=fs)

        head, tail = edge(head_i, head_stats), edge(tail_i, tail_stats)
        faces = _cluster(obs)
        for n, f in enumerate(faces):
            crop = f.pop("_crop", None)
            if crop:
                thumbs[f"f{n}"] = crop
        if bgs:
            merged["chroma_bg"] = [float(np.median([b[0][c] for b in bgs])) for c in range(2)]
            merged["bg_frac"] = float(np.median([b[1] for b in bgs]))
        merged["noise"] = None if noise is None else round(noise, 6)
        if floors:
            merged["black"] = [float(np.median([f[0][c] for f in floors])) for c in range(3)]
            merged["black_spread"] = float(np.median([f[1] for f in floors]))

        info = src.info
        return dict(
            version=ANALYSIS_VERSION, space=space, guess=g, signal=sig,
            temporal=dict(kind=tmp["kind"], spread=tmp["spread"], rep=round(tmp["rep"], 4)),
            stats=merged, faces=faces, detector=detector, frames=len(order), edges=edges,
            head=head, tail=tail, fade=fade, strip=strip, not_faces=len(rejected),
            recognizer=(engine.recognizer if engine is not None and detector == "yunet" else None),
            source=dict(codec=info.codec, pix_fmt=info.pix_fmt, bits=info.bits, width=info.width,
                        height=info.height, fps=round(info.fps, 3), range=info.range_flag,
                        matrix=info.matrix_flag, n_frames=n_total),
        ), thumbs
    finally:
        src.close()
