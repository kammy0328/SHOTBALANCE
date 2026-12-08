"""얼굴 검출(YuNet)과 인물 임베딩(SFace). 둘 다 OpenCV DNN, CPU 로 돈다.

모델은 상업적 이용이 가능한 라이선스다 (YuNet: MIT, SFace: Apache-2.0).
모델 파일이 없으면 얼굴 기능만 꺼지고 나머지 분석은 그대로 동작한다.
"""
from __future__ import annotations

import os
import threading

import cv2
import numpy as np

YUNET = "face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface_2021dec.onnx"
MODEL_URLS = {
    YUNET: ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/" + YUNET,
            "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    SFACE: ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/" + SFACE,
            "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}

#: SFace 코사인 유사도 기준 (공식 권장 임계값 0.363)
# 컷과 컷 사이에서 같은 인물로 잇는 기준. 실제 MV(115컷, 얼굴 325개)에서 0.363 은 한 컷 안의 서로 다른 사람
# 쌍의 4% 를 넘겼고, 0.42 는 2.8% 로 줄이는 대신 혼자 남는 얼굴이 36개에서 59개로 늘었다. 그 사이를 쓴다.
LINK_ID = 0.40
# 가장 닮은 인물과 그다음 인물의 차이가 이보다 작으면 잇지 않는다. 0 이면 끈다: 같은 사람이 둘로 갈라져 있으면
# 둘 다와 닮아서 또 갈라지는 연쇄가 생긴다 (0.04 로 두면 혼자 남는 얼굴이 107개까지 늘었다)
LINK_MARGIN = 0.0
SAME_ID = 0.363

# 고정밀 인물 인식 (선택): InsightFace 의 ArcFace R50 (buffalo_l 묶음의 w600k_r50). SFace 보다 변별력이 높다.
# 이 모델은 비상업 연구용 라이선스로 배포된다. 그래서 앱에 넣어 배포하지 않고, 사용자가 받기를 눌렀을 때만
# InsightFace 의 공식 배포처에서 내려받는다.
ARCFACE = "w600k_r50.onnx"
ARCFACE_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
ARCFACE_SHA = "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"
# ArcFace 코사인 유사도 기준. 실제 작품 한 편(115컷, 얼굴 309개)에서 맞춘 값:
# 다른 사람끼리의 유사도는 0.04 를 중심으로 표준편차 0.06 이라 0.25 위로는 거의 올라오지 않았다 (추정 오인 2 / 5856쌍)
ARC_SAME_ID = 0.28
ARC_LINK_ID = 0.28
VERIFY_SIDE = 320         # 얼굴 재확인: 잘라 낸 그림의 크기
VERIFY_CONTEXT = 2.25     # 얼굴 재확인: 상자의 몇 배를 잘라 보는가
VERIFY_BIG = 0.60         # 큰 클로즈업을 좁게 잘라 다시 볼 때의 기준
VERIFY_MIN = 0.30         # 재확인 점수가 이보다 낮으면 얼굴이 아닌 것으로 보고 버린다
ARC_DUP = 0.45            # 같은 프레임의 두 얼굴이 이만큼 닮았으면 한 얼굴을 두 번 검출한 것이다
_ARC_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                          [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


def _is_arc(f: dict) -> bool:
    e = f.get("emb")
    return e is not None and len(e) == 512


def same_threshold(f: dict) -> float:
    """한 컷 안에서 같은 인물로 묶는 기준 (임베딩을 뽑은 모델에 따라 다르다)."""
    return ARC_SAME_ID if _is_arc(f) else SAME_ID


def link_threshold(f: dict) -> float:
    """컷과 컷 사이에서 같은 인물로 잇는 기준."""
    return ARC_LINK_ID if _is_arc(f) else LINK_ID


def fetch_arcface(dest_dir, progress=None) -> str:
    """고정밀 모델을 받아 dest_dir 에 둔다. 묶음(zip, 약 290MB)에서 인식 모델 하나만 꺼낸다."""
    import hashlib
    import tempfile
    import urllib.request
    import zipfile
    dest = os.path.join(str(dest_dir), ARCFACE)
    if os.path.isfile(dest):
        return dest
    os.makedirs(str(dest_dir), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zpath = os.path.join(tmp, "pack.zip")
        with urllib.request.urlopen(ARCFACE_URL, timeout=120) as r, open(zpath, "wb") as f:
            total, got = int(r.headers.get("Content-Length") or 0), 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if progress:
                    progress(got, total)
        with zipfile.ZipFile(zpath) as z:
            data = z.read(ARCFACE)
    if hashlib.sha256(data).hexdigest() != ARCFACE_SHA:
        raise ValueError("체크섬이 맞지 않습니다")
    part = dest + ".part"
    with open(part, "wb") as f:
        f.write(data)
    os.replace(part, dest)
    return dest


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class FaceEngine:
    def __init__(self, model_dirs):
        """model_dirs: 모델 파일을 찾을 폴더(하나 또는 여러 개). 앞에 있는 폴더가 우선한다."""
        if isinstance(model_dirs, (str, os.PathLike)):
            model_dirs = [model_dirs]
        self.model_dirs = [str(d) for d in (model_dirs or [])]
        self._lock = threading.Lock()
        self._det = None
        self._rec = None
        self._arc = None
        self._tried = False
        self.error: str | None = None

    def _path(self, name: str) -> str:
        for d in self.model_dirs:
            p = os.path.join(d, name)
            if os.path.isfile(p):
                return p
        return os.path.join(self.model_dirs[0] if self.model_dirs else "", name)

    @property
    def detector_ready(self) -> bool:
        return os.path.isfile(self._path(YUNET))

    @property
    def recognizer_ready(self) -> bool:
        return os.path.isfile(self._path(SFACE))

    @property
    def hq_ready(self) -> bool:
        return os.path.isfile(self._path(ARCFACE))

    @property
    def recognizer(self) -> str | None:
        """임베딩을 뽑는 모델 이름. 분석 결과에 적어 두고, 모델이 바뀌면 다시 분석한다."""
        return "arcface" if self.hq_ready else "sface" if self.recognizer_ready else None

    def _load(self) -> None:
        if self._tried:
            return
        self._tried = True
        try:
            # 모델은 파일 경로가 아니라 메모리로 읽어 넘긴다. Windows 의 OpenCV 는 한글이 들어간 경로
            # (사용자 이름이 한글인 PC 의 임시 폴더 · AppData)를 열지 못한다
            none = np.empty(0, np.uint8)

            def blob(name: str) -> np.ndarray:
                return np.fromfile(self._path(name), np.uint8)

            if self.detector_ready:
                try:
                    y = blob(YUNET)
                    self._det = cv2.FaceDetectorYN.create("onnx", y, none, (320, 320), 0.6, 0.3, 200)
                    self._ver = cv2.FaceDetectorYN.create("onnx", y, none, (VERIFY_SIDE, VERIFY_SIDE), 0.05, 0.3, 50)
                except (cv2.error, TypeError):
                    self._det = cv2.FaceDetectorYN.create(self._path(YUNET), "", (320, 320), 0.6, 0.3, 200)
                    self._ver = cv2.FaceDetectorYN.create(self._path(YUNET), "", (VERIFY_SIDE, VERIFY_SIDE), 0.05, 0.3, 50)
            if self.hq_ready:
                try:
                    self._arc = cv2.dnn.readNetFromONNX(blob(ARCFACE))
                except (cv2.error, TypeError):
                    self._arc = cv2.dnn.readNetFromONNX(self._path(ARCFACE))
            if self.recognizer_ready:
                try:
                    self._rec = cv2.FaceRecognizerSF.create("onnx", blob(SFACE), none)
                except (cv2.error, TypeError):
                    self._rec = cv2.FaceRecognizerSF.create(self._path(SFACE), "")
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {str(e)[:120]}"
            self._det = self._det or None

    @property
    def available(self) -> bool:
        with self._lock:
            self._load()
            return self._det is not None

    def _detect_at(self, bgr: np.ndarray, long_side: int) -> list[dict]:
        h, w = bgr.shape[:2]
        k = min(1.0, long_side / max(h, w))
        if k < 1.0:
            small = cv2.resize(bgr, (max(2, int(round(w * k))), max(2, int(round(h * k)))), interpolation=cv2.INTER_AREA)
        else:
            small = bgr
        self._det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self._det.detect(small)
        out = []
        if faces is None:
            return out
        for f in faces:
            f = f.astype(np.float32)
            out.append(dict(box=tuple(float(v) / k for v in f[:4]),
                            lm=(f[4:14].reshape(5, 2) / k).tolist(), score=float(f[14]), row=f, scale=k))
        return out

    def verify(self, bgr: np.ndarray, box) -> float | None:
        """검출된 상자가 정말 얼굴인지 다시 본다: 상자 주변만 잘라 정해진 크기로 맞춘 뒤 한 번 더 검출해 그 점수를 돌려준다.
        손 · 뒤통수 · 그릇처럼 화면 전체에서 우연히 걸린 것은 따로 떼어 보면 점수가 낮다.
        실제 작품의 얼굴 309개에서 0.3 아래는 거의 전부 얼굴이 아니었다. 검출기를 못 쓰면 None."""
        with self._lock:
            self._load()
            ver = getattr(self, "_ver", None)
            if ver is None:
                return None
            x, y, bw, bh = (float(v) for v in box)
            cx, cy = x + bw / 2, y + bh / 2
            h, w = bgr.shape[:2]

            def score(context: float, lim: float) -> float | None:
                side = context * max(bw, bh)
                x0, y0, x1, y1 = (int(round(v)) for v in (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2))
                pad = (max(0, -y0), max(0, y1 - h), max(0, -x0), max(0, x1 - w))
                crop = bgr[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
                if crop.size == 0:
                    return 0.0
                if any(pad):
                    crop = cv2.copyMakeBorder(crop, *pad, cv2.BORDER_REPLICATE)
                crop = cv2.resize(crop, (VERIFY_SIDE, VERIFY_SIDE),
                                  interpolation=cv2.INTER_CUBIC if crop.shape[0] < VERIFY_SIDE else cv2.INTER_AREA)
                try:
                    _, found = ver.detect(crop)
                except cv2.error:
                    return None
                best, c = 0.0, VERIFY_SIDE / 2
                for r in (found if found is not None else []):
                    if abs(r[0] + r[2] / 2 - c) < lim and abs(r[1] + r[3] / 2 - c) < lim and r[2] > lim:
                        best = max(best, float(r[14]))
                return best

            best = score(VERIFY_CONTEXT, VERIFY_SIDE * 0.22)
            if best is not None and best < VERIFY_MIN and max(bw, bh) >= 0.25 * w:
                # 화면을 가득 채운 클로즈업은 주변을 넓게 자르면 화면 밖(늘린 가장자리)이 많이 들어가 점수가 떨어진다.
                # 좁게 잘라 한 번 더 보고, 그때는 더 높은 점수를 요구한다
                tight = score(1.35, VERIFY_SIDE * 0.28)
                if tight is not None and tight >= VERIFY_BIG:
                    return tight
            return best

    def detect(self, bgr: np.ndarray) -> list[dict]:
        """여러 크기로 검출해 합친다. YuNet 은 대략 10~300px 얼굴에 맞춰 학습돼 있어서
        클로즈업은 작게 줄인 쪽에서, 와이드샷의 작은 얼굴은 큰 쪽에서 잡힌다."""
        with self._lock:
            self._load()
            if self._det is None:
                return []
            found: list[dict] = []
            for side in (320, 640, 1280):
                if side > 320 and max(bgr.shape[:2]) < side * 0.75:
                    break
                for f in self._detect_at(bgr, side):
                    dup = next((g for g in found if _iou(g["box"], f["box"]) > 0.4), None)
                    if dup is None:
                        found.append(f)
                    elif f["score"] > dup["score"] + 0.02:
                        found[found.index(dup)] = f
            return found

    def embed(self, bgr: np.ndarray, face: dict) -> list[float] | None:
        with self._lock:
            self._load()
            if self._rec is None and self._arc is None:
                return None
            try:
                row = face["row"].copy()
                row[:14] = row[:14] / face["scale"]       # 원본 해상도 좌표로
                if self._arc is not None:
                    m, _ = cv2.estimateAffinePartial2D(row[4:14].reshape(5, 2).astype(np.float32), _ARC_TEMPLATE,
                                                       method=cv2.LMEDS)
                    aligned = cv2.warpAffine(bgr, m, (112, 112))
                    self._arc.setInput(cv2.dnn.blobFromImage(aligned, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True))
                    feat = self._arc.forward().reshape(-1).astype(np.float32)
                else:
                    aligned = self._rec.alignCrop(bgr, row)
                    feat = self._rec.feature(aligned).reshape(-1).astype(np.float32)
            except Exception:  # noqa: BLE001
                return None
            nrm = float(np.linalg.norm(feat))
            face["enorm"] = round(nrm, 2)          # 임베딩 크기. 얼굴이 아닌 검출에서 작게 나온다 (기록만 한다)
            return (feat / nrm).tolist() if nrm > 0 else None


def similarity(a: dict, b: dict) -> float:
    """두 인물 관측의 유사도 (0..1). 합성 소스는 ident 힌트로, 실제 영상은 임베딩으로."""
    ia, ib = a.get("ident"), b.get("ident")
    if ia is not None or ib is not None:
        return 1.0 if ia == ib else 0.0
    ea, eb = a.get("emb"), b.get("emb")
    if ea is None or eb is None or len(ea) != len(eb):
        return 0.0
    return float(np.dot(np.asarray(ea, np.float32), np.asarray(eb, np.float32)))
