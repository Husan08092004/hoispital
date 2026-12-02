"""Yuz: topish (YuNet), jins (InsightFace genderage), yuz izi (SFace)."""
import time
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parent / "models"


class FaceAnalyzer:
    MIN_FACE = 36     # piksel: bundan kichik yuz ishonchsiz
    MAX_SAMPLES = 20  # bir odamdan shuncha namunadan keyin to'xtaymiz
    MIN_SAMPLES = 3   # qaror uchun kamida shuncha namuna
    DECIDE = 0.7      # jins: o'rtacha ehtimol shundan yuqori bo'lsa qaror

    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(
            str(MODELS / "face_detection_yunet_2023mar.onnx"), "", (320, 240), 0.85, 0.3, 50)
        self.gender_net = cv2.dnn.readNetFromONNX(str(MODELS / "genderage.onnx"))
        self.recognizer = cv2.FaceRecognizerSF.create(str(MODELS / "face_recognition_sface_2021dec.onnx"), "")
        self.tracks = {}   # track_id -> {"m": erkak*og'irlik, "w": og'irlik, "n": soni, "emb": yig'indi}
        self.latest = (0.0, [])  # (vaqt, [(yuz maydoni, yuz izi)]) — xodim qo'shish uchun
        self.capturing = False   # xodim qo'shilayotganda barcha yuzlardan iz olamiz

    # ---------------------------------------------------------------- yordamchi
    @staticmethod
    def _frontal(f):
        fw = f[2]
        rex, lex, nx = f[4], f[6], f[8]
        eye = abs(lex - rex)
        return eye >= 0.3 * fw and abs(nx - (rex + lex) / 2) < 0.25 * eye

    def _male_prob(self, frame, f):
        fx, fy, fw, fh = f[:4]
        cx, cy, side = fx + fw / 2, fy + fh / 2, 1.5 * max(fw, fh)
        s = 96.0 / side
        M = np.float32([[s, 0, 48 - cx * s], [0, s, 48 - cy * s]])
        face = cv2.warpAffine(frame, M, (96, 96), borderValue=0)
        self.gender_net.setInput(cv2.dnn.blobFromImage(face, 1.0, (96, 96), (0, 0, 0), swapRB=True))
        out = self.gender_net.forward()[0][:2]
        e = np.exp(out - out.max())
        return float(e[1] / e.sum())  # [ayol, erkak]

    def _embedding(self, frame, f):
        aligned = self.recognizer.alignCrop(frame, f)
        v = self.recognizer.feature(aligned).flatten().astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-9)

    def _detect_heads(self, frame, people, max_side=320):
        """Yuzni butun kadrdan emas, faqat odamlarning yuqori yarmidan qidiradi (tezroq)."""
        h, w = frame.shape[:2]
        found = []
        for _, x1, y1, x2, y2 in people:
            bw, bh = x2 - x1, y2 - y1
            ax, bx = int(max(x1 - 0.1 * bw, 0)), int(min(x2 + 0.1 * bw, w))
            ay, by = int(max(y1 - 0.1 * bh, 0)), int(min(y1 + 0.55 * bh, h))
            if bx - ax < self.MIN_FACE or by - ay < self.MIN_FACE:
                continue
            crop = frame[ay:by, ax:bx]
            k = min(1.0, max_side / max(crop.shape[:2]))
            small = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else crop
            self.detector.setInputSize((small.shape[1], small.shape[0]))
            _, faces = self.detector.detect(small)
            if faces is None:
                continue
            for f in faces[:2]:
                f = f.copy()
                f[:14] /= k                     # kichraytirishni qaytaramiz
                f[[0, 4, 6, 8, 10, 12]] += ax   # x koordinatalar (ramka va 5 nuqta)
                f[[1, 5, 7, 9, 11, 13]] += ay   # y koordinatalar
                cx, cy = f[0] + f[2] / 2, f[1] + f[3] / 2
                # ustma-ust odam ramkalarida bir yuz ikki marta topilmasin
                if any(g[0] <= cx <= g[0] + g[2] and g[1] <= cy <= g[1] + g[3] for g in found):
                    continue
                found.append(f)
        return found

    # ---------------------------------------------------------------- asosiy
    def update(self, frame, people):
        """people: [(track_id, x1, y1, x2, y2)]. Yuz ramkalarini qaytaradi."""
        need = [p for p in people if p[0] is not None
                and self.tracks.get(p[0], {}).get("n", 0) < self.MAX_SAMPLES]
        faces = self._detect_heads(frame, people if self.capturing else need)
        drawn, latest = [], []
        if faces:
            for f in faces:
                fx, fy, fw, fh = (int(v) for v in f[:4])
                if min(fw, fh) < self.MIN_FACE or not self._frontal(f):
                    continue
                cx, cy = fx + fw / 2, fy + fh / 2
                owner = next((p for p in need if p[1] <= cx <= p[3]
                              and p[2] <= cy <= p[2] + (p[4] - p[2]) * 0.5), None)
                drawn.append((fx, fy, fw, fh))
                if owner is None and not self.capturing:
                    continue
                emb = self._embedding(frame, f)
                latest.append((fw * fh, emb))
                if owner is None:
                    continue
                weight = float(f[14]) * min(fw, 120) / 120
                t = self.tracks.setdefault(owner[0], {"m": 0.0, "w": 0.0, "n": 0,
                                                      "emb": np.zeros(128, np.float32)})
                t["m"] += self._male_prob(frame, f) * weight
                t["w"] += weight
                t["n"] += 1
                t["emb"] += emb * weight
        self.latest = (time.time(), latest)
        return drawn

    def samples(self, tid):
        return self.tracks.get(tid, {}).get("n", 0)

    def gender(self, tid):
        t = self.tracks.get(tid)
        if not t or t["n"] < self.MIN_SAMPLES or t["w"] <= 0:
            return None
        p = t["m"] / t["w"]
        return "male" if p >= self.DECIDE else "female" if p <= 1 - self.DECIDE else None

    def embedding(self, tid):
        t = self.tracks.get(tid)
        if not t or t["n"] < self.MIN_SAMPLES:
            return None
        v = t["emb"]
        return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)

    def forget(self, tid):
        self.tracks.pop(tid, None)

    def reset(self):
        self.tracks.clear()
