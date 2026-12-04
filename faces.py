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
    LEARN_MIN_FACE = 60  # burchak namunasi uchun yuz kamida shuncha piksel (kichik yuzdan iz sifatsiz)

    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(
            str(MODELS / "face_detection_yunet_2023mar.onnx"), "", (320, 240), 0.85, 0.3, 50)
        self.gender_net = cv2.dnn.readNetFromONNX(str(MODELS / "genderage.onnx"))
        self.recognizer = cv2.FaceRecognizerSF.create(str(MODELS / "face_recognition_sface_2021dec.onnx"), "")
        self.tracks = {}   # track_id -> {"m": erkak*og'irlik, "w": og'irlik, "n": soni, "emb": yig'indi}
        self.latest = (0.0, [])  # (vaqt, [(yuz maydoni, yuz izi)]) — xodim qo'shish uchun
        self.capturing = False   # xodim qo'shilayotganda barcha yuzlardan iz olamiz
        self.learn_samples = {}  # tid -> [iz]: tanilgan bemorning boshqa burchakdagi yuzlari (take_learn)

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
    @classmethod
    def _usable_angle(cls, f):
        """Yon tomonga burilgan, lekin hali yaroqli yuz (to'liq profil emas): o'rganish uchun."""
        fw = f[2]
        eye = abs(f[6] - f[4])
        return min(f[2], f[3]) >= cls.LEARN_MIN_FACE and f[14] >= 0.9 and eye >= 0.12 * fw

    def take_learn(self):
        """Langar qilingan treklardan yig'ilgan burchak namunalari {tid: [iz]}; olingach tozalanadi."""
        out, self.learn_samples = self.learn_samples, {}
        return out

    def update(self, frame, people, learn=()):
        """people: [(track_id, x1, y1, x2, y2)]. Yuz ramkalarini qaytaradi.
        learn — tanilgan bemor treklari: ularning yon tomondan ko'ringan yuzlari ham namuna sifatida
        `learn_samples` ga yig'iladi (odatdagi yig'indiga qo'shilmaydi — u faqat to'g'ri yuzlardan)."""
        learn = set(learn)
        need = [p for p in people if p[0] is not None
                and (self.tracks.get(p[0], {}).get("n", 0) < self.MAX_SAMPLES or p[0] in learn)]
        faces = self._detect_heads(frame, people if self.capturing else need)
        drawn, latest = [], []
        if faces:
            for f in faces:
                fx, fy, fw, fh = (int(v) for v in f[:4])
                if min(fw, fh) < self.MIN_FACE:
                    continue
                cx, cy = fx + fw / 2, fy + fh / 2
                owner = next((p for p in need if p[1] <= cx <= p[3]
                              and p[2] <= cy <= p[2] + (p[4] - p[2]) * 0.5), None)
                learning = owner is not None and owner[0] in learn
                if not self._frontal(f):
                    # Yon tomonga qaragan yuz: odatdagi izga aralashtirilmaydi, alohida "yon iz"ga yig'iladi —
                    # bemorning o'rganilgan yon namunalari bilan solishtirish uchun (side_embedding).
                    if owner is None or not self._usable_angle(f):
                        continue
                    t = self.tracks.setdefault(owner[0], self._new_track())
                    if t["sn"] >= self.MAX_SAMPLES and not learning:
                        continue
                    drawn.append((fx, fy, fw, fh))
                    emb = self._embedding(frame, f)
                    if t["sn"] < self.MAX_SAMPLES:
                        t["side"] += emb
                        t["sn"] += 1
                    if learning:
                        samples = self.learn_samples.setdefault(owner[0], [])
                        if len(samples) < 5:
                            samples.append(emb)
                    continue
                drawn.append((fx, fy, fw, fh))
                if owner is None and not self.capturing:
                    continue
                emb = self._embedding(frame, f)
                latest.append((fw * fh, emb))
                if owner is None:
                    continue
                if learning:
                    samples = self.learn_samples.setdefault(owner[0], [])
                    if len(samples) < 5:
                        samples.append(emb)
                if self.tracks.get(owner[0], {}).get("n", 0) >= self.MAX_SAMPLES:
                    continue        # izi allaqachon to'la — faqat o'rganish uchun kuzatilyapti
                weight = float(f[14]) * min(fw, 120) / 120
                t = self.tracks.setdefault(owner[0], self._new_track())
                t["m"] += self._male_prob(frame, f) * weight
                t["w"] += weight
                t["n"] += 1
                t["emb"] += emb * weight
        self.latest = (time.time(), latest)
        return drawn

    @staticmethod
    def _new_track():
        return {"m": 0.0, "w": 0.0, "n": 0, "emb": np.zeros(128, np.float32),
                "sn": 0, "side": np.zeros(128, np.float32)}

    def samples(self, tid):
        return self.tracks.get(tid, {}).get("n", 0)

    def side_samples(self, tid):
        return self.tracks.get(tid, {}).get("sn", 0)

    def side_embedding(self, tid):
        """Yon tomondan ko'ringan yuzlarning o'rtacha izi (kamida MIN_SAMPLES namuna bo'lsa)."""
        t = self.tracks.get(tid)
        if not t or t.get("sn", 0) < self.MIN_SAMPLES:
            return None
        v = t["side"]
        return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)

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
        self.learn_samples.pop(tid, None)

    def reset(self):
        self.tracks.clear()
        self.learn_samples.clear()
