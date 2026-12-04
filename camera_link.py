"""Web app'da ro'yxatdan o'tayotgan bemorni klinika kamerasida avtomatik topib, kamera izini unga bog'lash.

Muammo: telefon selfisi va eshik/reception kamerasidagi tasvir juda farq qiladi (masofa, burchak, obyektiv,
yorug'lik), shuning uchun faqat selfi bilan tanish ishonchsiz. Yechim: bemor reception'da web app orqali
yuzini ro'yxatdan o'tkazayotgan PAYTDA kamera ham uni ko'rib turadi. Shu vaqt oralig'ida kadrda bo'lgan
odamlardan selfiga eng o'xshashi topiladi va uning KAMERA izi bemorga yoziladi — keyin kamera bemorni
o'z tasviri bilan solishtiradi (o'xshashlik ancha yuqori chiqadi).

Xato bog'lab qo'ymaslik uchun qat'iy shartlar:
  - nomzod sessiya vaqtida kadrda bo'lgan va yetarli yuz namunasi bor;
  - selfiga o'xshashligi LINK_MIN dan yuqori;
  - ikkinchi nomzoddan kamida LINK_MARGIN farq bilan oldinda (reception'da bir necha kishi bo'lsa);
  - xodim emas va boshqa bemorga allaqachon tegishli emas (bu tekshiruv chaqiruvchida — `exclude`).
Bu modul kamera/tarmoqqa bog'liq emas — to'liq testlanadi.
"""
import os

import numpy as np

import envfile

envfile.load()

LINK_MIN = float(os.environ.get("CAMERA_LINK_MIN", "0.40"))       # selfi <-> kamera o'xshashligi chegarasi
LINK_MARGIN = float(os.environ.get("CAMERA_LINK_MARGIN", "0.10"))  # birinchi va ikkinchi nomzod orasidagi farq
LINK_WAIT = float(os.environ.get("CAMERA_LINK_WAIT", "90"))       # sessiya tugagach shuncha soniya izlanadi
BEFORE = 15.0          # sessiya boshlanishidan shuncha oldin ko'ringan odam ham hisobga olinadi (soat farqi, navbat)
KEEP = 300.0           # kamera xotirasi: shuncha soniya oldin ko'ringan treklar saqlanadi
MIN_SAMPLES = 3


class FaceArchive:
    """Kadrda ko'ringan treklarning yuz izlari va ko'ringan vaqti (epoch soniya). Faqat xotirada."""

    def __init__(self, keep=KEEP):
        self.keep = keep
        self.tracks = {}   # tid -> {"first", "last", "emb", "n"}

    def seen(self, tid, now, emb=None, n=0):
        t = self.tracks.get(tid)
        if t is None:
            t = self.tracks[tid] = {"first": now, "last": now, "emb": None, "n": 0}
        t["last"] = now
        if emb is not None and n >= t["n"]:
            t["emb"], t["n"] = emb, n

    def candidates(self, t0, t1):
        """[t0, t1] oralig'ida ko'ringan va yuzi yetarli yig'ilgan treklar: [(tid, emb, n)]."""
        return [(tid, t["emb"], t["n"]) for tid, t in self.tracks.items()
                if t["emb"] is not None and t["n"] >= MIN_SAMPLES and t["last"] >= t0 and t["first"] <= t1]

    def prune(self, now):
        for tid in [k for k, t in self.tracks.items() if now - t["last"] > self.keep]:
            del self.tracks[tid]

    def clear(self):
        self.tracks.clear()


def choose(selfie, candidates, exclude=None, min_sim=None, margin=None):
    """Selfiga eng mos kamera trekini tanlaydi.
    Natija: {"status": "linked"|"ambiguous"|"low"|"none", "tid", "emb", "score", "second"}.
    exclude(tid, emb) -> True bo'lsa nomzod chiqarib tashlanadi (xodim / boshqa bemor)."""
    min_sim = LINK_MIN if min_sim is None else min_sim
    margin = LINK_MARGIN if margin is None else margin
    scored = sorted(((float(np.dot(selfie, emb)), tid, emb) for tid, emb, _ in candidates
                     if not (exclude and exclude(tid, emb))), key=lambda r: r[0], reverse=True)
    if not scored:
        return {"status": "none", "tid": None, "emb": None, "score": 0.0, "second": 0.0}
    best, tid, emb = scored[0]
    second = scored[1][0] if len(scored) > 1 else 0.0
    res = {"tid": tid, "emb": emb, "score": round(best, 3), "second": round(second, 3)}
    if best < min_sim:
        return {**res, "status": "low"}
    if best - second < margin:
        return {**res, "status": "ambiguous"}
    return {**res, "status": "linked"}
