"""Hodisaga shaxs biriktirish: yuz eshikdan keyin kechikib ko'rinsa ham bemor ismi yozilishi kerak.

PeopleCounter kamera/modelsiz yaratib bo'lmaydi, shuning uchun uning metodlarini soxta `self` bilan chaqiramiz.
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import checkin  # noqa: E402
import patients  # noqa: E402
import store  # noqa: E402


def _unit(seed):
    v = np.random.default_rng(seed).normal(size=128).astype(np.float32)
    return v / np.linalg.norm(v)


class FakeFaces:
    def __init__(self):
        self.emb, self.g = {}, {}

    def embedding(self, tid):
        return self.emb.get(tid)

    def gender(self, tid):
        return self.g.get(tid)

    def side_embedding(self, tid):
        return None

    def side_samples(self, tid):
        return 0


class IdentityTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app  # noqa: WPS433 — og'ir import faqat shu test uchun
        cls.app = app

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        store.DB_PATH = Path(self._tmp.name) / "t.db"
        store.init()
        patients.init()
        checkin.init()
        PC = self.app.PeopleCounter
        self.pc = type("FakePC", (), {
            "LATE_ID": PC.LATE_ID, "ID_TRIES": PC.ID_TRIES, "OWNER_HOLD": PC.OWNER_HOLD,
            "_identify": PC._identify, "_claim_patient": PC._claim_patient, "_match_patient": PC._match_patient, "_assign_visitor": PC._assign_visitor,
            "_count": PC._count, "_resolve_pending": PC._resolve_pending,
        })()
        self.pc.faces = FakeFaces()
        self.pc._patient_confirm = patients.MatchConfirmer(PC.PATIENT_CONFIRM)
        self.pc._pending = {}
        self.pc._seen = {}
        self.pc._who = {}
        self.pc._patient_owner = {}
        self.pc._anchors = {}
        self.selfie = _unit(1)
        self.pid, _ = patients.create_or_update(55, "Ilxom Tilovov", "+998901112233")
        patients.set_selfie(self.pid, self.selfie)

    def tearDown(self):
        self._tmp.cleanup()

    def event(self, eid):
        with store._db() as con:
            return dict(con.execute("SELECT * FROM events WHERE id=?", (eid,)).fetchone())

    def visits_today(self):
        with store._db() as con:
            return con.execute("SELECT COALESCE(SUM(visits),0) FROM visitors").fetchone()[0]

    def test_face_seen_long_after_door_still_names_patient(self):
        """Eshikda yuz yo'q; 20 soniyadan keyin odam kameraga yaqinlashib, yuzi ko'rindi."""
        pc, tid = self.pc, 7
        pc._seen[tid] = 0.0
        eid = pc._count(tid, "in", now=0.0)
        self.assertIsNone(self.event(eid)["patient_id"])
        for t in range(1, 20):                       # 20 s davomida yuz yo'q
            pc._seen[tid] = float(t)
            pc._resolve_pending(float(t))
        self.assertIn(tid, pc._pending, "Odam hali kadrda — shaxsni kutish davom etishi kerak")
        noisy = self.selfie + 0.05 * _unit(2)
        pc.faces.emb[tid] = noisy / np.linalg.norm(noisy)
        pc.faces.g[tid] = "male"
        for t in (20.0, 20.3):                       # bemor tasdig'i ketma-ket 2 marta
            pc._seen[tid] = t
            pc._resolve_pending(t)
        ev = self.event(eid)
        self.assertEqual(ev["patient_id"], self.pid)
        self.assertEqual(ev["gender"], "male")
        self.assertNotIn(tid, pc._pending)
        self.assertEqual(patients.get_patient(self.pid)["visits"][0]["status"], "open")

    def test_stranger_becomes_one_visitor_once(self):
        """Begona odam: bir necha urinishdan keyin bitta anonim tashrifchi, tashriflar soni 1."""
        pc, tid = self.pc, 8
        pc._seen[tid] = 0.0
        pc.faces.emb[tid] = _unit(99)
        pc.faces.g[tid] = "female"
        eid = pc._count(tid, "in", now=0.0)
        for i in range(1, 30):
            pc._seen[tid] = i * 0.1
            pc._resolve_pending(i * 0.1)
        ev = self.event(eid)
        self.assertIsNone(ev["patient_id"])
        self.assertIsNotNone(ev["visitor_id"])
        self.assertEqual(self.visits_today(), 1, "Har kadrda tashriflar soni oshmasligi kerak")
        self.assertNotIn(tid, pc._pending)

    def _near(self, k):
        """Bemor selfisiga o'xshashligi k bo'lgan yuz izi."""
        other = _unit(50)
        other -= np.dot(other, self.selfie) * self.selfie
        other /= np.linalg.norm(other)
        return (k * self.selfie + np.sqrt(1 - k * k) * other).astype(np.float32)

    def test_below_80_percent_not_matched(self):
        self.assertEqual(patients.match_patient(self._near(0.75))[0], None)
        pid, _, score = patients.match_patient(self._near(0.85))
        self.assertEqual(pid, self.pid)
        self.assertAlmostEqual(score, 0.85, places=2)

    def test_same_patient_not_given_to_two_people(self):
        """Kadrda ikki kishi: biri haqiqiy bemor (0.95), ikkinchisi unga o'xshash (0.82). Ism faqat birinchisida."""
        import time
        pc = self.pc
        now = time.time()
        pc._seen.update({1: now, 2: now})
        pc.faces.emb[1], pc.faces.emb[2] = self._near(0.95), self._near(0.82)
        for _ in range(2):                                   # tasdiq uchun ketma-ket 2 marta
            a, b = pc._identify(1), pc._identify(2)
        self.assertEqual(a[1], self.pid)
        self.assertIsNone(b[1], "Ikkinchi odamga o'sha bemor ismi berilmasligi kerak")
        # Haqiqiy bemor kadrdan chiqib ketdi — keyin boshqasi egallashi mumkin (o'xshashlik 80% dan yuqori bo'lsa)
        pc._seen[1] = now - 10
        self.assertEqual(pc._identify(2)[1], self.pid)

    def test_pending_dropped_when_person_gone(self):
        pc, tid = self.pc, 9
        pc._seen[tid] = 0.0
        pc._count(tid, "in", now=0.0)
        del pc._seen[tid]                            # odam 10 s ko'rinmay, unutildi
        pc._resolve_pending(12.0)
        self.assertNotIn(tid, pc._pending)


if __name__ == "__main__":
    unittest.main()
