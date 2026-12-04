"""Tanilgan bemorning boshqa burchaklarini (yon tomon) o'rganish testlari.

Maqsad: bemor bir marta 80%+ tanilgach, uning yon tomondan ko'ringan yuzi ham namuna bo'lib yoziladi —
keyin yon tomondan ko'rinsa ham 80% chegara SAQLANGAN holda tanilsin. Va boshqa odamning yuzi hech qachon
bemorga yozilmasin (kuzatuvchi raqamni almashtirib yuborsa ham).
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


def _near(base, k, seed):
    o = _unit(seed)
    o -= np.dot(o, base) * base
    o /= np.linalg.norm(o)
    return (k * base + np.sqrt(1 - k * k) * o).astype(np.float32)


class _DB(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        store.DB_PATH = Path(self._tmp.name) / "t.db"
        store.init()
        patients.init()
        checkin.init()
        self.front = _unit(1)                                   # bemorning to'g'ri qaragan kamera izi
        self.pid, _ = patients.create_or_update(55, "Ilkhom Tilovov", "+998901112233")
        patients.enroll_face(self.pid, self.front)
        self.other_front = _unit(2)
        self.oid, _ = patients.create_or_update(66, "Xasan Tilovov", "+998901112244")
        patients.enroll_face(self.oid, self.other_front)

    def tearDown(self):
        self._tmp.cleanup()


class TemplateGuardTestCase(_DB):
    def test_side_view_learned_then_recognized_above_80(self):
        side = _near(self.front, 0.75, 3)                      # o'lchovdagidek: yon tomon ~75%
        self.assertIsNone(patients.match_patient(side)[0], "O'rganishdan oldin 80% ga yetmaydi")
        self.assertEqual(patients.add_template(self.pid, side), "added")
        later_side = _near(side, 0.9, 4)                       # keyingi safar yana yon tomondan
        pid, _, score = patients.match_patient(later_side)
        self.assertEqual(pid, self.pid)
        self.assertGreaterEqual(score, 0.80)

    def test_stranger_face_never_added(self):
        stranger = _near(self.front, 0.10, 5)
        self.assertEqual(patients.add_template(self.pid, stranger), "too_different")
        self.assertEqual(patients.template_count(self.pid), 0)

    def test_face_closer_to_other_patient_not_added(self):
        mixed = (0.55 * self.front + 0.6 * self.other_front).astype(np.float32)
        self.assertEqual(patients.add_template(self.pid, mixed), "other_patient")

    def test_redundant_not_added_and_limit(self):
        self.assertEqual(patients.add_template(self.pid, _near(self.front, 0.95, 6)), "redundant")
        for i in range(patients.TEMPLATE_MAX + 5):
            patients.add_template(self.pid, _near(self.front, 0.6, 100 + i))
        self.assertEqual(patients.template_count(self.pid), patients.TEMPLATE_MAX)

    def test_delete_patient_removes_templates(self):
        patients.add_template(self.pid, _near(self.front, 0.7, 7))
        patients.delete_patient(self.pid)
        self.assertEqual(patients.template_count(self.pid), 0)


class FakeFaces:
    def __init__(self):
        self.learn = {}

    def take_learn(self):
        out, self.learn = self.learn, {}
        return out


class LearningFlowTestCase(_DB):
    @classmethod
    def setUpClass(cls):
        import app  # noqa: WPS433
        cls.PC = app.PeopleCounter

    def make(self):
        PC = self.PC
        pc = type("FakePC", (), {
            "LEARN_TRY_EVERY": PC.LEARN_TRY_EVERY, "LEARN_ADD_EVERY": PC.LEARN_ADD_EVERY,
            "_learn_targets": PC._learn_targets, "_isolated": staticmethod(PC._isolated), "_learn_templates": PC._learn_templates,
        })()
        pc.faces = FakeFaces()
        pc._anchors = {1: self.pid}
        pc._learn_next, pc._learn_added = {}, {}
        return pc

    def test_isolated_person_side_view_is_learned(self):
        pc = self.make()
        self.assertEqual(pc._learn_targets(0.0), {1})
        pc.faces.learn = {1: [_near(self.front, 0.74, 8)]}
        pc._learn_templates([(1, 100, 100, 300, 700), (2, 1500, 100, 1700, 700)], now=10.0)
        self.assertEqual(patients.template_count(self.pid), 1)
        self.assertEqual(pc._learn_targets(10.1), set(), "5 soniyada bittadan ko'p emas")

    def test_not_learned_when_people_overlap(self):
        pc = self.make()
        pc.faces.learn = {1: [_near(self.front, 0.74, 9)]}
        pc._learn_templates([(1, 100, 100, 300, 700), (2, 320, 120, 520, 720)], now=10.0)   # yonma-yon
        self.assertEqual(patients.template_count(self.pid), 0)

    def test_track_switched_to_stranger_stops_learning(self):
        pc = self.make()
        pc.faces.learn = {1: [_near(self.front, 0.05, 10)]}          # trek begonaga o'tib ketgan
        pc._learn_templates([(1, 100, 100, 300, 700)], now=10.0)
        self.assertEqual(patients.template_count(self.pid), 0)
        self.assertNotIn(1, pc._anchors, "Shubhali trekdan o'rganish to'xtatilishi kerak")


if __name__ == "__main__":
    unittest.main()
