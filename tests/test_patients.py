"""Bemor identifikatsiyasi testlari. Ishga tushirish: python -m unittest discover -s tests -v"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import patients  # noqa: E402
import store  # noqa: E402


def rand_emb():
    v = np.random.randn(128).astype(np.float32)  # standart normal: musbat/manfiy aralash, haqiqiy izga yaqinroq
    return v / np.linalg.norm(v)


class PatientsTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        store.DB_PATH = Path(self._tmp.name) / "test.db"
        store.init()
        patients.init()

    def tearDown(self):
        self._tmp.cleanup()

    def test_register_and_enroll_then_match(self):
        pid, name = patients.create_or_update(111, "Sardor Aliyev", "+998901234567")
        self.assertEqual(name, "Sardor Aliyev")
        emb = rand_emb()
        patients.enroll_face(pid, emb)
        found_id, found_name, score = patients.match_patient(emb)
        self.assertEqual(found_id, pid)
        self.assertEqual(found_name, "Sardor Aliyev")
        self.assertGreater(score, patients.MATCH_THRESHOLD)

    def test_unknown_face_does_not_match(self):
        pid, _ = patients.create_or_update(222, "Boshqa Odam", "+998901111111")
        patients.enroll_face(pid, rand_emb())
        found_id, found_name, score = patients.match_patient(rand_emb())
        self.assertIsNone(found_id)
        self.assertEqual(score, 0.0)

    def test_confidence_tiers(self):
        mid = (patients.MATCH_THRESHOLD + patients.HIGH_CONFIDENCE) / 2
        self.assertEqual(patients.confidence_tier(mid)[1], "medium")
        self.assertEqual(patients.confidence_tier(patients.HIGH_CONFIDENCE + 0.1)[1], "high")
        self.assertEqual(patients.confidence_tier(patients.MATCH_THRESHOLD - 0.1)[1], "unknown")

    def test_reregistration_updates_existing_patient(self):
        pid1, _ = patients.create_or_update(333, "Ism Birinchi", "+998907777777")
        pid2, name2 = patients.create_or_update(333, "Ism Ikkinchi", "+998907777777")
        self.assertEqual(pid1, pid2)
        self.assertEqual(name2, "Ism Ikkinchi")
        self.assertEqual(len(patients.list_patients()), 1)

    def test_init_is_idempotent(self):
        patients.init()
        patients.init()

    def test_visit_open_close_and_cancel(self):
        pid, _ = patients.create_or_update(444, "Tashrif Testi", "+998909999999")
        patients.open_visit(pid)
        self.assertEqual(patients.get_patient(pid)["visits"][0]["status"], "open")
        patients.close_visit(pid)
        self.assertEqual(patients.get_patient(pid)["visits"][0]["status"], "closed")
        patients.cancel_last_event(pid, "out")   # "Chiqdi" bekor qilinsa, tashrif qayta ochiladi
        self.assertEqual(patients.get_patient(pid)["visits"][0]["status"], "open")

    def test_phone_is_masked_in_list_and_profile(self):
        pid, _ = patients.create_or_update(555, "Maxfiylik Testi", "+998905554433")
        self.assertNotIn("5554433", patients.list_patients()[0]["phone"])
        self.assertNotIn("5554433", patients.get_patient(pid)["phone"])

    def test_patient_code_format(self):
        self.assertEqual(patients.patient_code(1), "P-000001")
        self.assertEqual(patients.patient_code(124), "P-000124")


class MatchConfirmerTestCase(unittest.TestCase):
    def test_confirms_after_consecutive_matches(self):
        c = patients.MatchConfirmer(confirm=2)
        self.assertIsNone(c.check("t1", 7))      # 1-marta — hali tasdiqlanmagan
        self.assertEqual(c.check("t1", 7), 7)    # 2-marta ketma-ket — tasdiqlandi

    def test_different_candidate_resets_streak(self):
        c = patients.MatchConfirmer(confirm=2)
        c.check("t1", 7)
        self.assertIsNone(c.check("t1", 9))      # boshqa nomzod chiqdi — streak qaytadan 1 dan boshlanadi
        self.assertEqual(c.check("t1", 9), 9)    # endi shu nomzod ketma-ket 2-marta

    def test_none_candidate_clears_streak(self):
        c = patients.MatchConfirmer(confirm=2)
        c.check("t1", 7)
        c.check("t1", None)
        self.assertIsNone(c.check("t1", 7))      # streak tozalangan, qaytadan 1-martadan boshlaydi

    def test_forget_clears_track(self):
        c = patients.MatchConfirmer(confirm=2)
        c.check("t1", 7)
        c.forget("t1")
        self.assertIsNone(c.check("t1", 7))


if __name__ == "__main__":
    unittest.main()
