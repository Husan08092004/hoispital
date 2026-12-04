"""QR check-in tokenlari testlari. Ishga tushirish: python -m unittest discover -s tests -v"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import checkin  # noqa: E402
import store  # noqa: E402


class CheckinTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        store.DB_PATH = Path(self._tmp.name) / "test.db"
        store.init()
        checkin.init()

    def tearDown(self):
        self._tmp.cleanup()

    def test_create_and_scan_succeeds_once(self):
        raw = checkin.create_token(1)
        self.assertEqual(checkin.scan(raw), 1)

    def test_scanning_same_token_twice_fails(self):
        raw = checkin.create_token(1)
        checkin.scan(raw)
        self.assertIsNone(checkin.scan(raw))

    def test_expired_token_does_not_scan(self):
        raw = checkin.create_token(1, ttl_seconds=-1)   # darhol eskirgan
        self.assertIsNone(checkin.scan(raw))

    def test_unknown_token_does_not_scan(self):
        self.assertIsNone(checkin.scan("hech-qachon-berilmagan-token"))

    def test_raw_token_is_never_stored(self):
        raw = checkin.create_token(1)
        with store._db() as con:
            rows = con.execute("SELECT token_hash FROM checkin_tokens").fetchall()
        self.assertTrue(all(raw not in r["token_hash"] for r in rows))

    def test_active_scanned_returns_scanned_row(self):
        raw = checkin.create_token(7)
        checkin.scan(raw)
        row = checkin.active_scanned()
        self.assertEqual(row["patient_id"], 7)

    def test_complete_clears_active_scanned(self):
        raw = checkin.create_token(9)
        checkin.scan(raw)
        row = checkin.active_scanned()
        checkin.complete(row["id"])
        self.assertIsNone(checkin.active_scanned())

    def test_expire_stale_marks_old_pending_tokens(self):
        checkin.create_token(3, ttl_seconds=-1)
        checkin.expire_stale()
        with store._db() as con:
            status = con.execute("SELECT status FROM checkin_tokens").fetchone()["status"]
        self.assertEqual(status, "expired")


if __name__ == "__main__":
    unittest.main()
