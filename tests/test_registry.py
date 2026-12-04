"""VPS registry API va noutbuk sinxronlash testlari. Ishga tushirish: python -m unittest discover -s tests -v"""
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import checkin  # noqa: E402
import patients  # noqa: E402
import registry_server  # noqa: E402
import store  # noqa: E402

SECRET = "t" * 32


class FakeBot:
    qr_png = b"PNG"

    def __init__(self):
        self.sent = []

    def status(self):
        return {"ok": True, "username": "clinic_bot", "link": "https://t.me/clinic_bot?start=register"}

    def notify(self, tg_id, text):
        self.sent.append((tg_id, text))


def _use_db(path):
    store.DB_PATH = path
    store.init()
    patients.init()
    checkin.init()


class UpsertTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        _use_db(Path(self._tmp.name) / "laptop.db")

    def tearDown(self):
        self._tmp.cleanup()

    def test_upsert_keeps_registry_id_and_local_embedding(self):
        import numpy as np
        row = {"id": 7, "full_name": "Ali Valiyev", "phone": "+998901112233", "telegram_user_id": 55,
               "updated": "2026-12-04 10:00:00"}
        patients.upsert_from_registry(row)
        emb = np.ones(128, dtype=np.float32) / np.sqrt(128)
        patients.enroll_face(7, emb)
        patients.upsert_from_registry({**row, "full_name": "Ali Valiev"})
        p = patients.get_patient(7)
        self.assertEqual(p["full_name"], "Ali Valiev")
        self.assertTrue(p["enrolled"], "Sinxronlash lokal yuz izini o'chirmasligi kerak")

    def test_upsert_rekeys_local_patient_with_same_phone(self):
        pid, _ = patients.create_or_update(55, "Ali", "+998901112233")
        patients.open_visit(pid)
        patients.upsert_from_registry({"id": 42, "full_name": "Ali", "phone": "+998901112233",
                                       "telegram_user_id": 55, "updated": "x"})
        self.assertIsNone(patients.get_patient(pid))
        self.assertEqual(len(patients.get_patient(42)["visits"]), 1)

    def test_remote_scan_creates_local_scanned_token(self):
        checkin.record_remote_scan(9)
        self.assertEqual(checkin.active_scanned()["patient_id"], 9)


class RegistryApiTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        _use_db(Path(self._tmp.name) / "vps.db")
        registry_server.SECRET = SECRET
        registry_server.bot = FakeBot()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), registry_server.Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self._tmp.cleanup()

    def call(self, method, path, payload=None, secret=SECRET):
        data = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"}
        if secret:
            headers["Authorization"] = f"Bearer {secret}"
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())

    def test_requires_secret(self):
        for secret in (None, "wrong"):
            with self.assertRaises(urllib.error.HTTPError) as cm:
                self.call("GET", "/patients", secret=secret)
            self.assertEqual(cm.exception.code, 401)

    def test_health_is_public(self):
        self.assertTrue(self.call("GET", "/health", secret=None)["ok"])

    def test_patients_list_has_no_embedding(self):
        patients.create_or_update(55, "Ali", "+998901112233")
        rows = self.call("GET", "/patients")
        self.assertEqual(rows[0]["full_name"], "Ali")
        self.assertNotIn("embedding", rows[0])

    def test_scan_is_one_time(self):
        pid, _ = patients.create_or_update(55, "Ali", "+998901112233")
        raw = checkin.create_token(pid)
        self.assertEqual(self.call("POST", "/checkin/scan", {"token": raw})["patient"]["id"], pid)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.call("POST", "/checkin/scan", {"token": raw})
        self.assertEqual(cm.exception.code, 404)

    def test_notify_goes_through_bot(self):
        self.call("POST", "/notify", {"telegram_user_id": 55, "text": "salom"})
        self.assertEqual(registry_server.bot.sent, [(55, "salom")])


if __name__ == "__main__":
    unittest.main()
