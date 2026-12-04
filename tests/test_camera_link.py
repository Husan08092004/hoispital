"""Web app sessiyasi davomida klinika kamerasida bemorni topib, kamera izini bog'lash testlari."""
import base64
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import camera_link  # noqa: E402
import checkin  # noqa: E402
import patients  # noqa: E402
import registry_server  # noqa: E402
import store  # noqa: E402

SECRET = "s" * 32


def _unit(seed):
    v = np.random.default_rng(seed).normal(size=128).astype(np.float32)
    return v / np.linalg.norm(v)


def _near(base, k, seed):
    """base'ga o'xshashligi aynan k bo'lgan birlik vektor."""
    o = _unit(seed)
    o -= np.dot(o, base) * base
    o /= np.linalg.norm(o)
    return (k * base + np.sqrt(1 - k * k) * o).astype(np.float32)


def _db(tmp, name):
    store.DB_PATH = Path(tmp) / name
    store.init()
    patients.init()
    checkin.init()


class ChooseTestCase(unittest.TestCase):
    def setUp(self):
        self.selfie = _unit(1)

    def test_single_clear_match_links(self):
        r = camera_link.choose(self.selfie, [(5, _near(self.selfie, 0.55, 2), 6)], min_sim=0.4, margin=0.1)
        self.assertEqual((r["status"], r["tid"]), ("linked", 5))

    def test_two_similar_people_is_ambiguous(self):
        cands = [(5, _near(self.selfie, 0.55, 2), 6), (6, _near(self.selfie, 0.50, 3), 6)]
        self.assertEqual(camera_link.choose(self.selfie, cands, min_sim=0.4, margin=0.1)["status"], "ambiguous")

    def test_clear_winner_among_several(self):
        cands = [(5, _near(self.selfie, 0.60, 2), 6), (6, _near(self.selfie, 0.15, 3), 6),
                 (7, _near(self.selfie, 0.05, 4), 6)]
        r = camera_link.choose(self.selfie, cands, min_sim=0.4, margin=0.1)
        self.assertEqual((r["status"], r["tid"]), ("linked", 5))

    def test_stranger_only_is_low(self):
        r = camera_link.choose(self.selfie, [(5, _near(self.selfie, 0.2, 2), 6)], min_sim=0.4, margin=0.1)
        self.assertEqual(r["status"], "low")

    def test_excluded_staff_is_skipped(self):
        cands = [(5, _near(self.selfie, 0.7, 2), 6), (6, _near(self.selfie, 0.55, 3), 6)]
        r = camera_link.choose(self.selfie, cands, exclude=lambda tid, emb: tid == 5, min_sim=0.4, margin=0.1)
        self.assertEqual((r["status"], r["tid"]), ("linked", 6))

    def test_nobody_is_none(self):
        self.assertEqual(camera_link.choose(self.selfie, [])["status"], "none")


class ArchiveTestCase(unittest.TestCase):
    def test_window_and_samples(self):
        a = camera_link.FaceArchive(keep=100)
        a.seen(1, 10.0)                              # yuz hali yo'q
        a.seen(1, 12.0, _unit(1), 5)
        a.seen(2, 50.0, _unit(2), 5)                 # sessiyadan keyin keldi
        a.seen(3, 11.0, _unit(3), 2)                 # namunalar kam
        self.assertEqual([c[0] for c in a.candidates(9.0, 20.0)], [1])
        a.prune(200.0)
        self.assertEqual(a.tracks, {})


class RegistryLinkApiTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        _db(self._tmp.name, "vps.db")
        registry_server.SECRET = SECRET
        sent = self.sent = []
        registry_server.bot = type("B", (), {"token": "x", "notify": lambda s, tg, text: sent.append((tg, text))})()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), registry_server.Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self._tmp.cleanup()

    def call(self, method, path, payload=None):
        req = urllib.request.Request(self.base + path, method=method,
                                     data=json.dumps(payload).encode() if payload is not None else None,
                                     headers={"Authorization": f"Bearer {SECRET}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())

    def test_session_roundtrip_and_notification(self):
        pid, _ = patients.create_or_update(55, "Ali Valiyev", "+998901112233")
        patients.set_selfie(pid, _unit(1))
        now = time.time()
        sid = patients.create_link_session(pid, now - 30, now)
        pending = self.call("GET", "/camera-link/pending")
        self.assertEqual([s["id"] for s in pending], [sid])
        self.assertIsNotNone(pending[0]["patient"]["selfie_embedding"])
        self.assertEqual(patients.link_status(pid), "pending")
        self.assertTrue(self.call("POST", "/camera-link/result", {"id": sid, "status": "linked", "score": 0.6})["ok"])
        self.assertEqual(patients.link_status(pid), "linked")
        self.assertEqual(self.sent[0][0], 55)
        self.assertEqual(self.call("GET", "/camera-link/pending"), [])
        # natija ikkinchi marta yozilmaydi
        self.assertFalse(self.call("POST", "/camera-link/result", {"id": sid, "status": "low"})["ok"])

    def test_new_session_expires_old_one_and_old_sessions_expire(self):
        pid, _ = patients.create_or_update(55, "Ali Valiyev", "+998901112233")
        patients.set_selfie(pid, _unit(1))
        now = time.time()
        old = patients.create_link_session(pid, now - 2000, now - 1000)
        self.assertEqual(self.call("GET", "/camera-link/pending"), [])        # 10 daqiqadan eski
        new = patients.create_link_session(pid, now - 10, now)
        self.assertEqual([s["id"] for s in self.call("GET", "/camera-link/pending")], [new])
        self.assertNotEqual(old, new)

    def test_requires_secret(self):
        req = urllib.request.Request(self.base + "/camera-link/pending")
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(cm.exception.code, 401)


class CounterLinkTestCase(unittest.TestCase):
    """Noutbuk: sessiya kelganda kameradagi to'g'ri odam topilib, KAMERA izi bemorga yoziladi."""

    @classmethod
    def setUpClass(cls):
        import app  # noqa: WPS433
        cls.app = app

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        _db(self._tmp.name, "laptop.db")
        PC = self.app.PeopleCounter
        self.pc = type("FakePC", (), {
            "LINK_EVERY": PC.LINK_EVERY, "add_link_session": PC.add_link_session,
            "_link_exclude": PC._link_exclude, "_process_link_sessions": PC._process_link_sessions,
        })()
        self.pc.archive = camera_link.FaceArchive()
        self.pc._link_lock = threading.Lock()
        self.pc._link_sessions = []
        self.pc._who = {}
        self.pc._frame_no = 1
        self.reports = []
        self.app.bot = None
        self.selfie = _unit(1)
        self.row = {"id": 4, "full_name": "Ilkhom Tilovov", "phone": "+998901112233", "telegram_user_id": 55,
                    "selfie_embedding": base64.b64encode(self.selfie.tobytes()).decode(), "updated": "x"}
        patients.upsert_from_registry(self.row)

    def tearDown(self):
        self._tmp.cleanup()

    def test_patient_at_reception_gets_camera_embedding(self):
        now = 1000.0
        camera_face = _near(self.selfie, 0.55, 2)       # kamera ko'rgan yuz selfiga 55% o'xshash
        self.pc.archive.seen(10, now - 20, camera_face, 8)
        self.pc.archive.seen(11, now - 20, _near(self.selfie, 0.10, 3), 8)    # yonidagi boshqa odam
        self.pc.add_link_session({"id": 1, "patient_id": 4, "started": now - 25, "finished": now,
                                  "patient": self.row})
        self.pc._process_link_sessions(now)
        self.assertEqual(self.pc._link_sessions, [])
        self.assertTrue(patients.get_patient(4)["camera_face"])
        # Endi kamera o'z izi bilan taniydi: o'sha odamning keyingi kadri 80% dan yuqori
        pid, _, score = patients.match_patient(_near(camera_face, 0.9, 7))
        self.assertEqual(pid, 4)
        self.assertGreaterEqual(score, patients.MATCH_THRESHOLD)

    def test_waits_then_gives_up_when_not_seen(self):
        now = 1000.0
        self.pc.add_link_session({"id": 2, "patient_id": 4, "started": now - 25, "finished": now,
                                  "patient": self.row})
        self.pc._process_link_sessions(now + 5)
        self.assertEqual(len(self.pc._link_sessions), 1, "Hali kutish kerak — bemor kameraga yuz ko'rsatmagan")
        self.pc._process_link_sessions(now + camera_link.LINK_WAIT + 1)
        self.assertEqual(self.pc._link_sessions, [])
        self.assertFalse(patients.get_patient(4)["camera_face"])


if __name__ == "__main__":
    unittest.main()
