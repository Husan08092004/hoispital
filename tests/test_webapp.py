"""Telegram Mini App: imzo, ro'yxatdan o'tish, yuz va selfi izini sinxronlash testlari."""
import base64
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import checkin  # noqa: E402
import face_enroll  # noqa: E402
import patients  # noqa: E402
import registry_server  # noqa: E402
import store  # noqa: E402
import webapp_auth  # noqa: E402

TOKEN = "123456:TEST-token"


def _unit(seed):
    v = np.random.default_rng(seed).normal(size=128).astype(np.float32)
    return v / np.linalg.norm(v)


def _init_data(uid=55, auth_date=None, token=TOKEN):
    return webapp_auth.sign({"auth_date": str(auth_date or int(time.time())),
                             "user": json.dumps({"id": uid, "first_name": "Ali", "last_name": "Valiyev"})}, token)


class AuthTestCase(unittest.TestCase):
    def test_valid_signature(self):
        self.assertEqual(webapp_auth.verify(_init_data(), TOKEN)["id"], 55)

    def test_wrong_token_rejected(self):
        with self.assertRaises(webapp_auth.AuthError):
            webapp_auth.verify(_init_data(token="999:other"), TOKEN)

    def test_tampered_user_rejected(self):
        data = _init_data().replace("55", "56")
        with self.assertRaises(webapp_auth.AuthError):
            webapp_auth.verify(data, TOKEN)

    def test_old_data_rejected(self):
        with self.assertRaises(webapp_auth.AuthError):
            webapp_auth.verify(_init_data(auth_date=int(time.time()) - 3 * 86400), TOKEN)

    def test_empty_rejected(self):
        with self.assertRaises(webapp_auth.AuthError):
            webapp_auth.verify("", TOKEN)


class FakeBot:
    token = TOKEN
    qr_png = b""

    def __init__(self):
        self.registered_calls = []

    def status(self):
        return {"ok": True}

    def notify(self, *a):
        pass

    def registered(self, tg_id, name):
        self.registered_calls.append((tg_id, name))


class WebAppApiTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        store.DB_PATH = Path(self._tmp.name) / "vps.db"
        store.init()
        patients.init()
        checkin.init()
        registry_server.bot = FakeBot()
        registry_server._face_last.clear()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), registry_server.Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self._tmp.cleanup()

    def post(self, path, payload):
        req = urllib.request.Request(self.base + path, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_page_is_served(self):
        with urllib.request.urlopen(self.base + "/app/", timeout=5) as r:
            self.assertIn(b"telegram-web-app.js", r.read())

    def test_path_traversal_blocked(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(self.base + "/app/../registry_server.py", timeout=5)
        self.assertEqual(cm.exception.code, 404)

    def test_unsigned_request_rejected(self):
        code, _ = self.post("/webapp/me", {"initData": "user=%7B%22id%22%3A55%7D&hash=bad"})
        self.assertEqual(code, 401)

    def test_register_requires_verified_phone_and_consent(self):
        code, body = self.post("/webapp/register", {"initData": _init_data(), "full_name": "Ali Valiyev",
                                                    "consent": True})
        self.assertEqual(code, 400)
        self.assertIn("telefon", body["error"])
        patients.save_contact(55, "+998901112233")
        code, _ = self.post("/webapp/register", {"initData": _init_data(), "full_name": "Ali Valiyev"})
        self.assertEqual(code, 400, "Rozilik bo'lmasa ro'yxatdan o'tkazilmasligi kerak")
        code, body = self.post("/webapp/register", {"initData": _init_data(), "full_name": " Ali   Valiyev ",
                                                    "consent": True})
        self.assertEqual(code, 200)
        self.assertTrue(body["registered"])
        self.assertEqual(body["full_name"], "Ali Valiyev")
        self.assertEqual(body["phone"], "+998 90 *** ** 33")
        self.assertFalse(body["has_face"])

    def _register(self):
        patients.save_contact(55, "+998901112233")
        self.post("/webapp/register", {"initData": _init_data(), "full_name": "Ali Valiyev", "consent": True})

    def _guided(self):
        img = "data:image/jpeg;base64," + base64.b64encode(b"jpeg").decode()
        return {"initData": _init_data(), "front": [img] * 3,
                "poses": {d: img for d in ("right", "left", "up", "down")}}

    def test_face_enrollment_stores_selfie(self):
        self._register()
        emb = _unit(1)
        with mock.patch.object(face_enroll, "embedding_guided", return_value=(emb, 7)) as m:
            code, body = self.post("/webapp/face", self._guided())
        self.assertEqual(code, 200, body)
        front, poses = m.call_args[0]
        self.assertEqual(front, [b"jpeg"] * 3)
        self.assertEqual(set(poses), {"right", "left", "up", "down"})
        self.assertTrue(body["has_face"])
        self.assertEqual(registry_server.bot.registered_calls, [(55, "Ali Valiyev")])
        # Darhol qayta yuborish cheklanadi (1 CPU'ni himoya)
        with mock.patch.object(face_enroll, "embedding_guided", return_value=(emb, 7)):
            code, _ = self.post("/webapp/face", self._guided())
        self.assertEqual(code, 400)

    def test_single_photo_without_head_turns_rejected(self):
        """Eski "bitta selfi" usuli endi qabul qilinmaydi — burilishlarsiz jonlilik tekshirilmaydi."""
        self._register()
        code, body = self.post("/webapp/face", {"initData": _init_data(), "images": ["aGk="]})
        self.assertEqual(code, 400)
        self.assertIn("burilish", body["error"])

    def test_face_error_is_shown_to_user(self):
        self._register()
        with mock.patch.object(face_enroll, "embedding_guided",
                               side_effect=face_enroll.FaceError("Yuz topilmadi")):
            code, body = self.post("/webapp/face", self._guided())
        self.assertEqual((code, body["error"]), (400, "Yuz topilmadi"))

    def test_pose_requires_registration_and_returns_pose(self):
        code, _ = self.post("/webapp/pose", {"initData": _init_data(), "image": "aGk="})
        self.assertEqual(code, 400)
        self._register()
        with mock.patch.object(face_enroll, "pose_of", return_value={"faces": 1, "yaw": 0.01}):
            code, body = self.post("/webapp/pose", {"initData": _init_data(), "image": "aGk="})
        self.assertEqual((code, body["yaw"]), (200, 0.01))
        # juda tez kelgan keyingi so'rov o'tkazib yuboriladi
        with mock.patch.object(face_enroll, "pose_of", return_value={"faces": 1}):
            code, body = self.post("/webapp/pose", {"initData": _init_data(), "image": "aGk="})
        self.assertTrue(body.get("busy"))


class PoseMathTestCase(unittest.TestCase):
    """YuNet 5 nuqtasidan bosh holati: [x,y,w,h, o'ng ko'z, chap ko'z, burun, og'iz o'ng, og'iz chap, score]."""

    @staticmethod
    def face(nose_dx=0.0, nose_y=60.0):
        return np.array([0, 0, 100, 120, 30, 40, 70, 40, 50 + nose_dx, nose_y, 35, 80, 65, 80, 0.9], np.float32)

    def test_frontal_is_centered(self):
        yaw, pitch = face_enroll._pose(self.face())
        self.assertAlmostEqual(yaw, 0.0, places=3)
        self.assertAlmostEqual(pitch, 0.5, places=3)

    def test_turn_right_means_nose_moves_left_in_raw_image(self):
        yaw, pitch = face_enroll._pose(self.face(nose_dx=-12))
        self.assertTrue(face_enroll.direction_ok("right", yaw, pitch, 0.0, 0.5))
        self.assertFalse(face_enroll.direction_ok("left", yaw, pitch, 0.0, 0.5))

    def test_turn_left(self):
        yaw, pitch = face_enroll._pose(self.face(nose_dx=12))
        self.assertTrue(face_enroll.direction_ok("left", yaw, pitch, 0.0, 0.5))

    def test_up_and_down(self):
        up = face_enroll._pose(self.face(nose_y=54))
        down = face_enroll._pose(self.face(nose_y=66))
        self.assertTrue(face_enroll.direction_ok("up", *up, 0.0, 0.5))
        self.assertTrue(face_enroll.direction_ok("down", *down, 0.0, 0.5))
        self.assertFalse(face_enroll.direction_ok("up", *down, 0.0, 0.5))

    def test_small_movement_not_counted(self):
        yaw, pitch = face_enroll._pose(self.face(nose_dx=-5, nose_y=58))
        for d in ("right", "left", "up", "down"):
            self.assertFalse(face_enroll.direction_ok(d, yaw, pitch, 0.0, 0.5), d)

    def test_guided_requires_all_directions(self):
        with self.assertRaises(face_enroll.FaceError):
            face_enroll.embedding_guided([b"a", b"b", b"c"], {"right": b"x", "left": b"y"})


class SelfieSyncTestCase(unittest.TestCase):
    """VPS'dagi selfi izi noutbukka sinxron bo'ladi va kamera shu bilan taniydi."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

    def tearDown(self):
        self._tmp.cleanup()

    def _db(self, name):
        store.DB_PATH = Path(self._tmp.name) / name
        store.init()
        patients.init()
        checkin.init()

    def test_selfie_roundtrip_and_match(self):
        selfie = _unit(7)
        self._db("vps.db")
        pid, _ = patients.create_or_update(55, "Ali Valiyev", "+998901112233")
        patients.set_selfie(pid, selfie)
        rows = json.loads(json.dumps(patients.changed_since()))   # HTTP orqali o'tgandek

        self._db("laptop.db")
        for r in rows:
            patients.upsert_from_registry(r)
        noisy = selfie + 0.03 * _unit(8)
        noisy /= np.linalg.norm(noisy)
        got_id, name, score = patients.match_patient(noisy)
        self.assertEqual((got_id, name), (pid, "Ali Valiyev"))
        self.assertGreater(score, 0.9)
        self.assertEqual(patients.match_patient(_unit(99))[0], None, "Begona yuz tanilmasligi kerak")
        self.assertTrue(patients.get_patient(pid)["selfie_face"])

    def test_camera_embedding_survives_sync(self):
        self._db("laptop.db")
        row = {"id": 3, "full_name": "Ali", "phone": "+998901112233", "telegram_user_id": 55,
               "selfie_embedding": None, "updated": "x"}
        patients.upsert_from_registry(row)
        patients.enroll_face(3, _unit(5))
        patients.upsert_from_registry({**row, "selfie_embedding": base64.b64encode(_unit(6).tobytes()).decode()})
        p = patients.get_patient(3)
        self.assertTrue(p["camera_face"] and p["selfie_face"])
        self.assertEqual(patients.match_patient(_unit(5))[0], 3)
        self.assertEqual(patients.match_patient(_unit(6))[0], 3)


@unittest.skipUnless((face_enroll.MODELS / "face_recognition_sface_2021dec.onnx").exists(), "modellar yo'q")
class FaceEnrollModelTestCase(unittest.TestCase):
    def test_blank_image_has_no_face(self):
        import cv2
        ok, buf = cv2.imencode(".jpg", np.full((480, 360, 3), 128, np.uint8))
        with self.assertRaises(face_enroll.FaceError) as cm:
            face_enroll.embedding_from_images([buf.tobytes()] * 3)
        self.assertIn("Yuz topilmadi", str(cm.exception))

    def test_garbage_rejected(self):
        with self.assertRaises(face_enroll.FaceError):
            face_enroll.embedding_from_images([b"not an image"])

    def test_too_many_images_rejected(self):
        with self.assertRaises(face_enroll.FaceError):
            face_enroll.embedding_from_images([b"x"] * 10)


if __name__ == "__main__":
    unittest.main()
