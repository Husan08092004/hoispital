"""VPS uchun: Telegram bot + bemorlar ro'yxati (registry) API.

Kamera va yuz tanish noutbukda qoladi. VPS faqat:
  - Telegram botni doim ishlatib turadi (noutbuk o'chiq bo'lsa ham ro'yxatdan o'tish ishlaydi);
  - bemorlar (ism, telefon, telegram id) va QR tokenlarning asosiy nusxasini saqlaydi;
  - Telegram web app'ni (webapp/) beradi: ro'yxatdan o'tish va selfidan yuz izi (face_enroll.py);
  - noutbukka shu API orqali beradi. Klinika kamerasidagi yuz izlari VPS'ga yuborilmaydi,
    faqat web app selfi izi VPS'dan noutbukka tushadi.

Har bir so'rov `Authorization: Bearer <REGISTRY_SECRET>` bilan bo'lishi shart.
Server faqat 127.0.0.1 da tinglaydi — tashqaridan nginx (HTTPS) orqali kiriladi.

Ishga tushirish:  python registry_server.py      (.env: TELEGRAM_BOT_TOKEN, REGISTRY_SECRET)
"""
import base64
import binascii
import hmac
import json
import os
import threading
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import envfile

envfile.load()

import checkin  # noqa: E402
import face_enroll  # noqa: E402
import patients  # noqa: E402
import webapp_auth  # noqa: E402
import store  # noqa: E402
from telegram_bot import TelegramBot  # noqa: E402

HOST = os.environ.get("REGISTRY_HOST", "127.0.0.1")
PORT = int(os.environ.get("REGISTRY_PORT", "8090"))
SECRET = os.environ.get("REGISTRY_SECRET", "").strip()
MAX_BODY = 64 * 1024
MAX_FACE_BODY = 4 * 1024 * 1024        # /webapp/face: bir nechta JPEG (base64)
WEBAPP_DIR = Path(__file__).resolve().parent / "webapp"
FACE_COOLDOWN = 5                      # bir foydalanuvchi yuz yuborishlari orasida (soniya) — 1 CPU'ni himoya
STATIC_TYPES = {".html": "text/html; charset=utf-8", ".js": "application/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}

POSE_INTERVAL = 0.15                   # /webapp/pose: bir foydalanuvchidan shundan tez-tez kelsa — o'tkazib yuboriladi
MAX_POSE_BODY = 400 * 1024

SESSION_GAP = 120                      # pose so'rovlari orasida shuncha uzilish bo'lsa — yangi yuz sessiyasi
LINK_MESSAGES = {
    "linked": "📷 Klinika kamerasi ham sizni tanidi. Endi klinikaga kirganingizda avtomatik taniladi.",
    "ambiguous": "📷 Reception'da bir nechta odam bor edi, kamera sizni aniq ajrata olmadi. "
                 "Klinikada «📱 QR kodim» tugmasini bosib, QR'ni kameraga ko'rsating — yuzingiz bog'lanadi.",
    "low": "📷 Klinika kamerasi yuzingizni aniq ko'ra olmadi. Klinikada «📱 QR kodim» tugmasini bosib, "
           "QR'ni kameraga ko'rsating va 2-3 soniya kameraga qarab turing.",
    "none": "📷 Klinika kamerasi sizni ko'rmadi. Klinikaga kelganingizda «📱 QR kodim» tugmasini bosib, "
            "QR'ni kameraga ko'rsating — yuzingiz kameraga bog'lanadi.",
}

_face_last = {}
_pose_last = {}
_session_start = {}
_face_last_lock = threading.Lock()


def _b64_image(item):
    b64 = str(item or "").split(",", 1)[-1]   # "data:image/jpeg;base64,..." ham qabul qilinadi
    try:
        data = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("Rasm buzilgan") from None
    if not data:
        raise ValueError("Rasm yuborilmadi")
    return data

bot = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self):
        got = self.headers.get("Authorization", "")
        ok = bool(SECRET) and hmac.compare_digest(got.encode("utf-8"), f"Bearer {SECRET}".encode("utf-8"))
        if not ok:
            self._json({"error": "Ruxsat yo'q"}, 401)
        return ok

    def _body(self, limit=MAX_BODY):
        n = int(self.headers.get("Content-Length", 0) or 0)
        if n > limit:
            raise ValueError("So'rov juda katta")
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/health":
            return self._json({"ok": True})
        if url.path == "/app" or url.path.startswith("/app/"):
            return self._static(url.path[len("/app"):].lstrip("/") or "index.html")
        if not self._authorized():
            return
        if url.path == "/patients":
            since = parse_qs(url.query).get("since", [None])[0]
            return self._json(patients.changed_since(since))
        if url.path == "/camera-link/pending":
            return self._json(patients.pending_link_sessions(time.time()))
        if url.path == "/bot/status":
            return self._json(bot.status())
        if url.path == "/bot/qr.png":
            if not bot.qr_png:
                return self._json({"error": "QR hali tayyor emas"}, 503)
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(bot.qr_png)))
            self.end_headers()
            self.wfile.write(bot.qr_png)
            return
        self._json({"error": "Topilmadi"}, 404)

    def _static(self, name):
        f = (WEBAPP_DIR / name).resolve()
        if WEBAPP_DIR.resolve() not in f.parents or not f.is_file() or f.suffix not in STATIC_TYPES:
            return self._json({"error": "Topilmadi"}, 404)
        data = f.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", STATIC_TYPES[f.suffix])
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Permissions-Policy", "camera=(self)")
        self.end_headers()
        self.wfile.write(data)

    # ---------------------------------------------------------------- web app (Telegram imzosi bilan)
    def _webapp(self, path):
        limit = {"/webapp/face": MAX_FACE_BODY, "/webapp/pose": MAX_POSE_BODY}.get(path, MAX_BODY)
        body = self._body(limit)
        user = webapp_auth.verify(str(body.get("initData", "")), bot.token if bot else "")
        tg_id = user["id"]
        if path == "/webapp/me":
            return self._json(_profile(tg_id, user))
        if path == "/webapp/register":
            if body.get("consent") is not True:
                raise ValueError("Ro'yxatdan o'tish uchun rozilik kerak")
            name = " ".join(str(body.get("full_name", "")).split())
            if not 3 <= len(name) <= 80 or not any(c.isalpha() for c in name):
                raise ValueError("Ism va familiyani to'liq kiriting")
            phone = patients.contact_of(tg_id)
            if not phone:
                raise ValueError("Avval telefon raqamingizni ulashing")
            _, name = patients.create_or_update(tg_id, name, phone)
            return self._json(_profile(tg_id, user))
        if path == "/webapp/pose":
            if not patients.by_telegram_id(tg_id):
                raise ValueError("Avval ro'yxatdan o'ting")
            with _face_last_lock:   # har ~0.3 s keladi; tezroq yuborilsa — 1 CPU'ni himoya
                if time.time() - _pose_last.get(tg_id, 0) < POSE_INTERVAL:
                    return self._json({"busy": True})
                now = time.time()
                if now - _pose_last.get(tg_id, 0) > SESSION_GAP:
                    _session_start[tg_id] = now   # yuz qadamining boshlanishi — kamera shu paytdan qidiradi
                _pose_last[tg_id] = now
            return self._json(face_enroll.pose_of(_b64_image(body.get("image"))))
        if path == "/webapp/face":
            p = patients.by_telegram_id(tg_id)
            if not p:
                raise ValueError("Avval ro'yxatdan o'ting")
            with _face_last_lock:
                if time.time() - _face_last.get(tg_id, 0) < FACE_COOLDOWN:
                    raise ValueError("Biroz kuting va qayta urinib ko'ring")
                _face_last[tg_id] = time.time()
            poses = body.get("poses")
            if not isinstance(poses, dict):
                raise ValueError("Yuz bosh burilishlari bilan olinishi kerak")
            front = [_b64_image(x) for x in (body.get("front") or [])]
            emb, used = face_enroll.embedding_guided(front, {str(d): _b64_image(x) for d, x in poses.items()})
            patients.set_selfie(p["id"], emb)
            now = time.time()
            # Shu vaqt oralig'ida klinika kamerasi bemorni topib, kamera izini bog'laydi (noutbuk, camera_link.py)
            patients.create_link_session(p["id"], _session_start.pop(tg_id, now - 60), now)
            if bot and hasattr(bot, "registered"):
                bot.registered(tg_id, p["full_name"])
            return self._json({**_profile(tg_id, user), "frames": used})
        self._json({"error": "Topilmadi"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        if path.startswith("/webapp/"):
            try:
                return self._webapp(path)
            except webapp_auth.AuthError as e:
                return self._json({"error": str(e)}, 401)
            except (ValueError, TypeError, json.JSONDecodeError) as e:
                return self._json({"error": str(e)}, 400)
        if not self._authorized():
            return
        try:
            body = self._body()
            if path == "/checkin/scan":
                pid = checkin.scan(str(body.get("token", "")))
                if not pid:
                    return self._json({"error": "Token yaroqsiz"}, 404)
                rows = [p for p in patients.changed_since() if p["id"] == pid]
                return self._json({"patient": rows[0] if rows else None})
            if path == "/notify":
                bot.notify(int(body.get("telegram_user_id") or 0), str(body.get("text", ""))[:1000])
                return self._json({"sent": True})
            if path == "/patients/delete":
                return self._json({"deleted": patients.delete_patient(int(body.get("id", 0)))})
            if path == "/camera-link/result":
                status = str(body.get("status", ""))
                score = body.get("score")
                tg = patients.set_link_result(int(body.get("id", 0)), status,
                                              float(score) if score is not None else None)
                if tg and bot:
                    bot.notify(tg, LINK_MESSAGES[status])
                return self._json({"ok": tg is not None})
            self._json({"error": "Topilmadi"}, 404)
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            self._json({"error": str(e)}, 400)


def _profile(tg_id, user):
    p = patients.by_telegram_id(tg_id)
    phone = p["phone"] if p else patients.contact_of(tg_id)
    return {
        "registered": bool(p),
        "full_name": p["full_name"] if p else " ".join(
            x for x in (user.get("first_name"), user.get("last_name")) if x),
        "phone": patients._mask_phone(phone) if phone else None,
        "has_face": bool(p and (p.get("selfie_embedding") or p.get("embedding"))),
        # klinika kamerasi bilan bog'lanish: pending | linked | ambiguous | low | none | expired | None
        "camera_link": patients.link_status(p["id"]) if p else None,
    }


def main():
    global bot
    if not SECRET or len(SECRET) < 24:
        raise SystemExit("REGISTRY_SECRET .env faylida yo'q yoki juda qisqa (kamida 24 belgi).")
    store.init()
    patients.init()
    checkin.init()
    bot = TelegramBot()
    bot.start()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    print(f"Registry API ishga tushdi: http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
