"""VPS uchun: Telegram bot + bemorlar ro'yxati (registry) API.

Kamera va yuz tanish noutbukda qoladi. VPS faqat:
  - Telegram botni doim ishlatib turadi (noutbuk o'chiq bo'lsa ham ro'yxatdan o'tish ishlaydi);
  - bemorlar (ism, telefon, telegram id) va QR tokenlarning asosiy nusxasini saqlaydi;
  - noutbukka shu API orqali beradi. Yuz izlari VPS'ga hech qachon yuborilmaydi.

Har bir so'rov `Authorization: Bearer <REGISTRY_SECRET>` bilan bo'lishi shart.
Server faqat 127.0.0.1 da tinglaydi — tashqaridan nginx (HTTPS) orqali kiriladi.

Ishga tushirish:  python registry_server.py      (.env: TELEGRAM_BOT_TOKEN, REGISTRY_SECRET)
"""
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import envfile

envfile.load()

import checkin  # noqa: E402
import patients  # noqa: E402
import store  # noqa: E402
from telegram_bot import TelegramBot  # noqa: E402

HOST = os.environ.get("REGISTRY_HOST", "127.0.0.1")
PORT = int(os.environ.get("REGISTRY_PORT", "8090"))
SECRET = os.environ.get("REGISTRY_SECRET", "").strip()
MAX_BODY = 64 * 1024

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

    def _body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        if n > MAX_BODY:
            raise ValueError("So'rov juda katta")
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/health":
            return self._json({"ok": True})
        if not self._authorized():
            return
        if url.path == "/patients":
            since = parse_qs(url.query).get("since", [None])[0]
            return self._json(patients.changed_since(since))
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

    def do_POST(self):
        if not self._authorized():
            return
        path = urlparse(self.path).path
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
            self._json({"error": "Topilmadi"}, 404)
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            self._json({"error": str(e)}, 400)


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
