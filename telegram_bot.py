"""Telegram bot: bemorni bitta doimiy QR (deep link) orqali ro'yxatdan o'tkazadi.

Standart kutubxona (urllib) bilan ishlaydi — qo'shimcha HTTP kutubxonasi kerak emas.
Bitta statik QR hamma uchun: token/muddat yo'q, chunki /start bosilganda bot chat_id
orqali odamni taniydi (allaqachon ro'yxatdan o'tgan bo'lsa qayta so'ramaydi).
"""
import io
import json
import os
import threading
import time
import urllib.error
import urllib.request

try:
    import qrcode
except ImportError:  # qrcode faqat bot uchun kerak — u yo'q bo'lsa ham sayt ishlasin
    qrcode = None

import checkin
import envfile
import patients

envfile.load()

API = "https://api.telegram.org/bot{token}/{method}"
QR_BUTTON = "\U0001F4F1 QR kodim"
WEBAPP_URL = os.environ.get("WEBAPP_URL", "").strip()   # Mini App manzili (HTTPS), masalan https://.../app/


class TelegramBot(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        self.username = None
        self.link = None
        self.qr_png = None
        self.ok = False
        self._offset = 0

    # ---------------------------------------------------------------- Telegram API
    def _call(self, method, payload=None, timeout=35):
        url = API.format(token=self.token, method=method)
        data = json.dumps(payload or {}).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())

    def _send(self, chat_id, text, reply_markup=None):
        payload = {"chat_id": chat_id, "text": text}
        if reply_markup:
            payload["reply_markup"] = reply_markup
        self._call("sendMessage", payload)

    def _send_photo(self, chat_id, photo_bytes, caption=None, reply_markup=None):
        """sendPhoto — multipart/form-data, qo'shimcha kutubxonasiz qo'lda tuzilgan."""
        boundary = "----ClinicCheckinBoundary"
        parts = []

        def field(name, value):
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
                        .encode("utf-8"))

        field("chat_id", chat_id)
        if caption:
            field("caption", caption)
        if reply_markup:
            field("reply_markup", json.dumps(reply_markup))
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="photo"; filename="qr.png"\r\n'
                    'Content-Type: image/png\r\n\r\n'.encode("utf-8"))
        parts.append(photo_bytes)
        parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)
        url = API.format(token=self.token, method="sendPhoto")
        req = urllib.request.Request(url, data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=35) as resp:
            return json.loads(resp.read())

    def notify(self, telegram_user_id, text):
        """Kamera ipidan (boshqa thread) chaqirish uchun — oddiy bloklaydigan HTTP so'rov, xavfsiz."""
        if not telegram_user_id:
            return
        try:
            self._send(telegram_user_id, text)
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            print(f"Telegram xabar yuborilmadi: {e}", flush=True)

    # ---------------------------------------------------------------- QR (bitta, doimiy)
    def _build_qr(self):
        info = self._call("getMe")
        self.username = info["result"]["username"]
        self.link = f"https://t.me/{self.username}?start=register"
        img = qrcode.make(self.link)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        self.qr_png = buf.getvalue()
        self.ok = True

    def status(self):
        return {"ok": self.ok, "username": self.username, "link": self.link}

    # ---------------------------------------------------------------- tsikl
    def run(self):
        if not self.token:
            print("TELEGRAM_BOT_TOKEN topilmadi — .env fayliga token yozing. Bot ishlamaydi.", flush=True)
            return
        if qrcode is None:
            print("'qrcode' kutubxonasi o'rnatilmagan (pip install qrcode). Bot ishlamaydi.", flush=True)
            return
        while not self.ok:
            try:
                self._build_qr()
                self._setup_menu()
                print(f"Telegram bot ishga tushdi: https://t.me/{self.username}", flush=True)
            except (urllib.error.URLError, OSError, KeyError, TimeoutError) as e:
                print(f"Telegram botga ulanib bo'lmadi: {e}. 5 soniyadan keyin qayta urinaman.", flush=True)
                time.sleep(5)
        while True:
            try:
                updates = self._call("getUpdates", {"offset": self._offset, "timeout": 30})
                for upd in updates.get("result", []):
                    self._offset = upd["update_id"] + 1
                    try:
                        self._handle(upd)
                    except Exception as e:  # bitta xabardagi xato butun botni to'xtatmasin
                        print(f"Telegram xabarini qayta ishlashda xato: {e}", flush=True)
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                print(f"Telegram so'rovida xatolik: {e}", flush=True)
                time.sleep(3)

    # ---------------------------------------------------------------- muloqot
    def _handle(self, upd):
        if "callback_query" in upd:
            return self._on_callback(upd["callback_query"])
        msg = upd.get("message")
        if not msg:
            return
        chat_id = msg["chat"]["id"]
        if "contact" in msg:
            return self._on_contact(chat_id, msg.get("from", {}).get("id"), msg["contact"])
        text = (msg.get("text") or "").strip()
        if text.startswith("/start"):
            return self._on_start(chat_id)
        if text == QR_BUTTON:
            return self._on_qr_request(chat_id)

    def _main_keyboard(self):
        return {"keyboard": [[{"text": QR_BUTTON}]], "resize_keyboard": True}

    def _webapp_button(self, text):
        return {"inline_keyboard": [[{"text": text, "web_app": {"url": WEBAPP_URL}}]]}

    def _setup_menu(self):
        """Chat pastidagi "menyu" tugmasi ham web app'ni ochsin."""
        if WEBAPP_URL:
            self._call("setChatMenuButton", {"menu_button": {
                "type": "web_app", "text": "Ro'yxatdan o'tish", "web_app": {"url": WEBAPP_URL}}})

    def _on_start(self, chat_id):
        existing = patients.by_telegram_id(chat_id)
        if not WEBAPP_URL:
            self._send(chat_id, "Ro'yxatdan o'tish hozircha ishlamayapti. Keyinroq urinib ko'ring.")
            return
        if existing:
            has_face = existing.get("selfie_embedding") is not None or existing.get("embedding") is not None
            self._send(chat_id, f"Qaytib xush kelibsiz, {existing['full_name']}!",
                       reply_markup=self._main_keyboard())
            if not has_face:
                self._send(chat_id, "Yuzingiz hali ro'yxatga olinmagan. Kamera sizni tanishi uchun yuzni qo'shing:",
                           reply_markup=self._webapp_button("📸 Yuzni qo'shish"))
            return
        self._send(
            chat_id,
            "Assalomu alaykum!\n\nKlinikada ro'yxatdan o'tish uchun quyidagi tugmani bosing. "
            "Ism-familiya, telefon raqami va yuzingizni ro'yxatga olamiz — keyin kamera sizni avtomatik taniydi.",
            reply_markup=self._webapp_button("📝 Ro'yxatdan o'tish"))

    def _on_contact(self, chat_id, from_id, contact):
        # Faqat o'z raqami: boshqa odamning kontaktini yuborib, uning nomidan ro'yxatdan o'tib bo'lmasin.
        if not from_id or contact.get("user_id") != from_id:
            self._send(chat_id, "Iltimos, faqat o'zingizning raqamingizni yuboring.")
            return
        patients.save_contact(from_id, contact.get("phone_number", ""))
        self._send(chat_id, "✅ Raqam qabul qilindi. Ilovada ro'yxatdan o'tishni davom ettiring.",
                   reply_markup={"remove_keyboard": True})

    def _on_callback(self, cq):
        self._call("answerCallbackQuery", {"callback_query_id": cq["id"]})
        if cq.get("data") == "new_qr":
            self._on_qr_request(cq["message"]["chat"]["id"])

    def registered(self, chat_id, full_name):
        """Web app'da ro'yxatdan o'tish tugaganda (registry_server'dan) chaqiriladi."""
        try:
            self._send(chat_id, f"✅ {full_name}, ro'yxatdan o'tdingiz!\n\n"
                                "Klinikaga kelganingizda kamera sizni avtomatik taniydi.",
                       reply_markup=self._main_keyboard())
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            print(f"Telegram xabar yuborilmadi: {e}", flush=True)

    def _on_qr_request(self, chat_id):
        p = patients.by_telegram_id(chat_id)
        if not p:
            self._send(chat_id, "Avval ro'yxatdan o'ting: /start")
            return
        raw = checkin.create_token(p["id"])
        img = qrcode.make(raw)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        self._send_photo(
            chat_id, buf.getvalue(),
            caption=f"\U0001F4F1 Klinikaga kirish QR\n\nUshbu QR kodni kirishdagi kameraga tutib turing.\n\n"
                   f"⏱ Amal qilish muddati: {checkin.QR_TTL} soniya",
            reply_markup={"inline_keyboard": [[{"text": "\U0001F504 Yangi QR", "callback_data": "new_qr"}]]})
