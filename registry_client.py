"""Noutbuk uchun: Telegram bot VPS'da ishlaganda uning o'rnini bosadigan mijoz.

`.env` da REGISTRY_URL va REGISTRY_SECRET bo'lsa, app.py lokal TelegramBot o'rniga shuni ishlatadi.
TelegramBot bilan bir xil interfeys: status(), qr_png, notify(), start().

  - har SYNC_INTERVAL soniyada VPS'dan yangi/o'zgargan bemorlarni tortib, lokal bazaga yozadi;
  - kamera o'qigan QR tokenni VPS'da tekshiradi (scan);
  - bemorga Telegram xabarini VPS'dagi bot orqali yuboradi.
Internet uzilsa kamera va sanash ishlayveradi — faqat yangi ro'yxatdan o'tganlar kechroq keladi.
"""
import json
import os
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import quote

import checkin
import envfile
import patients

envfile.load()

URL = os.environ.get("REGISTRY_URL", "").strip().rstrip("/")
SECRET = os.environ.get("REGISTRY_SECRET", "").strip()
SYNC_INTERVAL = int(os.environ.get("REGISTRY_SYNC_INTERVAL", "10"))
LINK_POLL = 3    # kamera bilan bog'lash sessiyalari shuncha soniyada bir so'raladi
NET_ERRORS = (urllib.error.URLError, OSError, TimeoutError, ValueError)


def enabled():
    return bool(URL and SECRET)


class RemoteBot(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.ok = False
        self.username = None
        self.link = None
        self.qr_png = None
        self._since = None
        self._link_seen = set()
        self.on_link_session = None   # app.py ulaydi: counter.add_link_session

    # ---------------------------------------------------------------- HTTP
    def _req(self, method, path, payload=None, timeout=10, raw=False):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(URL + path, data=data, method=method, headers={
            "Authorization": f"Bearer {SECRET}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
        return body if raw else json.loads(body)

    # ---------------------------------------------------------------- TelegramBot interfeysi
    def status(self):
        return {"ok": self.ok, "username": self.username, "link": self.link}

    def notify(self, telegram_user_id, text):
        """Kamera ipidan chaqiriladi — uni to'xtatmaslik uchun alohida ipda yuboramiz."""
        if not telegram_user_id:
            return

        def send():
            try:
                self._req("POST", "/notify", {"telegram_user_id": telegram_user_id, "text": text})
            except NET_ERRORS as e:
                print(f"VPS orqali Telegram xabar yuborilmadi: {e}", flush=True)
        threading.Thread(target=send, daemon=True).start()

    # ---------------------------------------------------------------- registry
    def scan(self, raw_token):
        """QR tokenni VPS'da tekshiradi. To'g'ri bo'lsa bemorni lokal bazaga yozib, patient_id qaytaradi."""
        try:
            res = self._req("POST", "/checkin/scan", {"token": raw_token}, timeout=5)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                print(f"QR tekshirishda VPS xatosi: {e}", flush=True)
            return None
        except NET_ERRORS as e:
            print(f"QR tekshirib bo'lmadi (VPS bilan aloqa yo'q): {e}", flush=True)
            return None
        p = res.get("patient")
        if not p:
            return None
        patients.upsert_from_registry(p)
        checkin.record_remote_scan(p["id"])
        return p["id"]

    def delete_patient(self, pid):
        try:
            self._req("POST", "/patients/delete", {"id": pid})
        except NET_ERRORS as e:
            # ValueError — sayt foydalanuvchiga xabar sifatida ko'rsatadi (400)
            raise ValueError(f"VPS bilan aloqa yo'q, bemor o'chirilmadi: {e}") from None

    def sync(self):
        q = f"?since={quote(self._since)}" if self._since else ""
        rows = self._req("GET", "/patients" + q)
        for r in rows:
            patients.upsert_from_registry(r)
            self._since = max(self._since or "", r["updated"])
        return len(rows)

    def _refresh_bot(self):
        st = self._req("GET", "/bot/status")
        self.username, self.link = st.get("username"), st.get("link")
        if st.get("ok"):
            self.qr_png = self._req("GET", "/bot/qr.png", raw=True)
            self.ok = True

    # ---------------------------------------------------------------- kamera bilan bog'lash (camera_link.py)
    def poll_link_sessions(self):
        """Web app'da yuzini endi ro'yxatdan o'tkazgan bemorlar — kamerada qidirish uchun on_link_session'ga."""
        for s in self._req("GET", "/camera-link/pending", timeout=5):
            if s["id"] in self._link_seen:
                continue
            self._link_seen.add(s["id"])
            patients.upsert_from_registry(s["patient"])
            if self.on_link_session:
                self.on_link_session(s)

    def report_link(self, session_id, status, score):
        """Natijani VPS'ga (u bemorga Telegram xabar yuboradi). Kamera ipini to'xtatmaslik uchun alohida ipda."""
        def send():
            for _ in range(5):
                try:
                    self._req("POST", "/camera-link/result", {"id": session_id, "status": status, "score": score})
                    return
                except NET_ERRORS as e:
                    print(f"Kamera bog'lash natijasi VPS'ga yuborilmadi: {e}. Qayta urinaman.", flush=True)
                    time.sleep(5)
        threading.Thread(target=send, daemon=True).start()

    def run(self):
        print(f"Registry rejimi: bot VPS'da ({URL})", flush=True)
        reported = False
        last_sync = 0.0
        while True:
            try:
                if not self.ok:
                    self._refresh_bot()
                self.poll_link_sessions()               # tez-tez: bemor reception'da turgan paytda topish kerak
                if time.time() - last_sync >= SYNC_INTERVAL:
                    self.sync()
                    last_sync = time.time()
                if reported:
                    print("VPS bilan aloqa tiklandi.", flush=True)
                reported = False
            except NET_ERRORS as e:
                if not reported:
                    print(f"VPS bilan aloqa yo'q: {e}. Qayta urinib turaman.", flush=True)
                reported = True
            time.sleep(LINK_POLL)
