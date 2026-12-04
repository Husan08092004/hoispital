"""QR orqali avtomatik yuzni ro'yxatga olish: bir martalik, qisqa muddatli token.

store.py'dagi bazani qayta ishlatadi. Xom tokenni hech qachon saqlamaymiz — faqat hashini.
Bitta jadval token ham, "sessiya" ham: bitta kamera uchun alohida sessiya jadvali keraksiz.
"""
import datetime as dt
import hashlib
import os
import secrets

import envfile
import store
from store import _db, _lock, now_ts  # noqa: F401 — bazaviy naqshni qayta ishlatamiz

envfile.load()

QR_TTL = int(os.environ.get("CHECKIN_QR_TTL", "60"))                # QR shuncha soniya amal qiladi
FACE_WINDOW = int(os.environ.get("CHECKIN_FACE_WINDOW", "30"))      # skan qilingach, yuz uchun shuncha soniya kutiladi


def init():
    with _lock, _db() as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS checkin_tokens (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " patient_id INTEGER NOT NULL, token_hash TEXT NOT NULL,"
            " status TEXT NOT NULL CHECK (status IN ('pending','scanned','completed','expired')),"
            " created TEXT NOT NULL, expires_at TEXT NOT NULL, scanned_at TEXT)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_checkin_hash ON checkin_tokens(token_hash)")


def _hash(raw_token):
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_token(patient_id, ttl_seconds=None):
    """Xom tokenni qaytaradi (faqat shu safar — QR shu bilan chiziladi). Bazaga faqat hashi yoziladi."""
    raw = secrets.token_urlsafe(24)
    ts = now_ts()
    ttl = ttl_seconds if ttl_seconds is not None else QR_TTL
    expires = (dt.datetime.now() + dt.timedelta(seconds=ttl)).strftime("%Y-%m-%d %H:%M:%S")
    with _lock, _db() as con:
        con.execute(
            "INSERT INTO checkin_tokens(patient_id, token_hash, status, created, expires_at)"
            " VALUES (?,?,'pending',?,?)", (patient_id, _hash(raw), ts, expires))
    return raw


def scan(raw_token):
    """QR kameradan o'qilgan matn. Bir martalik: 'pending' va muddati o'tmagan bo'lsa 'scanned'ga o'tkazadi
    va patient_id qaytaradi. Aks holda (yo'q/eskirgan/ishlatilgan) None qaytaradi."""
    h = _hash(raw_token)
    ts = now_ts()
    with _lock, _db() as con:
        row = con.execute(
            "SELECT id, patient_id FROM checkin_tokens WHERE token_hash=? AND status='pending' AND expires_at>?",
            (h, ts)).fetchone()
        if not row:
            return None
        con.execute("UPDATE checkin_tokens SET status='scanned', scanned_at=? WHERE id=?", (ts, row["id"]))
        return row["patient_id"]


def record_remote_scan(patient_id):
    """Token VPS'da tekshirilgan (registry rejimi): lokal 'scanned' yozuv yaratamiz, shunda
    active_scanned/complete/expire_stale o'zgarishsiz ishlaydi. Muddat — yuz kutish oynasi."""
    ts = now_ts()
    expires = (dt.datetime.now() + dt.timedelta(seconds=FACE_WINDOW)).strftime("%Y-%m-%d %H:%M:%S")
    with _lock, _db() as con:
        con.execute(
            "INSERT INTO checkin_tokens(patient_id, token_hash, status, created, expires_at, scanned_at)"
            " VALUES (?,?,'scanned',?,?,?)", (patient_id, "remote", ts, expires, ts))


def active_scanned():
    """Hozir yuz kutilayotgan ('scanned') tokenlardan eng oxirgisi, yoki None."""
    with _lock, _db() as con:
        row = con.execute(
            "SELECT id, patient_id, scanned_at FROM checkin_tokens WHERE status='scanned'"
            " ORDER BY id DESC LIMIT 1").fetchone()
        return dict(row) if row else None


def complete(token_id):
    with _lock, _db() as con:
        con.execute("UPDATE checkin_tokens SET status='completed' WHERE id=?", (token_id,))


def expire_stale():
    """Muddati o'tgan 'pending'/'scanned' tokenlarni 'expired'ga o'tkazadi. Har kadrda chaqirish xavfsiz."""
    with _lock, _db() as con:
        con.execute("UPDATE checkin_tokens SET status='expired'"
                    " WHERE status IN ('pending','scanned') AND expires_at<=?", (now_ts(),))
