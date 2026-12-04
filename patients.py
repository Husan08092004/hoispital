"""Bemor shaxsini aniqlash: ro'yxatdan o'tgan bemorlar, yuz izi bo'yicha tanish, tashriflar tarixi.

store.py'dagi bazani (DB_PATH, _lock, _db) qayta ishlatadi — alohida ulanish yo'q.
Oddiy tashrifchidan farqi: kun bo'yicha tozalanmaydi, Telegram orqali ism/telefon bilan bog'langan.
"""
import os
import threading

import numpy as np

import envfile
import store
from store import _db, _lock, _vec, now_ts, today  # noqa: F401 — bazaviy naqshni qayta ishlatamiz

envfile.load()
# Chegaralar konfiguratsiyadan (.env) olinadi, hardcode qilinmagan.
MATCH_THRESHOLD = float(os.environ.get("PATIENT_MATCH_THRESHOLD", "0.38"))
HIGH_CONFIDENCE = float(os.environ.get("PATIENT_HIGH_CONFIDENCE", "0.55"))

_visit_lock = threading.Lock()   # faqat ushbu modul ichidagi tashrif holatini himoya qiladi


def init():
    with _lock, _db() as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS patients (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " full_name TEXT NOT NULL, phone TEXT NOT NULL UNIQUE, telegram_user_id INTEGER UNIQUE,"
            " embedding BLOB, created TEXT NOT NULL, updated TEXT NOT NULL)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_patients_phone ON patients(phone)")
        con.execute(
            "CREATE TABLE IF NOT EXISTS patient_visits (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " patient_id INTEGER NOT NULL, entry_ts TEXT NOT NULL, exit_ts TEXT,"
            " status TEXT NOT NULL CHECK (status IN ('open','closed')))")
        con.execute("CREATE INDEX IF NOT EXISTS idx_visits_patient ON patient_visits(patient_id)")


def patient_code(pid):
    """Faqat ko'rinish uchun: bazadagi haqiqiy butun id o'zgarmaydi, faqat shu formatda ko'rsatiladi."""
    return f"P-{pid:06d}"


class MatchConfirmer:
    """Bir xil moslik (masalan bir xil patient_id) ketma-ket necha marta chiqishini kuzatadi.
    Bitta kadrdagi tasodifiy moslik odamni xato bemorga bog'lab qo'ymasligi uchun — kamera/baza
    bilan bog'liq emas, shuning uchun alohida sinaladi."""

    def __init__(self, confirm=2):
        self.confirm = confirm
        self._streak = {}

    def check(self, key, candidate):
        """candidate — shu safar topilgan nomzod (masalan patient_id) yoki None.
        Faqat ketma-ket `confirm` marta bir xil chiqsa, shu qiymatni qaytaradi; aks holda None."""
        if candidate is None:
            self._streak.pop(key, None)
            return None
        prev, count = self._streak.get(key, (None, 0))
        count = count + 1 if prev == candidate else 1
        self._streak[key] = (candidate, count)
        return candidate if count >= self.confirm else None

    def forget(self, key):
        self._streak.pop(key, None)


def _mask_phone(phone):
    """+998901234567 -> +998 90 *** ** 67 ko'rinishidagi maxfiylashtirilgan raqam."""
    digits = "".join(c for c in phone if c.isdigit())
    if len(digits) < 4:
        return "***"
    return f"+{digits[:3]} {digits[3:5]} *** ** {digits[-2:]}"


def confidence_tier(score):
    """(foiz, daraja) qaytaradi: daraja — 'high' | 'medium' | 'unknown'."""
    percent = max(0, min(100, round(score * 100)))
    if score >= HIGH_CONFIDENCE:
        return percent, "high"
    if score >= MATCH_THRESHOLD:
        return percent, "medium"
    return percent, "unknown"


# ------------------------------ ro'yxatdan o'tish --------------------------- #
def by_telegram_id(tg_id):
    with _lock, _db() as con:
        r = con.execute("SELECT * FROM patients WHERE telegram_user_id=?", (tg_id,)).fetchone()
        return dict(r) if r else None


def telegram_id_of(pid):
    """Faqat ichki foydalanish uchun (masalan, kamera thread'idan botga xabar yuborish) — API orqali ochilmaydi."""
    with _lock, _db() as con:
        r = con.execute("SELECT telegram_user_id FROM patients WHERE id=?", (pid,)).fetchone()
        return r["telegram_user_id"] if r else None


def by_phone(phone):
    with _lock, _db() as con:
        r = con.execute("SELECT * FROM patients WHERE phone=?", (phone,)).fetchone()
        return dict(r) if r else None


def create_or_update(tg_id, full_name, phone):
    """Telefon raqami bo'yicha bemorni topadi (qayta ro'yxatdan o'tish) yoki yangisini yaratadi.
    (patient_id, ism) qaytaradi."""
    full_name = full_name.strip()
    phone = phone.strip()
    if not full_name:
        raise ValueError("Ism kiritilmadi")
    if not phone:
        raise ValueError("Telefon raqami kiritilmadi")
    ts = now_ts()
    with _lock, _db() as con:
        row = con.execute("SELECT id FROM patients WHERE phone=?", (phone,)).fetchone()
        if row:
            con.execute("UPDATE patients SET full_name=?, telegram_user_id=?, updated=? WHERE id=?",
                        (full_name, tg_id, ts, row["id"]))
            return row["id"], full_name
        cur = con.execute(
            "INSERT INTO patients(full_name, phone, telegram_user_id, embedding, created, updated)"
            " VALUES (?,?,?,NULL,?,?)", (full_name, phone, tg_id, ts, ts))
        return cur.lastrowid, full_name


def changed_since(since=None):
    """Registry serveri uchun: `since` dan keyin o'zgargan bemorlar (yuz izisiz — u faqat noutbukda)."""
    sql = "SELECT id, full_name, phone, telegram_user_id, updated FROM patients"
    args = ()
    if since:
        sql += " WHERE updated >= ?"
        args = (since,)
    with _lock, _db() as con:
        return [dict(r) for r in con.execute(sql + " ORDER BY updated, id", args)]


def upsert_from_registry(row):
    """Noutbuk tomoni: VPS'dagi bemorni lokal bazaga yozadi. id VPS bilan bir xil saqlanadi,
    lokal yuz izi (embedding) tegilmaydi."""
    with _lock, _db() as con:
        # Bir xil telefon boshqa id bilan qolib ketgan bo'lsa (masalan lokal bot davridan) — VPS id'siga o'tkazamiz.
        old = con.execute("SELECT id FROM patients WHERE phone=? AND id<>?", (row["phone"], row["id"])).fetchone()
        if old and not con.execute("SELECT 1 FROM patients WHERE id=?", (row["id"],)).fetchone():
            con.execute("UPDATE patients SET id=? WHERE id=?", (row["id"], old["id"]))
            con.execute("UPDATE patient_visits SET patient_id=? WHERE patient_id=?", (row["id"], old["id"]))
            con.execute("UPDATE events SET patient_id=? WHERE patient_id=?", (row["id"], old["id"]))
        elif old:
            con.execute("DELETE FROM patients WHERE id=?", (old["id"],))
        con.execute(
            "UPDATE patients SET telegram_user_id=NULL WHERE telegram_user_id=? AND id<>?",
            (row["telegram_user_id"], row["id"]))
        ts = now_ts()
        con.execute(
            "INSERT INTO patients(id, full_name, phone, telegram_user_id, embedding, created, updated)"
            " VALUES (?,?,?,?,NULL,?,?) ON CONFLICT(id) DO UPDATE SET full_name=excluded.full_name,"
            " phone=excluded.phone, telegram_user_id=excluded.telegram_user_id",
            (row["id"], row["full_name"], row["phone"], row["telegram_user_id"], ts, ts))


def enroll_face(patient_id, emb):
    """Yuz izini (qayta) yozadi — xodim ro'yxatga olish tugmasi orqali, bir martalik, o'rtachalanmaydi."""
    with _lock, _db() as con:
        cur = con.execute("UPDATE patients SET embedding=?, updated=? WHERE id=?",
                          (emb.astype(np.float32).tobytes(), now_ts(), patient_id))
        if cur.rowcount == 0:
            raise ValueError("Bemor topilmadi")


def delete_patient(pid):
    with _lock, _db() as con:
        con.execute("DELETE FROM patient_visits WHERE patient_id=?", (pid,))
        return con.execute("DELETE FROM patients WHERE id=?", (pid,)).rowcount


# ------------------------------ yuzni tanish -------------------------------- #
def match_patient(emb):
    """(patient_id, full_name, score) yoki (None, None, 0.0). Kunlar bo'yicha cheklanmagan — doimiy shaxs."""
    with _lock, _db() as con:
        rows = con.execute("SELECT id, full_name, embedding FROM patients WHERE embedding IS NOT NULL").fetchall()
    best, score = None, MATCH_THRESHOLD
    for r in rows:
        s = float(np.dot(emb, _vec(r["embedding"])))
        if s > score:
            best, score = r, s
    return (best["id"], best["full_name"], score) if best else (None, None, 0.0)


# ------------------------------ tashriflar ----------------------------------- #
def open_visit(patient_id, ts=None):
    with _visit_lock, _lock, _db() as con:
        existing = con.execute(
            "SELECT id FROM patient_visits WHERE patient_id=? AND status='open'", (patient_id,)).fetchone()
        if existing:
            return existing["id"]
        cur = con.execute("INSERT INTO patient_visits(patient_id, entry_ts, status) VALUES (?,?,'open')",
                          (patient_id, ts or now_ts()))
        return cur.lastrowid


def close_visit(patient_id, ts=None):
    with _visit_lock, _lock, _db() as con:
        row = con.execute(
            "SELECT id FROM patient_visits WHERE patient_id=? AND status='open' ORDER BY id DESC LIMIT 1",
            (patient_id,)).fetchone()
        if row:
            con.execute("UPDATE patient_visits SET exit_ts=?, status='closed' WHERE id=?", (ts or now_ts(), row["id"]))


def cancel_last_event(patient_id, direction):
    """Chiziqdan o'tib darhol qaytgan hodisa bekor qilinganda tashrif holatini qaytaradi."""
    with _visit_lock, _lock, _db() as con:
        if direction == "in":
            row = con.execute(
                "SELECT id FROM patient_visits WHERE patient_id=? AND status='open' ORDER BY id DESC LIMIT 1",
                (patient_id,)).fetchone()
            if row:
                con.execute("DELETE FROM patient_visits WHERE id=?", (row["id"],))
        else:
            row = con.execute(
                "SELECT id FROM patient_visits WHERE patient_id=? AND status='closed' ORDER BY id DESC LIMIT 1",
                (patient_id,)).fetchone()
            if row:
                con.execute("UPDATE patient_visits SET exit_ts=NULL, status='open' WHERE id=?", (row["id"],))


# ------------------------------ ro'yxat / profil ----------------------------- #
def list_patients(q=None, since=None):
    """Telefon har doim maxfiylashtirilgan ko'rinishda qaytadi (RBAC hali yo'q)."""
    sql = "SELECT id, full_name, phone, embedding, created, updated FROM patients"
    args = []
    clauses = []
    if q:
        clauses.append("full_name LIKE ?")
        args.append(f"%{q}%")
    if since:
        clauses.append("created >= ?")
        args.append(since)
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY created DESC"
    with _lock, _db() as con:
        rows = con.execute(sql, args).fetchall()
    return [{"id": r["id"], "code": patient_code(r["id"]), "full_name": r["full_name"],
            "phone": _mask_phone(r["phone"]), "enrolled": r["embedding"] is not None,
            "created": r["created"], "updated": r["updated"]}
            for r in rows]


def get_patient(pid):
    with _lock, _db() as con:
        r = con.execute("SELECT id, full_name, phone, embedding, created, updated FROM patients WHERE id=?",
                        (pid,)).fetchone()
        if not r:
            return None
        visits = [dict(v) for v in con.execute(
            "SELECT entry_ts, exit_ts, status FROM patient_visits WHERE patient_id=? ORDER BY id DESC LIMIT 50",
            (pid,))]
    return {"id": r["id"], "code": patient_code(r["id"]), "full_name": r["full_name"],
            "phone": _mask_phone(r["phone"]), "enrolled": r["embedding"] is not None,
            "created": r["created"], "updated": r["updated"], "visits": visits}
