"""Baza: hodisalar, xodimlar va kunlik tashrifchilar (yuz izlari)."""
import contextlib
import datetime as dt
import sqlite3
import threading
from pathlib import Path

import numpy as np

DB_PATH = Path(__file__).resolve().parent / "data" / "visits.db"
MATCH = 0.38  # SFace kosinus o'xshashligi: shundan yuqori bo'lsa bir odam

_lock = threading.Lock()


@contextlib.contextmanager
def _db():
    """`with _db() as con:` — blok oxirida commit (xato bo'lsa rollback) va ulanish ALBATTA yopiladi.
    sqlite3.Connection'ning o'z `with` bloki faqat commit qiladi, ulanishni yopmaydi: VPS'da har so'rov
    ochiq qoldirgan ulanishlar 1024 limitga yetib, server "Too many open files" bilan to'xtab qolgan edi."""
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        with con:
            yield con
    finally:
        con.close()


def now_ts():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def today():
    return dt.date.today().isoformat()


def init():
    DB_PATH.parent.mkdir(exist_ok=True)
    with _lock, _db() as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " ts TEXT NOT NULL, direction TEXT NOT NULL CHECK (direction IN ('in','out')),"
            " track_id INTEGER)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts)")
        cols = {r[1] for r in con.execute("PRAGMA table_info(events)")}
        for col, typ in (("gender", "TEXT"), ("visitor_id", "INTEGER"), ("staff_id", "INTEGER"),
                         ("patient_id", "INTEGER")):
            if col not in cols:
                con.execute(f"ALTER TABLE events ADD COLUMN {col} {typ}")
        con.execute(
            "CREATE TABLE IF NOT EXISTS staff (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " name TEXT NOT NULL, embedding BLOB NOT NULL, created TEXT NOT NULL)")
        con.execute(
            "CREATE TABLE IF NOT EXISTS visitors (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " day TEXT NOT NULL, embedding BLOB, gender TEXT, first_seen TEXT,"
            " last_seen TEXT, visits INTEGER NOT NULL DEFAULT 0)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_visitors_day ON visitors(day)")
        con.execute(
            "CREATE TABLE IF NOT EXISTS occupancy_adjustments (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " event_id INTEGER NOT NULL, reason TEXT, created TEXT NOT NULL)")
    purge_old_faces()


def purge_old_faces():
    """Bemorlarning yuz izlari faqat bugun uchun kerak: eskilarini o'chiramiz."""
    with _lock, _db() as con:
        con.execute("UPDATE visitors SET embedding=NULL WHERE day<? AND embedding IS NOT NULL", (today(),))


def _vec(blob):
    return np.frombuffer(blob, dtype=np.float32)


# ------------------------------ xodimlar ---------------------------------- #
def staff_list():
    with _lock, _db() as con:
        return [dict(r) for r in con.execute("SELECT id, name, created FROM staff ORDER BY name")]


def staff_add(name, emb):
    with _lock, _db() as con:
        cur = con.execute("INSERT INTO staff(name, embedding, created) VALUES (?,?,?)",
                          (name, emb.astype(np.float32).tobytes(), now_ts()))
        return cur.lastrowid


def staff_delete(sid):
    with _lock, _db() as con:
        return con.execute("DELETE FROM staff WHERE id=?", (sid,)).rowcount


def match_staff(emb):
    """(staff_id, ism) yoki (None, None)."""
    with _lock, _db() as con:
        rows = con.execute("SELECT id, name, embedding FROM staff").fetchall()
    best, score = None, MATCH
    for r in rows:
        s = float(np.dot(emb, _vec(r["embedding"])))
        if s > score:
            best, score = r, s
    return (best["id"], best["name"]) if best else (None, None)


# ------------------------------ tashrifchilar ------------------------------ #
def match_visitor(emb, gender, create):
    """Bugungi tashrifchilardan o'xshashini topadi. create=True bo'lsa topilmasa yangisini ochadi
    va tashriflar sonini oshiradi. (visitor_id, visits) yoki (None, 0)."""
    day, ts = today(), now_ts()
    with _lock, _db() as con:
        rows = con.execute("SELECT id, embedding, visits FROM visitors WHERE day=? AND embedding IS NOT NULL",
                           (day,)).fetchall()
        best, score = None, MATCH
        for r in rows:
            s = float(np.dot(emb, _vec(r["embedding"])))
            if s > score:
                best, score = r, s
        if best is None:
            if not create:
                return None, 0
            cur = con.execute(
                "INSERT INTO visitors(day, embedding, gender, first_seen, last_seen, visits) VALUES (?,?,?,?,?,1)",
                (day, emb.astype(np.float32).tobytes(), gender, ts, ts))
            return cur.lastrowid, 1
        if create:
            # yuz izini yangilaymiz: eski va yangi o'rtachasi
            merged = _vec(best["embedding"]) + emb
            merged = (merged / np.linalg.norm(merged)).astype(np.float32)
            con.execute("UPDATE visitors SET embedding=?, last_seen=?, visits=visits+1,"
                        " gender=COALESCE(gender, ?) WHERE id=?",
                        (merged.tobytes(), ts, gender, best["id"]))
            return best["id"], best["visits"] + 1
        return best["id"], best["visits"]


# ------------------------------ hodisalar --------------------------------- #
def record_event(direction, track_id, gender=None, visitor_id=None, staff_id=None, patient_id=None, ts=None):
    """ts — hodisaning asl vaqti (eshik o'rganilgach orqaga qarab qo'shilganda). Berilmasa — hozir."""
    with _lock, _db() as con:
        cur = con.execute(
            "INSERT INTO events(ts, direction, track_id, gender, visitor_id, staff_id, patient_id)"
            " VALUES (?,?,?,?,?,?,?)",
            (ts or now_ts(), direction, track_id, gender, visitor_id, staff_id, patient_id))
        return cur.lastrowid


def delete_event(eid):
    """Odam chiziqdan o'tib darhol qaytsa, hodisa bekor qilinadi. Tashriflar soni ham qaytariladi.
    Topilgan hodisani qaytaradi ({"direction", "visitor_id", "patient_id"}) yoki None."""
    with _lock, _db() as con:
        row = con.execute("SELECT direction, visitor_id, patient_id FROM events WHERE id=?", (eid,)).fetchone()
        if row is None:
            return None
        con.execute("DELETE FROM events WHERE id=?", (eid,))
        if row["direction"] == "in" and row["visitor_id"]:
            con.execute("UPDATE visitors SET visits=MAX(visits-1, 0) WHERE id=?", (row["visitor_id"],))
        return dict(row)


def update_event(eid, gender=None, visitor_id=None, staff_id=None, patient_id=None):
    with _lock, _db() as con:
        con.execute("UPDATE events SET gender=COALESCE(gender, ?), visitor_id=COALESCE(visitor_id, ?),"
                    " staff_id=COALESCE(staff_id, ?), patient_id=COALESCE(patient_id, ?) WHERE id=?",
                    (gender, visitor_id, staff_id, patient_id, eid))


def day_stats(day):
    with _lock, _db() as con:
        rows = con.execute(
            "SELECT e.ts, e.direction, e.track_id, e.gender, e.visitor_id, e.staff_id, e.patient_id,"
            " s.name AS staff_name, v.visits, p.full_name AS patient_name"
            " FROM events e LEFT JOIN staff s ON s.id=e.staff_id LEFT JOIN visitors v ON v.id=e.visitor_id"
            " LEFT JOIN patients p ON p.id=e.patient_id"
            " WHERE e.ts LIKE ? ORDER BY e.ts", (day + "%",)).fetchall()
    hourly = [{"hour": h, "in": 0, "out": 0} for h in range(24)]
    guests = {"in": 0, "out": 0}
    staff = {"in": 0, "out": 0}
    genders = {d: {"male": 0, "female": 0, "unknown": 0} for d in ("in", "out")}
    unique_ids, unique_patients, unknown_faces = set(), set(), 0
    for r in rows:
        d = r["direction"]
        if r["staff_id"]:
            staff[d] += 1
            continue
        guests[d] += 1
        hourly[int(r["ts"][11:13])][d] += 1
        genders[d][r["gender"] or "unknown"] += 1
        if d == "in":
            if r["patient_id"]:
                unique_patients.add(r["patient_id"])
            elif r["visitor_id"]:
                unique_ids.add(r["visitor_id"])
            else:
                unknown_faces += 1
    recent = []
    for r in rows[-25:][::-1]:
        if r["staff_name"]:
            who = f"Xodim: {r['staff_name']}"
        elif r["patient_name"]:
            who = r["patient_name"]
        elif r["visitor_id"]:
            who = f"Tashrifchi #{r['visitor_id']}" + (f" ({r['visits']}-marta)" if (r["visits"] or 0) > 1 else "")
        else:
            who = "Yuzi ko'rinmadi"
        recent.append({"time": r["ts"][11:], "direction": r["direction"], "gender": r["gender"],
                       "who": who, "staff": bool(r["staff_id"]), "patient": bool(r["patient_id"])})
    unique_total = len(unique_ids) + len(unique_patients) + unknown_faces
    return {
        "date": day,
        "in": guests["in"],
        "out": guests["out"],
        "unique": unique_total,
        "repeat": guests["in"] - unique_total,
        "inside": max(guests["in"] + staff["in"] - guests["out"] - staff["out"], 0),
        "staff": staff,
        "genders": genders,
        "hourly": hourly,
        "recent": recent,
    }


# ------------------------------ ichkarida / kutish vaqti -------------------- #
# Oddiy "bugungi KIRDI - CHIQDI" formulasi kamera har doim chiqishni ko'rmasa (masalan, odam
# eshikdan uzoqda, detektsiya o'tkazib yuborgan lahzada) xato to'planib boradi: CHIQDI yozilmagan
# "KIRDI" abadiy "ichkarida" bo'lib qolaveradi. Shuning uchun har bir shaxs (xodim/bemor/tashrifchi/
# noma'lum track) uchun KIRDI->CHIQDI juftlarini (seanslarni) tuzamiz: juft topilmagan "KIRDI" —
# haqiqatan hali ichkarida YOKI chiqish o'tkazib yuborilgan bo'lishi mumkin. Buni ajratish uchun:
# STALE_HOURS'dan ko'p vaqt o'tgan bo'lsa — "ehtimol o'tkazib yuborilgan", ishonch pastga tushadi va
# administrator qo'lda "yopishi" (reconcile) mumkin.
STALE_HOURS = 3


def _identity_key(r):
    """Bitta jismoniy odamni kuzatish uchun: xodim/bemor/tashrifchi identifikatori, bo'lmasa track_id
    (eng ishonchsizi — faqat shu ishga tushirish davomida, jarayon qayta boshlansa ID'lar takrorlanadi)."""
    if r["staff_id"]:
        return ("s", r["staff_id"])
    if r["patient_id"]:
        return ("p", r["patient_id"])
    if r["visitor_id"]:
        return ("v", r["visitor_id"])
    return ("t", r["track_id"])


def _sessions(con):
    """Barcha hodisalarni xronologik tartibda KIRDI->CHIQDI juftlariga (seanslarga) ajratadi.
    Har bir identity uchun navbat (FIFO): CHIQDI kelganda eng eski ochiq KIRDI yopiladi — bu
    "ikki marta KIRDI, oralig'ida CHIQDI yo'qolgan" holatni ham oqilona hisoblaydi (eng eskisi yopiladi,
    keyingisi hali ochiq qoladi)."""
    rows = con.execute(
        "SELECT id, ts, direction, track_id, visitor_id, patient_id, staff_id FROM events"
        " ORDER BY ts, id").fetchall()
    reconciled = {r[0] for r in con.execute("SELECT event_id FROM occupancy_adjustments")}
    open_q, sessions = {}, []
    for r in rows:
        key = _identity_key(r)
        if r["direction"] == "in":
            s = {"key": key, "in_id": r["id"], "in_ts": r["ts"], "out_id": None, "out_ts": None,
                 "patient_id": r["patient_id"], "visitor_id": r["visitor_id"], "staff_id": r["staff_id"],
                 "reconciled": r["id"] in reconciled}
            sessions.append(s)
            open_q.setdefault(key, []).append(s)
        else:
            q = open_q.get(key)
            if q:
                s = q.pop(0)
                s["out_id"], s["out_ts"] = r["id"], r["ts"]
    return sessions


def occupancy_status(stale_hours=STALE_HOURS):
    """Hozir ichkarida: tasdiqlangan (confirmed) va "ehtimol chiqishi o'tkazib yuborilgan" (pending,
    administrator tasdig'ini kutayotgan) deb ikkiga bo'linadi. confidence: hech qanday pending
    bo'lmasa "high", aks holda "low" — frontend shu asosda ogohlantirish ko'rsatadi."""
    now = dt.datetime.now()
    with _lock, _db() as con:
        sessions = _sessions(con)
        last = con.execute("SELECT created FROM occupancy_adjustments ORDER BY created DESC LIMIT 1").fetchone()
    confirmed, pending = [], []
    for s in sessions:
        if s["out_ts"] is not None or s["reconciled"]:
            continue
        age_h = (now - dt.datetime.strptime(s["in_ts"], "%Y-%m-%d %H:%M:%S")).total_seconds() / 3600
        (pending if age_h >= stale_hours else confirmed).append(s)
    with _lock, _db() as con:
        try:
            names = {r["id"]: r["full_name"] for r in con.execute("SELECT id, full_name FROM patients")}
        except sqlite3.OperationalError:          # patients.init() hali chaqirilmagan bo'lishi mumkin
            names = {}
    pending_out = [{"event_id": s["in_id"], "since": s["in_ts"],
                    "who": names.get(s["patient_id"]) or (f"Tashrifchi #{s['visitor_id']}" if s["visitor_id"] else "Noma'lum")}
                   for s in pending]
    return {
        "count": len(confirmed),
        "confidence": "low" if pending else "high",
        "pending": pending_out,
        "last_reconciled": last["created"] if last else None,
    }


def reconcile(event_ids, reason=""):
    """Administrator "ehtimol o'tkazib yuborilgan" KIRDI'larni qo'lda yopadi (CHIQDI deb hisoblanadi)."""
    now = now_ts()
    with _lock, _db() as con:
        valid = {r[0] for r in con.execute(
            "SELECT id FROM events WHERE direction='in' AND id IN (%s)" % ",".join("?" * len(event_ids)),
            list(event_ids))} if event_ids else set()
        for eid in valid:
            con.execute("INSERT INTO occupancy_adjustments(event_id, reason, created) VALUES (?,?,?)",
                        (eid, reason, now))
        return len(valid)


DWELL_BUCKETS = (("0-30s", 30), ("30s-2min", 120), ("2-5min", 300), ("5-10min", 600), ("10min+", None))


def dwell_stats(day=None):
    """Yopilgan (KIRDI+CHIQDI juftlashgan) seanslar bo'yicha necha daqiqa ichkarida bo'lish statistikasi.
    day berilsa — faqat o'sha kuni kirganlar (YYYY-MM-DD)."""
    with _lock, _db() as con:
        sessions = _sessions(con)
    closed = [s for s in sessions if s["out_ts"] and (not day or s["in_ts"].startswith(day))]
    durations = sorted(
        (dt.datetime.strptime(s["out_ts"], "%Y-%m-%d %H:%M:%S")
         - dt.datetime.strptime(s["in_ts"], "%Y-%m-%d %H:%M:%S")).total_seconds()
        for s in closed)
    n = len(durations)
    buckets = {label: 0 for label, _ in DWELL_BUCKETS}
    for d in durations:
        for label, upto in DWELL_BUCKETS:
            if upto is None or d < upto:
                buckets[label] += 1
                break
    return {
        "n": n,
        "avg": round(sum(durations) / n, 1) if n else 0,
        "median": durations[n // 2] if n else 0,
        "max": durations[-1] if n else 0,
        "buckets": buckets,
    }
