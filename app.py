"""Klinikaga kirgan va chiqqan odamlarni kamera orqali sanash.

Ishga tushirish:  python app.py
Sayt:             http://127.0.0.1:8080
"""
import base64
import datetime as dt
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from ultralytics import YOLO

import camera_link
import checkin
import patients
import registry_client
import store
from counting import (DEFAULT_DOOR, DEFAULT_LINE, DOOR_SOURCES, MODES, SIDES, DoorLearner, DoorZoneCounter,
                      LineCrossCounter, box_iou, legacy_to_line, other_side, replay_tracks, validate_door,
                      validate_line)
from faces import FaceAnalyzer
from telegram_bot import TelegramBot

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
SETTINGS_PATH = DATA / "settings.json"
STATIC = BASE / "static"
MODELS = BASE / "models"
MODEL_PATH = MODELS / "yolo11s.pt" if (MODELS / "yolo11s.pt").exists() else MODELS / "yolov8n.pt"
TRACKER = str(MODELS / "tracker.yaml")
# 512 -> 640: yon-yonma yurgan ikki odam ko'proq piksel bilan ajratiladi (benchmarklandi: CPU'da
# 512=~7.3 FPS, 640=~5.3 FPS, 960=~2.8 FPS — 960+ bu mashinada kuzatuv uzilishiga olib keladi).
DETECT_SIZE = 640
MAX_WIDTH = 1280
DEBUG = os.environ.get("CAMERA_DEBUG", "").strip() == "1"  # 1 bo'lsa: xom YOLO/kuzatuv qarorlari konsolga
GENDER_UZ = {"male": "Erkak", "female": "Ayol"}

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8080"))

# mode: "door" — kamera xona ichida, eshikka qaragan (asosiy); "line" — eshik ostonasidagi chiziq
# door_source: "auto" — eshik odamlar harakatidan o'rganiladi; "manual" — foydalanuvchi belgilagan
DEFAULTS = {"source": "0", "mode": "door", "door": dict(DEFAULT_DOOR), "door_source": "auto",
            "line": dict(DEFAULT_LINE), "entry_side": "A", "exit_side": "B", "confidence": 0.45}
LEGACY_KEYS = ("orientation", "position", "invert")

IN_BGR = (23, 138, 0)       # yashil — KIRDI
OUT_BGR = (224, 125, 37)    # ko'k — CHIQDI
IDLE_BGR = (200, 200, 200)


# --------------------------------------------------------------------------- #
class Settings:
    """data/settings.json. Eski {orientation, position, invert} formati avtomatik
    {line, entry_side, exit_side} ga o'tkaziladi (eski fayl .bak sifatida saqlanadi)."""

    def __init__(self, path=SETTINGS_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()
        raw = {}
        try:
            raw = json.loads(self.path.read_text("utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("JSON obyekt emas")
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as e:
            print(f"Sozlamalar fayli o'qilmadi ({e}). Standart sozlamalar ishlatiladi.", flush=True)
            raw = {}
        self._data, migrated = self._normalize(raw)
        if migrated and self.path.exists():
            bak = self.path.with_suffix(".json.bak")
            try:
                if not bak.exists():          # birinchi (eng eski) zaxira nusxa saqlanib qoladi
                    bak.write_text(json.dumps(raw, indent=2), "utf-8")
            except OSError:
                pass
            self._save()
            print("Sozlamalar yangi formatga o'tkazildi (eski nusxa: settings.json.bak).", flush=True)

    @staticmethod
    def _normalize(raw):
        """(toza sozlamalar, migratsiya bo'ldimi)."""
        data = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
        if isinstance(raw.get("source"), (str, int)) and str(raw["source"]).strip():
            data["source"] = str(raw["source"]).strip()
        try:
            data["confidence"] = min(0.9, max(0.1, float(raw.get("confidence", data["confidence"]))))
        except (TypeError, ValueError):
            pass
        migrated = False
        if "line" in raw:
            try:
                data["line"] = validate_line(raw["line"])
            except ValueError:
                migrated = True
            if raw.get("entry_side") in SIDES:
                data["entry_side"] = raw["entry_side"]
            elif raw.get("exit_side") in SIDES:
                data["entry_side"] = other_side(raw["exit_side"])
        elif any(k in raw for k in LEGACY_KEYS):
            data["line"], data["entry_side"] = legacy_to_line(
                raw.get("orientation", "vertical"), raw.get("position", 0.5), bool(raw.get("invert", False)))
            migrated = True
        data["exit_side"] = other_side(data["entry_side"])
        if any(k in raw for k in LEGACY_KEYS):
            migrated = True
        if "door" in raw:
            try:
                data["door"] = validate_door(raw["door"])
            except ValueError:
                migrated = True
        if raw.get("mode") in MODES:
            data["mode"] = raw["mode"]
        else:
            migrated = migrated or bool(raw)    # eski faylga eshik rejimini qo'shamiz
        if raw.get("door_source") in DOOR_SOURCES:
            data["door_source"] = raw["door_source"]
        else:
            # foydalanuvchi eshikni o'zi belgilagan bo'lsa — qo'lda, aks holda avtomatik o'rganish
            data["door_source"] = "manual" if data["door"] != validate_door(DEFAULT_DOOR) else "auto"
            migrated = migrated or bool(raw)
        return data, migrated

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), "utf-8")
        os.replace(tmp, self.path)  # yozish yarmida uzilsa ham eski fayl buzilmaydi

    def get(self):
        with self._lock:
            return json.loads(json.dumps(self._data))

    def update(self, new):
        if not isinstance(new, dict):
            raise ValueError("Sozlamalar noto'g'ri yuborildi")
        with self._lock:
            data = json.loads(json.dumps(self._data))
            if "source" in new:
                src = str(new["source"]).strip()
                if not src:
                    raise ValueError("Kamera manbasi bo'sh bo'lmasligi kerak")
                data["source"] = src
            if "confidence" in new:
                data["confidence"] = min(0.9, max(0.1, float(new["confidence"])))
            if "line" in new:
                data["line"] = validate_line(new["line"])
            elif any(k in new for k in LEGACY_KEYS):     # eski API bilan moslik
                data["line"], data["entry_side"] = legacy_to_line(
                    new.get("orientation", "vertical"), new.get("position", 0.5), bool(new.get("invert", False)))
                data["mode"] = "line"
            if "entry_side" in new:
                if new["entry_side"] not in SIDES:
                    raise ValueError("Kirish tomoni noto'g'ri")
                data["entry_side"] = new["entry_side"]
            elif "exit_side" in new:
                if new["exit_side"] not in SIDES:
                    raise ValueError("Chiqish tomoni noto'g'ri")
                data["entry_side"] = other_side(new["exit_side"])
            data["exit_side"] = other_side(data["entry_side"])
            if "door" in new:
                data["door"] = validate_door(new["door"])
                data["door_source"] = "manual"         # qo'lda saqlangan eshik
            if "door_source" in new:
                if new["door_source"] not in DOOR_SOURCES:
                    raise ValueError("Eshikni aniqlash usuli noto'g'ri")
                data["door_source"] = new["door_source"]
            if "mode" in new:
                if new["mode"] not in MODES:
                    raise ValueError("Sanash usuli noto'g'ri")
                data["mode"] = new["mode"]
            self._data = data
            self._save()
            return json.loads(json.dumps(data))


# --------------------------------------------------------------------------- #
class FrameReader(threading.Thread):
    """Kameradan doim eng oxirgi kadrni o'qib turadi — RTSP'da kechikish to'planmasin."""

    def __init__(self, src):
        super().__init__(daemon=True)
        if src.isdigit():
            self.cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW)
        else:
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
            self.cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        self.alive = self.cap.isOpened()
        self._cond = threading.Condition()
        self._frame, self._seq = None, 0

    def run(self):
        while self.alive:
            ok, f = self.cap.read()
            if not ok:
                self.alive = False
                break
            with self._cond:
                self._frame, self._seq = f, self._seq + 1
                self._cond.notify_all()
        self.cap.release()
        with self._cond:
            self._cond.notify_all()

    def read(self, last_seq, timeout=5.0):
        with self._cond:
            self._cond.wait_for(lambda: self._seq != last_seq or not self.alive, timeout)
            if self._seq == last_seq:
                return None, last_seq
            return self._frame, self._seq

    def stop(self):
        self.alive = False


# --------------------------------------------------------------------------- #
class PeopleCounter(threading.Thread):
    LOST_AFTER = 10      # soniya: shuncha ko'rinmagan odamni unutamiz
    LATE_ID = 60.0       # hodisadan keyin shuncha soniya (odam kadrda ekan) jinsi va shaxsi aniqlanib boriladi:
                         # eshik uzoqda, yuz odatda odam xonaga kirib kameraga yaqinlashgandagina ko'rinadi
    OWNER_HOLD = 2.0     # bemor ismi egasi shuncha soniya ko'rinmasa, boshqa odamga o'tishi mumkin
    ID_TRIES = 6        # yuz bor, lekin shuncha urinishda xodim/bemor topilmasa — anonim tashrifchi
    TEST_SECONDS = 180   # test rejimi shuncha soniyadan keyin o'zi to'xtaydi
    FLASH = 1.5          # "KIRDI"/"CHIQDI" yozuvi videoda shuncha soniya turadi
    PATIENT_CONFIRM = 2  # bemor moslik ketma-ket shuncha marta chiqsagina tasdiqlanadi (yolg'on moslikdan himoya)
    QR_SCAN_EVERY = 5    # check-in QR shuncha kadrda bir marta qidiriladi (tezlik uchun)

    def __init__(self, settings):
        super().__init__(daemon=True)
        self.settings = settings
        self.faces = FaceAnalyzer()
        # kamida 3 kadr, 2 soniya takrordan himoya, o'lik zona, qaytishni bekor qilish — counting.py
        self.lines = LineCrossCounter()
        self.zone = DoorZoneCounter()
        self.active = self.zone        # joriy rejimdagi hisoblagich
        self._lock = threading.Lock()
        self._jpeg = None
        self.ok, self.status, self.fps, self.in_frame = False, "Kamera ochilmoqda...", 0.0, 0
        self._test_lock = threading.Lock()
        self._test = None         # {"line", "entry_side", "until"} — saqlanmagan qoralama bilan sinov
        self._test_events, self._test_seq = [], 0
        self._was_test = (False, None)
        # eshikni avtomatik o'rganish
        self._learn_lock = threading.Lock()
        self.learner = DoorLearner(self._load_learning())
        self._auto_door = None        # hozir ishlatilayotgan o'rganilgan eshik (barqaror)
        self._auto_est = self.learner.estimate()
        if self._auto_est["ready"]:
            self._auto_door = self._auto_est["door"]
        self._backlog = []            # eshik hali topilmaganda tugagan yo'llar — topilgach qayta hisoblanadi
        self._frame_size = (16, 9)
        self._qr = cv2.QRCodeDetector()
        self._last_remote_qr = None
        self._frame_no = 0
        # web app'da yuzini ro'yxatdan o'tkazayotgan bemorlarni kamerada topib bog'lash (camera_link.py)
        self.archive = camera_link.FaceArchive()
        self._link_lock = threading.Lock()
        self._link_sessions = []   # VPS'dan kelgan: {"id","started","finished","patient":{...},"next_try"}
        self._reset_tracks()

    def _reset_tracks(self):
        self._seen, self._who, self._conf, self._flash = {}, {}, {}, {}
        self._patient_confirm = patients.MatchConfirmer(self.PATIENT_CONFIRM)
        self._patient_owner = {}  # patient_id -> (tid, o'xshashlik): bitta bemor — bitta odam
        self._anchors = {}        # tid -> patient_id: 80%+ tanilgan trek, undan boshqa burchaklar o'rganiladi
        self._learn_next, self._learn_added = {}, {}
        self._checkin = None  # QR orqali skanerlangan, hozir yuz kutilayotgan ro'yxatga olish: {"token_id","patient_id","deadline"}
        self._paths = {}     # tid -> [(vaqt, (x1, y1, x2, y2) 0..1)] — eshikni o'rganish uchun
        self._pending = {}   # tid -> {"eid", "dir", "until"}
        self.archive.clear()  # kuzatuvchi qayta boshlansa trek raqamlari takrorlanishi mumkin
        self.lines.reset()
        self.zone.reset()
        self.faces.reset()

    # ---------------------------------------------------------------- test rejimi
    def start_test(self, cfg):
        """cfg: {"mode": "door", "door": {...}} yoki {"mode": "line", "line": {...}, "entry_side": "A"}"""
        with self._test_lock:
            if self._test is None:
                self._test_events = []
            self._test = dict(cfg, until=time.time() + self.TEST_SECONDS)

    def stop_test(self):
        with self._test_lock:
            self._test = None

    def test_status(self, since=0):
        with self._test_lock:
            active = self._test is not None and time.time() < self._test["until"]
            return {
                "active": active,
                "remaining": max(0, int(self._test["until"] - time.time())) if active else 0,
                "events": [e for e in self._test_events if e["seq"] > since],
            }

    def _current_test(self, now):
        with self._test_lock:
            if self._test and now >= self._test["until"]:
                self._test = None
            return dict(self._test) if self._test else None

    def _add_test_event(self, kind, tid, direction):
        with self._test_lock:
            self._test_seq += 1
            self._test_events.append({
                "seq": self._test_seq, "time": time.strftime("%H:%M:%S"), "kind": kind,
                "direction": direction, "track": tid, "confidence": round(self._conf.get(tid, 0.0) * 100),
            })
            self._test_events = self._test_events[-50:]

    def jpeg(self):
        with self._lock:
            return self._jpeg

    def info(self):
        return {"ok": self.ok, "status": self.status, "fps": round(self.fps, 1), "in_frame": self.in_frame}

    # ---------------------------------------------------------------- tsikl
    def run(self):
        reader, current, model, seq, day = None, None, None, 0, store.today()
        last = time.time()
        while True:
            s = self.settings.get()
            if reader is None or not reader.alive or s["source"] != current:
                if reader:
                    reader.stop()
                current = s["source"]
                self.ok, self.status = False, "Kamera ochilmoqda..."
                reader = FrameReader(current)
                if not reader.alive:
                    reader = None
                    self.status = "Kamera ochilmadi, 3 soniyadan keyin qayta urinaman"
                    time.sleep(3)
                    continue
                reader.start()
                model, seq = YOLO(str(MODEL_PATH)), 0
                self._reset_tracks()

            frame, seq = reader.read(seq)
            if frame is None:
                reader.stop()
                reader = None
                self.ok, self.status = False, "Kameradan tasvir kelmayapti, qayta ulanmoqda..."
                time.sleep(2)
                continue

            if store.today() != day:          # yangi kun: kechagi yuz izlarini o'chiramiz
                day = store.today()
                store.purge_old_faces()
            checkin.expire_stale()            # muddati o'tgan QR tokenlar (hali skanerlanmaganlar ham)

            frame = self._process(frame, model, s)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                with self._lock:
                    self._jpeg = buf.tobytes()
            now = time.time()
            self.fps = 0.9 * self.fps + 0.1 / max(now - last, 1e-3)
            last = now
            self.ok, self.status = True, "Ishlayapti"

    # ---------------------------------------------------------------- shaxs
    def _identify(self, tid):
        """Yuz izi bo'yicha faqat xodim yoki ro'yxatdan o'tgan bemor: (staff_id, patient_id, yuz_bormi).
        Bemor moslik ketma-ket PATIENT_CONFIRM marta chiqsagina tasdiqlanadi. Anonim tashrifchi bu yerda
        YARATILMAYDI — u har kadrda chaqirilganda tashriflar sonini oshirib yuborardi (_assign_visitor)."""
        emb = self.faces.embedding(tid)
        side = self.faces.side_embedding(tid)
        if emb is None and side is None:
            return None, None, False
        if emb is not None:
            staff_id, _ = store.match_staff(emb)
            if staff_id:
                return staff_id, None, True
        patient_id, _, score = self._match_patient(tid)
        confirmed = self._patient_confirm.check(tid, patient_id)
        if confirmed and not self._claim_patient(tid, confirmed, score):
            confirmed = None
        # faqat yon iz bo'lsa — anonim tashrifchi uchun "yuz bor" deb hisoblanmaydi (u to'g'ri yuz bilan ishlaydi)
        return None, confirmed, emb is not None

    def _match_patient(self, tid):
        """To'g'ri qaragan va yon tomon izlaridan qaysi biri bemorga yaqinroq bo'lsa — o'sha.
        Chegara (80%) ikkalasiga ham bir xil: yon iz bemorning o'rganilgan yon namunalari bilan solishtiriladi."""
        best = (None, None, 0.0)
        for emb in (self.faces.embedding(tid), self.faces.side_embedding(tid)):
            if emb is not None:
                res = patients.match_patient(emb)
                if res[0] is not None and res[2] > best[2]:
                    best = res
        return best

    # ---------------------------------------------------------------- web app sessiyasi -> kamera izi
    LINK_EVERY = 1.0     # har bir sessiya shuncha soniyada bir tekshiriladi (CPU'ni tejash)

    def add_link_session(self, session):
        """RemoteBot ipidan chaqiriladi: bemor web app'da yuzini endi ro'yxatdan o'tkazdi."""
        blob = session["patient"].get("selfie_embedding")
        if not blob:
            return
        session = dict(session, selfie=np.frombuffer(base64.b64decode(blob), np.float32), next_try=0.0)
        with self._link_lock:
            self._link_sessions = [s for s in self._link_sessions if s["patient_id"] != session["patient_id"]]
            self._link_sessions.append(session)
        print(f"Kamera bog'lash: {session['patient']['full_name']} uchun kamerada qidirilmoqda", flush=True)

    def _link_exclude(self, pid):
        """Nomzod xodim yoki BOSHQA bemor bo'lsa — bog'lanmaydi."""
        def exclude(tid, emb):
            if store.match_staff(emb)[0]:
                return True
            other, _, _ = patients.match_patient(emb)
            return other is not None and other != pid
        return exclude

    def _process_link_sessions(self, now):
        if self._frame_no % 50 == 0:
            self.archive.prune(now)
        with self._link_lock:
            sessions = list(self._link_sessions)
        for s in sessions:
            if now < s["next_try"]:
                continue
            s["next_try"] = now + self.LINK_EVERY
            pid = s["patient_id"]
            cands = self.archive.candidates(s["started"] - camera_link.BEFORE, now)
            res = camera_link.choose(s["selfie"], cands, exclude=self._link_exclude(pid))
            timeout = now > s["finished"] + camera_link.LINK_WAIT
            if res["status"] != "linked" and not timeout:
                continue                       # bemor hali kameraga yuzini ko'rsatmagan bo'lishi mumkin — kutamiz
            if res["status"] == "linked":
                patients.enroll_face(pid, res["emb"])
                self._who.pop(res["tid"], None)          # videodagi yozuv darhol yangilansin
            name = s["patient"]["full_name"]
            print(f"Kamera bog'lash: {name} -> {res['status']} (o'xshashlik {res['score']:.2f},"
                  f" ikkinchi nomzod {res['second']:.2f}, nomzodlar {len(cands)})", flush=True)
            if isinstance(bot, registry_client.RemoteBot):
                bot.report_link(s["id"], res["status"], res["score"])
            with self._link_lock:
                self._link_sessions = [x for x in self._link_sessions if x["id"] != s["id"]]

    def _claim_patient(self, tid, pid, score):
        """Bitta bemor bir vaqtda faqat BITTA odamga beriladi: kadrda ikki kishi bir bemorga o'xshasa,
        o'xshashligi yuqorirog'i oladi. Oldingi egasi hozir ko'rinmayotgan bo'lsa — yangisiga o'tadi."""
        now = time.time()
        owner = self._patient_owner.get(pid)
        if owner and owner[0] != tid:
            if now - self._seen.get(owner[0], -1e9) < self.OWNER_HOLD and owner[1] >= score:
                return False
            self._who.pop(owner[0], None)          # eski egasining yozuvi qayta hisoblansin (ismsiz qoladi)
            self._anchors.pop(owner[0], None)
        self._patient_owner[pid] = (tid, score)
        self._anchors[tid] = pid                   # shu trekdan bemorning boshqa burchaklari o'rganiladi
        return True

    # ---------------------------------------------------------------- burchaklarni o'rganish
    LEARN_TRY_EVERY = 0.5    # bitta trekdan shuncha soniyada bir namuna sinab ko'riladi (CPU)
    LEARN_ADD_EVERY = 5.0    # bitta bemorga shuncha soniyada bittadan ko'p namuna qo'shilmaydi

    def _learn_targets(self, now):
        """Hozir namuna olinadigan langar treklar."""
        return {tid for tid, pid in self._anchors.items()
                if now >= self._learn_next.get(tid, -1e9)
                and now - self._learn_added.get(pid, -1e9) >= self.LEARN_ADD_EVERY}

    @staticmethod
    def _isolated(box, others):
        """Atrofida boshqa odam yo'qmi: ramka har tomonga yarim eniga kengaytirilganda boshqa ramka tegmasin.
        Odamlar kesishgan paytda kuzatuvchi raqamlarni almashtirib yuborishi mumkin — bunday namuna olinmaydi."""
        x1, y1, x2, y2 = box
        m = (x2 - x1) * 0.5
        return all(o[2] < x1 - m or o[0] > x2 + m or o[3] < y1 or o[1] > y2 for o in others)

    def _learn_templates(self, people, now):
        """people: [(tid, x1, y1, x2, y2)] — shu kadrdagi barcha odamlar."""
        samples = self.faces.take_learn()
        for tid in list(self._learn_next):
            if tid not in self._anchors:
                self._learn_next.pop(tid, None)
        for tid, embs in samples.items():
            pid = self._anchors.get(tid)
            if pid is None or not embs:
                continue
            self._learn_next[tid] = now + self.LEARN_TRY_EVERY
            box = next((p[1:] for p in people if p[0] == tid), None)
            if box is None or not self._isolated(box, [p[1:] for p in people if p[0] != tid]):
                continue
            for emb in embs:
                res = patients.add_template(pid, emb)
                if res == "added":
                    self._learn_added[pid] = now
                    print(f"Yangi burchak o'rganildi: bemor #{pid} (namunalar: {patients.template_count(pid)})",
                          flush=True)
                    break
                if res in ("too_different", "other_patient"):
                    # trek boshqa odamga o'tgan bo'lishi mumkin — bu trekdan o'rganishni to'xtatamiz
                    self._anchors.pop(tid, None)
                    break

    def _assign_visitor(self, tid, eid, direction):
        """Xodim ham, bemor ham bo'lmagan odam — bugungi anonim tashrifchi. Bitta hodisaga bir marta."""
        emb = self.faces.embedding(tid)
        if emb is None:
            return
        visitor_id, _ = store.match_visitor(emb, self.faces.gender(tid), create=(direction == "in"))
        if visitor_id:
            store.update_event(eid, visitor_id=visitor_id)

    def _label(self, tid):
        """(ko'rsatiladigan nom, turi) qaytaradi. Turi: 'staff' | 'high' | 'medium' | None."""
        n = self.faces.samples(tid) + self.faces.side_samples(tid)
        cached = self._who.get(tid)
        if cached is None or n - cached[0] >= 3:
            name, kind = None, None
            emb = self.faces.embedding(tid)
            staff_name = store.match_staff(emb)[1] if emb is not None else None
            if staff_name:
                name, kind = staff_name, "staff"
            else:
                pid, pname, score = self._match_patient(tid)
                if self._patient_confirm.check(tid, pid) and self._claim_patient(tid, pid, score):
                    percent, tier = patients.confidence_tier(score)
                    name, kind = f"{pname} ({percent}%)", tier
            cached = self._who[tid] = (n, name, kind)
        return cached[1], cached[2]

    # ---------------------------------------------------------------- QR check-in (avtomatik ro'yxatga olish)
    def _scan_checkin_qr(self, frame, now):
        """Bemor telefonidagi bir martalik QR'ni kameradan o'qiydi. Topilsa, yuz kutish sessiyasini ochadi."""
        try:
            text, _, _ = self._qr.detectAndDecode(frame)
        except cv2.error:
            return   # OpenCV ba'zan noaniq konturlarda xato tashlaydi — bu kadrni shunchaki o'tkazib yuboramiz
        if not text:
            return
        if isinstance(bot, registry_client.RemoteBot):
            if text == self._last_remote_qr:
                return   # bir xil QR har kadrda VPS'ga qayta-qayta yuborilmasin
            self._last_remote_qr = text
            patient_id = bot.scan(text)
        else:
            patient_id = checkin.scan(text)
        if not patient_id:
            return   # noma'lum, eskirgan yoki allaqachon ishlatilgan token — jim e'tibor bermaymiz
        row = checkin.active_scanned()
        self._checkin = {"token_id": row["id"] if row else None, "patient_id": patient_id,
                         "deadline": now + checkin.FACE_WINDOW}
        if bot:
            bot.notify(patients.telegram_id_of(patient_id), "✅ Tasdiqlandi! Kamera oldida 2-3 soniya tik turing.")

    def _handle_checkin(self, ids, now):
        """QR tasdiqlangandan keyin: faqat bitta odam ko'rinsa va yuzi yetarli namunaga ega bo'lsa, bog'laydi."""
        info = self._checkin
        if now > info["deadline"]:
            checkin.expire_stale()
            if bot:
                bot.notify(patients.telegram_id_of(info["patient_id"]),
                          "⏱ Vaqt tugadi. Qaytadan urinish uchun \U0001F4F1 QR kodim tugmasini bosing.")
            self._checkin = None
            return
        present = [t for t in ids if t is not None]
        if len(present) != 1:
            return   # bir nechta yoki hech kim yo'q — kim ekanini taxmin qilmaymiz, kutamiz
        tid = present[0]
        if self.faces.samples(tid) < FaceAnalyzer.MIN_SAMPLES:
            return
        emb = self.faces.embedding(tid)
        if emb is None:
            return
        patients.enroll_face(info["patient_id"], emb)
        if info["token_id"] is not None:
            checkin.complete(info["token_id"])
        if bot:
            bot.notify(patients.telegram_id_of(info["patient_id"]),
                      "\U0001F389 Yuzingiz muvaffaqiyatli bog'landi! Endi kamera sizni avtomatik taniydi.")
        self._checkin = None

    def _count(self, tid, direction, now):
        g = self.faces.gender(tid)
        staff_id, patient_id, _ = self._identify(tid)
        eid = store.record_event(direction, tid, g, None, staff_id, patient_id)
        if patient_id:
            (patients.open_visit if direction == "in" else patients.close_visit)(patient_id)
        # Eshik kameradan uzoq: u yerda yuz kichik va ko'pincha hali yig'ilmagan bo'ladi. Shuning uchun shaxs
        # odam kadrda ko'rinib turgan butun vaqt (LATE_ID gacha) aniqlanib boriladi — _resolve_pending.
        id_done = staff_id is not None or patient_id is not None
        if g is None or not id_done:
            self._pending[tid] = {"eid": eid, "dir": direction, "until": now + self.LATE_ID,
                                  "g": g is not None, "id": id_done, "tries": 0}
        return eid

    def _apply(self, d, now, test):
        """counting.py qarorini bajaradi: real rejimda bazaga, test rejimida test lentasiga."""
        if DEBUG:
            print(f"[DECIDE] tid={d.tid} kind={d.kind} dir={d.direction} test={test}", flush=True)
        if d.kind == "count":
            self._flash[d.tid] = ("KIRDI" if d.direction == "in" else "CHIQDI",
                                  IN_BGR if d.direction == "in" else OUT_BGR, now + self.FLASH)
            if test:
                self._add_test_event("count", d.tid, d.direction)
            else:
                self.active.set_ref(d.tid, self._count(d.tid, d.direction, now))
        else:  # cancel: chiziqdan o'tib darhol qaytdi
            self._flash[d.tid] = ("QAYTDI", IDLE_BGR, now + self.FLASH)
            if test:
                self._add_test_event("cancel", d.tid, d.direction)
            elif d.ref is not None:
                row = store.delete_event(d.ref)
                if row and row.get("patient_id"):
                    patients.cancel_last_event(row["patient_id"], row["direction"])
                if self._pending.get(d.tid, {}).get("eid") == d.ref:
                    self._pending.pop(d.tid, None)

    def _resolve_pending(self, now):
        for tid, p in list(self._pending.items()):
            if not p["g"]:
                g = self.faces.gender(tid)
                if g:
                    store.update_event(p["eid"], gender=g)
                    p["g"] = True
            if not p["id"]:
                staff_id, patient_id, has_face = self._identify(tid)
                if staff_id or patient_id:
                    store.update_event(p["eid"], staff_id=staff_id, patient_id=patient_id)
                    if patient_id:
                        (patients.open_visit if p["dir"] == "in" else patients.close_visit)(patient_id)
                    p["id"] = True
                elif has_face:
                    # Yuz bor, lekin xodim/bemor emas. Bemor tasdig'i bir necha kadr talab qiladi —
                    # shuncha urinishdan keyin ham topilmasa, bir marta anonim tashrifchi sifatida yozamiz.
                    p["tries"] += 1
                    if p["tries"] > self.ID_TRIES:
                        self._assign_visitor(tid, p["eid"], p["dir"])
                        p["id"] = True
            gone = tid not in self._seen
            if (p["g"] and p["id"]) or now > p["until"] or gone:
                self._pending.pop(tid, None)

    # ---------------------------------------------------------------- kadr
    def _process(self, frame, model, s):
        # Odamni topish/kuzatish kichraytirilgan kadrda (tezlik), yuz esa ASL kadrdan (aniqlik):
        # kameraning 4K asosiy oqimida yuz 1280 kadrdagidan 3 barobar katta — tanish shunga bog'liq.
        full, scale = frame, 1.0
        if frame.shape[1] > MAX_WIDTH:
            scale = frame.shape[1] / MAX_WIDTH
            frame = cv2.resize(frame, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
        h, w = frame.shape[:2]
        now = time.time()

        # test rejimida saqlanmagan qoralama chiziq, aks holda saqlangan chiziq
        test = self._current_test(now)
        cfg = test or s
        mode = cfg.get("mode", "door")
        if (bool(test), mode) != self._was_test:   # test/real yoki usul almashdi: holatlar aralashmasin
            self._was_test = (bool(test), mode)
            self.lines.reset()
            self.zone.reset()
        self._frame_size = (w, h)
        self.learner.aspect = w / h
        if mode == "door":
            # test — qoralama; qo'lda — saqlangan; avtomatik — o'rganilgan eshik (hali topilmagan bo'lsa None)
            door = cfg["door"] if test or s.get("door_source") == "manual" else self._auto_door
            if door:
                self.active = self.zone
                self.zone.configure(door, w, h)
            else:
                self.active = None          # eshik o'rganilmoqda: hodisalar keyin qayta hisoblanadi
        else:
            self.active = self.lines
            self.lines.configure(cfg["line"], cfg["entry_side"], w, h)

        if DEBUG and self._frame_no % 30 == 0:
            print(f"[FRAME] original={full.shape[1]}x{full.shape[0]} yolo_input={w}x{h} "
                  f"imgsz_param={DETECT_SIZE}", flush=True)

        raw_n = None
        if DEBUG:
            # Ikki marta bir xil kadrda ishga tushiramiz: iou=1.0 bilan NMS deyarli hech narsani
            # yutmaydi (deyarli "xom" soni), haqiqiy iou (model.track pastda, standart 0.7) bilan esa
            # chindan ishlatiladigan natija. Farq bo'lsa — NMS ikki odamdan birini yutayotgan bo'ladi.
            try:
                raw_res = model.predict(frame, classes=[0], conf=s["confidence"], imgsz=DETECT_SIZE,
                                        iou=1.0, agnostic_nms=False, max_det=300, verbose=False)[0]
                raw_n = len(raw_res.boxes) if raw_res.boxes is not None else 0
            except Exception as e:
                print(f"[DETECT] diagnostika xatosi (e'tiborsiz qoldirildi): {e}", flush=True)

        res = model.track(frame, persist=True, classes=[0], conf=s["confidence"],
                          imgsz=DETECT_SIZE, tracker=TRACKER, verbose=False)[0]
        boxes = res.boxes
        xyxy = boxes.xyxy.tolist() if boxes is not None else []
        ids = boxes.id.int().tolist() if boxes is not None and boxes.id is not None else [None] * len(xyxy)
        confs = boxes.conf.tolist() if boxes is not None else []
        self.in_frame = len(xyxy)
        if DEBUG:
            raw = ", ".join(f"id={t} box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}) conf={c:.2f}"
                            for t, (x1, y1, x2, y2), c in zip(ids, xyxy, confs))
            nms_note = " <<< NMS bir detektsiyani yutgan bo'lishi mumkin" if raw_n is not None and raw_n > len(xyxy) else ""
            print(f"[DETECT] raw(iou=1.0)={raw_n} post_nms(iou=0.7)={len(xyxy)}{nms_note}  {raw}", flush=True)
            if ids and len(set(i for i in ids if i is not None)) != len([i for i in ids if i is not None]):
                print(f"[DETECT] !!! BIR XIL TRACK ID IKKI RAMKAGA BERILDI: {ids}", flush=True)
            try:
                trk = model.predictor.trackers[0]
                print(f"[TRACK] tracked={[t.track_id for t in trk.tracked_stracks]} "
                      f"lost={[t.track_id for t in trk.lost_stracks]} "
                      f"removed={[t.track_id for t in trk.removed_stracks][-5:]}", flush=True)
            except (AttributeError, IndexError):
                pass
        self._frame_no += 1
        if self._checkin is None and self._frame_no % self.QR_SCAN_EVERY == 0:
            self._scan_checkin_qr(frame, now)

        people = [(t, *(v * scale for v in b)) for t, b in zip(ids, xyxy)]
        for fx, fy, fw, fh in self.faces.update(full, people, learn=self._learn_targets(now)):
            fx, fy, fw, fh = (int(v / scale) for v in (fx, fy, fw, fh))
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 255, 255), 1)
        self._learn_templates(people, now)
        self._resolve_pending(now)
        for tid in ids:
            if tid is not None:
                n = self.faces.samples(tid)
                self.archive.seen(tid, now, self.faces.embedding(tid) if n >= camera_link.MIN_SAMPLES else None, n)
        self._process_link_sessions(now)
        if self._checkin is not None:
            self._handle_checkin(ids, now)

        for tid, (x1, y1, x2, y2), conf in zip(ids, xyxy, confs):
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            color, label = IDLE_BGR, ""
            if tid is not None:
                self._seen[tid] = now
                self._conf[tid] = float(conf)
                path = self._paths.setdefault(tid, [])
                prev_center = path[-1][1] if path else None
                path.append((now, (x1 / w, y1 / h, x2 / w, y2 / h)))
                if len(path) > 600:                      # uzoq turgan odam: har ikkinchi nuqtani qoldiramiz
                    self._paths[tid] = path[::2]
                if self.active is self.zone:
                    decisions = self.zone.update(tid, (x1, y1, x2, y2), now)
                elif self.active is self.lines:
                    decisions = self.lines.update(tid, cx, cy, now)
                else:
                    decisions = []
                if DEBUG and (decisions or prev_center is None):
                    cur_c = ((x1 + x2) / 2 / w, (y2) / h)
                    print(f"[COUNT] tid={tid} prev={prev_center} cur={cur_c} "
                          f"decisions={[(d.kind, d.direction) for d in decisions]}", flush=True)
                for d in decisions:
                    self._apply(d, now, bool(test))
                last = self.active.last_direction(tid) if self.active else None
                color = IN_BGR if last == "in" else OUT_BGR if last == "out" else IDLE_BGR
                name, kind = self._label(tid)
                g = self.faces.gender(tid)
                if kind == "staff":
                    label = f"#{tid} {name} (xodim)"
                elif kind in ("high", "medium"):
                    label = f"#{tid} {name}"   # OpenCV shrifti emoji chizmaydi, shuning uchun faqat matn
                else:
                    label = f"#{tid} " + GENDER_UZ.get(g, "")
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.circle(frame, (cx, cy), 4, color, -1)
            if label:
                cv2.putText(frame, label.strip(), (int(x1) + 4, int(y1) + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            if DEBUG:
                cv2.putText(frame, f"{conf * 100:.0f}%", (int(x1) + 4, int(y2) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            flash = self._flash.get(tid)
            if flash and now < flash[2]:
                self._draw_badge(frame, flash[0], flash[1], int(x1), int(y1))

        if DEBUG:
            hud = f"FPS {self.fps:4.1f}  aniqlangan {len(xyxy)}  treklar {len(self._seen)}"
            cv2.putText(frame, hud, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

        # eshikda g'oyib bo'lganlar / yangi tomonga o'tib kadrdan chiqib ketganlar
        if self.active:
            for d in self.active.expire(now):
                self._apply(d, now, bool(test))

        # tugagan yo'llar -> eshikni o'rganish (yuz ma'lumoti hali bor paytda)
        for tid in [t for t, p in self._paths.items() if now - p[-1][0] > self.FINALIZE_AFTER]:
            self._finalize_path(tid, s, bool(test), now)

        for tid in [t for t, ts in self._seen.items() if now - ts > self.LOST_AFTER]:
            for d in (self._seen, self._who, self._conf, self._flash, self._anchors, self._learn_next):
                d.pop(tid, None)
            self._patient_confirm.forget(tid)
            self.faces.forget(tid)
        # Eshik ramkasi videoga emas, saytda vektor qatlam sifatida chiziladi
        # (static/door-editor.js) — tahrirlash paytida ikki xil ramka ko'rinmasin.
        return frame

    # ---------------------------------------------------------------- eshikni o'rganish
    FINALIZE_AFTER = 2.0      # shuncha soniya ko'rinmagan yo'l tugagan hisoblanadi
    BACKLOG_MAX = 500         # o'rganish paytida eslab qolinadigan yo'llar
    BACKLOG_AGE = 3 * 3600    # ... va ularning eng ko'p yoshi (soniya)
    LEARN_FILE = DATA / "door_learning.json"

    def _load_learning(self):
        try:
            data = json.loads(self.LEARN_FILE.read_text("utf-8"))
            return data.get("events", []) if isinstance(data, dict) else []
        except (OSError, ValueError):
            return []

    def _save_learning(self):
        try:
            tmp = self.LEARN_FILE.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"events": self.learner.events}), "utf-8")
            os.replace(tmp, self.LEARN_FILE)
        except OSError as e:
            print(f"Eshik o'rganish ma'lumoti saqlanmadi: {e}", flush=True)

    def _finalize_path(self, tid, s, test, now):
        path = self._paths.pop(tid)
        with self._learn_lock:
            auto = s.get("mode", "door") == "door" and s.get("door_source") == "auto"
            if auto and self._auto_door is None and not test and len(path) >= 3:
                # eshik hali topilmagan: yo'l va shu odamning yuz ma'lumotini eslab qolamiz
                self._backlog.append({"tid": tid, "path": path, "gender": self.faces.gender(tid),
                                      "emb": self.faces.embedding(tid)})
                self._backlog = [b for b in self._backlog[-self.BACKLOG_MAX:]
                                 if now - b["path"][-1][0] < self.BACKLOG_AGE]
            if self.learner.observe(path):
                self._save_learning()
                self._update_auto(s, now)

    def _update_auto(self, s, now):
        est = self._auto_est = self.learner.estimate()
        if not est["ready"]:
            return
        cur = self._auto_door
        # eshik birinchi marta topildi yoki kamera surilib, eshik boshqa joyga ko'chdi
        if cur is None or box_iou(cur, est["door"]) < 0.6:
            self._auto_door = est["door"]
            print(f"Eshik avtomatik aniqlandi: {est['door']} (ishonch {int(est['confidence'] * 100)}%)", flush=True)
            if cur is None and self._backlog:
                self._replay_backlog(est["door"])

    def _replay_backlog(self, door):
        """O'rganish paytida o'tgan odamlarni topilgan eshik bilan asl vaqti bo'yicha statistikaga qo'shadi."""
        backlog, self._backlog = self._backlog, []
        by_tid = {b["tid"]: b for b in backlog}
        events = replay_tracks(door, {b["tid"]: b["path"] for b in backlog}, *self._frame_size)
        for t, direction, tid in events:
            b = by_tid[tid]
            staff_id = visitor_id = patient_id = None
            if b["emb"] is not None:
                staff_id, _ = store.match_staff(b["emb"])
                if not staff_id:
                    patient_id, _, _ = patients.match_patient(b["emb"])
                    if not patient_id:
                        visitor_id, _ = store.match_visitor(b["emb"], b["gender"], create=(direction == "in"))
            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))
            store.record_event(direction, tid, b["gender"], visitor_id, staff_id, patient_id, ts=ts)
            if patient_id:
                (patients.open_visit if direction == "in" else patients.close_visit)(patient_id, ts)
        print(f"O'rganish paytidagi {len(events)} ta hodisa statistikaga qo'shildi.", flush=True)

    def auto_status(self):
        s = self.settings.get()
        est = self._auto_est
        return {
            "source": s.get("door_source", "auto"),
            "state": "ready" if self._auto_door else "learning",
            "door": self._auto_door,
            "progress": est["progress"], "support": est["support"], "births": est["births"],
            "deaths": est["deaths"], "needed": -(-DoorLearner.MIN_SUPPORT // 2), "confidence": est["confidence"],
            "waiting": len(self._backlog),
        }

    def reset_learning(self):
        with self._learn_lock:
            self.learner.reset()
            self._save_learning()
            self._auto_est = self.learner.estimate()
            self._auto_door = None
            self._backlog = []

    @staticmethod
    def _draw_badge(frame, text, color, x, y):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        y = max(y - 12, th + 12)
        cv2.rectangle(frame, (x, y - th - 10), (x + tw + 16, y + 4), color, -1)
        cv2.putText(frame, text, (x + 8, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # ---------------------------------------------------------------- xodim qo'shish
    def capture_face(self, seconds=3.0):
        """Kadrda bitta yuz bo'lsa, bir necha soniya davomida yuz izini yig'adi."""
        embs, seen_t, end = [], 0.0, time.time() + seconds
        self.faces.capturing = True
        try:
            while time.time() < end:
                t, faces = self.faces.latest
                if t != seen_t:
                    seen_t = t
                    if len(faces) > 1:
                        raise ValueError("Kadrda bir nechta yuz bor. Faqat xodim kameraga qarab tursin.")
                    if faces:
                        embs.append(faces[0][1])
                time.sleep(0.05)
        finally:
            self.faces.capturing = False
        if len(embs) < 3:
            raise ValueError("Yuz yetarlicha ko'rinmadi. Xodim kameraga yaqinroq kelib, to'g'ri qarab tursin.")
        v = np.mean(embs, axis=0)
        return (v / np.linalg.norm(v)).astype(np.float32)


# --------------------------------------------------------------------------- #
settings = None   # main() da yaratiladi (import paytida faylga tegmasin)
counter = None
bot = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        if url.path in ("/", "/index.html"):
            body = (STATIC / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif url.path == "/api/stats":
            day = q.get("date", [store.today()])[0]
            try:
                dt.date.fromisoformat(day)
            except ValueError:
                return self._json({"error": "Sana noto'g'ri"}, 400)
            data = store.day_stats(day)
            data["camera"] = counter.info()
            data["door"] = counter.auto_status()
            data["today"] = store.today()
            self._json(data)
        elif url.path == "/api/occupancy":
            self._json(store.occupancy_status())
        elif url.path == "/api/dwell":
            day = q.get("date", [""])[0].strip() or None
            if day:
                try:
                    dt.date.fromisoformat(day)
                except ValueError:
                    return self._json({"error": "Sana noto'g'ri"}, 400)
            self._json(store.dwell_stats(day))
        elif url.path == "/api/settings":
            self._json(settings.get())
        elif url.path == "/api/door/auto":
            self._json(counter.auto_status())
        elif url.path == "/api/line/test":
            try:
                since = int(q.get("since", ["0"])[0])
            except ValueError:
                since = 0
            self._json(counter.test_status(since))
        elif url.path.startswith("/static/"):
            self._static(url.path[len("/static/"):])
        elif url.path == "/api/staff":
            self._json(store.staff_list())
        elif url.path == "/api/patients":
            query = q.get("q", [""])[0].strip() or None
            since = q.get("since", [""])[0].strip() or None
            self._json(patients.list_patients(query, since))
        elif url.path == "/api/patients/detail":
            pid = int(q.get("id", ["0"])[0] or 0)
            data = patients.get_patient(pid)
            if data is None:
                return self._json({"error": "Bemor topilmadi"}, 404)
            self._json(data)
        elif url.path == "/api/registration/bot":
            self._json(bot.status())
        elif url.path == "/api/registration/qr":
            if not bot.qr_png:
                return self._json({"error": "QR hali tayyor emas, biroz kuting"}, 503)
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(bot.qr_png)))
            self.end_headers()
            self.wfile.write(bot.qr_png)
        elif url.path == "/video":
            self._stream()
        else:
            self._json({"error": "Topilmadi"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/occupancy/reconcile":
                body = self._body()
                ids = body.get("event_ids") or []
                if not isinstance(ids, list) or not ids:
                    raise ValueError("event_ids bo'sh bo'lmasligi kerak")
                n = store.reconcile(ids, str(body.get("reason", "")).strip())
                return self._json({"reconciled": n, "occupancy": store.occupancy_status()})
            if path == "/api/settings":
                body = self._body()
                saved = settings.update(body)
                if any(k in body for k in ("line", "entry_side", "exit_side", "door", "mode")):
                    counter.stop_test()       # saqlangan chiziq darhol ishlay boshlaydi
                return self._json(saved)
            if path == "/api/line/test":
                body = self._body()
                if body.get("mode", "line" if "line" in body else "door") == "door":
                    counter.start_test({"mode": "door", "door": validate_door(body.get("door"))})
                else:
                    if body.get("entry_side") not in SIDES:
                        raise ValueError("Kirish tomoni noto'g'ri")
                    counter.start_test({"mode": "line", "line": validate_line(body.get("line")),
                                        "entry_side": body["entry_side"]})
                return self._json(counter.test_status())
            if path == "/api/door/auto":
                # {"source": "auto"} — avtomatik aniqlashga qaytish, {"source": "manual"} — joriy ramkani qo'lda qoldirish
                body = self._body()
                upd = {"door_source": body.get("source"), "mode": "door"}
                if body.get("source") == "manual" and counter.auto_status()["door"]:
                    upd["door"] = counter.auto_status()["door"]   # o'rganilganini qo'lda tahrirlash uchun olamiz
                    upd["door_source"] = "manual"
                settings.update(upd)
                counter.stop_test()
                return self._json(counter.auto_status())
            if path == "/api/door/auto/reset":
                counter.reset_learning()
                return self._json(counter.auto_status())
            if path == "/api/line/test/stop":
                counter.stop_test()
                return self._json(counter.test_status())
            if path == "/api/staff":
                name = str(self._body().get("name", "")).strip()
                if not name:
                    raise ValueError("Xodimning ismini yozing")
                emb = counter.capture_face()
                return self._json({"id": store.staff_add(name, emb), "name": name})
            if path == "/api/staff/delete":
                return self._json({"deleted": store.staff_delete(int(self._body().get("id", 0)))})
            if path == "/api/patients/enroll":
                pid = int(self._body().get("id", 0))
                if not pid:
                    raise ValueError("Bemor tanlanmadi")
                emb = counter.capture_face()
                patients.enroll_face(pid, emb)
                return self._json({"enrolled": True, "id": pid})
            if path == "/api/patients/delete":
                pid = int(self._body().get("id", 0))
                if isinstance(bot, registry_client.RemoteBot):
                    bot.delete_patient(pid)   # avval VPS'da — aks holda keyingi sinxronda qaytib keladi
                return self._json({"deleted": patients.delete_patient(pid)})
            self._json({"error": "Topilmadi"}, 404)
        except (ValueError, TypeError) as e:
            self._json({"error": str(e)}, 400)

    STATIC_TYPES = {".css": "text/css; charset=utf-8", ".js": "application/javascript; charset=utf-8"}

    def _static(self, name):
        path = STATIC / name
        ctype = self.STATIC_TYPES.get(path.suffix)
        # faqat static/ ichidagi .css/.js fayllar (papkadan tashqariga chiqib bo'lmaydi)
        if not ctype or "/" in name or "\\" in name or not path.is_file():
            return self._json({"error": "Topilmadi"}, 404)
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while True:
                jpg = counter.jpeg()
                if jpg:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                time.sleep(0.07)
        except (ConnectionError, OSError):
            pass


def main():
    global counter, settings, bot
    DATA.mkdir(exist_ok=True)
    store.init()
    patients.init()
    checkin.init()
    settings = Settings()
    counter = PeopleCounter(settings)
    counter.start()
    bot = registry_client.RemoteBot() if registry_client.enabled() else TelegramBot()
    if isinstance(bot, registry_client.RemoteBot):
        bot.on_link_session = counter.add_link_session
    bot.start()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    print(f"Sayt ishga tushdi: http://127.0.0.1:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
