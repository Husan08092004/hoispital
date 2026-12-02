"""Chiziqdan o'tishni aniqlash: istalgan burchakdagi chiziq, A/B tomonlar, KIRDI/CHIQDI.

Kamera, model va bazaga bog'liq emas — faqat geometriya va har bir kuzatuv (track) holati.
Shuning uchun alohida test qilinadi: tests/test_counting.py

Tomonlar:
    Chiziq P1 -> P2 yo'nalishida. Nuqta C uchun ishorali masofa:
        d = cross(P2 - P1, C - P1) / |P2 - P1|
    d > 0  -> "A" tomon,  d < 0 -> "B" tomon (rasm koordinatalarida, y pastga).
    |d| < o'lik zona -> hech qaysi tomon emas (chiziq ustida).
    Frontend xuddi shu formuladan foydalanadi (static/line-editor.js).

Hodisa:
    entry_side -> boshqa tomon = "in" (KIRDI), teskarisi = "out" (CHIQDI).
"""
from dataclasses import dataclass, field
import math

SIDES = ("A", "B")


def other_side(side):
    return "B" if side == "A" else "A"


@dataclass
class Decision:
    kind: str        # "count" | "cancel"
    tid: int
    direction: str   # "in" | "out" (cancel uchun: bekor qilinayotgan hodisaning yo'nalishi)
    ref: object = None  # cancel: bekor qilinadigan hodisaning identifikatori (masalan event id)


@dataclass
class _Track:
    frames: int = 0
    seen: float = 0.0
    side: str = None          # tasdiqlangan oxirgi tomon
    pending_to: str = None    # boshqa tomonga o'tish kuzatilmoqda
    pending_n: int = 0
    last_dir: str = None      # oxirgi sanalgan hodisa
    last_t: float = 0.0
    last_ref: object = None


@dataclass
class LineCrossCounter:
    min_frames: int = 3        # shuncha kadrda ko'rilmagan track sanalmaydi
    cooldown: float = 2.0      # bir track bir xil yo'nalishda shuncha soniya ichida qayta sanalmaydi
    reversal: float = 5.0      # o'tib, shuncha soniya ichida qaytsa — oldingi hodisa bekor qilinadi
    confirm_frames: int = 2    # yangi tomonda ketma-ket shuncha kadr turgandagina o'tish tasdiqlanadi
    dead_zone: float = 0.03    # chiziq atrofidagi o'lik zona, kadrning katta tomoniga nisbatan
    segment_margin: float = 0.1  # chiziq uchlaridan tashqarida shuncha (uzunlikka nisbatan) ham hisob
    lost_commit: float = 1.0   # yangi tomonga o'tib, keyin yo'qolgan track shuncha soniyadan keyin sanaladi
    forget_after: float = 10.0
    tracks: dict = field(default_factory=dict)
    _geom: tuple = None
    _key: tuple = None

    # ------------------------------------------------------------ sozlash
    def configure(self, line, entry_side, width, height):
        """line: {"x1","y1","x2","y2"} — kadrga nisbatan 0..1. Sozlama o'zgarsa holat tozalanadi."""
        key = (line["x1"], line["y1"], line["x2"], line["y2"], entry_side, width, height)
        if key == self._key:
            return
        x1, y1 = line["x1"] * width, line["y1"] * height
        x2, y2 = line["x2"] * width, line["y2"] * height
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        self._geom = (x1, y1, dx, dy, length, self.dead_zone * max(width, height)) if length >= 1 else None
        self.entry_side = entry_side
        self._key = key
        self.reset()

    def reset(self):
        self.tracks.clear()

    # ------------------------------------------------------------ geometriya
    def signed_distance(self, x, y):
        x1, y1, dx, dy, length, _ = self._geom
        return (dx * (y - y1) - dy * (x - x1)) / length

    def side_of(self, x, y):
        """'A', 'B' yoki None (o'lik zonada)."""
        if self._geom is None:
            return None
        d = self.signed_distance(x, y)
        dead = self._geom[5]
        return "A" if d > dead else "B" if d < -dead else None

    def within_segment(self, x, y):
        """Nuqtaning chiziqqa proyeksiyasi chiziq kesmasi ichidami (uchlari atrofida biroz zaxira bilan)."""
        x1, y1, dx, dy, length, _ = self._geom
        u = ((x - x1) * dx + (y - y1) * dy) / (length * length)
        return -self.segment_margin <= u <= 1 + self.segment_margin

    # ------------------------------------------------------------ asosiy
    def update(self, tid, x, y, now):
        """Track nuqtasini yangilaydi. Qaror(lar) ro'yxatini qaytaradi."""
        st = self.tracks.setdefault(tid, _Track())
        st.frames += 1
        st.seen = now
        side = self.side_of(x, y)
        if side is None:                      # chiziq ustida: holat o'zgarmaydi
            return []
        if st.side is None:                   # birinchi marta aniq tomonda ko'rindi
            st.side = side
            return []
        if side == st.side:                   # o'z tomonida — boshlangan o'tish bekor
            st.pending_to, st.pending_n = None, 0
            return []
        if not self.within_segment(x, y):     # chiziq uchini aylanib o'tdi — kesib o'tmadi
            st.side, st.pending_to, st.pending_n = side, None, 0
            return []
        if st.pending_to == side:
            st.pending_n += 1
        else:
            st.pending_to, st.pending_n = side, 1
        if st.pending_n < self.confirm_frames:
            return []
        return self._cross(tid, st, side, now)

    def expire(self, now):
        """Yo'qolgan track'lar: yangi tomonga o'tib yo'qolganlarini sanaydi, eskilarini unutadi."""
        out = []
        for tid, st in list(self.tracks.items()):
            idle = now - st.seen
            if st.pending_to and idle >= self.lost_commit:
                out += self._cross(tid, st, st.pending_to, now)
            if idle >= self.forget_after:
                del self.tracks[tid]
        return out

    def _cross(self, tid, st, to_side, now):
        from_side = st.side
        st.side, st.pending_to, st.pending_n = to_side, None, 0
        if st.frames < self.min_frames:
            return []
        direction = "in" if from_side == self.entry_side else "out"
        if st.last_dir and st.last_dir != direction and now - st.last_t <= self.reversal:
            # o'tib, darhol orqaga qaytdi: oldingi hodisa bekor
            d = Decision("cancel", tid, st.last_dir, st.last_ref)
            st.last_dir, st.last_t, st.last_ref = None, 0.0, None
            return [d]
        if st.last_dir == direction and now - st.last_t < self.cooldown:
            return []
        st.last_dir, st.last_t, st.last_ref = direction, now, None
        return [Decision("count", tid, direction)]

    # ------------------------------------------------------------ yordamchi
    def set_ref(self, tid, ref):
        """Ilova hodisani bazaga yozgach, uning id sini bog'lab qo'yadi (bekor qilish uchun)."""
        st = self.tracks.get(tid)
        if st:
            st.last_ref = ref

    def last_direction(self, tid):
        st = self.tracks.get(tid)
        return st.last_dir if st else None


# ================================================================ eshik zonasi
@dataclass
class _DoorTrack:
    frames: int = 0
    seen: float = 0.0
    origin: str = None        # birinchi ko'ringan joy: "door" | "room"
    zone: str = None          # tasdiqlangan joriy zona
    pending: str = None
    pending_n: int = 0
    room_seen: bool = False   # xona ichida tasdiqlangan holda ko'ringanmi
    entered: bool = False     # KIRDI sanalganmi
    exited: bool = False      # CHIQDI sanalganmi
    near: bool = False        # oxirgi kadrda eshik yonidami
    last_dir: str = None
    last_t: float = 0.0
    last_ref: object = None


@dataclass
class DoorZoneCounter:
    """Kamera xona ichida, eshikka qarab turadi. Foydalanuvchi eshikni to'rtburchak bilan belgilaydi.

    KIRDI  — track eshik zonasida paydo bo'lib, xona ichiga (zonadan tashqariga) o'tdi.
    CHIQDI — xonada ko'ringan track eshik zonasiga kirib, o'sha yerda yo'qoldi.
    Eshik oldidan o'tib ketgan (xona -> eshik -> xona) odam sanalmaydi.
    Kamera oldidan o'tgan, eshikni to'sgan odam (ramkasi eshikdan ancha katta) eshikda deb hisoblanmaydi.
    """
    min_frames: int = 3
    cooldown: float = 2.0
    reversal: float = 5.0        # kirib, shuncha soniya ichida chiqib ketsa — KIRDI bekor
    confirm_frames: int = 2
    margin: float = 0.04         # eshik atrofidagi o'lik zona, kadrning katta tomoniga nisbatan
    max_height: float = 1.5      # ramka balandligi eshik balandligidan shuncha marta katta bo'lsa — kamera oldida
    lost_commit: float = 1.0
    forget_after: float = 10.0
    tracks: dict = field(default_factory=dict)
    _rect: tuple = None
    _key: tuple = None

    def configure(self, door, width, height):
        key = (door["x1"], door["y1"], door["x2"], door["y2"], width, height)
        if key == self._key:
            return
        self._rect = (door["x1"] * width, door["y1"] * height, door["x2"] * width, door["y2"] * height,
                      self.margin * max(width, height))
        self._key = key
        self.reset()

    def reset(self):
        self.tracks.clear()

    def classify(self, x1, y1, x2, y2):
        """(zona, eshik yonidami): zona = "door" | "room" | None (o'lik zonada).

        Odamning joyi uning OYOG'I (ramkaning pastki o'rtasi) bo'yicha: eshikda turgan odamning oyog'i
        ostonada; xonaga kirib kameraga yaqinlashgan sari oyog'i tasvirda ostonadan pastga tushadi.
        (Markaz bo'yicha bo'lsa, kameraga to'g'ri yurgan odam doim "eshikda" ko'rinib qolardi.)"""
        dx1, dy1, dx2, dy2, m = self._rect
        fx, fy = (x1 + x2) / 2, y2
        if (y2 - y1) > self.max_height * (dy2 - dy1):       # kamera oldida, eshikni to'sib turibdi
            return "room", False
        inside = dx1 <= fx <= dx2 and dy1 <= fy <= dy2
        near = dx1 - m <= fx <= dx2 + m and dy1 - m <= fy <= dy2 + m
        return ("door" if inside else "room" if not near else None), near

    def update(self, tid, box, now):
        if self._rect is None:
            return []
        st = self.tracks.setdefault(tid, _DoorTrack())
        st.frames += 1
        st.seen = now
        zone, st.near = self.classify(*box)
        if st.origin is None:
            st.origin = "door" if st.near else "room"
            st.zone = st.origin
            st.room_seen = st.origin == "room"
            return []
        if zone is None or zone == st.zone:
            st.pending, st.pending_n = None, 0
            return []
        if st.pending == zone:
            st.pending_n += 1
        else:
            st.pending, st.pending_n = zone, 1
        if st.pending_n < self.confirm_frames:
            return []
        st.zone, st.pending, st.pending_n = zone, None, 0
        if zone == "room":
            st.room_seen = True
            if st.origin == "door" and not st.entered and st.frames >= self.min_frames:
                st.entered = True
                return self._decide(tid, st, "in", now)
        return []

    def expire(self, now):
        out = []
        for tid, st in list(self.tracks.items()):
            idle = now - st.seen
            if (idle >= self.lost_commit and not st.exited and st.room_seen and st.frames >= self.min_frames
                    and (st.zone == "door" or st.near)):
                st.exited = True
                out += self._decide(tid, st, "out", now)
            if idle >= self.forget_after:
                del self.tracks[tid]
        return out

    def _decide(self, tid, st, direction, now):
        if st.last_dir and st.last_dir != direction and now - st.last_t <= self.reversal:
            d = Decision("cancel", tid, st.last_dir, st.last_ref)
            st.last_dir, st.last_t, st.last_ref = None, 0.0, None
            return [d]
        if st.last_dir == direction and now - st.last_t < self.cooldown:
            return []
        st.last_dir, st.last_t, st.last_ref = direction, now, None
        return [Decision("count", tid, direction)]

    def set_ref(self, tid, ref):
        st = self.tracks.get(tid)
        if st:
            st.last_ref = ref

    def last_direction(self, tid):
        st = self.tracks.get(tid)
        return st.last_dir if st else None


# ================================================================ eshikni avtomatik o'rganish
def _quantile(vals, q):
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def box_iou(a, b):
    """Ikki {x1,y1,x2,y2} to'rtburchakning ustma-ust tushish ulushi (0..1)."""
    ix = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    inter = ix * iy
    area = lambda r: (r["x2"] - r["x1"]) * (r["y2"] - r["y1"])  # noqa: E731
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


class DoorLearner:
    """Eshikni odamlar qayerda paydo bo'lib, qayerda g'oyib bo'lishidan o'rganadi.

    Har bir tugagan track (yo'l) uchun boshlanish ("birth") va tugash ("death") nuqtalari yig'iladi.
    Eshik — ikkalasi ham eng zich to'plangan joy. Koordinatalar kadrga nisbatan 0..1.
    Shovqin filtrlari: kam kadr, kam harakat (o'tirgan odam), kadr chetidan chiqish, kameraga juda yaqin.
    """
    WINDOW = 400          # oxirgi shuncha nuqta saqlanadi (kamera surilsa eski ma'lumot chiqib ketadi)
    MIN_SUPPORT = 12      # eshik to'plamida kamida shuncha nuqta
    MIN_EACH = 4          # ... ulardan kamida shuncha "paydo bo'lish" va shuncha "g'oyib bo'lish"
    MIN_FRACTION = 0.3    # barcha nuqtalarning kamida shuncha ulushi eshikda
    MIN_FRAMES = 8
    MIN_DURATION = 1.0
    MIN_PATH = 0.10       # yo'l uzunligi (kadr balandligiga nisbatan): o'tirgan odamlar chiqib ketadi
    EDGE = 0.012          # ramka kadr chetiga shuncha yaqin bo'lsa — kadrdan chiqish/kirish, eshik emas
    MAX_BOX_H = 0.85      # kameraga juda yaqin odam
    RADIUS = 0.08         # zichlik radiusi
    CLUSTER = 0.12        # eshik to'plami radiusi

    def __init__(self, events=None, aspect=16 / 9):
        self.events = list(events or [])[-self.WINDOW:]
        self.aspect = aspect

    # ------------------------------------------------------------ yig'ish
    def _edge(self, b):
        return (b[0] < self.EDGE or b[2] > 1 - self.EDGE or b[3] > 1 - self.EDGE
                or (b[3] - b[1]) > self.MAX_BOX_H)

    def _center(self, b):
        return ((b[0] + b[2]) / 2 * self.aspect, (b[1] + b[3]) / 2)

    def valid(self, samples):
        if len(samples) < self.MIN_FRAMES or samples[-1][0] - samples[0][0] < self.MIN_DURATION:
            return False
        path, prev = 0.0, self._center(samples[0][1])
        for _, b in samples[1:]:
            c = self._center(b)
            path += math.hypot(c[0] - prev[0], c[1] - prev[1])
            prev = c
        return path >= self.MIN_PATH

    def observe(self, samples):
        """samples: [(vaqt, (x1, y1, x2, y2))] — bitta tugagan track. Qo'shildimi?"""
        if not self.valid(samples):
            return False
        added = False
        for kind, (t, b) in (("birth", samples[0]), ("death", samples[-1])):
            if self._edge(b):
                continue
            self.events.append({"k": kind, "t": round(t, 1), "b": [round(float(v), 4) for v in b]})
            added = True
        self.events = self.events[-self.WINDOW:]
        return added

    def reset(self):
        self.events = []

    # ------------------------------------------------------------ baholash
    def estimate(self):
        pts = [(self._center(e["b"]), e) for e in self.events]
        empty = {"ready": False, "door": None, "support": 0, "births": 0, "deaths": 0,
                 "fraction": 0.0, "confidence": 0.0, "progress": 0.0, "total": len(pts)}
        if not pts:
            return empty

        def near(c, r):
            return [p for p in pts if math.hypot(p[0][0] - c[0], p[0][1] - c[1]) <= r]

        # eng zich nuqta, so'ng markazni ikki marta aniqlashtirish (mean-shift)
        center = max((p[0] for p in pts), key=lambda c: len(near(c, self.RADIUS)))
        for _ in range(2):
            m = near(center, self.CLUSTER)
            center = (sum(p[0][0] for p in m) / len(m), sum(p[0][1] for p in m) / len(m))
        members = [p[1] for p in near(center, self.CLUSTER)]
        births = sum(e["k"] == "birth" for e in members)
        deaths = len(members) - births
        fraction = len(members) / len(pts)
        ready = (len(members) >= self.MIN_SUPPORT and births >= self.MIN_EACH and deaths >= self.MIN_EACH
                 and fraction >= self.MIN_FRACTION)
        progress = min(1.0, len(members) / self.MIN_SUPPORT, births / self.MIN_EACH, deaths / self.MIN_EACH)
        confidence = min(1.0, len(members) / (2 * self.MIN_SUPPORT)) * 0.5 + min(1.0, fraction) * 0.5
        return {"ready": ready, "door": self._door(members) if len(members) >= 3 else None,
                "support": len(members), "births": births, "deaths": deaths, "fraction": round(fraction, 2),
                "confidence": round(confidence, 2), "progress": round(progress, 2), "total": len(pts)}

    @staticmethod
    def _door(members):
        bs = [e["b"] for e in members]
        cxs = [(b[0] + b[2]) / 2 for b in bs]
        bw = _quantile([b[2] - b[0] for b in bs], 0.5)
        x1 = _quantile(cxs, 0.1) - 0.6 * bw
        x2 = _quantile(cxs, 0.9) + 0.6 * bw
        y1 = _quantile([b[1] for b in bs], 0.25) - 0.03
        y2 = _quantile([b[3] for b in bs], 0.75) + 0.02
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
        if x2 - x1 < 0.05:
            c = (x1 + x2) / 2
            x1, x2 = max(0.0, c - 0.025), min(1.0, c + 0.025)
        if y2 - y1 < 0.1:
            c = (y1 + y2) / 2
            y1, y2 = max(0.0, c - 0.05), min(1.0, c + 0.05)
        return {"x1": round(x1, 4), "y1": round(y1, 4), "x2": round(x2, 4), "y2": round(y2, 4)}


def replay_tracks(door, tracks, width, height):
    """O'rganish paytida o'tgan odamlarni topilgan eshik bilan qayta hisoblaydi.
    tracks: {tid: [(vaqt, (x1, y1, x2, y2) 0..1)]}  ->  [(vaqt, "in"/"out", tid)] (bekor qilinganlarsiz)."""
    out = []
    for tid, samples in tracks.items():
        if not samples:
            continue
        c = DoorZoneCounter()
        c.configure(door, width, height)
        evs = []
        for t, b in samples:
            px = (b[0] * width, b[1] * height, b[2] * width, b[3] * height)
            evs += [(t, d) for d in c.update(tid, px, t)]
        end = samples[-1][0] + c.lost_commit + 0.01
        evs += [(end, d) for d in c.expire(end)]
        kept = []
        for t, d in evs:
            if d.kind == "count":
                kept.append((t, d.direction, tid))
            elif kept:
                kept.pop()               # bekor qilish oxirgi hodisani o'chiradi
        out += kept
    return sorted(out, key=lambda e: e[0])


# ---------------------------------------------------------------- sozlamalar
DEFAULT_LINE = {"x1": 0.5, "y1": 0.08, "x2": 0.5, "y2": 0.92}
DEFAULT_DOOR = {"x1": 0.4, "y1": 0.15, "x2": 0.6, "y2": 0.85}
MODES = ("door", "line")
DOOR_SOURCES = ("auto", "manual")


def validate_door(door):
    try:
        d = {k: float(door[k]) for k in ("x1", "y1", "x2", "y2")}
    except (KeyError, TypeError, ValueError):
        raise ValueError("Eshik noto'g'ri belgilangan")
    if not all(0.0 <= v <= 1.0 and math.isfinite(v) for v in d.values()):
        raise ValueError("Eshik kadr ichida bo'lishi kerak")
    d["x1"], d["x2"] = sorted((d["x1"], d["x2"]))
    d["y1"], d["y2"] = sorted((d["y1"], d["y2"]))
    if d["x2"] - d["x1"] < 0.03 or d["y2"] - d["y1"] < 0.05:
        raise ValueError("Eshik juda kichik belgilangan")
    return {k: round(v, 4) for k, v in d.items()}


def validate_line(line):
    try:
        clean = {k: float(line[k]) for k in ("x1", "y1", "x2", "y2")}
    except (KeyError, TypeError, ValueError):
        raise ValueError("Chiziq noto'g'ri berilgan")
    if not all(0.0 <= v <= 1.0 and math.isfinite(v) for v in clean.values()):
        raise ValueError("Chiziq kadr ichida bo'lishi kerak")
    if math.hypot(clean["x2"] - clean["x1"], clean["y2"] - clean["y1"]) < 0.05:
        raise ValueError("Chiziq juda qisqa")
    return {k: round(v, 4) for k, v in clean.items()}


def legacy_to_line(orientation, position, invert):
    """Eski {orientation, position, invert} sozlamasini yangi {line, entry_side} ga o'tkazadi.

    Eskida: odam 'in_side' tomonga o'tsa KIRDI; in_side = +1 (o'ng/past) yoki invert bo'lsa -1.
    Kirish tomoni (odam qayerdan keladi) — in_side ning teskarisi.
    """
    p = min(0.9, max(0.1, float(position)))
    if orientation == "horizontal":
        line = {"x1": 0.05, "y1": p, "x2": 0.95, "y2": p}       # A = past, B = yuqori
        entry = "A" if invert else "B"
    else:
        line = {"x1": p, "y1": 0.05, "x2": p, "y2": 0.95}       # A = chap, B = o'ng
        entry = "B" if invert else "A"
    return line, entry
