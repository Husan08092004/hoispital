"""Web app (telefon kamerasi) rasmlaridan yuz izi olish.

Klinika kamerasi (faces.py) bilan AYNAN bir xil modellar va normalizatsiya ishlatiladi — YuNet + SFace,
alignCrop, L2-normal 128 son. Shuning uchun bu iz bilan kamera odamni taniy oladi.
Rasmlar hech qayerga saqlanmaydi: faqat xotirada ishlanadi, natijada faqat iz qoladi.
"""
import threading
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parent / "models"

MAX_IMAGES = 6
MAX_IMAGE_BYTES = 600 * 1024
MAX_SIDE = 720          # kattaroq rasm shu o'lchamga kichraytiriladi
MIN_FACE = 90           # piksel (kichraytirilgandan keyin): selfi yaqindan olinadi, kichik yuz — yomon kadr
SAME_PERSON = 0.55      # har bir kadr izi o'rtachaga kamida shuncha yaqin bo'lsin (kadrlar orasida odam almashmasin)


class FaceError(ValueError):
    """Foydalanuvchiga ko'rsatiladigan tushunarli xato."""


_lock = threading.Lock()   # cv2 modellari thread-safe emas; VPS'da 1 CPU — navbat bilan ishlaymiz
_models = None


def _load():
    global _models
    if _models is None:
        det = cv2.FaceDetectorYN.create(
            str(MODELS / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.85, 0.3, 50)
        rec = cv2.FaceRecognizerSF.create(str(MODELS / "face_recognition_sface_2021dec.onnx"), "")
        _models = (det, rec)
    return _models


def _frontal(f):
    """faces.FaceAnalyzer._frontal bilan bir xil: ko'zlar orasi yetarli, burun o'rtada."""
    fw = f[2]
    rex, lex, nx = f[4], f[6], f[8]
    eye = abs(lex - rex)
    return eye >= 0.3 * fw and abs(nx - (rex + lex) / 2) < 0.25 * eye


def _decode(data):
    if len(data) > MAX_IMAGE_BYTES:
        raise FaceError("Rasm juda katta")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FaceError("Rasmni o'qib bo'lmadi")
    k = min(1.0, MAX_SIDE / max(img.shape[:2]))
    if k < 1:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return img


def _frame_embedding(det, rec, img):
    """(iz, sabab). Iz bo'lmasa sabab — nima uchun kadr yaramadi."""
    det.setInputSize((img.shape[1], img.shape[0]))
    _, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return None, "no_face"
    big = [f for f in faces if min(f[2], f[3]) >= MIN_FACE * 0.6]
    if len(big) > 1:
        return None, "many_faces"
    f = max(faces, key=lambda r: r[2] * r[3])
    if min(f[2], f[3]) < MIN_FACE:
        return None, "too_small"
    if not _frontal(f):
        return None, "not_frontal"
    v = rec.feature(rec.alignCrop(img, f)).flatten().astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9), None


# ------------------------------------------------------------------ bosh holati (Face ID uslubi)
# YuNet 5 nuqtasi: [4,5] o'ng ko'z, [6,7] chap ko'z, [8,9] burun, [10,11] / [12,13] og'iz burchaklari.
# yaw  = burunning ko'zlar o'rtasidan gorizontal siljishi / ko'zlar orasi (rasm koordinatasida, oynasiz).
#        Odam O'Z o'ng tomoniga burilsa burun rasmda chapga siljiydi -> yaw kamayadi.
# pitch = burunning ko'z chizig'idan og'iz chizig'igacha bo'lgan nisbiy o'rni. Tepaga qarasa kamayadi.
YAW_TURN = 0.22      # ~20°: shu qadar o'ng/chapga burilsa hisoblanadi (boshlang'ich holatga nisbatan)
PITCH_TURN = 0.09    # tepaga/pastga
CENTER_YAW = 0.15    # "to'g'ri qaragan" deb hisoblash chegarasi
DIRECTIONS = ("right", "left", "up", "down")


def _pose(f):
    rex, rey, lex, ley, nx, ny = f[4], f[5], f[6], f[7], f[8], f[9]
    mx, my = (f[10] + f[12]) / 2, (f[11] + f[13]) / 2
    ex, ey = (rex + lex) / 2, (rey + ley) / 2
    eye = max(float(np.hypot(lex - rex, ley - rey)), 1e-6)
    span = max(float(my - ey), 1e-6)
    return float((nx - ex) / eye), float((ny - ey) / span)


def _detect(det, img):
    det.setInputSize((img.shape[1], img.shape[0]))
    _, faces = det.detect(img)
    return [] if faces is None else list(faces)


def pose_of(data):
    """Bitta kichik kadr uchun: yuzlar soni va (bitta bo'lsa) holati. Web app har ~0.3 s chaqiradi."""
    img = _decode(data)
    h, w = img.shape[:2]
    with _lock:
        det, _ = _load()
        faces = _detect(det, img)
    big = [f for f in faces if f[2] >= 0.12 * w]
    if not faces:
        return {"faces": 0}
    if len(big) > 1:
        return {"faces": len(big)}
    f = max(faces, key=lambda r: r[2] * r[3])
    yaw, pitch = _pose(f)
    return {"faces": 1, "yaw": round(yaw, 3), "pitch": round(pitch, 3),
            "size": round(float(f[2]) / w, 3),
            "cx": round(float(f[0] + f[2] / 2) / w, 3), "cy": round(float(f[1] + f[3] / 2) / h, 3)}


def direction_ok(direction, yaw, pitch, yaw0, pitch0, slack=1.0):
    dy, dp = yaw - yaw0, pitch - pitch0
    return {"right": dy <= -YAW_TURN * slack, "left": dy >= YAW_TURN * slack,
            "up": dp <= -PITCH_TURN * slack, "down": dp >= PITCH_TURN * slack}[direction]


def embedding_guided(front, poses):
    """Face ID uslubidagi ro'yxatga olish.
    front — to'g'ri qaragan kadrlar (iz shulardan olinadi); poses — {"right"|"left"|"up"|"down": kadr}.
    Har bir burilish serverda qayta tekshiriladi: yuz bitta, o'sha odam va bosh haqiqatan shu tomonga burilgan.
    Bu oddiy jonlilik tekshiruvi ham: bitta qotgan rasm bilan o'tib bo'lmaydi."""
    if not 2 <= len(front) <= 4:
        raise FaceError("To'g'ri qaragan kadrlar yetarli emas")
    if set(poses) != set(DIRECTIONS):
        raise FaceError("Barcha tomonga burilish kerak")
    front_imgs = [_decode(b) for b in front]
    pose_imgs = {d: _decode(b) for d, b in poses.items()}
    embs, base, reasons = [], [], []
    with _lock:
        det, rec = _load()
        for img in front_imgs:
            e, why = _frame_embedding(det, rec, img)
            if e is None:
                reasons.append(why)
                continue
            faces = _detect(det, img)
            base.append(_pose(max(faces, key=lambda r: r[2] * r[3])))
            embs.append(e)
        if len(embs) < 2:
            why = max(set(reasons), key=reasons.count) if reasons else "no_face"
            raise FaceError(REASONS[why])
        mean = np.mean(embs, axis=0)
        mean /= np.linalg.norm(mean) + 1e-9
        if any(float(np.dot(e, mean)) < SAME_PERSON for e in embs):
            raise FaceError("Kadrlarda turli odamlar chiqdi. Qaytadan urinib ko'ring.")
        yaw0 = float(np.mean([b[0] for b in base]))
        pitch0 = float(np.mean([b[1] for b in base]))
        side_embs = []
        for d, img in pose_imgs.items():
            faces = _detect(det, img)
            if not faces:
                raise FaceError("Burilgan holatda yuz ko'rinmadi. Qaytadan, sekinroq buriling.")
            f = max(faces, key=lambda r: r[2] * r[3])
            if not direction_ok(d, *_pose(f), yaw0, pitch0, slack=0.85):
                raise FaceError("Bosh burilishi tasdiqlanmadi. Qaytadan urinib ko'ring.")
            v = rec.feature(rec.alignCrop(img, f)).flatten().astype(np.float32)
            v /= np.linalg.norm(v) + 1e-9
            if float(np.dot(v, mean)) < 0.30:
                raise FaceError("Burilish paytida boshqa odam chiqdi. Kadrda faqat siz bo'ling.")
            side_embs.append(v)
    # Kamera eshik ustida turadi — bemor yuzini biroz burchak ostida ko'radi. Yon kadrlarni
    # kichik og'irlik bilan qo'shamiz: asosiy iz to'g'ri kadrlardan, lekin burchaklarga chidamliroq.
    full = mean * len(embs) + 0.5 * np.sum([v for v in side_embs if float(np.dot(v, mean)) >= 0.5] or
                                           [np.zeros(128, np.float32)], axis=0)
    full /= np.linalg.norm(full) + 1e-9
    return full.astype(np.float32), len(embs) + len(side_embs)


REASONS = {
    "no_face": "Yuz topilmadi. Yorug'roq joyda, kameraga to'g'ri qarang.",
    "many_faces": "Kadrda faqat siz bo'lishingiz kerak.",
    "too_small": "Telefonni yaqinroq tuting — yuzingiz ramkani to'ldirsin.",
    "not_frontal": "Kameraga to'g'ri qarang, boshingizni burmang.",
}


def embedding_from_images(images, min_good=None):
    """images — JPEG/PNG baytlar ro'yxati. L2-normal o'rtacha iz va ishlatilgan kadrlar sonini qaytaradi.
    Kamida `min_good` (standart: 3 yoki rasmlar soni, qaysi kichik bo'lsa) yaroqli kadr kerak."""
    if not images:
        raise FaceError("Rasm yuborilmadi")
    if len(images) > MAX_IMAGES:
        raise FaceError("Rasmlar juda ko'p")
    need = min_good if min_good is not None else min(3, len(images))
    decoded = [_decode(b) for b in images]
    embs, reasons = [], []
    with _lock:
        det, rec = _load()
        for img in decoded:
            e, why = _frame_embedding(det, rec, img)
            if e is None:
                reasons.append(why)
            else:
                embs.append(e)
    if len(embs) < need:
        why = max(set(reasons), key=reasons.count) if reasons else "no_face"
        raise FaceError(REASONS[why])
    mean = np.mean(embs, axis=0)
    mean /= np.linalg.norm(mean) + 1e-9
    if any(float(np.dot(e, mean)) < SAME_PERSON for e in embs):
        raise FaceError("Kadrlarda turli odamlar chiqdi. Qaytadan, faqat o'zingiz turib urinib ko'ring.")
    return mean.astype(np.float32), len(embs)
