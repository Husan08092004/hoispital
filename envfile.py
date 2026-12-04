"""`.env` faylidan KEY=VALUE qatorlarini muhit o'zgaruvchilariga yuklaydi. Qo'shimcha kutubxona kerak emas.

Allaqachon o'rnatilgan o'zgaruvchini bosib o'tmaydi (setdefault), shuning uchun istalgan
modul boshida chaqirish xavfsiz va bir necha marta chaqirilsa ham zararsiz.
"""
import os
from pathlib import Path

_PATH = Path(__file__).resolve().parent / ".env"


def load():
    try:
        text = _PATH.read_text("utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())
