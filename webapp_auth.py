"""Telegram Mini App `initData` imzosini tekshirish.

https://core.telegram.org/bots/webapps#validating-data-received-via-the-mini-app
secret = HMAC_SHA256(key="WebAppData", msg=bot_token); hash = HMAC_SHA256(secret, data_check_string).
Shu tekshiruvsiz istalgan odam boshqaning telegram id'si bilan so'rov yubora olardi.
"""
import hashlib
import hmac
import json
import time
from urllib.parse import parse_qsl

MAX_AGE = 24 * 3600   # initData shundan eski bo'lsa qabul qilinmaydi


class AuthError(ValueError):
    pass


def verify(init_data, bot_token, now=None, max_age=MAX_AGE):
    """To'g'ri bo'lsa Telegram foydalanuvchisi (dict, kamida "id") qaytaradi, aks holda AuthError."""
    if not init_data or not bot_token:
        raise AuthError("Telegram ma'lumoti yo'q. Ilovani bot ichidan oching.")
    fields = dict(parse_qsl(init_data, keep_blank_values=True))
    got = fields.pop("hash", "")
    check = "\n".join(f"{k}={v}" for k, v in sorted(fields.items()))
    secret = hmac.new(b"WebAppData", bot_token.encode("utf-8"), hashlib.sha256).digest()
    expected = hmac.new(secret, check.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(got, expected):
        raise AuthError("Telegram imzosi noto'g'ri")
    try:
        auth_date = int(fields.get("auth_date", "0"))
        user = json.loads(fields.get("user", "{}"))
        uid = int(user["id"])
    except (ValueError, KeyError, TypeError):
        raise AuthError("Telegram ma'lumoti buzilgan") from None
    if (now or time.time()) - auth_date > max_age:
        raise AuthError("Sessiya eskirgan. Ilovani yopib, qayta oching.")
    user["id"] = uid
    return user


def sign(fields, bot_token):
    """Faqat testlar uchun: Telegram kabi imzolangan initData satrini yasaydi."""
    from urllib.parse import urlencode
    check = "\n".join(f"{k}={v}" for k, v in sorted(fields.items()))
    secret = hmac.new(b"WebAppData", bot_token.encode("utf-8"), hashlib.sha256).digest()
    return urlencode({**fields, "hash": hmac.new(secret, check.encode("utf-8"), hashlib.sha256).hexdigest()})
