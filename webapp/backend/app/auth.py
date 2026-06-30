from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi import Header, HTTPException

from .settings import get_settings


_TOKENS: dict[str, dict] = {}


def _get_demo_users() -> dict[str, dict[str, str]]:
    """
    Demo users for local/testing login.

    Notes:
    - This is still demo authentication, not production auth.
    - Passwords are plain text because this is only for a local/demo app.
    - Each account uses a different email, so chat sessions/messages stay separated
      by user_email in SQLite.
    """
    settings = get_settings()

    users = {
        settings.DEMO_EMAIL.strip().lower(): {
            "password": settings.DEMO_PASSWORD,
            "name": settings.DEMO_NAME,
        },
        "test1@local": {
            "password": "test123",
            "name": "Test User 1",
        },
        "test2@local": {
            "password": "test234",
            "name": "Test User 2",
        },
        "doctor@local": {
            "password": "doctor123",
            "name": "Doctor Demo",
        },
    }

    return users


def login_demo(email: str, password: str) -> dict:
    normalized_email = (email or "").strip().lower()
    users = _get_demo_users()

    user = users.get(normalized_email)

    if not user or password != user["password"]:
        raise HTTPException(status_code=401, detail="Sai email hoặc mật khẩu demo.")

    token = str(uuid4())
    _TOKENS[token] = {
        "email": normalized_email,
        "name": user["name"],
        "expires_at": datetime.now(timezone.utc) + timedelta(hours=24),
    }

    return {
        "access_token": token,
        "token_type": "Bearer",
        "user": {
            "email": normalized_email,
            "name": user["name"],
        },
    }


def require_user(authorization: str | None = Header(default=None)) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Thiếu token.")

    token = authorization.replace("Bearer ", "").strip()
    record = _TOKENS.get(token)

    if not record:
        raise HTTPException(status_code=401, detail="Token không hợp lệ.")

    if record["expires_at"] < datetime.now(timezone.utc):
        _TOKENS.pop(token, None)
        raise HTTPException(status_code=401, detail="Token hết hạn.")

    return {
        "email": record["email"],
        "name": record["name"],
    }
