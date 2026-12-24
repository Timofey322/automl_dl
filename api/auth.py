import hmac
from datetime import UTC, datetime, timedelta
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from api.settings import USER_ID, USER_ROLE, app_password, app_username, jwt_minutes, jwt_secret

bearer = HTTPBearer(auto_error=False)


def issue_token(username: str, password: str) -> dict:
    user_ok = hmac.compare_digest(username, app_username())
    password_ok = hmac.compare_digest(password, app_password())
    if not (user_ok and password_ok):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Неверные учётные данные")
    minutes = jwt_minutes()
    expires = datetime.now(UTC) + timedelta(minutes=minutes)
    token = jwt.encode(
        {"sub": str(USER_ID), "role": USER_ROLE, "exp": expires},
        jwt_secret(),
        algorithm="HS256",
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "user_id": USER_ID,
        "expires_in": minutes * 60,
    }


def current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> dict:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Нужен токен")
    try:
        payload = jwt.decode(credentials.credentials, jwt_secret(), algorithms=["HS256"])
        user_id = int(payload["sub"])
        role = str(payload["role"])
    except (jwt.PyJWTError, KeyError, TypeError, ValueError):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Токен недействителен") from None
    return {"id": user_id, "role": role}


def require_admin(user: Annotated[dict, Depends(current_user)]) -> dict:
    if user["role"] != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Недостаточно прав")
    return user
