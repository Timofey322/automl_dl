"""Settings come from the environment. Secrets are not stored in Git."""

import os


def database_url() -> str:
    return os.environ.get("DATABASE_URL", "sqlite:///./research.db")


def jwt_secret() -> str:
    secret = os.environ.get("JWT_SECRET", "")
    if len(secret) < 16:
        raise RuntimeError("JWT_SECRET must be set and at least 16 characters")
    return secret


def jwt_minutes() -> int:
    return int(os.environ.get("JWT_EXPIRE_MINUTES", "30"))


def app_username() -> str:
    return os.environ.get("APP_USERNAME", "researcher")


def app_password() -> str:
    password = os.environ.get("APP_PASSWORD", "")
    if not password:
        raise RuntimeError("APP_PASSWORD must be set")
    return password


USER_ID = 1
USER_ROLE = "admin"
