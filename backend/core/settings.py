"""Application settings, read from environment variables or a local .env file."""
from __future__ import annotations

import secrets
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "backend" / "fullstack_data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "development"
    log_level: str = "INFO"
    # PostgreSQL in normal use. Without DATABASE_URL a local SQLite file is used, and
    # /api/health says so, so the fallback is never mistaken for PostgreSQL.
    database_url: str = ""
    secret_key: str = ""
    access_token_expire_minutes: int = 120
    max_upload_mb: int = 500
    max_audio_upload_mb: int = 100
    max_media_seconds: int = 1800
    keep_uploads: bool = False
    allowed_origins: str = "http://127.0.0.1:5173,http://localhost:5173"
    upload_dir: Path = ROOT / "backend" / "fullstack_uploads"
    result_dir: Path = ROOT / "backend" / "fullstack_results"

    @property
    def resolved_database_url(self) -> str:
        url = self.database_url or f"sqlite:///{(DATA_DIR / 'analysis.sqlite3').as_posix()}"
        # Use the installed psycopg 3 driver for plain postgresql:// addresses.
        for prefix in ("postgresql://", "postgres://"):
            if url.startswith(prefix):
                return "postgresql+psycopg://" + url[len(prefix):]
        return url

    @property
    def origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


def _load_secret(settings: Settings) -> str:
    """Return SECRET_KEY, or create a random one for this computer on first start."""
    if settings.secret_key:
        if len(settings.secret_key) < 32:
            raise RuntimeError("SECRET_KEY must be at least 32 characters long.")
        return settings.secret_key
    if settings.app_env == "production":
        raise RuntimeError("SECRET_KEY must be set when APP_ENV=production.")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "secret.key"
    if not path.is_file():
        path.write_text(secrets.token_urlsafe(48), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip()


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.secret_key = _load_secret(settings)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.result_dir.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return settings
