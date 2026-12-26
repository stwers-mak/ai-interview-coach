"""Small, explicit configuration surface for the local-first app."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)

BEIJING_TZ = timezone(timedelta(hours=8))
TERMINAL_STATUSES = {"completed", "failed"}
BUSY_STATUSES = {"preparing", "evaluating", "synthesizing"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def today_key() -> str:
    return datetime.now(BEIJING_TZ).strftime("%Y-%m-%d")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(slots=True)
class Settings:
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    llm_mode: str = "auto"
    timeout: float = 70.0
    max_tokens: int = 3200
    daily_limit: int = 120
    pipeline_mode: str = "classic"
    max_session_llm_calls: int = 40
    soft_session_llm_calls: int = 30
    db_path: Path = BASE_DIR / "data" / "interview.db"

    @classmethod
    def from_env(cls) -> "Settings":
        raw_db = os.getenv("INTERVIEW_DB_PATH", str(BASE_DIR / "data" / "interview.db"))
        return cls(
            api_key=os.getenv("LLM_API_KEY", "").strip(),
            base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip().rstrip("/"),
            model=os.getenv("LLM_MODEL", "deepseek-chat").strip(),
            llm_mode=os.getenv("LLM_MODE", "auto").strip().lower(),
            timeout=_env_float("LLM_TIMEOUT", 70.0),
            max_tokens=_env_int("LLM_MAX_TOKENS", 3200),
            daily_limit=max(1, _env_int("DAILY_LLM_LIMIT", 120)),
            pipeline_mode=("adaptive" if os.getenv("INTERVIEW_PIPELINE", "classic").strip().lower() == "adaptive" else "classic"),
            max_session_llm_calls=max(8, _env_int("MAX_SESSION_LLM_CALLS", 40)),
            soft_session_llm_calls=max(4, _env_int("SOFT_SESSION_LLM_CALLS", 30)),
            db_path=Path(raw_db),
        )

    @property
    def wants_real(self) -> bool:
        return self.llm_mode not in {"stub", "offline", "fake"}

    @property
    def use_real(self) -> bool:
        return self.wants_real and bool(self.api_key)

    @property
    def provider_label(self) -> str:
        if self.use_real:
            return "deepseek"
        if self.wants_real and self.llm_mode == "real":
            return "stub (missing key)"
        return "stub (offline)"
