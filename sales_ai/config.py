"""All settings come from environment variables (.env) and campaign.toml."""
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


def _flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name, "").strip().lower()
    return default if not value else value in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # Claude
    anthropic_api_key: str = ""
    claude_model: str = "claude-haiku-5-5"
    claude_timeout: float = 8.0  # Twilio gives up on a webhook after about 15 s
    # Twilio
    twilio_sid: str = ""
    twilio_token: str = ""
    twilio_number: str = ""
    public_base_url: str = ""
    voice: str = "Google.en-US-Chirp3-HD-Aoede"
    speech_language: str = "en-US"
    # Live conversation: interruptions, natural turn-taking and an expressive voice
    live_conversation: bool = False
    live_voice_provider: str = "ElevenLabs"
    live_voice: str = "UgBBYS2sOqTuMpoF3BR0-v4"
    max_live_turns: int = 30
    # Calling rules
    allowed_numbers: list[str] = field(default_factory=list)  # empty = nobody, "*" = any
    auto_dial: bool = False
    max_concurrent_calls: int = 2
    calls_per_second: float = 1.0  # Twilio's own limit applies on top
    call_start_hour: int = 10
    call_end_hour: int = 18
    timezone: str = "Asia/Kolkata"
    default_region: str = "IN"
    max_attempts: int = 3
    max_turns: int = 12
    # Follow-up
    hubspot_token: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = ""
    # App
    admin_password: str = ""
    db_path: str = str(ROOT / "sales_ai.db")
    run_worker: bool = True
    campaign: dict = field(default_factory=dict)

    @property
    def phone_enabled(self) -> bool:
        return all([self.twilio_sid, self.twilio_token, self.twilio_number, self.public_base_url])

    @property
    def email_enabled(self) -> bool:
        return bool(self.smtp_host and self.smtp_from)

    def validate(self) -> None:
        if self.public_base_url and not self.admin_password:
            raise RuntimeError(
                "PUBLIC_BASE_URL is set, so the dashboard can be reached from the internet. "
                "Set ADMIN_PASSWORD in .env first."
            )
        if self.public_base_url and not self.public_base_url.startswith("https://"):
            raise RuntimeError("PUBLIC_BASE_URL must start with https://")


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    env = os.environ.get
    with open(env("CAMPAIGN_FILE") or ROOT / "campaign.toml", "rb") as f:
        campaign = tomllib.load(f)
    s = Settings(
        anthropic_api_key=env("ANTHROPIC_API_KEY", ""),
        claude_model=env("CLAUDE_MODEL") or "claude-haiku-5-5",
        twilio_sid=env("TWILIO_ACCOUNT_SID", ""),
        twilio_token=env("TWILIO_AUTH_TOKEN", ""),
        twilio_number=env("TWILIO_PHONE_NUMBER", ""),
        public_base_url=env("PUBLIC_BASE_URL", "").rstrip("/"),
        voice=env("TWILIO_VOICE") or "Google.en-US-Chirp3-HD-Aoede",
        speech_language=env("SPEECH_LANGUAGE") or "en-US",
        live_conversation=_flag("LIVE_CONVERSATION"),
        live_voice_provider=env("LIVE_VOICE_PROVIDER") or "ElevenLabs",
        live_voice=env("LIVE_VOICE") or "UgBBYS2sOqTuMpoF3BR0-v4",
        allowed_numbers=[n.strip() for n in env("ALLOWED_NUMBERS", "").split(",") if n.strip()],
        auto_dial=_flag("AUTO_DIAL"),
        max_concurrent_calls=max(1, int(env("MAX_CONCURRENT_CALLS") or 2)),
        calls_per_second=max(0.1, float(env("CALLS_PER_SECOND") or 1)),
        call_start_hour=int(env("CALL_START_HOUR") or 10),
        call_end_hour=int(env("CALL_END_HOUR") or 18),
        timezone=env("TIMEZONE") or "Asia/Kolkata",
        default_region=env("DEFAULT_REGION") or "IN",
        hubspot_token=env("HUBSPOT_TOKEN", ""),
        smtp_host=env("SMTP_HOST", ""),
        smtp_port=int(env("SMTP_PORT") or 587),
        smtp_user=env("SMTP_USER", ""),
        smtp_password=env("SMTP_PASSWORD", ""),
        smtp_from=env("SMTP_FROM", ""),
        admin_password=env("ADMIN_PASSWORD", ""),
        db_path=env("DB_PATH") or str(ROOT / "sales_ai.db"),
        campaign=campaign,
    )
    s.validate()
    return s
