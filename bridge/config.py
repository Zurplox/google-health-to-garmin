"""Configuration loader for the Google Health -> Garmin Connect bridge."""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

GOOGLE_HEALTH_API_BASE = "https://health.googleapis.com/v4"

# Scopes required to read workouts (including GPS/TCX), body metrics, hydration, and optional daily rollups.
GOOGLE_HEALTH_SCOPES = [
    "https://www.googleapis.com/auth/googlehealth.activity_and_fitness.readonly",
    "https://www.googleapis.com/auth/googlehealth.location.readonly",
    "https://www.googleapis.com/auth/googlehealth.health_metrics_and_measurements.readonly",
    "https://www.googleapis.com/auth/googlehealth.nutrition.readonly",
    "https://www.googleapis.com/auth/googlehealth.sleep.readonly",
]


@dataclass(frozen=True)
class BridgeConfig:
    google_token_path: Path
    garmin_token_dir: Path
    state_path: Path
    export_dir: Path
    google_client_id: str | None
    google_client_secret: str | None
    garmin_email: str | None
    garmin_password: str | None
    garmin_is_cn: bool
    data_source_family: str


def _materialize_b64_file(env_var: str, target_path: Path) -> None:
    """Decode a base64 secret into target_path if the env var is set."""
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(base64.b64decode(raw))


def load_config(base_dir: Path | None = None) -> BridgeConfig:
    """Load configuration from environment variables and optional .env file."""
    root = base_dir or Path.cwd()
    load_dotenv(root / ".env")

    google_token_path = Path(
        os.getenv("GOOGLE_TOKEN_PATH", str(root / "tokens" / "google_token.json"))
    )
    garmin_token_dir = Path(
        os.getenv("GARMIN_TOKEN_DIR", str(root / "tokens" / "garmin_tokens"))
    )
    state_path = Path(os.getenv("BRIDGE_STATE_PATH", str(root / "state.json")))
    export_dir = Path(os.getenv("BRIDGE_EXPORT_DIR", str(root / "exports")))

    # Support GitHub Actions base64-encoded secrets out of the box.
    _materialize_b64_file("GOOGLE_TOKEN_B64", google_token_path)
    _materialize_b64_file("GARMIN_TOKENS_B64", garmin_token_dir / "garmin_tokens.json")

    return BridgeConfig(
        google_token_path=google_token_path,
        garmin_token_dir=garmin_token_dir,
        state_path=state_path,
        export_dir=export_dir,
        google_client_id=os.getenv("GOOGLE_CLIENT_ID") or None,
        google_client_secret=os.getenv("GOOGLE_CLIENT_SECRET") or None,
        garmin_email=os.getenv("GARMIN_EMAIL") or None,
        garmin_password=os.getenv("GARMIN_PASSWORD") or None,
        garmin_is_cn=os.getenv("GARMIN_IS_CN", "false").lower() == "true",
        data_source_family=os.getenv(
            "GOOGLE_DATA_SOURCE_FAMILY", "users/me/dataSourceFamilies/all-sources"
        ),
    )
