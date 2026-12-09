"""One-time local Garmin Connect login (with MFA + curl_cffi TLS impersonation)."""

from __future__ import annotations

import base64
import getpass
import sys
from pathlib import Path

from garminconnect import Garmin

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bridge.config import load_config  # noqa: E402


def _prompt_mfa() -> str:
    return input("Enter Garmin Connect MFA code: ").strip()


def main() -> None:
    cfg = load_config(ROOT)
    email = cfg.garmin_email or input("Garmin Connect email: ").strip()
    password = cfg.garmin_password or getpass.getpass("Garmin Connect password: ")

    cfg.garmin_token_dir.mkdir(parents=True, exist_ok=True)
    client = Garmin(
        email=email,
        password=password,
        is_cn=cfg.garmin_is_cn,
        prompt_mfa=_prompt_mfa,
    )
    client.login(str(cfg.garmin_token_dir))

    token_file = cfg.garmin_token_dir / "garmin_tokens.json"
    if not token_file.exists():
        raise SystemExit(f"Login succeeded but expected token file was not found at {token_file}")

    b64 = base64.b64encode(token_file.read_bytes()).decode("ascii")
    print(f"\nSaved Garmin Connect session tokens to: {token_file}")
    print("\nFor GitHub Actions, save this value as secret `GARMIN_TOKENS_B64`:\n")
    print(b64)


if __name__ == "__main__":
    main()
