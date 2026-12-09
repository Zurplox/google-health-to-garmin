"""One-time local OAuth 2.0 bootstrap for Google Health API v4."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bridge.config import GOOGLE_HEALTH_SCOPES, load_config  # noqa: E402


def main() -> None:
    cfg = load_config(ROOT)
    client_secret_file = ROOT / "client_secret.json"

    if client_secret_file.exists():
        flow = InstalledAppFlow.from_client_secrets_file(
            str(client_secret_file), scopes=GOOGLE_HEALTH_SCOPES
        )
    elif cfg.google_client_id and cfg.google_client_secret:
        client_config = {
            "installed": {
                "client_id": cfg.google_client_id,
                "client_secret": cfg.google_client_secret,
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
                "redirect_uris": ["http://localhost"],
            }
        }
        flow = InstalledAppFlow.from_client_config(
            client_config, scopes=GOOGLE_HEALTH_SCOPES
        )
    else:
        raise SystemExit(
            "Provide either client_secret.json in the repo root or set "
            "GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in .env."
        )

    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
    cfg.google_token_path.parent.mkdir(parents=True, exist_ok=True)
    token_json = creds.to_json()
    cfg.google_token_path.write_text(token_json, encoding="utf-8")

    b64 = base64.b64encode(token_json.encode("utf-8")).decode("ascii")
    print(f"\nSaved Google Health OAuth token to: {cfg.google_token_path}")
    print("\nFor GitHub Actions, save this value as secret `GOOGLE_TOKEN_B64`:\n")
    print(b64)


if __name__ == "__main__":
    main()
