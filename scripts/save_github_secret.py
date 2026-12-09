"""Encrypt and save a GitHub Actions repository secret using libsodium SealedBox."""

from __future__ import annotations

import base64
import os
import sys

import requests
from nacl import encoding, public


def save_repo_secret(repo: str, secret_name: str, secret_value: str, gh_token: str) -> None:
    headers = {
        "Authorization": f"Bearer {gh_token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    key_url = f"https://api.github.com/repos/{repo}/actions/secrets/public-key"
    key_resp = requests.get(key_url, headers=headers, timeout=20)
    key_resp.raise_for_status()
    key_data = key_resp.json()

    pk = public.PublicKey(key_data["key"].encode("utf-8"), encoding.Base64Encoder())
    sealed = public.SealedBox(pk).encrypt(secret_value.encode("utf-8"))
    encrypted_value = base64.b64encode(sealed).decode("ascii")

    put_url = f"https://api.github.com/repos/{repo}/actions/secrets/{secret_name}"
    put_resp = requests.put(
        put_url,
        headers=headers,
        json={"encrypted_value": encrypted_value, "key_id": key_data["key_id"]},
        timeout=20,
    )
    put_resp.raise_for_status()
    print(f"Successfully saved repository secret `{secret_name}` in {repo}.")


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python scripts/save_github_secret.py <SECRET_NAME> <FILE_PATH>")

    secret_name = sys.argv[1]
    file_path = sys.argv[2]
    repo = os.environ["GITHUB_REPOSITORY"]
    gh_token = os.environ.get("GH_ADMIN_PAT", "").strip()
    if not gh_token:
        raise SystemExit(
            "GH_ADMIN_PAT secret is not set. Add a Fine-Grained PAT with Secrets: Read & Write "
            "as repository secret `GH_ADMIN_PAT` so this workflow can store tokens securely."
        )

    with open(file_path, "rb") as fh:
        b64_val = base64.b64encode(fh.read()).decode("ascii")

    save_repo_secret(repo, secret_name, b64_val, gh_token)


if __name__ == "__main__":
    main()
