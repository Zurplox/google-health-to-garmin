"""Persistent deduplication state for synced Google Health records."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class SyncState:
    """Tracks synced Google Health data point IDs to prevent duplicates in Garmin Connect."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._data: dict[str, Any] = {
            "last_sync_utc": None,
            "synced": {
                "exercises": {},
                "sleep": {},
                "weight": {},
                "hydration": {},
                "blood_pressure": {},
            },
        }
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        self._data["last_sync_utc"] = loaded.get("last_sync_utc")
        synced = loaded.get("synced", {})
        for bucket in ("exercises", "sleep", "weight", "hydration", "blood_pressure"):
            self._data["synced"][bucket] = dict(synced.get(bucket, {}))

    def is_synced(self, bucket: str, record_id: str) -> bool:
        return record_id in self._data["synced"].get(bucket, {})

    def mark_synced(self, bucket: str, record_id: str, metadata: dict[str, Any] | None = None) -> None:
        if bucket not in self._data["synced"]:
            self._data["synced"][bucket] = {}
        self._data["synced"][bucket][record_id] = {
            "synced_at": datetime.now(timezone.utc).isoformat(),
            **(metadata or {}),
        }

    def touch_last_sync(self) -> None:
        self._data["last_sync_utc"] = datetime.now(timezone.utc).isoformat()

    @property
    def last_sync_utc(self) -> str | None:
        return self._data.get("last_sync_utc")

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(self._data, fh, indent=2, sort_keys=True)
        tmp.replace(self.path)
