"""Garmin Connect client wrapper using garminconnect >= 0.3.22 (native curl_cffi auth)."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from garminconnect import Garmin

from bridge.google_health import ExerciseRecord, HydrationRecord, WeightRecord

logger = logging.getLogger(__name__)


class GarminBridgeClient:
    """Authenticates with Garmin Connect via saved tokens and uploads health records."""

    def __init__(
        self,
        token_dir: Path,
        email: str | None = None,
        password: str | None = None,
        is_cn: bool = False,
        dry_run: bool = False,
    ) -> None:
        self.token_dir = token_dir
        self.email = email
        self.password = password
        self.is_cn = is_cn
        self.dry_run = dry_run
        self._client: Garmin | None = None

    def connect(self) -> None:
        if self.dry_run:
            logger.info("[dry-run] Skipping Garmin Connect login.")
            return

        token_file = self.token_dir / "garmin_tokens.json"
        if token_file.exists():
            client = Garmin(is_cn=self.is_cn)
            client.login(str(self.token_dir))
            self._client = client
            logger.info("Authenticated with Garmin Connect using cached tokens.")
            return

        if not self.email or not self.password:
            raise RuntimeError(
                f"No cached Garmin tokens at {token_file} and GARMIN_EMAIL/GARMIN_PASSWORD not set. "
                "Run `python scripts/auth_garmin.py` once from your local machine."
            )

        self.token_dir.mkdir(parents=True, exist_ok=True)
        client = Garmin(email=self.email, password=self.password, is_cn=self.is_cn)
        client.login(str(self.token_dir))
        self._client = client
        logger.info("Authenticated with Garmin Connect and saved tokens to %s.", self.token_dir)

    def upload_exercise_tcx(self, record: ExerciseRecord, tcx_bytes: bytes) -> str:
        """Upload a TCX activity file to Garmin Connect."""
        if self.dry_run:
            logger.info(
                "[dry-run] Would upload exercise %s (%s, %s, %.0fs)",
                record.record_id,
                record.exercise_type,
                record.start_time.isoformat(),
                record.duration_seconds,
            )
            return "dry-run"

        assert self._client is not None, "Call connect() before uploading."
        with tempfile.TemporaryDirectory(prefix="gh_garmin_") as tmpdir:
            tcx_path = Path(tmpdir) / f"google_health_{record.record_id}.tcx"
            tcx_path.write_bytes(tcx_bytes)
            try:
                self._client.upload_activity(str(tcx_path))
                return "uploaded"
            except Exception as exc:
                msg = str(exc).lower()
                if "409" in msg or "duplicate" in msg or "already" in msg:
                    logger.info("Exercise %s already exists in Garmin Connect.", record.record_id)
                    return "duplicate"
                raise

    def upload_weight(self, record: WeightRecord) -> str:
        """Upload weight (and body fat % when available) to Garmin Connect."""
        ts_iso = record.timestamp.isoformat()
        if self.dry_run:
            logger.info(
                "[dry-run] Would log weight %.2f kg (body_fat=%s) at %s",
                record.weight_kg,
                record.body_fat_pct,
                ts_iso,
            )
            return "dry-run"

        assert self._client is not None, "Call connect() before uploading."
        if record.body_fat_pct is not None:
            self._client.add_body_composition(
                timestamp=ts_iso,
                weight=record.weight_kg,
                percent_fat=record.body_fat_pct,
            )
        else:
            self._client.add_weigh_in(
                weight=record.weight_kg,
                unitKey="kg",
                timestamp=ts_iso,
            )
        return "uploaded"

    def upload_hydration(self, record: HydrationRecord) -> str:
        """Upload a hydration entry (ml) to Garmin Connect."""
        cdate = record.timestamp.strftime("%Y-%m-%d")
        ts_iso = record.timestamp.isoformat()
        if self.dry_run:
            logger.info(
                "[dry-run] Would log hydration %.0f ml on %s",
                record.volume_ml,
                cdate,
            )
            return "dry-run"

        assert self._client is not None, "Call connect() before uploading."
        self._client.add_hydration_data(
            value_in_ml=record.volume_ml,
            timestamp=ts_iso,
            cdate=cdate,
        )
        return "uploaded"
