"""Garmin Connect client wrapper using garminconnect >= 0.3.22 (native curl_cffi auth)."""

from __future__ import annotations

import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from garminconnect import Garmin

from bridge.google_health import ExerciseRecord, HydrationRecord, SleepRecord, WeightRecord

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
                "Run `python scripts/auth_garmin.py` once to generate GARMIN_TOKENS_B64."
            )

        self.token_dir.mkdir(parents=True, exist_ok=True)
        client = Garmin(email=self.email, password=self.password, is_cn=self.is_cn)
        client.login(str(self.token_dir))
        self._client = client
        logger.info("Authenticated with Garmin Connect and saved tokens to %s.", self.token_dir)

    def upload_exercise_tcx(self, record: ExerciseRecord, tcx_bytes: bytes) -> str:
        """Upload a TCX activity file (with GPS & HR when present) to Garmin Connect."""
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
        """Upload weight (plus body fat % and BMI when available) to Garmin Connect."""
        ts_iso = record.timestamp.isoformat()
        if self.dry_run:
            logger.info(
                "[dry-run] Would log weight %.2f kg (body_fat=%s, bmi=%s) at %s",
                record.weight_kg,
                record.body_fat_pct,
                record.bmi,
                ts_iso,
            )
            return "dry-run"

        assert self._client is not None, "Call connect() before uploading."
        if record.body_fat_pct is not None or record.bmi is not None:
            self._client.add_body_composition(
                timestamp=ts_iso,
                weight=record.weight_kg,
                percent_fat=record.body_fat_pct,
                bmi=record.bmi,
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

    def upload_sleep(self, record: SleepRecord) -> str:
        """Sync sleep window to Garmin Connect via set_sleep_window (or nap for short sessions).

        Main sleep: try set_sleep_window first; if Garmin says there is no
        sleep record yet (error mentions create_sleep_window / no sleep
        record found), fall back to create_sleep_window.
        Naps: Garmin only accepts naps ending today; older naps are skipped
        (not errors) so they don't fail the whole sync.
        """
        cdate = record.end_time.strftime("%Y-%m-%d")
        if self.dry_run:
            logger.info(
                "[dry-run] Would sync sleep %s (%s -> %s, %.0f min)",
                record.record_id,
                record.start_time.isoformat(),
                record.end_time.isoformat(),
                record.duration_minutes,
            )
            return "dry-run"

        assert self._client is not None, "Call connect() before uploading."
        if record.duration_minutes < 180 and hasattr(self._client, "add_nap"):
            if record.end_time.date() < datetime.now(timezone.utc).date():
                logger.warning(
                    "Skipping past nap %s (ended %s, before today).",
                    record.record_id,
                    record.end_time.date().isoformat(),
                )
                return "skipped_past_nap"
            try:
                self._client.add_nap(record.start_time, record.end_time)
            except Exception as exc:
                if "napEndTimestampGMT must be today" in str(exc):
                    logger.warning("Skipping past nap %s: %s", record.record_id, exc)
                    return "skipped_past_nap"
                raise
            return "nap_uploaded"

        if hasattr(self._client, "set_sleep_window"):
            try:
                self._client.set_sleep_window(cdate, record.start_time, record.end_time)
                return "sleep_window_updated"
            except Exception as exc:
                msg = str(exc).lower()
                if "create_sleep_window" in msg or "no sleep record found" in msg:
                    if hasattr(self._client, "create_sleep_window"):
                        self._client.create_sleep_window(
                            cdate, record.start_time, record.end_time
                        )
                        return "sleep_window_created"
                raise

        logger.warning("Installed garminconnect version does not expose set_sleep_window.")
        return "unsupported"
