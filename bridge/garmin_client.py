"""Garmin Connect client wrapper using garminconnect >= 0.3.22 (native curl_cffi auth)."""

from __future__ import annotations

import logging
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from garminconnect import Garmin

from bridge.google_health import ExerciseRecord, HydrationRecord, SleepRecord, WeightRecord

logger = logging.getLogger(__name__)

# Garmin-first: never overwrite, duplicate, or double-count data Garmin
# already has. Every upload below first checks what Garmin already holds
# for that date / interval and skips with a "skipped_existing_garmin_*"
# status instead of writing. Range queries (activities, weigh-ins) are
# fetched once per sync run; per-day sleep/hydration lookups are cached.


def _parse_garmin_datetime(value: str | None) -> datetime | None:
    """Parse a Garmin 'YYYY-MM-DD HH:MM:SS' timestamp as UTC.

    Prefers startTimeGMT (true UTC); startTimeLocal falls back to UTC, which
    is close enough for the ±15-minute proximity guard.
    """
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return None


def _iter_weigh_ins(data: dict | list | None) -> list[dict]:
    if isinstance(data, list):
        return [e for e in data if isinstance(e, dict)]
    if isinstance(data, dict):
        for key in ("dateWeightList", "weighIns", "weightList"):
            items = data.get(key)
            if isinstance(items, list):
                return [e for e in items if isinstance(e, dict)]
    return []


def _weigh_in_date(entry: dict) -> str | None:
    date = entry.get("date") or entry.get("calendarDate")
    if date:
        return str(date)[:10]
    ts_ms = entry.get("timestamp") or entry.get("dateTimestamp")
    if ts_ms:
        try:
            return datetime.fromtimestamp(float(ts_ms) / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        except (ValueError, TypeError, OSError):
            return None
    return None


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
        # Garmin-first caches: range queries fetched once per run, per-day
        # sleep/hydration lookups cached by date.
        self._activities_cache: list[dict] | None = None
        self._weigh_in_dates: set[str] | None = None
        self._sleep_cache: dict[str, dict] = {}
        self._hydration_cache: dict[str, float] = {}

    def connect(self) -> None:
        # Dry-run still authenticates (read-only): the Garmin-first guards
        # need to query what Garmin already has, even when nothing is written.
        token_file = self.token_dir / "garmin_tokens.json"
        if token_file.exists():
            client = Garmin(is_cn=self.is_cn)
            client.login(str(self.token_dir))
            self._client = client
            self.save_tokens()
            if self.dry_run:
                logger.info("[dry-run] Authenticated with Garmin Connect (read-only; no writes).")
            else:
                logger.info("Authenticated with Garmin Connect using cached tokens.")
            return

        if not self.email or not self.password:
            if self.dry_run:
                logger.warning(
                    "[dry-run] No cached Garmin tokens at %s and GARMIN_EMAIL/GARMIN_PASSWORD "
                    "not set — guard checks disabled, dry-run will report 'would upload'.",
                    token_file,
                )
                return
            raise RuntimeError(
                f"No cached Garmin tokens at {token_file} and GARMIN_EMAIL/GARMIN_PASSWORD not set. "
                "Run `python scripts/auth_garmin.py` once to generate GARMIN_TOKENS_B64."
            )

        self.token_dir.mkdir(parents=True, exist_ok=True)
        client = Garmin(email=self.email, password=self.password, is_cn=self.is_cn)
        client.login(str(self.token_dir))
        self._client = client
        self.save_tokens()
        if self.dry_run:
            logger.info("[dry-run] Authenticated with Garmin Connect (read-only; no writes).")
        else:
            logger.info("Authenticated with Garmin Connect and saved tokens to %s.", self.token_dir)

    def save_tokens(self) -> None:
        """Persist the current Garmin session, including any rotated refresh token."""
        if self._client is not None:
            self._client.client.dump(str(self.token_dir))

    def preload_existing(self, start_date: str, end_date: str) -> None:
        """Fetch existing Garmin activities + weigh-ins for the sync range once.

        Safe fallback: if a query fails, the guard for that domain is empty
        (uploads proceed as before) and the failure is logged, not fatal.
        In dry-run this still runs — the guard queries are read-only.
        """
        if self._client is None:
            return
        self._load_activities(start_date, end_date)
        try:
            data = self._client.get_weigh_ins(start_date, end_date) or {}
            self._weigh_in_dates = {
                d for d in (_weigh_in_date(e) for e in _iter_weigh_ins(data)) if d
            }
        except Exception as exc:
            logger.warning("Could not fetch existing Garmin weigh-ins: %s", exc)
            self._weigh_in_dates = set()

    def _load_activities(self, start_date: str, end_date: str) -> list[dict]:
        if self._activities_cache is not None:
            return self._activities_cache
        if self._client is None:
            return []
        try:
            self._activities_cache = list(
                self._client.get_activities_by_date(start_date, end_date) or []
            )
        except Exception as exc:
            logger.warning("Could not fetch existing Garmin activities: %s", exc)
            self._activities_cache = []
        return self._activities_cache

    def _existing_activity_for(self, record: ExerciseRecord) -> dict | None:
        """Return a Garmin activity overlapping [start, end] or starting
        within ±15 minutes of the exercise start, else None."""
        cdate = record.start_time.strftime("%Y-%m-%d")
        for act in self._load_activities(cdate, cdate):
            start = _parse_garmin_datetime(
                act.get("startTimeGMT") or act.get("startTimeLocal")
            )
            if start is None:
                continue
            duration = float(act.get("duration") or 0)
            end = start + timedelta(seconds=duration)
            if start < record.end_time and end > record.start_time:
                return act
            if abs((start - record.start_time).total_seconds()) <= 15 * 60:
                return act
        return None

    def _sleep_data(self, cdate: str) -> dict:
        if cdate not in self._sleep_cache:
            if self._client is None:
                return {}
            try:
                self._sleep_cache[cdate] = self._client.get_sleep_data(cdate) or {}
            except Exception as exc:
                logger.warning("Could not fetch Garmin sleep data for %s: %s", cdate, exc)
                self._sleep_cache[cdate] = {}
        return self._sleep_cache[cdate]

    @staticmethod
    def _has_main_sleep(data: dict) -> bool:
        dto = (data or {}).get("dailySleepDTO") or {}
        return bool(
            dto.get("id")
            or float(dto.get("sleepTimeSeconds") or 0) > 0
            or dto.get("sleepStartTimestampGMT")
        )

    @staticmethod
    def _garmin_nap_overlaps(data: dict, record: SleepRecord) -> bool:
        """True if Garmin's sleep data for the day already contains a nap
        overlapping this one (by nap timestamps, or any nap at all when no
        timestamps are exposed — Garmin-first means never duplicate)."""
        dto = (data or {}).get("dailySleepDTO") or {}
        nap_start_ms = dto.get("napStartTimestampGMT")
        nap_end_ms = dto.get("napEndTimestampGMT")
        if nap_start_ms and nap_end_ms:
            nap_start = datetime.fromtimestamp(float(nap_start_ms) / 1000, tz=timezone.utc)
            nap_end = datetime.fromtimestamp(float(nap_end_ms) / 1000, tz=timezone.utc)
            return nap_start < record.end_time and nap_end > record.start_time
        return float(dto.get("napTimeSeconds") or 0) > 0

    def _has_weigh_in(self, cdate: str) -> bool:
        if self._weigh_in_dates is None:
            if self._client is None:
                return False
            try:
                data = self._client.get_daily_weigh_ins(cdate) or {}
                self._weigh_in_dates = {
                    d for d in (_weigh_in_date(e) for e in _iter_weigh_ins(data)) if d
                }
            except Exception as exc:
                logger.warning("Could not fetch Garmin weigh-ins for %s: %s", cdate, exc)
                return False
        return cdate in self._weigh_in_dates

    def _hydration_ml(self, cdate: str) -> float:
        if cdate not in self._hydration_cache:
            if self._client is None:
                return 0.0
            try:
                data = self._client.get_hydration_data(cdate) or {}
                self._hydration_cache[cdate] = float(data.get("valueInML") or 0)
            except Exception as exc:
                logger.warning("Could not fetch Garmin hydration data for %s: %s", cdate, exc)
                self._hydration_cache[cdate] = 0.0
        return self._hydration_cache[cdate]

    def upload_exercise_tcx(self, record: ExerciseRecord, tcx_bytes: bytes) -> str:
        """Upload a TCX activity file (with GPS & HR when present) to Garmin Connect.

        Garmin-first guard runs even in dry-run (read-only): if Garmin
        already has the activity, it is skipped, not "would upload".
        """
        existing = self._existing_activity_for(record)
        if existing is not None:
            logger.info(
                "Skipping exercise %s: Garmin already has activity %s starting %s.",
                record.record_id,
                existing.get("activityId"),
                existing.get("startTimeGMT") or existing.get("startTimeLocal"),
            )
            return "skipped_existing_garmin_activity"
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
        """Upload weight (plus body fat % and BMI when available) to Garmin Connect.

        Garmin-first guard runs even in dry-run (read-only).
        """
        ts_iso = record.timestamp.isoformat()
        cdate = record.timestamp.strftime("%Y-%m-%d")
        if self._has_weigh_in(cdate):
            logger.info(
                "Skipping weight %s: Garmin already has a weigh-in on %s.",
                record.record_id,
                cdate,
            )
            return "skipped_existing_garmin_weight"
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
        """Upload a hydration entry (ml) to Garmin Connect.

        Garmin-first guard runs even in dry-run (read-only).
        """
        cdate = record.timestamp.strftime("%Y-%m-%d")
        ts_iso = record.timestamp.isoformat()
        if self._hydration_ml(cdate) > 0:
            logger.info(
                "Skipping hydration %s: Garmin already has %.0f ml logged on %s.",
                record.record_id,
                self._hydration_ml(cdate),
                cdate,
            )
            return "skipped_existing_garmin_hydration"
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
        """Sync sleep to Garmin Connect — Garmin-first, never edit existing sleep.

        Main sleep: only create a window when Garmin has no sleep record for
        cdate (checked via get_sleep_data / dailySleepDTO). set_sleep_window
        is never called, so an existing Garmin sleep record is untouched.
        Naps: Garmin only accepts naps ending today; older naps are skipped
        (not errors), and a nap overlapping one Garmin already has is skipped.
        All guard checks run even in dry-run (read-only); only the write is
        skipped then.
        """
        cdate = record.end_time.strftime("%Y-%m-%d")
        if record.duration_minutes < 180 and hasattr(self._client, "add_nap"):
            if record.end_time.date() < datetime.now(timezone.utc).date():
                logger.warning(
                    "Skipping past nap %s (ended %s, before today).",
                    record.record_id,
                    record.end_time.date().isoformat(),
                )
                return "skipped_past_nap"
            if self._garmin_nap_overlaps(self._sleep_data(cdate), record):
                logger.info(
                    "Skipping nap %s: Garmin already has a nap on %s.",
                    record.record_id,
                    cdate,
                )
                return "skipped_existing_garmin_sleep"
            if self.dry_run:
                logger.info(
                    "[dry-run] Would sync nap %s (%s -> %s, %.0f min)",
                    record.record_id,
                    record.start_time.isoformat(),
                    record.end_time.isoformat(),
                    record.duration_minutes,
                )
                return "dry-run"
            assert self._client is not None, "Call connect() before uploading."
            try:
                self._client.add_nap(record.start_time, record.end_time)
            except Exception as exc:
                if "napEndTimestampGMT must be today" in str(exc):
                    logger.warning("Skipping past nap %s: %s", record.record_id, exc)
                    return "skipped_past_nap"
                raise
            return "nap_uploaded"

        if self._has_main_sleep(self._sleep_data(cdate)):
            logger.info(
                "Skipping sleep %s: Garmin already has sleep for %s.",
                record.record_id,
                cdate,
            )
            return "skipped_existing_garmin_sleep"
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
        try:
            self._client.create_sleep_window(cdate, record.start_time, record.end_time)
        except Exception as exc:
            msg = str(exc).lower()
            if "already" in msg or "exists" in msg or "409" in msg:
                logger.info(
                    "Skipping sleep %s: Garmin reports a sleep record already exists for %s.",
                    record.record_id,
                    cdate,
                )
                return "skipped_existing_garmin_sleep"
            raise
        return "sleep_window_created"
