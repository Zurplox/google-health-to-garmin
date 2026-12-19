"""Garmin Connect client wrapper using garminconnect >= 0.3.22 (native curl_cffi auth)."""

from __future__ import annotations

import logging
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from garminconnect import Garmin

from bridge.google_health import (
    BloodPressureRecord,
    ExerciseRecord,
    HydrationRecord,
    SleepRecord,
    WeightRecord,
)

logger = logging.getLogger(__name__)

GARMIN_ACTIVITY_TYPES: dict[str, tuple[str, ...]] = {
    "RUNNING": ("running",),
    "TREADMILL": ("treadmill_running",),
    "TREADMILL_RUNNING": ("treadmill_running",),
    "TRAIL_RUNNING": ("trail_running",),
    "TRACK_RUNNING": ("track_running",),
    "WALKING": ("walking",),
    "TREADMILL_WALKING": ("treadmill_walking",),
    "HIKING": ("hiking",),
    "BIKING": ("cycling",),
    "CYCLING": ("cycling",),
    "ROAD_BIKING": ("cycling",),
    "MOUNTAIN_BIKING": ("mountain_biking",),
    "INDOOR_CYCLING": ("indoor_cycling",),
    "SPINNING": ("indoor_cycling",),
    "STATIONARY_BIKING": ("indoor_cycling",),
    "STRENGTH_TRAINING": ("strength_training",),
    "WEIGHTLIFTING": ("strength_training",),
    "WEIGHTS": ("strength_training",),
    "HIIT": ("hiit",),
    "HIGH_INTENSITY_INTERVAL_TRAINING": ("hiit",),
    "ELLIPTICAL": ("elliptical",),
    "ROWING": ("indoor_rowing",),
    "INDOOR_ROWING": ("indoor_rowing",),
    "STAIR_CLIMBING": ("stair_climbing",),
    "CROSSFIT": ("fitness_equipment",),
    "CIRCUIT_TRAINING": ("fitness_equipment",),
    "AEROBICS": ("indoor_cardio",),
    "CARDIO": ("indoor_cardio",),
    "YOGA": ("yoga",),
    "PILATES": ("pilates",),
    "STRETCHING": ("breathwork", "yoga"),
    "SWIMMING": ("lap_swimming",),
    "POOL_SWIMMING": ("lap_swimming",),
    "OPEN_WATER_SWIMMING": ("open_water_swimming",),
    "BADMINTON": ("badminton", "racket_sports"),
    "TENNIS": ("tennis",),
    "PICKLEBALL": ("pickleball",),
    "BASKETBALL": ("basketball",),
    "SOCCER": ("soccer",),
    "FOOTBALL": ("soccer",),
    "GOLF": ("golf",),
}

ACTIVITY_TYPE_LABELS = {
    "RUNNING": "Run",
    "TREADMILL": "Treadmill Run",
    "TREADMILL_RUNNING": "Treadmill Run",
    "TRAIL_RUNNING": "Trail Run",
    "TRACK_RUNNING": "Track Run",
    "WALKING": "Walk",
    "TREADMILL_WALKING": "Treadmill Walk",
    "HIKING": "Hike",
    "BIKING": "Bike Ride",
    "CYCLING": "Bike Ride",
    "ROAD_BIKING": "Road Bike",
    "MOUNTAIN_BIKING": "Mountain Bike",
    "INDOOR_CYCLING": "Indoor Cycling",
    "SPINNING": "Spin",
    "STATIONARY_BIKING": "Stationary Bike",
    "STRENGTH_TRAINING": "Strength Training",
    "WEIGHTLIFTING": "Weightlifting",
    "WEIGHTS": "Strength Training",
    "HIIT": "HIIT",
    "HIGH_INTENSITY_INTERVAL_TRAINING": "HIIT",
    "ELLIPTICAL": "Elliptical",
    "ROWING": "Rowing",
    "INDOOR_ROWING": "Indoor Rowing",
    "STAIR_CLIMBING": "Stair Climbing",
    "CROSSFIT": "CrossFit",
    "CIRCUIT_TRAINING": "Circuit Training",
    "AEROBICS": "Aerobics",
    "CARDIO": "Cardio",
    "YOGA": "Yoga",
    "PILATES": "Pilates",
    "STRETCHING": "Stretching",
    "SWIMMING": "Swim",
    "POOL_SWIMMING": "Pool Swim",
    "OPEN_WATER_SWIMMING": "Open Water Swim",
    "BADMINTON": "Badminton",
    "TENNIS": "Tennis",
    "PICKLEBALL": "Pickleball",
    "BASKETBALL": "Basketball",
    "SOCCER": "Soccer",
    "FOOTBALL": "Soccer",
    "GOLF": "Golf",
}

# Garmin-first: never overwrite, duplicate, or double-count data Garmin
# already has. Every upload below first checks what Garmin already holds
# for that date / interval and skips with a "skipped_existing_garmin_*"
# status instead of writing. Range queries (activities, weigh-ins) are
# fetched once per sync run; per-day sleep/hydration lookups are cached.


def _parse_garmin_datetime(value: str | int | float | None) -> datetime | None:
    """Parse Garmin timestamps as UTC for cross-source duplicate checks."""
    if not value:
        return None
    try:
        if isinstance(value, (int, float)) or str(value).isdigit():
            return datetime.fromtimestamp(float(value) / 1000, tz=timezone.utc)
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (ValueError, TypeError, OSError):
        return None


def _activity_type_rows(data: object) -> list[dict]:
    rows: list[dict] = []
    if isinstance(data, dict):
        if data.get("typeKey") and data.get("typeId") is not None:
            rows.append(data)
        for value in data.values():
            rows.extend(_activity_type_rows(value))
    elif isinstance(data, list):
        for value in data:
            rows.extend(_activity_type_rows(value))
    return rows


def _valid_activity_id(value: object) -> str | None:
    if value is not None and str(value).isdigit() and int(value) > 0:
        return str(value)
    return None


def _activity_id_from_upload_response(data: object) -> str | None:
    """Extract the new activity ID from an upload_activity() response.

    Garmin's TCX import returns detailedImportResult.successes[0].internalId;
    other shapes expose activityId / id. Check the import result first so a
    nested unrelated id is never picked up by the generic search.
    """
    if isinstance(data, dict):
        import_result = data.get("detailedImportResult")
        if isinstance(import_result, dict):
            successes = import_result.get("successes")
            if isinstance(successes, list):
                for success in successes:
                    if isinstance(success, dict):
                        for key in ("internalId", "activityId", "activity_id", "id"):
                            activity_id = _valid_activity_id(success.get(key))
                            if activity_id:
                                return activity_id
        for key in ("internalId", "activityId", "activity_id"):
            activity_id = _valid_activity_id(data.get(key))
            if activity_id:
                return activity_id
        for value in data.values():
            activity_id = _activity_id_from_upload_response(value)
            if activity_id:
                return activity_id
        return _valid_activity_id(data.get("id"))
    if isinstance(data, list):
        for value in data:
            activity_id = _activity_id_from_upload_response(value)
            if activity_id:
                return activity_id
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


def _blood_pressure_rows(data: object) -> list[dict]:
    rows: list[dict] = []
    if isinstance(data, dict):
        if any(key in data for key in ("systolic", "systolicPressure")) and any(
            key in data for key in ("diastolic", "diastolicPressure")
        ):
            rows.append(data)
        for value in data.values():
            rows.extend(_blood_pressure_rows(value))
    elif isinstance(data, list):
        for value in data:
            rows.extend(_blood_pressure_rows(value))
    return rows


def _blood_pressure_value(reading: dict, *keys: str) -> float | None:
    for key in keys:
        value = reading.get(key)
        if isinstance(value, dict):
            value = (
                value.get("millimetersOfMercury")
                or value.get("mmHg")
                or value.get("value")
            )
        try:
            if value is not None:
                return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _blood_pressure_timestamp(reading: dict) -> datetime | None:
    for key in (
        "measurementTimestampGMT",
        "timestampGMT",
        "timestamp",
        "dateTime",
        "measurementTimestampLocal",
    ):
        value = reading.get(key)
        if value is not None:
            parsed = _parse_garmin_datetime(value)
            if parsed:
                return parsed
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
        self._blood_pressure_cache: list[dict] | None = None
        self._blood_pressure_guard_failed = False
        self._activity_types_cache: dict[str, dict] | None = None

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

    def preload_blood_pressure(self, start_date: str, end_date: str) -> None:
        """Fetch Garmin blood pressure readings once for the active sync range."""
        if self._client is None:
            self._blood_pressure_guard_failed = True
            return
        try:
            data = self._client.get_blood_pressure(start_date, end_date) or {}
            self._blood_pressure_cache = _blood_pressure_rows(data)
        except Exception as exc:
            logger.warning("Could not fetch existing Garmin blood-pressure readings: %s", exc)
            self._blood_pressure_guard_failed = True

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

    def _activity_type(self, exercise_type: str) -> dict | None:
        if self._activity_types_cache is None:
            if self._client is None:
                self._activity_types_cache = {}
            else:
                try:
                    self._activity_types_cache = {
                        str(row["typeKey"]): row
                        for row in _activity_type_rows(self._client.get_activity_types())
                    }
                except Exception as exc:
                    logger.warning("Could not fetch Garmin activity types: %s", exc)
                    self._activity_types_cache = {}
        normalized = exercise_type.strip().upper().replace("-", "_").replace(" ", "_")
        for key in (*GARMIN_ACTIVITY_TYPES.get(normalized, ()), "other"):
            activity_type = self._activity_types_cache.get(key)
            if activity_type is not None:
                return activity_type
        logger.warning(
            "No Garmin activity type available for Google Health exercise type %s.",
            exercise_type,
        )
        return None

    @staticmethod
    def _activity_title(record: ExerciseRecord) -> str:
        raw_exercise = record.raw.get("exercise") if isinstance(record.raw, dict) else None
        exercise = raw_exercise if isinstance(raw_exercise, dict) else {}
        for value in (
            exercise.get("title"),
            exercise.get("name"),
            exercise.get("exerciseName"),
            record.raw.get("activityName") if isinstance(record.raw, dict) else None,
            record.raw.get("title") if isinstance(record.raw, dict) else None,
            record.raw.get("displayName") if isinstance(record.raw, dict) else None,
        ):
            if isinstance(value, str) and value.strip():
                return value.strip()
        normalized = record.exercise_type.strip().upper().replace("-", "_").replace(" ", "_")
        label = ACTIVITY_TYPE_LABELS.get(
            normalized,
            normalized.replace("_", " ").title() if normalized else "Workout",
        )
        hour = record.start_time.hour
        daypart = (
            "Morning" if 5 <= hour < 12 else
            "Afternoon" if 12 <= hour < 17 else
            "Evening" if 17 <= hour < 21 else
            "Night"
        )
        return f"{daypart} {label}"

    # Garmin ingests TCX uploads asynchronously; poll with backoff before
    # giving up on resolving the new activity ID for metadata updates.
    _UPLOAD_POLL_DELAYS = (3, 5, 8, 10)

    def _snapshot_existing_activity_ids(self, record: ExerciseRecord) -> set[str]:
        """Activity IDs already in Garmin around the workout, pre-upload.

        Post-upload matching must only ever pick a newly created ID, never
        one that existed before upload_activity() was called.
        """
        start = record.start_time.astimezone(timezone.utc)
        window = (
            (start - timedelta(days=1)).strftime("%Y-%m-%d"),
            (start + timedelta(days=1)).strftime("%Y-%m-%d"),
        )
        ids: set[str] = set()
        for activity in self._activities_cache or []:
            activity_id = _valid_activity_id(activity.get("activityId"))
            if activity_id:
                ids.add(activity_id)
        try:
            activities = self._client.get_activities_by_date(*window) or []
        except Exception as exc:
            logger.warning(
                "Could not snapshot existing Garmin activities before upload: %s",
                exc,
            )
            return ids
        for activity in activities:
            activity_id = _valid_activity_id(activity.get("activityId"))
            if activity_id:
                ids.add(activity_id)
        return ids

    def _resolve_uploaded_activity_id(
        self,
        upload_response: object,
        record: ExerciseRecord,
        pre_existing_ids: set[str] | None = None,
    ) -> str | None:
        if hasattr(upload_response, "json"):
            try:
                upload_response = upload_response.json()
            except Exception:
                pass
        activity_id = _activity_id_from_upload_response(upload_response)
        if activity_id:
            return activity_id

        # No ID in the upload response: poll the date window (backfilled
        # workouts can sit behind newer activities, so never rely on a
        # most-recent list) while Garmin finishes async TCX ingestion.
        pre_existing_ids = pre_existing_ids or set()
        start = record.start_time.astimezone(timezone.utc)
        window = (
            (start - timedelta(days=1)).strftime("%Y-%m-%d"),
            (start + timedelta(days=1)).strftime("%Y-%m-%d"),
        )
        last_error: Exception | None = None
        for delay in self._UPLOAD_POLL_DELAYS:
            time.sleep(delay)
            try:
                activities = self._client.get_activities_by_date(*window) or []
            except Exception as exc:
                last_error = exc
                continue
            matches: list[tuple[float, str]] = []
            for activity in activities:
                candidate_id = _valid_activity_id(activity.get("activityId"))
                if candidate_id is None or candidate_id in pre_existing_ids:
                    continue
                # Strictly startTimeGMT (UTC); local time only as fallback.
                start_value = activity.get("startTimeGMT") or activity.get(
                    "startTimeLocal"
                )
                activity_start = _parse_garmin_datetime(start_value)
                if activity_start is None:
                    continue
                delta = abs((activity_start - start).total_seconds())
                if delta <= 5 * 60:
                    matches.append((delta, candidate_id))
            if matches:
                return min(matches, key=lambda match: match[0])[1]
        if last_error is not None:
            logger.warning(
                "Could not resolve uploaded Garmin activity ID; "
                "activity lookup failed: %s",
                last_error,
            )
        else:
            logger.warning(
                "Could not match uploaded Garmin activity to update metadata "
                "(start=%s): no newly created activity within 5 minutes "
                "after %d lookup attempts.",
                start.strftime("%Y-%m-%d %H:%M:%S"),
                len(self._UPLOAD_POLL_DELAYS),
            )
        return None

    def _enrich_uploaded_activity(
        self,
        upload_response: object,
        record: ExerciseRecord,
        pre_existing_ids: set[str] | None = None,
    ) -> str | None:
        activity_id = self._resolve_uploaded_activity_id(
            upload_response, record, pre_existing_ids
        )
        if activity_id is None:
            logger.warning(
                "Skipping Garmin activity metadata update; "
                "uploaded activity ID could not be resolved."
            )
            return None

        activity_type = self._activity_type(record.exercise_type)
        if activity_type is not None:
            try:
                self._client.set_activity_type(
                    activity_id=activity_id,
                    type_id=int(activity_type["typeId"]),
                    type_key=activity_type["typeKey"],
                    parent_type_id=int(activity_type["parentTypeId"]),
                )
            except Exception as exc:
                logger.warning("Could not set Garmin activity type: %s", exc)

        try:
            self._client.set_activity_name(activity_id, self._activity_title(record))
        except Exception as exc:
            logger.warning("Could not set Garmin activity name: %s", exc)

        details = ["Synced from Google Health."]
        if record.distance_meters is not None:
            details.append(f"Distance: {record.distance_meters / 1000:.2f} km.")
        if record.calories_kcal is not None:
            details.append(f"Calories: {record.calories_kcal:.0f} kcal.")
        if record.average_hr is not None:
            details.append(f"Average heart rate: {record.average_hr} bpm.")
        try:
            self._client.set_activity_description(activity_id, " ".join(details))
        except Exception as exc:
            logger.warning("Could not set Garmin activity description: %s", exc)
        return activity_id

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
        pre_existing_ids = self._snapshot_existing_activity_ids(record)
        with tempfile.TemporaryDirectory(prefix="gh_garmin_") as tmpdir:
            tcx_path = Path(tmpdir) / f"google_health_{record.record_id}.tcx"
            tcx_path.write_bytes(tcx_bytes)
            try:
                upload_response = self._client.upload_activity(str(tcx_path))
            except Exception as exc:
                msg = str(exc).lower()
                if "409" in msg or "duplicate" in msg or "already" in msg:
                    logger.info("Exercise %s already exists in Garmin Connect.", record.record_id)
                    return "duplicate"
                raise
            resolved_id: str | None = None
            try:
                resolved_id = self._enrich_uploaded_activity(
                    upload_response, record, pre_existing_ids
                )
            except Exception as exc:
                logger.warning("Could not enrich Garmin activity metadata: %s", exc)
            if self._activities_cache is not None:
                self._activities_cache.append(
                    {
                        "activityId": resolved_id
                        or _activity_id_from_upload_response(upload_response)
                        or "uploaded",
                        "startTimeGMT": record.start_time.strftime("%Y-%m-%d %H:%M:%S"),
                        "duration": record.duration_seconds,
                    }
                )
            return "uploaded"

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

    def upload_blood_pressure(self, record: BloodPressureRecord) -> str:
        """Add a blood-pressure reading only when Garmin has no matching value."""
        if self._blood_pressure_cache is None and not self._blood_pressure_guard_failed:
            cdate = record.timestamp.strftime("%Y-%m-%d")
            self.preload_blood_pressure(cdate, cdate)
        if self._blood_pressure_guard_failed or self._blood_pressure_cache is None:
            raise RuntimeError("Cannot verify existing Garmin blood-pressure readings.")

        record_day = record.timestamp.astimezone(timezone.utc).date()
        for existing in self._blood_pressure_cache:
            timestamp = _blood_pressure_timestamp(existing)
            systolic = _blood_pressure_value(existing, "systolic", "systolicPressure")
            diastolic = _blood_pressure_value(existing, "diastolic", "diastolicPressure")
            if timestamp and abs((timestamp - record.timestamp).total_seconds()) <= 15 * 60:
                logger.info("Skipping blood-pressure reading already present in Garmin.")
                return "skipped_existing_garmin_blood_pressure"
            if (
                timestamp
                and timestamp.date() == record_day
                and systolic == record.systolic
                and diastolic == record.diastolic
            ):
                logger.info("Skipping blood-pressure measurement already present in Garmin.")
                return "skipped_existing_garmin_blood_pressure"

        ts_iso = record.timestamp.isoformat()
        if self.dry_run:
            logger.info("[dry-run] Would add a blood-pressure reading.")
            return "dry-run"

        assert self._client is not None, "Call connect() before uploading."
        self._client.set_blood_pressure(
            systolic=record.systolic,
            diastolic=record.diastolic,
            pulse=record.pulse,
            timestamp=ts_iso,
        )
        self._blood_pressure_cache.append(
            {
                "systolic": record.systolic,
                "diastolic": record.diastolic,
                "pulse": record.pulse,
                "measurementTimestampGMT": ts_iso,
            }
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
