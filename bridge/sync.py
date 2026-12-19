"""CLI entry point for syncing Google Health API v4 data to Garmin Connect."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from bridge.config import load_config
from bridge.garmin_client import GarminBridgeClient
from bridge.google_health import GoogleHealthClient
from bridge.state import SyncState

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("bridge.sync")

# blood_pressure is opt-in only: Google Health API v4 does not expose a
# `blood-pressure` data type yet (HTTP 400), so it stays out of the defaults.
ALL_TYPES = "exercises,heart_rate,sleep,steps,body,hydration"


@dataclass
class SyncSummary:
    exercises_synced: int = 0
    exercises_skipped: int = 0
    weights_synced: int = 0
    weights_skipped: int = 0
    hydration_synced: int = 0
    hydration_skipped: int = 0
    blood_pressure_synced: int = 0
    blood_pressure_skipped: int = 0
    sleep_synced: int = 0
    sleep_skipped: int = 0
    steps_days_exported: int = 0
    errors: int = 0


def write_public_status(
    status_path: Path,
    state: SyncState,
    summary: SyncSummary,
    enabled_types: set[str],
    lookback_days: int | None,
) -> None:
    """Write privacy-safe aggregate telemetry for the GitHub Pages dashboard."""
    history: list[dict] = []
    if status_path.exists():
        try:
            existing = json.loads(status_path.read_text(encoding="utf-8"))
            history = list(existing.get("recent_runs", []))[:19]
        except Exception:
            history = []

    now_iso = datetime.now(timezone.utc).isoformat()
    run_entry = {
        "timestamp_utc": now_iso,
        "status": "error" if summary.errors else "ok",
        "types": sorted(enabled_types),
        "lookback_days": lookback_days,
        "synced": {
            "exercises": summary.exercises_synced,
            "sleep": summary.sleep_synced,
            "steps_days": summary.steps_days_exported,
            "body": summary.weights_synced,
            "hydration": summary.hydration_synced,
            "blood_pressure": summary.blood_pressure_synced,
        },
        "skipped": {
            "exercises": summary.exercises_skipped,
            "sleep": summary.sleep_skipped,
            "body": summary.weights_skipped,
            "hydration": summary.hydration_skipped,
            "blood_pressure": summary.blood_pressure_skipped,
        },
        "errors": summary.errors,
    }
    history.insert(0, run_entry)

    synced_buckets = state._data.get("synced", {})
    payload = {
        "last_sync_utc": state.last_sync_utc or now_iso,
        "last_status": run_entry["status"],
        "totals": {
            "exercises": len(synced_buckets.get("exercises", {})),
            "sleep": len(synced_buckets.get("sleep", {})),
            "body": len(synced_buckets.get("weight", {})),
            "hydration": len(synced_buckets.get("hydration", {})),
            "blood_pressure": len(synced_buckets.get("blood_pressure", {})),
            "steps_days": summary.steps_days_exported,
        },
        "recent_runs": history,
    }
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _rollup_date_str(item: dict) -> str | None:
    # dailyRollUp returns civilStartTime.date; keep startDate as a fallback.
    start = (item.get("civilStartTime") or {}).get("date") or item.get("startDate") or {}
    if not start:
        return None
    return f"{start['year']:04d}-{start['month']:02d}-{start['day']:02d}"


def _rollup_totals(
    rollups: list[dict], sections: list[str], keys: list[str]
) -> dict[str, float]:
    """Collapse dailyRollUp points into {date: value}, tolerating payload shape variants.

    Distance keys carry their unit in the name (Millimeters -> km, Meters -> km).
    """
    totals: dict[str, float] = {}
    for item in rollups:
        date_str = _rollup_date_str(item)
        if not date_str:
            continue
        val: float | None = None
        used_key = ""
        for section in sections:
            obj = item.get(section)
            if isinstance(obj, dict):
                for key in keys:
                    if obj.get(key) is not None:
                        val = float(obj[key])
                        used_key = key
                        break
                if val is not None:
                    break
        if val is None:
            for key in keys:
                if item.get(key) is not None:
                    val = float(item[key])
                    used_key = key
                    break
        if val is None:
            continue
        if "Millimeters" in used_key:
            val /= 1_000_000.0
        elif "Meters" in used_key:
            val /= 1_000.0
        totals[date_str] = val
    return totals


def export_fitbit_style_csv(
    gh_client: GoogleHealthClient,
    since_utc: datetime,
    export_dir: Path,
) -> tuple[Path, int]:
    """Export daily rollups into a Fitbit-format CSV for Garmin Connect Web Import.

    Columns: Date, Calories Burned, Steps, Distance, Floors.
    Distance is converted from millimeters to km; calories are kcal.
    One failing rollup type is skipped (logged) instead of failing the whole export.
    """
    start_date = since_utc.strftime("%Y-%m-%d")
    end_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _fetch(data_type: str) -> list[dict]:
        try:
            return gh_client.daily_rollup(data_type, start_date, end_date)
        except Exception as exc:
            logger.warning("Skipping daily %s rollup: %s", data_type, exc)
            return []

    steps = _rollup_totals(_fetch("steps"), ["steps"], ["countSum", "count", "value"])
    calories = _rollup_totals(
        _fetch("total-calories"),
        ["totalCalories", "total-calories"],
        ["energyKcalSum", "caloriesKcalSum", "energyKcal", "value"],
    )
    distance = _rollup_totals(
        _fetch("distance"),
        ["distance"],
        ["distanceMillimetersSum", "distanceMetersSum", "distanceMillimeters", "distanceMeters"],
    )
    floors = _rollup_totals(
        _fetch("floors"),
        ["floors"],
        ["countSum", "floorsClimbedSum", "count", "value"],
    )

    dates = sorted(set(steps) | set(calories) | set(distance) | set(floors))

    export_dir.mkdir(parents=True, exist_ok=True)
    out_path = export_dir / f"garmin_steps_import_{start_date}_to_{end_date}.csv"
    rows_written = 0
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Activities"])
        writer.writerow(["Date", "Calories Burned", "Steps", "Distance", "Floors"])
        for date_str in dates:
            writer.writerow(
                [
                    date_str,
                    int(round(calories.get(date_str, 0))),
                    int(steps.get(date_str, 0)),
                    round(distance.get(date_str, 0.0), 2),
                    int(floors.get(date_str, 0)),
                ]
            )
            rows_written += 1

    logger.info("Exported %d days of activity to Fitbit-format CSV: %s", rows_written, out_path)
    return out_path, rows_written


def run_sync(
    gh_client: GoogleHealthClient,
    garmin_client: GarminBridgeClient,
    state: SyncState,
    since_utc: datetime,
    enabled_types: set[str],
    dry_run: bool = False,
    status_path: Path | None = None,
    lookback_days: int | None = None,
    export_dir: Path | None = None,
) -> SyncSummary:
    summary = SyncSummary()
    garmin_client.connect()
    include_hr = "heart_rate" in enabled_types

    # Garmin-first: fetch existing Garmin activities + weigh-ins once for the
    # whole range so every upload can skip what Garmin already has.
    preload = getattr(garmin_client, "preload_existing", None)
    if callable(preload):
        try:
            preload(
                since_utc.strftime("%Y-%m-%d"),
                datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            )
        except Exception as exc:
            logger.warning("Garmin pre-check failed, guards will query per record: %s", exc)

    if "blood_pressure" in enabled_types:
        preload_blood_pressure = getattr(garmin_client, "preload_blood_pressure", None)
        if callable(preload_blood_pressure):
            try:
                preload_blood_pressure(
                    since_utc.strftime("%Y-%m-%d"),
                    datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                )
            except Exception as exc:
                logger.warning(
                    "Garmin blood-pressure pre-check failed; per-record checks will retry: %s",
                    exc,
                )

    if "exercises" in enabled_types:
        exercises = gh_client.list_exercises(since_utc)
        logger.info("Found %d Google Health exercises since %s.", len(exercises), since_utc.date())
        for ex in exercises:
            if state.is_synced("exercises", ex.record_id):
                summary.exercises_skipped += 1
                continue
            try:
                tcx_bytes = gh_client.export_exercise_tcx(ex, include_heart_rate=include_hr)
                status = garmin_client.upload_exercise_tcx(ex, tcx_bytes)
                if not dry_run:
                    state.mark_synced(
                        "exercises",
                        ex.record_id,
                        {"type": ex.exercise_type, "start": ex.start_time.isoformat(), "status": status},
                    )
                if status == "skipped_existing_garmin_activity":
                    summary.exercises_skipped += 1
                else:
                    summary.exercises_synced += 1
            except Exception as exc:
                logger.error("Failed to sync exercise %s: %s", ex.record_id, exc)
                summary.errors += 1

    if "sleep" in enabled_types:
        sleeps = gh_client.list_sleep_sessions(since_utc)
        logger.info("Found %d Google Health sleep sessions since %s.", len(sleeps), since_utc.date())
        for rec in sleeps:
            if state.is_synced("sleep", rec.record_id):
                summary.sleep_skipped += 1
                continue
            try:
                status = garmin_client.upload_sleep(rec)
                if not dry_run:
                    # Persist every outcome, including skipped past naps, so a
                    # skipped nap is never retried on the next weekly run.
                    state.mark_synced("sleep", rec.record_id, {"status": status})
                if status in ("skipped_past_nap", "skipped_existing_garmin_sleep"):
                    summary.sleep_skipped += 1
                else:
                    summary.sleep_synced += 1
            except Exception as exc:
                logger.warning("Sleep sync skipped/failed for %s: %s", rec.record_id, exc)
                summary.errors += 1

    if "body" in enabled_types:
        weights = gh_client.list_body_measurements(since_utc)
        logger.info("Found %d Google Health weight entries since %s.", len(weights), since_utc.date())
        for rec in weights:
            if state.is_synced("weight", rec.record_id):
                summary.weights_skipped += 1
                continue
            try:
                status = garmin_client.upload_weight(rec)
                if not dry_run:
                    state.mark_synced("weight", rec.record_id, {"status": status})
                if status == "skipped_existing_garmin_weight":
                    summary.weights_skipped += 1
                else:
                    summary.weights_synced += 1
            except Exception as exc:
                logger.error("Failed to sync weight %s: %s", rec.record_id, exc)
                summary.errors += 1

    if "hydration" in enabled_types:
        logs = gh_client.list_hydration_logs(since_utc)
        logger.info("Found %d Google Health hydration entries since %s.", len(logs), since_utc.date())
        for rec in logs:
            if state.is_synced("hydration", rec.record_id):
                summary.hydration_skipped += 1
                continue
            try:
                status = garmin_client.upload_hydration(rec)
                if not dry_run:
                    state.mark_synced("hydration", rec.record_id, {"status": status})
                if status == "skipped_existing_garmin_hydration":
                    summary.hydration_skipped += 1
                else:
                    summary.hydration_synced += 1
            except Exception as exc:
                logger.error("Failed to sync hydration %s: %s", rec.record_id, exc)
                summary.errors += 1

    if "blood_pressure" in enabled_types:
        try:
            readings = gh_client.list_blood_pressure(since_utc)
        except Exception as exc:
            # Fail-soft: an unsupported blood-pressure endpoint must never
            # crash the run. No health values are logged here.
            logger.warning(
                "Blood-pressure sync skipped; readings unavailable (%s).",
                type(exc).__name__,
            )
            readings = []
        for rec in readings:
            if state.is_synced("blood_pressure", rec.record_id):
                summary.blood_pressure_skipped += 1
                continue
            try:
                status = garmin_client.upload_blood_pressure(rec)
                if not dry_run:
                    state.mark_synced("blood_pressure", rec.record_id, {"status": status})
                if status == "skipped_existing_garmin_blood_pressure":
                    summary.blood_pressure_skipped += 1
                else:
                    summary.blood_pressure_synced += 1
            except Exception as exc:
                logger.error(
                    "Failed to sync blood-pressure reading (%s).",
                    type(exc).__name__,
                )
                summary.errors += 1

    if "steps" in enabled_types and export_dir is not None:
        try:
            _, count = export_fitbit_style_csv(gh_client, since_utc, export_dir)
            summary.steps_days_exported = count
        except Exception as exc:
            logger.error("Failed to export daily steps CSV: %s", exc)
            summary.errors += 1

    if not dry_run:
        state.touch_last_sync()
        state.save()
        if status_path is not None:
            write_public_status(status_path, state, summary, enabled_types, lookback_days)

    garmin_client.save_tokens()
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sync Google Health API v4 data (activities, heart rate, sleep, steps, body, hydration) to Garmin Connect."
    )
    parser.add_argument(
        "--days",
        type=int,
        default=7,
        help="Lookback window in days when --since is not provided (default: 7).",
    )
    parser.add_argument(
        "--since",
        type=str,
        default=None,
        help="Start date in YYYY-MM-DD (UTC), overrides --days.",
    )
    parser.add_argument(
        "--types",
        type=str,
        default=ALL_TYPES,
        help=f"Comma-separated data domains to sync (default: {ALL_TYPES}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch from Google Health and log planned uploads without writing to Garmin Connect.",
    )
    parser.add_argument(
        "--export-csv",
        action="store_true",
        help="Force daily steps CSV export even if 'steps' is omitted from --types.",
    )
    parser.add_argument(
        "--status-path",
        type=str,
        default="docs/status.json",
        help="Path to write privacy-safe aggregate status JSON for GitHub Pages (default: docs/status.json).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config()

    if args.since:
        since_utc = datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        lookback_days = None
    else:
        since_utc = datetime.now(timezone.utc) - timedelta(days=args.days)
        lookback_days = args.days

    enabled_types = {t.strip().lower() for t in args.types.split(",") if t.strip()}
    if args.export_csv:
        enabled_types.add("steps")

    gh_client = GoogleHealthClient(token_path=cfg.google_token_path)
    garmin_client = GarminBridgeClient(
        token_dir=cfg.garmin_token_dir,
        email=cfg.garmin_email,
        password=cfg.garmin_password,
        is_cn=cfg.garmin_is_cn,
        dry_run=args.dry_run,
    )
    state = SyncState(cfg.state_path)

    summary = run_sync(
        gh_client=gh_client,
        garmin_client=garmin_client,
        state=state,
        since_utc=since_utc,
        enabled_types=enabled_types,
        dry_run=args.dry_run,
        status_path=Path(args.status_path) if args.status_path else None,
        lookback_days=lookback_days,
        export_dir=cfg.export_dir,
    )

    logger.info(
        "Sync complete | exercises=%d (skipped %d) | sleep=%d (skipped %d) | weights=%d (skipped %d) | hydration=%d (skipped %d) | steps_csv_days=%d | errors=%d",
        summary.exercises_synced,
        summary.exercises_skipped,
        summary.sleep_synced,
        summary.sleep_skipped,
        summary.weights_synced,
        summary.weights_skipped,
        summary.hydration_synced,
        summary.hydration_skipped,
        summary.steps_days_exported,
        summary.errors,
    )
    return 1 if summary.errors else 0


if __name__ == "__main__":
    sys.exit(main())
