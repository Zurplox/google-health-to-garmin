"""Google Health API v4 client and TCX/metric extractors."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials

from bridge.config import GOOGLE_HEALTH_API_BASE, GOOGLE_HEALTH_SCOPES

logger = logging.getLogger(__name__)


@dataclass
class ExerciseRecord:
    record_id: str
    resource_name: str
    exercise_type: str
    start_time: datetime
    end_time: datetime
    duration_seconds: float
    calories_kcal: float | None
    distance_meters: float | None
    average_hr: int | None
    raw: dict[str, Any]


@dataclass
class WeightRecord:
    record_id: str
    timestamp: datetime
    weight_kg: float
    body_fat_pct: float | None = None
    bmi: float | None = None


@dataclass
class HydrationRecord:
    record_id: str
    timestamp: datetime
    volume_ml: float


def _parse_iso_utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _extract_id(resource_name: str) -> str:
    return resource_name.rstrip("/").split("/")[-1]


def _map_tcx_sport(exercise_type: str) -> str:
    """Map Google Health exercise type strings to valid TCX Sport attributes."""
    upper = (exercise_type or "").upper()
    if any(tok in upper for tok in ("RUN", "JOG", "TREADMILL")):
        return "Running"
    if any(tok in upper for tok in ("BIK", "CYCL", "SPIN")):
        return "Biking"
    return "Other"


def build_fallback_tcx(record: ExerciseRecord) -> bytes:
    """Generate a standards-compliant TCX file when Google Health has no GPS TCX export."""
    ns = "http://www.garmin.com/xmlschemas/TrainingCenterDatabase/v2"
    ET.register_namespace("", ns)

    root = ET.Element(f"{{{ns}}}TrainingCenterDatabase")
    activities = ET.SubElement(root, f"{{{ns}}}Activities")
    activity = ET.SubElement(
        activities, f"{{{ns}}}Activity", {"Sport": _map_tcx_sport(record.exercise_type)}
    )

    start_iso = record.start_time.strftime("%Y-%m-%dT%H:%M:%SZ")
    end_iso = record.end_time.strftime("%Y-%m-%dT%H:%M:%SZ")

    ET.SubElement(activity, f"{{{ns}}}Id").text = start_iso
    lap = ET.SubElement(activity, f"{{{ns}}}Lap", {"StartTime": start_iso})
    ET.SubElement(lap, f"{{{ns}}}TotalTimeSeconds").text = f"{max(record.duration_seconds, 1.0):.1f}"
    ET.SubElement(lap, f"{{{ns}}}DistanceMeters").text = f"{record.distance_meters or 0.0:.2f}"
    ET.SubElement(lap, f"{{{ns}}}Calories").text = str(int(round(record.calories_kcal or 0)))

    if record.average_hr:
        avg_hr_el = ET.SubElement(lap, f"{{{ns}}}AverageHeartRateBpm")
        ET.SubElement(avg_hr_el, f"{{{ns}}}Value").text = str(record.average_hr)

    ET.SubElement(lap, f"{{{ns}}}Intensity").text = "Active"
    ET.SubElement(lap, f"{{{ns}}}TriggerMethod").text = "Manual"

    track = ET.SubElement(lap, f"{{{ns}}}Track")
    for ts, dist in ((start_iso, 0.0), (end_iso, record.distance_meters or 0.0)):
        tp = ET.SubElement(track, f"{{{ns}}}Trackpoint")
        ET.SubElement(tp, f"{{{ns}}}Time").text = ts
        ET.SubElement(tp, f"{{{ns}}}DistanceMeters").text = f"{dist:.2f}"
        if record.average_hr:
            hr_el = ET.SubElement(tp, f"{{{ns}}}HeartRateBpm")
            ET.SubElement(hr_el, f"{{{ns}}}Value").text = str(record.average_hr)

    ET.SubElement(activity, f"{{{ns}}}Notes").text = (
        f"Synced from Google Health ({record.exercise_type}, id={record.record_id})"
    )
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


class GoogleHealthClient:
    """Thin REST client for Google Health API v4 (health.googleapis.com/v4)."""

    def __init__(
        self,
        token_path: Path,
        session: requests.Session | None = None,
        timeout: int = 30,
    ) -> None:
        self.token_path = token_path
        self.timeout = timeout
        self.session = session or requests.Session()
        self._creds = self._load_credentials()

    def _load_credentials(self) -> Credentials:
        if not self.token_path.exists():
            raise FileNotFoundError(
                f"Google Health token file not found at {self.token_path}. "
                "Run `python scripts/auth_google.py` first."
            )
        creds = Credentials.from_authorized_user_file(
            str(self.token_path), scopes=GOOGLE_HEALTH_SCOPES
        )
        if not creds.valid:
            if creds.expired and creds.refresh_token:
                creds.refresh(Request())
                self.token_path.write_text(creds.to_json(), encoding="utf-8")
            else:
                raise RuntimeError(
                    "Google Health credentials are invalid and cannot be refreshed. "
                    "Re-run `python scripts/auth_google.py`."
                )
        return creds

    def _headers(self) -> dict[str, str]:
        if self._creds.expired and self._creds.refresh_token:
            self._creds.refresh(Request())
            self.token_path.write_text(self._creds.to_json(), encoding="utf-8")
        return {
            "Authorization": f"Bearer {self._creds.token}",
            "Accept": "application/json",
        }

    def list_data_points(
        self,
        data_type: str,
        filter_expr: str | None = None,
        page_size: int = 1000,
    ) -> list[dict[str, Any]]:
        """Paginate GET /v4/users/me/dataTypes/{dataType}/dataPoints."""
        url = f"{GOOGLE_HEALTH_API_BASE}/users/me/dataTypes/{data_type}/dataPoints"
        results: list[dict[str, Any]] = []
        page_token: str | None = None

        while True:
            params: dict[str, Any] = {"pageSize": page_size}
            if filter_expr:
                params["filter"] = filter_expr
            if page_token:
                params["pageToken"] = page_token

            resp = self.session.get(
                url, headers=self._headers(), params=params, timeout=self.timeout
            )
            resp.raise_for_status()
            payload = resp.json()
            results.extend(payload.get("dataPoints", []))
            page_token = payload.get("nextPageToken")
            if not page_token:
                break

        return results

    def list_exercises(self, since_utc: datetime) -> list[ExerciseRecord]:
        """Fetch exercise sessions since `since_utc` (pageSize capped at 25 by API)."""
        since_str = since_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        points = self.list_data_points(
            data_type="exercise",
            filter_expr=f'exercise.interval.start_time >= "{since_str}"',
            page_size=25,
        )
        records: list[ExerciseRecord] = []
        for dp in points:
            ex = dp.get("exercise") or {}
            interval = ex.get("interval") or {}
            start_raw = interval.get("startTime")
            end_raw = interval.get("endTime")
            if not start_raw or not end_raw:
                continue
            start_dt = _parse_iso_utc(start_raw)
            end_dt = _parse_iso_utc(end_raw)
            duration_s = max((end_dt - start_dt).total_seconds(), 1.0)

            metrics = ex.get("metricsSummary") or {}
            calories = metrics.get("caloriesKcal") or ex.get("caloriesKcal")
            distance_mm = metrics.get("distanceMillimeters") or ex.get("distanceMillimeters")
            distance_m = (
                float(distance_mm) / 1000.0
                if distance_mm is not None
                else metrics.get("distanceMeters")
            )
            avg_hr = metrics.get("averageHeartRateBeatsPerMinute") or ex.get("averageHeartRate")

            name = dp.get("name", "")
            records.append(
                ExerciseRecord(
                    record_id=_extract_id(name),
                    resource_name=name,
                    exercise_type=str(ex.get("exerciseType", "OTHER")),
                    start_time=start_dt,
                    end_time=end_dt,
                    duration_seconds=duration_s,
                    calories_kcal=float(calories) if calories is not None else None,
                    distance_meters=float(distance_m) if distance_m is not None else None,
                    average_hr=int(round(avg_hr)) if avg_hr is not None else None,
                    raw=dp,
                )
            )
        return records

    def export_exercise_tcx(self, record: ExerciseRecord) -> bytes:
        """Download native TCX via :exportExerciseTcx?alt=media, falling back to synthesized TCX."""
        url = (
            f"{GOOGLE_HEALTH_API_BASE}/users/me/dataTypes/exercise/"
            f"dataPoints/{record.record_id}:exportExerciseTcx"
        )
        headers = {
            "Authorization": f"Bearer {self._creds.token}",
            "Accept": "application/vnd.garmin.tcx+xml, application/xml, */*",
        }
        resp = self.session.get(
            url, headers=headers, params={"alt": "media"}, timeout=self.timeout
        )
        if resp.status_code == 200 and b"<TrainingCenterDatabase" in resp.content:
            return resp.content

        logger.warning(
            "Native TCX export unavailable for exercise %s (HTTP %s); generating fallback TCX.",
            record.record_id,
            resp.status_code,
        )
        return build_fallback_tcx(record)

    def list_body_measurements(self, since_utc: datetime) -> list[WeightRecord]:
        """Fetch weight points and pair nearby body-fat % readings within 15 minutes."""
        since_str = since_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        weight_points = self.list_data_points(
            data_type="weight",
            filter_expr=f'weight.sample_time.physical_time >= "{since_str}"',
        )

        # Fetch body-fat samples (best-effort if scope wasn't granted or no data exists).
        fat_samples: list[tuple[datetime, float]] = []
        try:
            fat_points = self.list_data_points(
                data_type="body-fat",
                filter_expr=f'body_fat.sample_time.physical_time >= "{since_str}"',
            )
            for dp in fat_points:
                bf = dp.get("bodyFat") or {}
                ts_raw = (bf.get("sampleTime") or {}).get("physicalTime")
                pct = bf.get("percentage")
                if ts_raw and pct is not None:
                    fat_samples.append((_parse_iso_utc(ts_raw), float(pct)))
        except requests.HTTPError as exc:
            logger.warning("Skipping body-fat lookup: %s", exc)

        records: list[WeightRecord] = []
        for dp in weight_points:
            w = dp.get("weight") or {}
            ts_raw = (w.get("sampleTime") or {}).get("physicalTime")
            grams = w.get("weightGrams")
            if not ts_raw or grams is None:
                continue
            ts = _parse_iso_utc(ts_raw)
            weight_kg = round(float(grams) / 1000.0, 3)

            matched_fat: float | None = None
            best_delta = 900.0  # 15 minutes
            for fat_ts, pct in fat_samples:
                delta = abs((fat_ts - ts).total_seconds())
                if delta <= best_delta:
                    best_delta = delta
                    matched_fat = round(pct, 2)

            records.append(
                WeightRecord(
                    record_id=_extract_id(dp.get("name", "")),
                    timestamp=ts,
                    weight_kg=weight_kg,
                    body_fat_pct=matched_fat,
                )
            )
        return records

    def list_hydration_logs(self, since_utc: datetime) -> list[HydrationRecord]:
        """Fetch hydration-log sessions since `since_utc`."""
        since_str = since_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        points = self.list_data_points(
            data_type="hydration-log",
            filter_expr=f'hydration_log.interval.start_time >= "{since_str}"',
        )
        records: list[HydrationRecord] = []
        for dp in points:
            hl = dp.get("hydrationLog") or {}
            ts_raw = (hl.get("interval") or {}).get("startTime")
            vol_obj = hl.get("amountConsumed") or hl.get("volume") or {}
            ml = vol_obj.get("milliliters")
            if not ts_raw or ml is None:
                continue
            records.append(
                HydrationRecord(
                    record_id=_extract_id(dp.get("name", "")),
                    timestamp=_parse_iso_utc(ts_raw),
                    volume_ml=float(ml),
                )
            )
        return records

    def daily_steps_rollup(self, start_date: str, end_date: str) -> list[dict[str, Any]]:
        """Fetch daily step totals via dailyRollUp for optional CSV export."""
        url = f"{GOOGLE_HEALTH_API_BASE}/users/me/dataTypes/steps/dataPoints:dailyRollUp"
        body = {
            "range": {
                "startDate": _date_dict(start_date),
                "endDate": _date_dict(end_date),
            },
            "windowSizeDays": 1,
        }
        resp = self.session.post(
            url, headers=self._headers(), json=body, timeout=self.timeout
        )
        resp.raise_for_status()
        return resp.json().get("rollupDataPoints", [])


def _date_dict(yyyy_mm_dd: str) -> dict[str, int]:
    y, m, d = (int(part) for part in yyyy_mm_dd.split("-"))
    return {"year": y, "month": m, "day": d}
