"""Google Health API v4 client and TCX/metric extractors."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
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


@dataclass
class SleepRecord:
    record_id: str
    start_time: datetime
    end_time: datetime
    duration_minutes: float


@dataclass
class HeartRateSample:
    timestamp: datetime
    bpm: int


def _parse_iso_utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _nearest_within(
    samples: list[tuple[datetime, float]], ts: datetime, window_seconds: float
) -> float | None:
    """Return the sample value nearest to `ts` within `window_seconds`, else None."""
    matched: float | None = None
    best_delta = window_seconds
    for sample_ts, value in samples:
        delta = abs((sample_ts - ts).total_seconds())
        if delta <= best_delta:
            best_delta = delta
            matched = value
    return matched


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


def build_fallback_tcx(
    record: ExerciseRecord,
    hr_samples: list[HeartRateSample] | None = None,
) -> bytes:
    """Generate a standards-compliant TCX file (with intraday HR trackpoints when available)."""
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

    avg_hr = record.average_hr
    max_hr: int | None = None
    if hr_samples:
        bpms = [s.bpm for s in hr_samples if s.bpm > 0]
        if bpms:
            avg_hr = avg_hr or int(round(sum(bpms) / len(bpms)))
            max_hr = max(bpms)

    if avg_hr:
        avg_hr_el = ET.SubElement(lap, f"{{{ns}}}AverageHeartRateBpm")
        ET.SubElement(avg_hr_el, f"{{{ns}}}Value").text = str(avg_hr)
    if max_hr:
        max_hr_el = ET.SubElement(lap, f"{{{ns}}}MaximumHeartRateBpm")
        ET.SubElement(max_hr_el, f"{{{ns}}}Value").text = str(max_hr)

    ET.SubElement(lap, f"{{{ns}}}Intensity").text = "Active"
    ET.SubElement(lap, f"{{{ns}}}TriggerMethod").text = "Manual"

    track = ET.SubElement(lap, f"{{{ns}}}Track")
    if hr_samples:
        total_dur = max(record.duration_seconds, 1.0)
        total_dist = record.distance_meters or 0.0
        for sample in sorted(hr_samples, key=lambda s: s.timestamp):
            elapsed = max(0.0, (sample.timestamp - record.start_time).total_seconds())
            frac = min(1.0, elapsed / total_dur)
            tp = ET.SubElement(track, f"{{{ns}}}Trackpoint")
            ET.SubElement(tp, f"{{{ns}}}Time").text = sample.timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")
            ET.SubElement(tp, f"{{{ns}}}DistanceMeters").text = f"{total_dist * frac:.2f}"
            hr_el = ET.SubElement(tp, f"{{{ns}}}HeartRateBpm")
            ET.SubElement(hr_el, f"{{{ns}}}Value").text = str(sample.bpm)
    else:
        for ts, dist in ((start_iso, 0.0), (end_iso, record.distance_meters or 0.0)):
            tp = ET.SubElement(track, f"{{{ns}}}Trackpoint")
            ET.SubElement(tp, f"{{{ns}}}Time").text = ts
            ET.SubElement(tp, f"{{{ns}}}DistanceMeters").text = f"{dist:.2f}"
            if avg_hr:
                hr_el = ET.SubElement(tp, f"{{{ns}}}HeartRateBpm")
                ET.SubElement(hr_el, f"{{{ns}}}Value").text = str(avg_hr)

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
                "Run `python scripts/auth_google.py` or bootstrap from GitHub Pages first."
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
                    "Google Health credentials are invalid and cannot be refreshed."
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
            if not resp.ok:
                logger.error(
                    "Google Health API request failed (HTTP %s %s): %s",
                    resp.status_code,
                    url,
                    resp.text,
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
        since_date = since_utc.astimezone(timezone.utc).strftime("%Y-%m-%d")
        points = self.list_data_points(
            data_type="exercise",
            filter_expr=f'exercise.interval.civil_start_time >= "{since_date}"',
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
                    average_hr=int(round(float(avg_hr))) if avg_hr is not None else None,
                    raw=dp,
                )
            )
        return records

    def list_heart_rate_samples(
        self, start_utc: datetime, end_utc: datetime
    ) -> list[HeartRateSample]:
        """Fetch intraday heart-rate samples between start_utc and end_utc."""
        s = start_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        e = end_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        points = self.list_data_points(
            data_type="heart-rate",
            filter_expr=(
                f'heart_rate.sample_time.physical_time >= "{s}" '
                f'AND heart_rate.sample_time.physical_time < "{e}"'
            ),
            page_size=1440,
        )
        samples: list[HeartRateSample] = []
        for dp in points:
            hr = dp.get("heartRate") or {}
            ts_raw = (hr.get("sampleTime") or {}).get("physicalTime")
            bpm = hr.get("beatsPerMinute")
            if ts_raw and bpm is not None:
                samples.append(HeartRateSample(timestamp=_parse_iso_utc(ts_raw), bpm=int(round(float(bpm)))))
        return samples

    def export_exercise_tcx(
        self, record: ExerciseRecord, include_heart_rate: bool = True
    ) -> bytes:
        """Download native TCX via :exportExerciseTcx?alt=media, falling back to HR-enriched TCX."""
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
        hr_samples: list[HeartRateSample] = []
        if include_heart_rate:
            try:
                hr_samples = self.list_heart_rate_samples(record.start_time, record.end_time)
            except Exception as exc:
                logger.warning("Could not enrich fallback TCX with HR samples: %s", exc)
        return build_fallback_tcx(record, hr_samples=hr_samples)

    def list_sleep_sessions(self, since_utc: datetime) -> list[SleepRecord]:
        """Fetch sleep sessions since `since_utc` (pageSize capped at 25 by API)."""
        since_str = since_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        points = self.list_data_points(
            data_type="sleep",
            filter_expr=f'sleep.interval.end_time >= "{since_str}"',
            page_size=25,
        )
        records: list[SleepRecord] = []
        for dp in points:
            sl = dp.get("sleep") or {}
            interval = sl.get("interval") or {}
            start_raw = interval.get("startTime")
            end_raw = interval.get("endTime")
            if not start_raw or not end_raw:
                continue
            start_dt = _parse_iso_utc(start_raw)
            end_dt = _parse_iso_utc(end_raw)
            dur_min = max((end_dt - start_dt).total_seconds() / 60.0, 1.0)
            records.append(
                SleepRecord(
                    record_id=_extract_id(dp.get("name", "")),
                    start_time=start_dt,
                    end_time=end_dt,
                    duration_minutes=round(dur_min, 1),
                )
            )
        return records

    def list_body_measurements(self, since_utc: datetime) -> list[WeightRecord]:
        """Fetch weight points, pair nearby body-fat % (15 min), and compute BMI.

        Google Health API has no built-in BMI data type (querying `bmi`
        returns HTTP 400), so BMI is calculated client-side from height:
        BMI = weight_kg / height_m^2, using the latest height at or before
        each weigh-in (else the earliest height on record).
        """
        since_str = since_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        weight_points = self.list_data_points(
            data_type="weight",
            filter_expr=f'weight.sample_time.physical_time >= "{since_str}"',
        )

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
                    fat_samples.append((_parse_iso_utc(ts_raw), round(float(pct), 2)))
        except requests.HTTPError as exc:
            logger.warning("Skipping body-fat lookup: %s", exc)

        height_samples: list[tuple[datetime, float]] = []
        try:
            # Height rarely changes: fetch all points (unfiltered) so an old
            # height still pairs with a recent weigh-in.
            height_points = self.list_data_points(data_type="height")
            for dp in height_points:
                h = dp.get("height") or {}
                ts_raw = (h.get("sampleTime") or {}).get("physicalTime")
                mm = h.get("heightMillimeters")
                height_m = (
                    float(mm) / 1000.0
                    if mm is not None
                    else (float(h["heightMeters"]) if h.get("heightMeters") is not None else None)
                )
                if ts_raw and height_m:
                    height_samples.append((_parse_iso_utc(ts_raw), height_m))
        except requests.HTTPError as exc:
            logger.warning("Skipping height lookup: %s", exc)

        def _bmi_for(ts: datetime, weight_kg: float) -> float | None:
            prior = [(hts, hm) for hts, hm in height_samples if hts <= ts]
            if prior:
                _, height_m = max(prior, key=lambda p: p[0])
            elif height_samples:
                _, height_m = min(height_samples, key=lambda p: p[0])
            else:
                return None
            if height_m <= 0:
                return None
            return round(weight_kg / (height_m * height_m), 2)

        records: list[WeightRecord] = []
        for dp in weight_points:
            w = dp.get("weight") or {}
            ts_raw = (w.get("sampleTime") or {}).get("physicalTime")
            grams = w.get("weightGrams")
            if not ts_raw or grams is None:
                continue
            ts = _parse_iso_utc(ts_raw)
            weight_kg = round(float(grams) / 1000.0, 3)

            records.append(
                WeightRecord(
                    record_id=_extract_id(dp.get("name", "")),
                    timestamp=ts,
                    weight_kg=weight_kg,
                    body_fat_pct=_nearest_within(fat_samples, ts, 900.0),
                    bmi=_bmi_for(ts, weight_kg),
                )
            )
        return records

    def list_hydration_logs(self, since_utc: datetime) -> list[HydrationRecord]:
        """Fetch hydration-log sessions since `since_utc`.

        The API rejects every server-side interval filter for this type
        (`hydration_log.interval.start_time` -> INVALID_DATA_POINT_FILTER),
        so fetch unfiltered and filter client-side by timestamp instead.
        """
        points = self.list_data_points(data_type="hydration-log")
        records: list[HydrationRecord] = []
        for dp in points:
            hl = dp.get("hydrationLog") or {}
            ts_raw = (hl.get("interval") or {}).get("startTime")
            vol_obj = hl.get("amountConsumed") or hl.get("volume") or {}
            ml = vol_obj.get("milliliters")
            if not ts_raw or ml is None:
                continue
            ts = _parse_iso_utc(ts_raw)
            if ts < since_utc:
                continue
            records.append(
                HydrationRecord(
                    record_id=_extract_id(dp.get("name", "")),
                    timestamp=ts,
                    volume_ml=float(ml),
                )
            )
        return records

    def daily_rollup(
        self, data_type: str, start_date: str, end_date: str
    ) -> list[dict[str, Any]]:
        """Fetch daily rollups for one data type (steps, total-calories, distance, floors).

        dailyRollUp takes a CivilTimeInterval range (start/end, each with date
        + time), not startDate/endDate. `end` is exclusive, so add 1 day to
        include end_date. total-calories is capped at 14 days per request
        (steps, distance and floors allow 90), so chunk longer ranges.
        """
        start_d = date.fromisoformat(start_date)
        end_d = date.fromisoformat(end_date) + timedelta(days=1)  # exclusive end
        max_days = 14 if data_type == "total-calories" else 90
        url = f"{GOOGLE_HEALTH_API_BASE}/users/me/dataTypes/{data_type}/dataPoints:dailyRollUp"

        results: list[dict[str, Any]] = []
        cur = start_d
        while cur < end_d:
            chunk_end = min(cur + timedelta(days=max_days), end_d)
            body = {
                "range": {
                    "start": _civil_time_dict(cur),
                    "end": _civil_time_dict(chunk_end),
                },
                "windowSizeDays": 1,
            }
            resp = self.session.post(
                url, headers=self._headers(), json=body, timeout=self.timeout
            )
            if not resp.ok:
                logger.error(
                    "Google Health dailyRollUp failed for %s (HTTP %s): %s",
                    data_type,
                    resp.status_code,
                    resp.text,
                )
            resp.raise_for_status()
            results.extend(resp.json().get("rollupDataPoints", []))
            cur = chunk_end
        return results

    def daily_steps_rollup(self, start_date: str, end_date: str) -> list[dict[str, Any]]:
        """Fetch daily step totals via dailyRollUp for Garmin Fitbit-CSV export."""
        return self.daily_rollup("steps", start_date, end_date)


def _date_dict(yyyy_mm_dd: str) -> dict[str, int]:
    y, m, d = (int(part) for part in yyyy_mm_dd.split("-"))
    return {"year": y, "month": m, "day": d}


def _civil_time_dict(d: date) -> dict[str, Any]:
    """CivilTimeInterval endpoint: midnight local date + zero time."""
    return {
        "date": {"year": d.year, "month": d.month, "day": d.day},
        "time": {"hours": 0, "minutes": 0, "seconds": 0, "nanos": 0},
    }
