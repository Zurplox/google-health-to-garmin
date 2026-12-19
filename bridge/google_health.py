"""Google Health API v4 client and TCX/metric extractors."""

from __future__ import annotations

import logging
import math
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


@dataclass
class LocationSample:
    timestamp: datetime
    latitude: float
    longitude: float
    altitude_meters: float | None = None


@dataclass
class BloodPressureRecord:
    record_id: str
    timestamp: datetime
    systolic: int
    diastolic: int
    pulse: int | None = None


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


def _location_value(location: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = location.get(key)
        if isinstance(value, dict):
            for nested_key in ("meters", "value", "degrees"):
                if value.get(nested_key) is not None:
                    return value[nested_key]
        elif value is not None:
            return value
    return None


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
    location_samples: list[LocationSample] | None = None,
) -> bytes:
    """Generate TCX with route, elevation, and intraday HR samples when available."""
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

    hr_samples = [s for s in hr_samples or [] if s.bpm > 0]
    location_samples = sorted(
        (
            sample
            for sample in location_samples or []
            if -90 <= sample.latitude <= 90 and -180 <= sample.longitude <= 180
        ),
        key=lambda sample: sample.timestamp,
    )
    hr_samples.sort(key=lambda sample: sample.timestamp)

    avg_hr = (
        int(round(sum(sample.bpm for sample in hr_samples) / len(hr_samples)))
        if hr_samples
        else record.average_hr
    )
    max_hr = max((sample.bpm for sample in hr_samples), default=None)

    if avg_hr:
        avg_hr_el = ET.SubElement(lap, f"{{{ns}}}AverageHeartRateBpm")
        ET.SubElement(avg_hr_el, f"{{{ns}}}Value").text = str(avg_hr)
    if max_hr:
        max_hr_el = ET.SubElement(lap, f"{{{ns}}}MaximumHeartRateBpm")
        ET.SubElement(max_hr_el, f"{{{ns}}}Value").text = str(max_hr)

    ET.SubElement(lap, f"{{{ns}}}Intensity").text = "Active"
    ET.SubElement(lap, f"{{{ns}}}TriggerMethod").text = "Manual"

    route_distances = [0.0]
    for previous, current in zip(location_samples, location_samples[1:]):
        lat1, lat2 = math.radians(previous.latitude), math.radians(current.latitude)
        dlat = lat2 - lat1
        dlon = math.radians(current.longitude - previous.longitude)
        haversine = (
            math.sin(dlat / 2) ** 2
            + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
        )
        route_distances.append(
            route_distances[-1] + 2 * 6_371_000 * math.asin(math.sqrt(haversine))
        )
    route_length = route_distances[-1] if route_distances else 0.0
    total_distance = (
        record.distance_meters
        if record.distance_meters is not None
        else route_length
    ) or 0.0
    distance_scale = total_distance / route_length if route_length else 1.0
    route_distances = [distance * distance_scale for distance in route_distances]

    locations_by_time = {sample.timestamp: (index, sample) for index, sample in enumerate(location_samples)}
    hr_by_time: dict[datetime, int] = {}
    for sample in hr_samples:
        hr_by_time[sample.timestamp] = sample.bpm
    point_times = sorted(set(locations_by_time) | set(hr_by_time))
    if not point_times:
        point_times = [record.start_time, record.end_time]

    def _distance_at(ts: datetime) -> float:
        if not location_samples:
            elapsed = max(0.0, (ts - record.start_time).total_seconds())
            duration = max(record.duration_seconds, 1.0)
            return total_distance * min(1.0, elapsed / duration)
        if ts <= location_samples[0].timestamp:
            return route_distances[0]
        if ts >= location_samples[-1].timestamp:
            return route_distances[-1]
        for index, (left, right) in enumerate(zip(location_samples, location_samples[1:])):
            if left.timestamp <= ts <= right.timestamp:
                span = (right.timestamp - left.timestamp).total_seconds()
                fraction = (
                    (ts - left.timestamp).total_seconds() / span if span > 0 else 0.0
                )
                return route_distances[index] + (
                    route_distances[index + 1] - route_distances[index]
                ) * fraction
        return route_distances[-1]

    track = ET.SubElement(lap, f"{{{ns}}}Track")
    for ts in point_times:
        tp = ET.SubElement(track, f"{{{ns}}}Trackpoint")
        ET.SubElement(tp, f"{{{ns}}}Time").text = ts.strftime("%Y-%m-%dT%H:%M:%SZ")
        location_entry = locations_by_time.get(ts)
        if location_entry:
            sample = location_entry[1]
            position = ET.SubElement(tp, f"{{{ns}}}Position")
            ET.SubElement(position, f"{{{ns}}}LatitudeDegrees").text = str(sample.latitude)
            ET.SubElement(position, f"{{{ns}}}LongitudeDegrees").text = str(sample.longitude)
            if sample.altitude_meters is not None:
                ET.SubElement(tp, f"{{{ns}}}AltitudeMeters").text = str(sample.altitude_meters)
        ET.SubElement(tp, f"{{{ns}}}DistanceMeters").text = f"{_distance_at(ts):.2f}"
        bpm = hr_by_time.get(ts)
        if bpm is not None:
            hr_el = ET.SubElement(tp, f"{{{ns}}}HeartRateBpm")
            ET.SubElement(hr_el, f"{{{ns}}}Value").text = str(bpm)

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

    def list_location_samples(
        self, start_utc: datetime, end_utc: datetime
    ) -> list[LocationSample]:
        """Fetch GPS points for an exercise interval."""
        start = start_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        end = end_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        points = self.list_data_points(
            data_type="location",
            filter_expr=(
                f'location.sample_time.physical_time >= "{start}" '
                f'AND location.sample_time.physical_time < "{end}"'
            ),
            page_size=5000,
        )
        samples: list[LocationSample] = []
        for dp in points:
            location = dp.get("location") or {}
            sample_time = location.get("sampleTime") or {}
            timestamp = sample_time.get("physicalTime") or dp.get("timestamp")
            latitude = _location_value(
                location, "latitudeDegrees", "latitude", "lat"
            )
            longitude = _location_value(
                location, "longitudeDegrees", "longitude", "lon", "lng"
            )
            if not timestamp or latitude is None or longitude is None:
                continue
            altitude = _location_value(
                location, "altitudeMeters", "altitude", "elevationMeters", "elevation"
            )
            try:
                samples.append(
                    LocationSample(
                        timestamp=_parse_iso_utc(str(timestamp)),
                        latitude=float(latitude),
                        longitude=float(longitude),
                        altitude_meters=float(altitude) if altitude is not None else None,
                    )
                )
            except (TypeError, ValueError):
                logger.warning("Skipping malformed Google Health location point.")
        return samples

    def list_blood_pressure(self, since_utc: datetime) -> list[BloodPressureRecord]:
        """Fetch blood-pressure readings since `since_utc`, if the token permits it."""
        since = since_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            points = self.list_data_points(
                data_type="blood-pressure",
                filter_expr=f'blood_pressure.sample_time.physical_time >= "{since}"',
            )
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code in (400, 403, 404):
                logger.warning(
                    "Google Health blood-pressure data is unavailable (HTTP %s); skipping.",
                    exc.response.status_code,
                )
                return []
            raise

        def metric(source: dict[str, Any], *keys: str) -> float | None:
            for key in keys:
                value = source.get(key)
                if isinstance(value, dict):
                    for unit_key in (
                        "millimetersOfMercury",
                        "mmHg",
                        "beatsPerMinute",
                        "value",
                    ):
                        if value.get(unit_key) is not None:
                            value = value[unit_key]
                            break
                if value is not None:
                    try:
                        return float(value)
                    except (TypeError, ValueError):
                        continue
            return None

        records: list[BloodPressureRecord] = []
        for dp in points:
            bp = dp.get("bloodPressure") or {}
            sample_time = bp.get("sampleTime") or {}
            timestamp = (
                sample_time.get("physicalTime")
                or bp.get("timestamp")
                or dp.get("timestamp")
            )
            systolic = metric(
                bp,
                "systolicMillimetersOfMercury",
                "systolicMmHg",
                "systolicPressure",
                "systolic",
            )
            diastolic = metric(
                bp,
                "diastolicMillimetersOfMercury",
                "diastolicMmHg",
                "diastolicPressure",
                "diastolic",
            )
            pulse = metric(
                bp,
                "pulseBeatsPerMinute",
                "pulseBpm",
                "heartRateBeatsPerMinute",
                "heartRateBpm",
                "beatsPerMinute",
                "pulse",
                "heartRate",
            )
            if not timestamp or systolic is None or diastolic is None:
                continue
            try:
                ts = _parse_iso_utc(str(timestamp))
                if ts < since_utc:
                    continue
                records.append(
                    BloodPressureRecord(
                        record_id=_extract_id(dp.get("name", "")),
                        timestamp=ts,
                        systolic=int(round(systolic)),
                        diastolic=int(round(diastolic)),
                        pulse=int(round(pulse)) if pulse is not None else None,
                    )
                )
            except (TypeError, ValueError):
                logger.warning("Skipping malformed Google Health blood-pressure point.")
        return records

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
        location_samples: list[LocationSample] = []
        try:
            location_samples = self.list_location_samples(
                record.start_time, record.end_time
            )
        except Exception as exc:
            logger.warning("Could not enrich fallback TCX with GPS samples: %s", exc)
        return build_fallback_tcx(
            record, hr_samples=hr_samples, location_samples=location_samples
        )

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
