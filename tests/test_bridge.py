"""Unit tests for the Google Health -> Garmin Connect bridge."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from bridge.garmin_client import GarminBridgeClient
from bridge.google_health import (
    ExerciseRecord,
    GoogleHealthClient,
    HydrationRecord,
    SleepRecord,
    WeightRecord,
    build_fallback_tcx,
)
from bridge.state import SyncState
from bridge.sync import export_fitbit_style_csv, run_sync


class FakeResponse:
    def __init__(self, payload: dict | None = None, content: bytes = b"", status_code: int = 200, text: str = ""):
        self._payload = payload or {}
        self.content = content
        self.status_code = status_code
        self.ok = status_code < 400
        self.text = text or json.dumps(self._payload)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._payload


class TestBridge(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.token_path = self.root / "google_token.json"
        self.token_path.write_text(
            json.dumps(
                {
                    "token": "fake-access-token",
                    "refresh_token": "fake-refresh-token",
                    "token_uri": "https://oauth2.googleapis.com/token",
                    "client_id": "fake-id",
                    "client_secret": "fake-secret",
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    @patch("bridge.garmin_client.Garmin")
    def test_dry_run_persists_garmin_tokens_after_login(self, garmin_cls: MagicMock) -> None:
        token_dir = self.root / "garmin_tokens"
        token_dir.mkdir()
        (token_dir / "garmin_tokens.json").write_text("{}", encoding="utf-8")

        client = MagicMock()
        garmin_cls.return_value = client

        bridge = GarminBridgeClient(token_dir=token_dir, dry_run=True)
        bridge.connect()

        client.login.assert_called_once_with(str(token_dir))
        client.client.dump.assert_called_once_with(str(token_dir))
        self.assertIs(bridge._client, client)

    @patch("bridge.google_health.Credentials.from_authorized_user_file")
    def test_parse_weight_and_pair_body_fat(self, mock_creds_loader: MagicMock) -> None:
        creds = MagicMock(valid=True, expired=False, token="tok")
        mock_creds_loader.return_value = creds

        session = MagicMock()
        session.get.side_effect = [
            FakeResponse(
                {
                    "dataPoints": [
                        {
                            "name": "users/me/dataTypes/weight/dataPoints/w-101",
                            "weight": {
                                "sampleTime": {"physicalTime": "2026-12-08T07:00:00Z"},
                                "weightGrams": 72450,
                            },
                        }
                    ]
                }
            ),
            FakeResponse(
                {
                    "dataPoints": [
                        {
                            "name": "users/me/dataTypes/body-fat/dataPoints/bf-101",
                            "bodyFat": {
                                "sampleTime": {"physicalTime": "2026-12-08T07:02:00Z"},
                                "percentage": 16.4,
                            },
                        }
                    ]
                }
            ),
            FakeResponse(
                {
                    "dataPoints": [
                        {
                            "name": "users/me/dataTypes/height/dataPoints/h-101",
                            "height": {
                                "sampleTime": {"physicalTime": "2026-12-01T07:00:00Z"},
                                "heightMillimeters": "1750",
                            },
                        }
                    ]
                }
            ),
        ]

        client = GoogleHealthClient(self.token_path, session=session)
        weights = client.list_body_measurements(datetime(2026, 12, 1, tzinfo=timezone.utc))

        self.assertEqual(len(weights), 1)
        self.assertEqual(weights[0].record_id, "w-101")
        self.assertAlmostEqual(weights[0].weight_kg, 72.45)
        self.assertAlmostEqual(weights[0].body_fat_pct, 16.4)
        # BMI computed client-side: 72.45 / 1.75^2 = 23.66.
        self.assertAlmostEqual(weights[0].bmi, 23.66)

    @patch("bridge.google_health.Credentials.from_authorized_user_file")
    def test_bmi_computed_from_older_height(self, mock_creds_loader: MagicMock) -> None:
        creds = MagicMock(valid=True, expired=False, token="tok")
        mock_creds_loader.return_value = creds

        session = MagicMock()
        session.get.side_effect = [
            FakeResponse(
                {
                    "dataPoints": [
                        {
                            "name": "users/me/dataTypes/weight/dataPoints/w-201",
                            "weight": {
                                "sampleTime": {"physicalTime": "2026-12-08T07:00:00Z"},
                                "weightGrams": 72450,
                            },
                        }
                    ]
                }
            ),
            FakeResponse({"dataPoints": []}),
            FakeResponse(
                {
                    "dataPoints": [
                        {
                            "name": "users/me/dataTypes/height/dataPoints/h-201",
                            "height": {
                                # Height recorded 18 days earlier still pairs (height is static).
                                "sampleTime": {"physicalTime": "2026-11-20T07:00:00Z"},
                                "heightMillimeters": "1750",
                            },
                        }
                    ]
                }
            ),
        ]

        client = GoogleHealthClient(self.token_path, session=session)
        weights = client.list_body_measurements(datetime(2026, 12, 1, tzinfo=timezone.utc))

        self.assertEqual(len(weights), 1)
        self.assertAlmostEqual(weights[0].bmi, 23.66)

    def test_fitbit_csv_includes_calories_steps_distance_floors(self) -> None:
        def _rollup(data_type: str, start_date: str, end_date: str) -> list[dict]:
            payloads = {
                "steps": [
                    {"civilStartTime": {"date": {"year": 2026, "month": 12, "day": 8}}, "steps": {"countSum": "8432"}},
                    {"civilStartTime": {"date": {"year": 2026, "month": 12, "day": 9}}, "steps": {"countSum": "10200"}},
                ],
                "total-calories": [
                    {"civilStartTime": {"date": {"year": 2026, "month": 12, "day": 8}}, "totalCalories": {"energyKcalSum": "2150"}},
                    {"civilStartTime": {"date": {"year": 2026, "month": 12, "day": 9}}, "totalCalories": {"energyKcalSum": "2400"}},
                ],
                "distance": [
                    {"civilStartTime": {"date": {"year": 2026, "month": 12, "day": 8}}, "distance": {"distanceMillimetersSum": "6500000"}},
                    {"civilStartTime": {"date": {"year": 2026, "month": 12, "day": 9}}, "distance": {"distanceMillimetersSum": "8200000"}},
                ],
                "floors": [
                    {"civilStartTime": {"date": {"year": 2026, "month": 12, "day": 8}}, "floors": {"countSum": "12"}},
                    {"civilStartTime": {"date": {"year": 2026, "month": 12, "day": 9}}, "floors": {"countSum": "8"}},
                ],
            }
            return payloads[data_type]

        gh = MagicMock()
        gh.daily_rollup.side_effect = _rollup

        out_path, count = export_fitbit_style_csv(
            gh, datetime(2026, 12, 8, tzinfo=timezone.utc), self.root / "exports"
        )
        self.assertEqual(count, 2)
        with out_path.open(encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(rows[0], ["Activities"])
        self.assertEqual(rows[1], ["Date", "Calories Burned", "Steps", "Distance", "Floors"])
        self.assertEqual(rows[2], ["2026-12-08", "2150", "8432", "6.5", "12"])
        self.assertEqual(rows[3], ["2026-12-09", "2400", "10200", "8.2", "8"])

    @patch("bridge.google_health.Credentials.from_authorized_user_file")
    def test_exercise_and_sleep_filters_use_api_v4_fields(self, mock_creds_loader: MagicMock) -> None:
        creds = MagicMock(valid=True, expired=False, token="tok")
        mock_creds_loader.return_value = creds

        session = MagicMock()
        session.get.side_effect = [
            FakeResponse({"dataPoints": []}),
            FakeResponse({"dataPoints": []}),
        ]

        client = GoogleHealthClient(self.token_path, session=session)
        since = datetime(2026, 12, 1, 10, 30, 0, tzinfo=timezone.utc)
        client.list_exercises(since)
        client.list_sleep_sessions(since)

        exercise_filter = session.get.call_args_list[0].kwargs["params"]["filter"]
        sleep_filter = session.get.call_args_list[1].kwargs["params"]["filter"]
        # Date-only civil_start_time, no Z suffix (HTTP 400 with start_time before).
        self.assertEqual(exercise_filter, 'exercise.interval.civil_start_time >= "2026-12-01"')
        self.assertEqual(sleep_filter, 'sleep.interval.end_time >= "2026-12-01T10:30:00Z"')

    @patch("bridge.google_health.Credentials.from_authorized_user_file")
    def test_list_data_points_logs_api_error_body(self, mock_creds_loader: MagicMock) -> None:
        creds = MagicMock(valid=True, expired=False, token="tok")
        mock_creds_loader.return_value = creds

        session = MagicMock()
        session.get.return_value = FakeResponse(
            {"error": {"message": "Invalid filter"}}, status_code=400, text="Invalid filter"
        )

        client = GoogleHealthClient(self.token_path, session=session)
        with self.assertLogs("bridge.google_health", level="ERROR") as logs:
            with self.assertRaises(RuntimeError):
                client.list_data_points(data_type="exercise")
        self.assertTrue(any("Invalid filter" in line for line in logs.output))

    @patch("bridge.google_health.Credentials.from_authorized_user_file")
    def test_exercise_parses_string_numbers(self, mock_creds_loader: MagicMock) -> None:
        creds = MagicMock(valid=True, expired=False, token="tok")
        mock_creds_loader.return_value = creds

        session = MagicMock()
        session.get.return_value = FakeResponse(
            {
                "dataPoints": [
                    {
                        "name": "users/me/dataTypes/exercise/dataPoints/ex-99",
                        "exercise": {
                            "exerciseType": "RUNNING",
                            "interval": {
                                "startTime": "2026-12-08T06:00:00Z",
                                "endTime": "2026-12-08T06:30:00Z",
                            },
                            "metricsSummary": {
                                "caloriesKcal": "340",
                                "distanceMillimeters": "5000",
                                # Google returns this as a string; round() on str raises TypeError.
                                "averageHeartRateBeatsPerMinute": "152",
                            },
                        },
                    }
                ]
            }
        )

        client = GoogleHealthClient(self.token_path, session=session)
        exercises = client.list_exercises(datetime(2026, 12, 1, tzinfo=timezone.utc))

        self.assertEqual(len(exercises), 1)
        self.assertEqual(exercises[0].average_hr, 152)
        self.assertAlmostEqual(exercises[0].calories_kcal, 340.0)

    @patch("bridge.google_health.Credentials.from_authorized_user_file")
    def test_hydration_filters_client_side_without_server_filter(self, mock_creds_loader: MagicMock) -> None:
        creds = MagicMock(valid=True, expired=False, token="tok")
        mock_creds_loader.return_value = creds

        session = MagicMock()
        session.get.return_value = FakeResponse(
            {
                "dataPoints": [
                    {
                        "name": "users/me/dataTypes/hydration-log/dataPoints/h-old",
                        "hydrationLog": {
                            "interval": {"startTime": "2026-11-01T09:00:00Z"},
                            "amountConsumed": {"milliliters": 250},
                        },
                    },
                    {
                        "name": "users/me/dataTypes/hydration-log/dataPoints/h-new",
                        "hydrationLog": {
                            "interval": {"startTime": "2026-12-08T09:00:00Z"},
                            "amountConsumed": {"milliliters": 500},
                        },
                    },
                ]
            }
        )

        client = GoogleHealthClient(self.token_path, session=session)
        logs = client.list_hydration_logs(datetime(2026, 12, 1, tzinfo=timezone.utc))

        # No server-side filter param: the API rejects hydration_log.interval.start_time.
        self.assertNotIn("filter", session.get.call_args.kwargs["params"])
        self.assertEqual([r.record_id for r in logs], ["h-new"])
        self.assertEqual(logs[0].volume_ml, 500.0)

    @patch("bridge.google_health.Credentials.from_authorized_user_file")
    def test_daily_rollup_uses_civil_interval_and_chunks_calories(self, mock_creds_loader: MagicMock) -> None:
        creds = MagicMock(valid=True, expired=False, token="tok")
        mock_creds_loader.return_value = creds

        session = MagicMock()
        session.post.return_value = FakeResponse({"rollupDataPoints": []})

        client = GoogleHealthClient(self.token_path, session=session)
        client.daily_rollup("total-calories", "2026-11-10", "2026-12-10")

        # 31 days inclusive -> 14 + 14 + 3 day chunks, end exclusive (+1 day).
        self.assertEqual(session.post.call_count, 3)
        bodies = [c.kwargs["json"] for c in session.post.call_args_list]
        self.assertEqual(bodies[0]["range"]["start"]["date"], {"year": 2026, "month": 11, "day": 10})
        self.assertEqual(bodies[0]["range"]["end"]["date"], {"year": 2026, "month": 11, "day": 24})
        self.assertEqual(bodies[0]["range"]["start"]["time"], {"hours": 0, "minutes": 0, "seconds": 0, "nanos": 0})
        self.assertEqual(bodies[2]["range"]["end"]["date"], {"year": 2026, "month": 12, "day": 11})
        self.assertNotIn("startDate", bodies[0]["range"])
        self.assertNotIn("endDate", bodies[0]["range"])

        session.post.reset_mock()
        client.daily_rollup("steps", "2026-11-10", "2026-12-10")
        self.assertEqual(session.post.call_count, 1)

    def test_sleep_skipped_when_garmin_has_sleep(self) -> None:
        bridge = GarminBridgeClient(token_dir=self.root / "garmin_tokens")
        mock_client = MagicMock()
        mock_client.get_sleep_data.return_value = {
            "dailySleepDTO": {
                "id": 12345,
                "sleepTimeSeconds": 27000,
                "sleepStartTimestampGMT": 1765234800000,
            }
        }
        bridge._client = mock_client

        rec = SleepRecord(
            record_id="s-1",
            start_time=datetime(2026, 12, 8, 23, 0, 0, tzinfo=timezone.utc),
            end_time=datetime(2026, 12, 9, 7, 0, 0, tzinfo=timezone.utc),
            duration_minutes=480.0,
        )
        self.assertEqual(bridge.upload_sleep(rec), "skipped_existing_garmin_sleep")
        mock_client.create_sleep_window.assert_not_called()
        mock_client.set_sleep_window.assert_not_called()

    def test_sleep_creates_window_only_when_garmin_has_none(self) -> None:
        bridge = GarminBridgeClient(token_dir=self.root / "garmin_tokens")
        mock_client = MagicMock()
        mock_client.get_sleep_data.return_value = {}
        bridge._client = mock_client

        rec = SleepRecord(
            record_id="s-1",
            start_time=datetime(2026, 12, 8, 23, 0, 0, tzinfo=timezone.utc),
            end_time=datetime(2026, 12, 9, 7, 0, 0, tzinfo=timezone.utc),
            duration_minutes=480.0,
        )
        self.assertEqual(bridge.upload_sleep(rec), "sleep_window_created")
        mock_client.create_sleep_window.assert_called_once_with(
            "2026-12-09", rec.start_time, rec.end_time
        )

        # "already exists" from create is a skip, not an error.
        mock_client.create_sleep_window.side_effect = RuntimeError(
            "409 sleep window already exists"
        )
        self.assertEqual(bridge.upload_sleep(rec), "skipped_existing_garmin_sleep")

    def test_exercise_skipped_when_garmin_activity_overlaps(self) -> None:
        bridge = GarminBridgeClient(token_dir=self.root / "garmin_tokens")
        mock_client = MagicMock()
        mock_client.get_activities_by_date.return_value = [
            {
                "activityId": 999,
                "startTimeGMT": "2026-12-08 07:00:00",
                "duration": 3600.0,
            }
        ]
        bridge._client = mock_client

        def _exercise(start: datetime, end: datetime) -> ExerciseRecord:
            return ExerciseRecord(
                record_id="e-1",
                resource_name="exercises/e-1",
                exercise_type="running",
                start_time=start,
                end_time=end,
                duration_seconds=(end - start).total_seconds(),
                calories_kcal=None,
                distance_meters=None,
                average_hr=None,
                raw={},
            )

        # Overlapping interval: Garmin 07:00-08:00 vs Google 07:30-08:00.
        overlapping = _exercise(
            datetime(2026, 12, 8, 7, 30, tzinfo=timezone.utc),
            datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(
            bridge.upload_exercise_tcx(overlapping, b"<tcx/>"),
            "skipped_existing_garmin_activity",
        )
        # No overlap, but starts within 15 min of the Garmin activity.
        nearby = _exercise(
            datetime(2026, 12, 8, 7, 10, tzinfo=timezone.utc),
            datetime(2026, 12, 8, 7, 15, tzinfo=timezone.utc),
        )
        self.assertEqual(
            bridge.upload_exercise_tcx(nearby, b"<tcx/>"),
            "skipped_existing_garmin_activity",
        )
        mock_client.upload_activity.assert_not_called()
        # Activities were fetched once and cached for both checks.
        mock_client.get_activities_by_date.assert_called_once()

    def test_weight_skipped_when_garmin_weigh_in_exists(self) -> None:
        bridge = GarminBridgeClient(token_dir=self.root / "garmin_tokens")
        mock_client = MagicMock()
        mock_client.get_weigh_ins.return_value = {
            "dateWeightList": [{"date": "2026-12-08", "weight": 63500}]
        }
        bridge._client = mock_client
        bridge.preload_existing("2026-12-01", "2026-12-10")

        same_day = WeightRecord(
            record_id="w-1",
            timestamp=datetime(2026, 12, 8, 7, 0, 0, tzinfo=timezone.utc),
            weight_kg=63.5,
            body_fat_pct=20.0,
            bmi=22.5,
        )
        self.assertEqual(bridge.upload_weight(same_day), "skipped_existing_garmin_weight")
        mock_client.add_body_composition.assert_not_called()
        mock_client.add_weigh_in.assert_not_called()

        other_day = WeightRecord(
            record_id="w-2",
            timestamp=datetime(2026, 12, 9, 7, 0, 0, tzinfo=timezone.utc),
            weight_kg=63.4,
        )
        self.assertEqual(bridge.upload_weight(other_day), "uploaded")
        mock_client.add_weigh_in.assert_called_once()

    def test_hydration_skipped_when_garmin_has_water(self) -> None:
        bridge = GarminBridgeClient(token_dir=self.root / "garmin_tokens")
        mock_client = MagicMock()
        mock_client.get_hydration_data.return_value = {"valueInML": 500.0}
        bridge._client = mock_client

        rec = HydrationRecord(
            record_id="h-1",
            timestamp=datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc),
            volume_ml=250.0,
        )
        self.assertEqual(bridge.upload_hydration(rec), "skipped_existing_garmin_hydration")
        mock_client.add_hydration_data.assert_not_called()
        # Hydration was queried once for the day and cached.
        mock_client.get_hydration_data.assert_called_once_with("2026-12-08")

    def test_nap_skipped_when_garmin_already_has_nap(self) -> None:
        bridge = GarminBridgeClient(token_dir=self.root / "garmin_tokens")
        mock_client = MagicMock()
        mock_client.get_sleep_data.return_value = {
            "dailySleepDTO": {"napTimeSeconds": 1800}
        }
        bridge._client = mock_client

        now = datetime.now(timezone.utc)
        rec = SleepRecord(
            record_id="s-nap",
            start_time=now - timedelta(minutes=90),
            end_time=now - timedelta(minutes=30),
            duration_minutes=60.0,
        )
        self.assertEqual(bridge.upload_sleep(rec), "skipped_existing_garmin_sleep")
        mock_client.add_nap.assert_not_called()

    def test_skipped_existing_garmin_exercise_is_persisted_not_retried(self) -> None:
        gh = MagicMock()
        gh.list_exercises.return_value = [
            ExerciseRecord(
                record_id="e-1",
                resource_name="exercises/e-1",
                exercise_type="running",
                start_time=datetime(2026, 12, 8, 7, 30, tzinfo=timezone.utc),
                end_time=datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc),
                duration_seconds=1800.0,
                calories_kcal=None,
                distance_meters=None,
                average_hr=None,
                raw={},
            )
        ]
        gh.export_exercise_tcx.return_value = b"<tcx/>"
        garmin = MagicMock()
        garmin.upload_exercise_tcx.return_value = "skipped_existing_garmin_activity"

        state_file = self.root / "state.json"
        state = SyncState(state_file)
        since = datetime(2026, 12, 1, tzinfo=timezone.utc)

        first = run_sync(gh, garmin, state, since, {"exercises"}, dry_run=False)
        self.assertEqual((first.exercises_skipped, first.errors), (1, 0))

        reloaded = SyncState(state_file)
        second = run_sync(gh, garmin, reloaded, since, {"exercises"}, dry_run=False)
        self.assertEqual((second.exercises_synced, second.exercises_skipped), (0, 1))
        garmin.upload_exercise_tcx.assert_called_once()

    def test_past_nap_skipped_without_error(self) -> None:
        bridge = GarminBridgeClient(token_dir=self.root / "garmin_tokens")
        mock_client = MagicMock()
        bridge._client = mock_client

        now = datetime.now(timezone.utc)
        rec = SleepRecord(
            record_id="s-nap",
            start_time=now - timedelta(days=1, minutes=60),
            end_time=now - timedelta(days=1),
            duration_minutes=60.0,
        )
        self.assertEqual(bridge.upload_sleep(rec), "skipped_past_nap")
        mock_client.add_nap.assert_not_called()

        # Same outcome when Garmin itself rejects a nap ending before today.
        mock_client.add_nap.side_effect = RuntimeError(
            "napEndTimestampGMT must be today"
        )
        rec_today = SleepRecord(
            record_id="s-nap2",
            start_time=now - timedelta(minutes=90),
            end_time=now - timedelta(minutes=30),
            duration_minutes=60.0,
        )
        self.assertEqual(bridge.upload_sleep(rec_today), "skipped_past_nap")

    def test_skipped_past_nap_is_persisted_not_retried(self) -> None:
        gh = MagicMock()
        gh.list_sleep_sessions.return_value = [
            SleepRecord(
                record_id="s-nap",
                start_time=datetime(2026, 12, 8, 13, 0, 0, tzinfo=timezone.utc),
                end_time=datetime(2026, 12, 8, 14, 0, 0, tzinfo=timezone.utc),
                duration_minutes=60.0,
            )
        ]
        garmin = MagicMock()
        garmin.upload_sleep.return_value = "skipped_past_nap"

        state_file = self.root / "state.json"
        state = SyncState(state_file)
        since = datetime(2026, 12, 1, tzinfo=timezone.utc)

        first = run_sync(gh, garmin, state, since, {"sleep"}, dry_run=False)
        self.assertEqual((first.sleep_skipped, first.errors), (1, 0))

        reloaded = SyncState(state_file)
        second = run_sync(gh, garmin, reloaded, since, {"sleep"}, dry_run=False)
        self.assertEqual((second.sleep_synced, second.sleep_skipped), (0, 1))
        garmin.upload_sleep.assert_called_once()

    def test_dry_run_guards_still_skip(self) -> None:
        """Dry-run runs the read-only Garmin-first guards; only writes are skipped."""
        bridge = GarminBridgeClient(token_dir=self.root / "garmin_tokens", dry_run=True)
        mock_client = MagicMock()
        mock_client.get_activities_by_date.return_value = [
            {
                "activityId": 999,
                "startTimeGMT": "2026-12-08 07:00:00",
                "duration": 3600.0,
            }
        ]
        mock_client.get_sleep_data.return_value = {
            "dailySleepDTO": {"id": 12345, "sleepTimeSeconds": 27000}
        }
        mock_client.get_weigh_ins.return_value = {
            "dateWeightList": [{"date": "2026-12-08"}]
        }
        mock_client.get_hydration_data.return_value = {"valueInML": 500.0}
        bridge._client = mock_client
        bridge.preload_existing("2026-12-01", "2026-12-10")

        exercise = ExerciseRecord(
            record_id="e-1",
            resource_name="exercises/e-1",
            exercise_type="running",
            start_time=datetime(2026, 12, 8, 7, 30, tzinfo=timezone.utc),
            end_time=datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc),
            duration_seconds=1800.0,
            calories_kcal=None,
            distance_meters=None,
            average_hr=None,
            raw={},
        )
        self.assertEqual(
            bridge.upload_exercise_tcx(exercise, b"<tcx/>"),
            "skipped_existing_garmin_activity",
        )
        sleep = SleepRecord(
            record_id="s-1",
            start_time=datetime(2026, 12, 8, 23, 0, 0, tzinfo=timezone.utc),
            end_time=datetime(2026, 12, 9, 7, 0, 0, tzinfo=timezone.utc),
            duration_minutes=480.0,
        )
        self.assertEqual(bridge.upload_sleep(sleep), "skipped_existing_garmin_sleep")
        weight = WeightRecord(
            record_id="w-1",
            timestamp=datetime(2026, 12, 8, 7, 0, 0, tzinfo=timezone.utc),
            weight_kg=63.5,
        )
        self.assertEqual(bridge.upload_weight(weight), "skipped_existing_garmin_weight")
        hydration = HydrationRecord(
            record_id="h-1",
            timestamp=datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc),
            volume_ml=250.0,
        )
        self.assertEqual(
            bridge.upload_hydration(hydration), "skipped_existing_garmin_hydration"
        )
        mock_client.upload_activity.assert_not_called()
        mock_client.create_sleep_window.assert_not_called()
        mock_client.add_weigh_in.assert_not_called()
        mock_client.add_hydration_data.assert_not_called()

    def test_dry_run_without_client_fails_open(self) -> None:
        """No Garmin login in dry-run: guards can't query, so it reports 'would upload'."""
        bridge = GarminBridgeClient(token_dir=self.root / "garmin_tokens", dry_run=True)
        exercise = ExerciseRecord(
            record_id="e-1",
            resource_name="exercises/e-1",
            exercise_type="running",
            start_time=datetime(2026, 12, 8, 7, 30, tzinfo=timezone.utc),
            end_time=datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc),
            duration_seconds=1800.0,
            calories_kcal=None,
            distance_meters=None,
            average_hr=None,
            raw={},
        )
        self.assertEqual(bridge.upload_exercise_tcx(exercise, b"<tcx/>"), "dry-run")

    def test_dry_run_persists_garmin_tokens_after_sync(self) -> None:
        gh = MagicMock()
        garmin = MagicMock()

        run_sync(
            gh,
            garmin,
            SyncState(self.root / "state.json"),
            datetime(2026, 12, 1, tzinfo=timezone.utc),
            set(),
            dry_run=True,
        )

        garmin.save_tokens.assert_called_once_with()

    def test_fallback_tcx_contains_valid_xml(self) -> None:
        rec = ExerciseRecord(
            record_id="ex-55",
            resource_name="users/me/dataTypes/exercise/dataPoints/ex-55",
            exercise_type="RUNNING",
            start_time=datetime(2026, 12, 8, 6, 0, 0, tzinfo=timezone.utc),
            end_time=datetime(2026, 12, 8, 6, 30, 0, tzinfo=timezone.utc),
            duration_seconds=1800.0,
            calories_kcal=340.0,
            distance_meters=5000.0,
            average_hr=152,
            raw={},
        )
        tcx = build_fallback_tcx(rec)
        self.assertIn(b"TrainingCenterDatabase", tcx)
        self.assertIn(b'Sport="Running"', tcx)
        self.assertIn(b"<Calories>340</Calories>", tcx)
        self.assertIn(b"<Value>152</Value>", tcx)

    def test_idempotent_sync_and_privacy_safe_pages_status(self) -> None:
        gh = MagicMock()
        gh.list_exercises.return_value = [
            ExerciseRecord(
                record_id="ex-1",
                resource_name="users/me/dataTypes/exercise/dataPoints/ex-1",
                exercise_type="WALKING",
                start_time=datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc),
                end_time=datetime(2026, 12, 8, 8, 45, tzinfo=timezone.utc),
                duration_seconds=2700.0,
                calories_kcal=210.0,
                distance_meters=3500.0,
                average_hr=112,
                raw={},
            )
        ]
        gh.export_exercise_tcx.return_value = b"<TrainingCenterDatabase></TrainingCenterDatabase>"
        gh.list_body_measurements.return_value = [
            WeightRecord(
                record_id="w-1",
                timestamp=datetime(2026, 12, 8, 7, 0, tzinfo=timezone.utc),
                weight_kg=71.2,
                body_fat_pct=15.8,
            )
        ]
        gh.list_hydration_logs.return_value = [
            HydrationRecord(
                record_id="h-1",
                timestamp=datetime(2026, 12, 8, 9, 0, tzinfo=timezone.utc),
                volume_ml=500.0,
            )
        ]

        garmin = MagicMock()
        garmin.upload_exercise_tcx.return_value = "uploaded"
        garmin.upload_weight.return_value = "uploaded"
        garmin.upload_hydration.return_value = "uploaded"

        state_file = self.root / "state.json"
        status_file = self.root / "docs" / "status.json"
        state = SyncState(state_file)
        since = datetime(2026, 12, 1, tzinfo=timezone.utc)

        first = run_sync(
            gh,
            garmin,
            state,
            since,
            {"exercises", "body", "hydration"},
            dry_run=False,
            status_path=status_file,
            lookback_days=7,
        )
        self.assertEqual((first.exercises_synced, first.weights_synced, first.hydration_synced), (1, 1, 1))
        self.assertEqual(first.errors, 0)

        # Verify docs/status.json has aggregate counts only and leaks no raw weight/body fat values.
        raw_status = status_file.read_text(encoding="utf-8")
        self.assertNotIn("71.2", raw_status)
        self.assertNotIn("15.8", raw_status)
        parsed = json.loads(raw_status)
        self.assertEqual(parsed["totals"], {"exercises": 1, "sleep": 0, "body": 1, "hydration": 1, "steps_days": 0})
        self.assertEqual(len(parsed["recent_runs"]), 1)

        # Reload state from disk and re-run: everything should be skipped.
        reloaded = SyncState(state_file)
        second = run_sync(
            gh,
            garmin,
            reloaded,
            since,
            {"exercises", "body", "hydration"},
            dry_run=False,
            status_path=status_file,
            lookback_days=7,
        )
        self.assertEqual((second.exercises_synced, second.weights_synced, second.hydration_synced), (0, 0, 0))
        self.assertEqual((second.exercises_skipped, second.weights_skipped, second.hydration_skipped), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
