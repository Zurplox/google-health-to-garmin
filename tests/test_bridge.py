"""Unit tests for the Google Health -> Garmin Connect bridge."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from bridge.google_health import (
    ExerciseRecord,
    GoogleHealthClient,
    HydrationRecord,
    WeightRecord,
    build_fallback_tcx,
)
from bridge.state import SyncState
from bridge.sync import run_sync


class FakeResponse:
    def __init__(self, payload: dict | None = None, content: bytes = b"", status_code: int = 200):
        self._payload = payload or {}
        self.content = content
        self.status_code = status_code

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
        ]

        client = GoogleHealthClient(self.token_path, session=session)
        weights = client.list_body_measurements(datetime(2026, 12, 1, tzinfo=timezone.utc))

        self.assertEqual(len(weights), 1)
        self.assertEqual(weights[0].record_id, "w-101")
        self.assertAlmostEqual(weights[0].weight_kg, 72.45)
        self.assertAlmostEqual(weights[0].body_fat_pct, 16.4)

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
