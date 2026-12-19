# Google Health API v4 -> Garmin Connect Bridge

A 100% GitHub-native (zero external host) Python 3.12+ sync bridge that transfers workouts, weight/body composition, and hydration logs from **Google Health API v4** (`health.googleapis.com/v4`) into **Garmin Connect** via `garminconnect >= 0.3.22` (`curl_cffi` native auth).

- **Repository:** `https://github.com/Zurplox/google-health-to-garmin`
- **Live GitHub Pages Control Panel:** `https://zurplox.github.io/google-health-to-garmin/`

## 100% GitHub-Only Setup Checklist

### 1. Google Cloud Console (Google Health API v4)
1. Enable **Google Health API** (`health.googleapis.com`) in your Google Cloud project.
2. Create an OAuth 2.0 **Web application** Client ID.
3. Add `https://zurplox.github.io/google-health-to-garmin/` as an **Authorized redirect URI**.

### 2. Add GitHub Actions Secrets
Go to **Settings -> Secrets and variables -> Actions -> New repository secret** and add:
- `GOOGLE_CLIENT_ID` — from Google Cloud Console
- `GOOGLE_CLIENT_SECRET` — from Google Cloud Console
- `GARMIN_EMAIL` — your Garmin Connect login email
- `GARMIN_PASSWORD` — your Garmin Connect password
- `GH_ADMIN_PAT` — a Fine-Grained PAT for `Zurplox/google-health-to-garmin` with **Secrets: Read & Write** (lets `auth-google.yml` and `auth-garmin.yml` save `GOOGLE_TOKEN_B64` and `GARMIN_TOKENS_B64` securely without printing them)

### 3. Bootstrap Both Tokens from GitHub Pages (No Local Python Needed)
1. Open **`https://zurplox.github.io/google-health-to-garmin/`**.
2. Paste your `GOOGLE_CLIENT_ID` into **Zero-Host Auth Bootstrap** and click **Connect Google Health**. After consenting, you'll be redirected back to your Pages dashboard—click **Save Token via GitHub Actions** to populate `GOOGLE_TOKEN_B64`.
3. Click **Run Garmin Auth Workflow** (enter your 6-digit MFA code if enabled) to populate `GARMIN_TOKENS_B64`.
   - *Cloudflare fallback:* If Garmin blocks a GitHub Actions runner IP during initial login, run `python scripts/auth_garmin.py` once on your home network (or Codespaces) and paste the printed `GARMIN_TOKENS_B64` into GitHub Secrets.

### 4. Run Your First Sync
Click **Run Sync Now** on `https://zurplox.github.io/google-health-to-garmin/` (or open **Actions -> Sync Google Health to Garmin Connect -> Run workflow**) with `dry_run` checked first, then run live. Scheduled syncs run automatically every 6 hours and auto-redeploy the dashboard with privacy-safe aggregate counts (`docs/status.json`).

## What Syncs Automatically vs. Garmin Platform Limits

| Google Health Data Type | Garmin Connect Target | Sync Mode | Notes |
| :--- | :--- | :--- | :--- |
| `exercise` (workouts + GPS) | Activity (`upload_activity`) | Automatic API | Exports native TCX via `:exportExerciseTcx?alt=media`; falls back to a synthesized TCX if GPS is absent. |
| `weight` + `body-fat` | Body Composition / Weigh-In | Automatic API | Pairs `body-fat` readings within 15 minutes of a `weight` entry into `add_body_composition`, otherwise calls `add_weigh_in`. |
| `hydration-log` | Daily Hydration (`add_hydration_data`) | Automatic API | Logs fluid intake in milliliters on the matching date. |
| `blood-pressure` | Blood Pressure | Automatic API | Syncs systolic, diastolic, and pulse readings only when Garmin has no matching measurement. |
| `steps` (daily totals) | Garmin Connect Web Import | Optional CSV (`--export-csv`) | Garmin Connect does not accept third-party API writes for raw daily steps, sleep stages, HRV, or Body Battery. |
