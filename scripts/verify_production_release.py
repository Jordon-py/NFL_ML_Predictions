"""Verify exact running Heroku code and bundle with read-only HTTPS checks."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import json
import re
import sys
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


REQUIRED_ARTIFACTS = ("home_pipe", "away_pipe", "win_pipe", "score_preprocessor", "win_preprocessor")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_json(origin, path, timeout):
    request = Request(origin + path, method="GET",
                      headers={"Accept": "application/json", "Cache-Control": "no-cache"})
    with build_opener(NoRedirect).open(request, timeout=timeout) as response:
        data = json.loads(response.read(1_048_577))
    if not isinstance(data, dict):
        raise ValueError(f"{path} did not return a JSON object")
    return data


def check(read, release_id, bundle, version=None, sha=None):
    release = read("/status/release")
    if release.get("release_id") != release_id:
        raise ValueError("Running release marker does not match")
    if sha is not None and release.get("git_sha") != sha:
        raise ValueError("Running SHA does not match; check deployment and Heroku dyno metadata")
    deployed_version = release.get("release_version")
    if deployed_version is not None and (not isinstance(deployed_version, str) or not re.fullmatch(r"v[1-9][0-9]*", deployed_version)):
        raise ValueError("Missing or invalid running release version")
    if version is not None and deployed_version != version:
        raise ValueError("Running release version does not match")
    status = read("/status/models")
    if status.get("ready") is not True:
        raise ValueError("Model bundle is not ready")
    artifacts = status.get("artifacts")
    if not isinstance(artifacts, dict) or not all(artifacts.get(k) is True for k in REQUIRED_ARTIFACTS):
        raise ValueError("Required model artifacts missing")
    provenance = status.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("bundle_version") != bundle:
        raise ValueError("Loaded model bundle version does not match")
    # Detect a release changing while the two status endpoints were sampled.
    if read("/status/release") != release:
        raise ValueError("Release changed during smoke check")
    return {"release_id": release_id, "git_sha": release.get("git_sha"), "release_version": deployed_version,
            "model_bundle": bundle, "ready": True}


def check_forward(read, probe=False):
    """Require the exact portable model. Exercise a future slate before kickoff."""
    model = read("/status/models").get("matchup_scorer") or {}
    parent = "80419607b1b6f954d9af053d002faf848417f2f971890bd45c52ff78b727d0fd"
    expected = "1c7e880c6f2f0f04d4f4b536e512d00c6c775beeff41f75dced61ac4fed0a4da"
    if (model.get("configured") != "matchup-v4" or model.get("forward_enabled") is not True
            or model.get("training_season") != 2026 or model.get("through_week") != 14
            or model.get("parent_sha256") != parent or model.get("retrieval_games") != 1869
            or model.get("calibration_games") != 1853 or model.get("fit_games") != 4571 or model.get("sha256") != expected):
        raise ValueError("Week 14 scorer is missing or incorrect")
    result = {"matchup_scorer": model["configured"], "through_week": 14, "sha256": expected}
    if probe:
        slate = read("/schedule/forecasts?season=2026&week=16").get("favorites", [])
        count = sum(str(row.get("prediction_source")).endswith("+matchup-v4") for row in slate)
        if not count or count != len(slate):
            raise ValueError("Expected matchup-v4 for every Week 16 forecast")
        result.update(games=len(slate), v4_games=count)
    return result


def check_verified(read, probe=True, version="v5"):
    """Check the actual scorer and an entire future slate, including silent fallback."""
    path = Path(__file__).resolve().parents[1] / f"backend/models/matchup_scores_{version}.json"
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    model = read("/status/models").get("matchup_scorer") or {}
    required = dict(configured=f"matchup-{version}", forward_enabled=True, training_season=2026,
                    through_week=16, season_finals=239, fit_games=4602, retrieval_games=1900,
                    calibration_games=1868, sha256=expected)
    if version == "v6":
        required.update(w1_games=1900, w2_games=1394, latest_game="2026_16_JAX_DAL")
    if any(model.get(k) != v for k,v in required.items()):
        raise ValueError("Missing or incorrect Week 16 scorer")
    if probe:
        slate = read("/schedule/forecasts?season=2026&week=17").get("favorites", [])
        ids = {item.get("game_id") for item in slate}
        if (len(slate) != 16 or len(ids) != 16 or not all(ids)
                or any(not str(item.get("prediction_source")).endswith(f"+matchup-{version}") for item in slate)):
            raise ValueError("Incomplete or mixed Week 17 forecasts")
        required[f"{version}_games"] = len(slate)
    return required


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-url", required=True)
    parser.add_argument("--expected-id", required=True)
    parser.add_argument("--expected-sha")
    parser.add_argument("--expected-bundle", required=True)
    parser.add_argument("--expected-release")
    parser.add_argument("--attempts", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=15)
    parser.add_argument("--delay", type=float, default=10)
    args = parser.parse_args()
    origin = args.backend_url.rstrip("/")
    parsed = urlsplit(origin)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None or parsed.path or parsed.query or parsed.fragment:
        parser.error("--backend-url must be a bare HTTPS origin")
    if (args.expected_sha is not None and not re.fullmatch(r"[0-9a-fA-F]{40}", args.expected_sha)) or not args.expected_bundle.strip() or not args.expected_id.strip():
        parser.error("Expected a release marker, nonempty bundle version and optional full Git SHA")
    if args.expected_release and not re.fullmatch(r"v[1-9][0-9]*", args.expected_release):
        parser.error("Invalid expected release version")
    if args.attempts < 1 or args.timeout <= 0 or args.delay < 0:
        parser.error("Invalid retry settings")
    for attempt in range(args.attempts):
        try:
            result = check(lambda path: read_json(origin, path, args.timeout),
                           args.expected_id, args.expected_bundle, args.expected_release,
                           args.expected_sha.lower() if args.expected_sha else None)
            if args.expected_id in {"nfl-2026-12-28-w16-v5", "nfl-2026-12-28-w16-v6"}:
                from datetime import datetime, timezone
                kickoff = datetime(2027, 1, 1, 1, 15, tzinfo=timezone.utc)
                result.update(check_verified(lambda path: read_json(origin, path, args.timeout),
                                             probe=datetime.now(timezone.utc) < kickoff, version=args.expected_id[-2:]))
            coach_release = args.expected_id in {"nfl-2026-12-22-w14-v4-coach", "nfl-2026-12-22-w14-v4-coach-2"}
            game_day = args.expected_id == "nfl-2026-12-23-w14-v4-gameday"
            if args.expected_id == "nfl-2026-12-21-w14-v4" or coach_release or game_day:
                from datetime import datetime, timezone
                kickoff = datetime(2026, 12, 25, 1, 15, tzinfo=timezone.utc)
                result.update(check_forward(lambda path: read_json(origin, path, args.timeout),
                                            probe=datetime.now(timezone.utc) < kickoff))
                if result.get("v4_games", 16) != 16:
                    raise ValueError("Week 16 schedule is incomplete")
            if coach_release or game_day:
                ai = read_json(origin, "/status/ai", args.timeout)
                if ai.get("provider") != "ollama_cloud":
                    raise ValueError("Expected the hosted Ollama provider")
                result.update(ai_provider=ai["provider"], ai_configured=ai.get("configured"),
                              ai_status=ai.get("status"))
            if game_day:
                paths = read_json(origin, "/openapi.json", args.timeout)["paths"]
                for path in ("/schedule/scoreboard", "/schedule/weather"):
                    if "get" not in paths.get(path, {}):
                        raise ValueError(f"Missing game-day endpoint {path}")
                result["game_day_routes"] = True
            print(json.dumps(result, sort_keys=True))
            return 0
        except (OSError, ValueError) as exc:
            print(f"Smoke check {attempt + 1}/{args.attempts}: {exc}", file=sys.stderr)
            if attempt + 1 < args.attempts:
                time.sleep(args.delay)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
