"""Verify exact running Heroku code and bundle with read-only HTTPS checks."""
from __future__ import annotations

import argparse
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
            print(json.dumps(result, sort_keys=True))
            return 0
        except (OSError, ValueError) as exc:
            print(f"Smoke check {attempt + 1}/{args.attempts}: {exc}", file=sys.stderr)
            if attempt + 1 < args.attempts:
                time.sleep(args.delay)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
