import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.services.release_identity import RELEASE_ID, get_release_identity
from scripts.verify_production_release import REQUIRED_ARTIFACTS, check


SHA = "a" * 40
RELEASE = {"release_id": RELEASE_ID, "git_sha": SHA, "release_version": "v42", "source": "embedded_release_manifest"}


def test_release_reports_only_allowlisted_heroku_provenance(monkeypatch):
    monkeypatch.setenv("HEROKU_SLUG_COMMIT", SHA.upper())
    monkeypatch.setenv("HEROKU_RELEASE_VERSION", "v42")
    monkeypatch.setenv("HEROKU_APP_ID", "not-public")
    app = FastAPI()
    app.add_api_route("/status/release", get_release_identity, methods=["GET"])
    response = TestClient(app).get("/status/release")
    assert response.json() == RELEASE
    assert response.headers["Cache-Control"] == "no-store"


def test_missing_or_invalid_metadata_never_fabricates_identity(monkeypatch):
    monkeypatch.setenv("HEROKU_SLUG_COMMIT", "wrong")
    monkeypatch.delenv("HEROKU_RELEASE_VERSION", raising=False)
    response = json.loads(get_release_identity().body)
    assert response["git_sha"] is response["release_version"] is None


def read_fixture(path):
    if path == "/status/release":
        return RELEASE.copy()
    assert path == "/status/models"
    return {"ready": True, "artifacts": dict.fromkeys(REQUIRED_ARTIFACTS, True),
            "provenance": {"bundle_version": "test-bundle"}}


def test_smoke_requires_sha_release_and_loaded_bundle():
    assert check(read_fixture, RELEASE_ID, "test-bundle", "v42")["ready"]
    with pytest.raises(ValueError, match="release marker"):
        check(read_fixture, "wrong-marker", "test-bundle")
    with pytest.raises(ValueError, match="SHA"):
        check(read_fixture, RELEASE_ID, "test-bundle", sha="b" * 40)
    with pytest.raises(ValueError, match="release version"):
        check(read_fixture, RELEASE_ID, "test-bundle", "v43")
    with pytest.raises(ValueError, match="bundle version"):
        check(read_fixture, RELEASE_ID, "other-bundle")


def test_smoke_rejects_nonready_artifact_and_changes():
    def incomplete(path):
        result = read_fixture(path)
        if path == "/status/models":
            result["artifacts"]["win_pipe"] = False
        return result

    with pytest.raises(ValueError, match="artifacts"):
        check(incomplete, RELEASE_ID, "test-bundle")
    replies = iter([RELEASE, read_fixture("/status/models"), dict(RELEASE, release_version="v43")])
    with pytest.raises(ValueError, match="changed"):
        check(lambda _: next(replies), RELEASE_ID, "test-bundle")


def test_served_main_app_mounts_release_status(monkeypatch):
    from backend.main import app

    monkeypatch.delenv("HEROKU_SLUG_COMMIT", raising=False)
    monkeypatch.delenv("HEROKU_RELEASE_VERSION", raising=False)
    response = TestClient(app).get("/status/release")
    assert response.status_code == 200
    assert response.json() == dict(RELEASE, git_sha=None, release_version=None)
    assert response.headers["Cache-Control"] == "no-store"
