"""Weekly ranking shortcuts must not submit individual picks or request commentary."""
from types import SimpleNamespace

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from backend.services import api_runtime as svc


app = FastAPI()
app.get("/schedule/forecasts")(svc.get_week_forecasts)
client = TestClient(app)
url = "/schedule/forecasts?season=2026&week=16"
game = dict(home_team="BUF", away_team="KC", season=2026, week=16)


def test_limits_and_required_week():
    for suffix in ("", "?season=2026", "?season=2026&week=0", "?season=2026&week=23"):
        assert client.get("/schedule/forecasts" + suffix).status_code == 422


def test_cached_summary_is_read_only_and_does_not_leak_context(monkeypatch):
    cached = dict(**game, point_diff=-2.75, home_win_probability=0.36,
                  expert_reasoning="private", explanation_fields={"dataset_path": "private"})
    before = dict(cached)

    def schedule(season, week, *, sync_scores):
        assert (season, week, sync_scores) == (2026, 16, False)
        return [game, game, {**game, "week": 17, "home_team": "NYJ"}]

    monkeypatch.setattr(svc, "_schedule_response", schedule)
    monkeypatch.setattr(svc, "_prediction_readiness_payload", lambda: {"blockers": []})
    monkeypatch.setattr(svc, "state", SimpleNamespace(
        refresh_dataset_if_changed=lambda: None,
        valid_team_codes=lambda: {"BUF", "KC"},
        _prediction_cache_key=lambda **kwargs: "BUF-KC",
        get_cached_prediction=lambda key: cached,
    ))
    response = client.get(url)
    assert response.status_code == 200
    assert "private" not in response.text
    data = response.json()
    assert data["slate"] == {"season": 2026, "week": 16, "game_count": 1}
    result, = data["favorites"]
    assert result["matchup"] == "KC @ BUF"
    assert result["predicted_winner"] == "KC"
    assert result["favorite_win_probability"] == 0.64
    assert result["projected_margin"] == 2.75
    assert cached == before
    assert not hasattr(svc.state, "last_prediction_at")


def test_reports_partial_coverage_and_propagates_service_failure(monkeypatch):
    games = [game, {**game, "away_team": "DAL", "home_team": "PHI"}]
    monkeypatch.setattr(svc, "_schedule_response", lambda **kwargs: games)
    failure = 400

    async def predict(payload, request, *, summary_only):
        assert summary_only
        if payload.home_team == "PHI":
            raise HTTPException(status_code=failure)
        return {**game, "point_diff": 4.5, "home_win_probability": 0.62}

    monkeypatch.setattr(svc, "_run_prediction", predict)
    data = client.get(url).json()
    assert data["slate"]["game_count"] == 2
    assert len(data["favorites"]) == 1
    failure = 503
    assert client.get(url).status_code == 503


def test_slate_exports_measured_effects_only():
    adjustments = {"w1_total_adjustment": 0.4, "w2_applied": True,
                   "w2_home_adjustment": 0.0, "w2_away_adjustment": -0.5,
                   "total_interval_80": [28, 60]}
    row = svc._summarize_prediction_for_slate({
        **game, "away_score": 23.145, "home_score": 21.32,
        "explanation_fields": {"matchup": {**adjustments, "artifact_sha256": "private"},
                               "dataset_path": "private"},
    })
    assert row["adjustments"] == adjustments
    assert row["away_score"] == 23.145 and "private" not in str(row)


def test_upcoming_coach_omits_started_and_undated_games(monkeypatch):
    import asyncio

    schedule = [{**game, "away_team": team, "kickoff": kickoff}
                for team, kickoff in [("KC", "2099-01-01T13:00:00Z"),
                                      ("DAL", "2001-01-01T13:00:00Z"), ("SF", None),
                                      ("NYJ", "2099-01-01T17:00:00Z")]]

    async def read_week(*args):
        return {"slate": {"season": 2026, "week": 16}, "favorites": [
            dict(matchup=f"{g['away_team']} @ BUF", favorite_win_probability=0.6 if g["away_team"] == "KC" else 0.55,
                 projected_margin=3 if g["away_team"] == "KC" else 4, predicted_winner="BUF", projected_score="21 - 24")
            for g in schedule]}

    async def answer(question, facts, slate, *, favorites):
        assert slate["upcoming_only"] and facts["scheduled"] == slate["game_count"] == 2
        assert facts["closest_win_odds"] == "NYJ @ BUF" and facts["strongest_favorite"] == "BUF"
        assert [g["matchup"] for g in facts["forecasts"]] == ["NYJ @ BUF", "KC @ BUF"]
        return favorites

    monkeypatch.setattr(svc, "_load_team_metadata_map", lambda: {})
    monkeypatch.setattr(svc, "_scheduled_games", lambda *args: schedule)
    monkeypatch.setattr(svc, "get_week_forecasts", read_week)
    monkeypatch.setattr(svc, "_coach_answer", answer)
    request = svc.PremiumChatRequest(message="Summarize upcoming games with the closest odds", season=2026,
                                     week=16, upcoming_only=True)
    result = asyncio.run(svc.chat_with_premium_ai(request, None))
    assert [g["matchup"] for g in result] == ["NYJ @ BUF", "KC @ BUF"]
