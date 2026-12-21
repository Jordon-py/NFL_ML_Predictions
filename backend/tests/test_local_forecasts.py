
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from backend.routes.local_forecasts import router, svc

app = FastAPI()
app.include_router(router)
client = TestClient(app)


def test_preview_disables_persistence_even_with_a_user_header(monkeypatch):
    observed = []
    async def predict(payload, request):
        observed.append((request, svc._prediction_persistence_enabled(request)))
        raise HTTPException(503, "test outage")

    monkeypatch.setattr(svc, "predict_game", predict)
    response = client.post("/predict/preview", headers={"X-User-Id": "test"},
        json={"season": 2026, "week": 1, "home_team": "KC", "away_team": "BUF"})
    assert response.status_code == 503
    request, enabled = observed[0]
    assert not enabled
    assert svc._prediction_persistence_enabled(request)


def test_public_scores_only_include_completed_games_for_one_season(monkeypatch):
    game = dict(home_team="BUF", away_team="KC", season=2025, week=1,
                home_score=20, away_score=0, status="final", private="never")
    frame = pd.DataFrame([game, dict(game, week=2, status="live"),
                          dict(game, season=2026), dict(game, week=3, away_score=None)])
    monkeypatch.setattr(svc, "_load_schedule_dataframe", lambda requested_season: frame)
    response = client.get("/schedule/results?season=2025")
    assert response.status_code == 200
    row, = response.json()
    assert row["week"] == 1 and row["away_score"] == 0
    assert "private" not in row
    assert client.get("/schedule/results?season=2").status_code == 422
