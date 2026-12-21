from fastapi.testclient import TestClient
from backend import main


def test_forecast_does_not_persist_and_legacy_route_can_be_retired(monkeypatch):
    seen = []
    async def fake_predict(payload, request):
        seen.append((payload.home_team, main.svc_runtime._prediction_persistence_enabled(request)))
        return {"home_team":"KC","away_team":"BUF","season":2026,"week":16,
                "home_score":24,"away_score":21,"home_win_probability":0.55,
                "away_win_probability":0.45,"predicted_winner":"KC",
                "game_id":"2026_16_KC_BUF","point_diff":3,
                "generated_at":"2026-12-20T00:00:00Z","mode":"test","win_classifier_used":True}
    monkeypatch.setattr(main.svc_runtime, "predict_game", fake_predict)
    c = TestClient(main.app)
    body = dict(home_team="KC", away_team="BUF", week=16, season=2026)
    # One existing route still works before a coordinated migration, without passing identity to new route.
    monkeypatch.delenv("VERIFIED_PROFILES_ONLY", raising=False)
    assert c.post("/forecast", json=body).status_code == 200
    assert c.post("/predict", json=body).status_code == 200
    monkeypatch.setenv("VERIFIED_PROFILES_ONLY","true")
    assert c.post("/predict", json=body).status_code == 200
    assert seen == [("KC",False),("KC",True),("KC",False)]
    for method,url in [("GET","/history"),("GET","/history/summary"),("DELETE","/history"),("GET","/history/summary/memory")]:
        assert c.request(method,url).status_code == 410
