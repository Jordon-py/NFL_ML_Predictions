"""Exercise the deployed ASGI routes down to the SDK's outgoing HTTP request, offline."""
import asyncio
import json
from collections import deque

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.ollama import client
from backend.ollama.coach import team_mentions
from backend.services import api_runtime as svc, profile_scores

WHEN = {"season": 2026, "week": 16}
GAME = {**WHEN, "away_team": "HOU", "home_team": "PHI"}
PRED = dict(**GAME, home_score=15.89, away_score=22.35, point_diff=-6.46,
            home_win_probability=.277, away_win_probability=.723,
            prediction_source="pipeline_primary+matchup-v4", game_id="test",
            explanation_fields={"dataset_path": "private", "matchup": {"total_interval_80": [24, 56]}},
            custom_history="never send", expert_reasoning="cached")
api = TestClient(app)


@pytest.fixture
def calls(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "test-secret")
    monkeypatch.setenv("OLLAMA_MODEL", "gemma4:31b-cloud")
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://ollama.com/api")
    monkeypatch.setattr(client, "_last_call", {})
    monkeypatch.setattr(client, "_retry_after", {})
    monkeypatch.setattr(client, "_starts", deque())
    monkeypatch.setattr(svc, "_nfl_agent", None)
    monkeypatch.setattr(profile_scores, "_games", None)
    observed = {"requests": [], "codes": [], "predicted": [], "text": "Houston has an edge. A close finish is possible."}

    async def send(self, request):
        observed["requests"].append(request)
        if observed.get("slow"):
            await asyncio.sleep(5)
        status = observed["codes"].pop(0) if observed["codes"] else 200
        if status != 200:
            return httpx.Response(status, json={"error": "private upstream details test-secret"},
                                  headers={"retry-after": "60", "location": "http://localhost:11434"})
        return httpx.Response(200, json={"model": "gemma4:31b", "done": True,
                                         "message": {"role": "assistant", "content": observed["text"]}})

    def schedule(season, week, *, sync_scores):
        assert sync_scores is False
        return [GAME, {**GAME, "week": 17, "home_team": "GB"}]

    async def predict(game, request, *, summary_only):
        assert summary_only
        observed["predicted"].append(game.model_dump())
        return PRED

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    monkeypatch.setattr(svc, "_schedule_response", schedule)
    monkeypatch.setattr(svc, "_run_prediction", predict)
    return observed


def chat(message, **options):
    return api.post("/premium/chat", json={**WHEN, "message": message, **options}, headers={"X-User-Id": "private-user"})


@pytest.mark.parametrize("message", ["Texans at Eagles", "PHI vs hou", "Houston Texans", "HOU@PHI", "Philadelphia"])
def test_asgi_chat_grounded_in_exact_fixture_and_sdk_request(calls, message):
    data = chat(message).json()
    assert calls["predicted"] == [GAME]
    req, = calls["requests"]
    assert str(req.url) == "https://ollama.com/api/chat"
    assert req.headers["authorization"] == "Bearer test-secret"
    body = json.loads(req.content)
    assert body["model"] == "gemma4:31b" and body["stream"] is False
    assert body["think"] is False and not body.get("format")
    assert body["messages"][1]["content"] == message
    assert len(req.content) < 2500 and "private" not in req.content.decode()
    assert data["used_llm"] and data["provider"] == "ollama_cloud"
    assert data["model_used"] == "gemma4:31b"
    assert "HOU 22 – PHI 16" in data["reply"] and "72% to win" in data["reply"]
    assert data["prediction"]["home_score"] == PRED["home_score"]
    assert data["prediction"]["predicted_winner"] == "HOU"
    assert "private" not in json.dumps(data)
    assert "predicted_winner" not in PRED  # Cached forecasts are immutable.


def test_followup_and_explanation_share_a_read_only_scorer(calls):
    for path in ["/premium/explain", "/api/premium/explain"]:
        assert api.post(path, json=GAME).json()["used_llm"]
    assert api.post("/api/premium/chat", json={**WHEN, "message": "Why?", "follow_up_team": "HOU"}).json()["has_prediction"]
    assert len(calls["requests"]) == 3 and calls["predicted"] == [GAME] * 3
    assert api.post("/premium/explain", json={**GAME, "home_team": "HOU", "away_team": "PHI"}).status_code == 422


def test_does_not_invent_a_match_or_save_another_weeks_forecast(calls):
    for query in ["Eagles vs Packers", "Bears", "HOU KC PHI"]:
        data = chat(query).json()
        assert data["source"] == "schedule" and not data["used_llm"]
    assert not calls["requests"] and not calls["predicted"]
    assert not team_mentions("Was there no way to win by ten?")


def test_whole_week_has_one_chat_and_no_nested_commentary(calls):
    data = chat("Which games are closest this week?").json()
    assert data["used_llm"] and data["slate"] == dict(**WHEN, game_count=1)
    assert calls["predicted"] == [GAME]
    req, = calls["requests"]
    assert "HOU @ PHI" in req.content.decode()
    assert "never send" not in req.content.decode() and "private" not in req.content.decode()


def test_status_checks_do_not_use_the_cloud_or_leak_fields(calls):
    assert api.get("/status/ai").json()["status"] == "untested"
    assert not calls["requests"]
    chat("What is the point spread?")
    snapshot = api.get("/status/ai")
    assert snapshot.headers["cache-control"] == "no-store"
    assert snapshot.json()["status"] == "available"
    assert "secret" not in snapshot.text and "spread" not in snapshot.text
    assert len(calls["requests"]) == 1


@pytest.mark.parametrize("code,reason", [(401, "unauthorized"), (402, "usage_required"), (403, "forbidden"),
                                        (404, "model_unavailable"), (429, "rate_limited"), (500, "provider_error"),
                                        (302, "provider_error")])
def test_provider_errors_are_redacted_and_truthful(calls, code, reason):
    calls["codes"] = [code, code]
    data = chat("Eagles").json()
    assert data["error_code"] == reason and not data["used_llm"] and data["model_used"] is None
    assert data["prediction"]["home_score"] == PRED["home_score"] and data["source"] == "forecast"
    assert "secret" not in json.dumps(data)
    assert chat("What is a touchdown?").status_code == 503
    assert len(calls["requests"]) == (1 if code in (402, 429) else 2)
    assert api.get("/status/ai").json()["error_code"] == reason


def test_usage_pause_preserves_the_forecast_and_recovers_automatically(calls):
    calls["codes"] = [402]
    for _ in range(2):
        reply = chat("Texans at Eagles").json()
        assert reply["source"] == "forecast" and reply["error_code"] == "usage_required"
        assert "HOU ahead by 6 points" in reply["reply"]
        assert "80% range for combined points is 24–56" in reply["reply"]
    assert len(calls["requests"]) == 1
    until, reason = client._retry_after[client.CLOUD]
    client._retry_after[client.CLOUD] = (until - 61, reason)
    assert chat("Texans at Eagles").json()["used_llm"]
    assert len(calls["requests"]) == 2
    assert api.get("/status/ai").json()["status"] == "available"


def test_fallback_never_invents_an_interval_or_breaks_a_rounded_tie():
    from backend.ollama.coach import forecast_facts, forecast_summary
    facts = forecast_facts(dict(PRED, explanation_fields={}, home_score=22.2))
    summary = forecast_summary(facts)
    assert "even after rounding" in summary and "80%" not in summary


def test_cloud_setup_without_a_key_never_attempts_a_call(calls, monkeypatch):
    monkeypatch.delenv("OLLAMA_API_KEY")
    monkeypatch.setenv("DYNO", "web.1")
    assert api.get("/status/ai").json()["error_code"] == "missing_key"
    assert chat("What is overtime?").status_code == 503
    assert chat("PHI").json()["source"] == "forecast"
    assert calls["requests"] == []


def test_local_client_strips_sdks_implicit_key_and_rejects_other_domains(calls):
    sdk = client.OllamaClient("http://localhost:11434").client
    assert "authorization" not in sdk._client.headers
    assert not sdk._client.follow_redirects
    asyncio.run(sdk._client.aclose())
    for url in ["https://ollama.com.example.org", "https://proxy.example/ollama.com", "https://user@ollama.com"]:
        with pytest.raises(ValueError):
            client.OllamaClient(url)


def test_one_budget_and_real_fallback_model(calls, monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "gemma4:31b-cloud,gemma4:31b,other:cloud")
    calls["codes"] = [404]
    result = chat("What is a touchdown?").json()
    assert result["model_used"] == "other"
    assert [json.loads(req.content)["model"] for req in calls["requests"]] == ["gemma4:31b", "other"]
    calls["slow"] = True
    result = asyncio.run(client.chat_once(messages=[{"role": "user", "content": "test"}], timeout_s=.1))
    assert result["error_code"] == "timeout" and client._active == 0


@pytest.mark.parametrize("text", ["", "Dallas won 53-0", "Team has 97% to win", "<think>private</think>",
                                  "PHI 22 – HOU 16", "Eagles 22-16"])
def test_blank_and_invented_results_fall_back_to_real_scores(calls, text):
    calls["text"] = text
    result = chat("Texans at Eagles").json()
    assert result["source"] == "forecast"
    assert "HOU 22 – PHI 16" in result["reply"]
    assert not text or text not in result["reply"]


def test_automatic_commentary_uses_the_same_client_and_validates_its_reply(calls):
    async def generate():
        return await svc._generate_expert_prediction(
            prediction=PRED, model_prediction={}, external_context={}, request=None)

    lines = ["Houston has the edge.", "Philadelphia trails in the projection.", "An upset is possible."]
    calls["text"] = json.dumps({"reasoning": lines, "home_score": 99})
    result = asyncio.run(generate())
    assert result["used_llm"] and result["reasoning_sentences"] == lines
    assert result["model"] == "gemma4:31b" and "home_score" not in result
    calls["text"] = '{"reasoning": "malformed"}'
    assert not asyncio.run(generate())["used_llm"]


def test_prior_games_only_and_home_away_alignment(monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    rows = [
        (13, "HOU", "SF", 0, 20, -30),
        (14, "IND", "HOU", 14, 24, -20),
        (15, "PHI", "GB", 21, 17, -10),
        (15, "HOU", "CHI", 85, 0, -2),
        (16, "PHI", "HOU", 99, 98, -2),
        (17, "GB", "PHI", 90, 17, 6),
    ]
    df = pd.DataFrame(rows, columns=["week", "home_team", "away_team", "home_score", "away_score", "days"])
    df["season"] = 2026
    df["kickoff_utc"] = now + pd.to_timedelta(df.days, unit="D")
    monkeypatch.setattr(profile_scores, "_games", df)
    monkeypatch.setattr(profile_scores, "_refresh_after", float("inf"))
    form = profile_scores.previous_form(2026, 16, "PHI", "HOU")
    assert form["HOU"] == {"games": 2, "through_week": 14, "points_scored_per_game": 12., "points_allowed_per_game": 17.}
    assert form["PHI"]["points_scored_per_game"] == 21
    assert not profile_scores.previous_form(2026, 16, "HOU", "PHI")
