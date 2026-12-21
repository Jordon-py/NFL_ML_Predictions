from pathlib import Path
import asyncio

import pandas as pd
import pytest

from backend.services import api_runtime as svc


def test_prediction_ai_payload_exposes_slate_dataset_and_model_learning(monkeypatch, tmp_path):
    dataset_path = tmp_path / "game_features.csv"
    dataset_path.write_text("season,week,home_team,away_team\n2026,1,HOU,BUF\n", encoding="utf-8")

    monkeypatch.setattr(svc.state, "dataset", pd.DataFrame({"season": [2026], "week": [1]}))
    monkeypatch.setattr(svc.state, "dataset_path", dataset_path)
    monkeypatch.setattr(svc.state, "dataset_hash", "hash123")

    prediction = {
        "season": 2026,
        "week": 1,
        "home_team": "HOU",
        "away_team": "BUF",
        "game_id": "2026_1_HOU_BUF",
        "home_score": 19.7,
        "away_score": 24.2,
        "home_win_probability": 0.298,
        "away_win_probability": 0.702,
        "point_diff": -4.5,
        "prediction_source": "pipeline_primary",
        "mode": "production",
        "win_classifier_used": True,
        "explanation_fields": {"row_quality_score": 98.0},
    }

    enriched = svc._attach_prediction_access_fields(dict(prediction), None)

    assert enriched["predicted_winner"] == "BUF"
    assert enriched["confidence_tier"] == "STRONG_EDGE"
    assert enriched["slate"]["label"] == "2026 Week 1"
    assert enriched["dataset_access"]["dataset_hash"] == "hash123"
    assert enriched["dataset_access"]["metadata_url"] == "/metadata/dataset"
    assert enriched["model_learning"]["plot"]["url"] == "/artifacts/models/training-metrics-plot.png"
    assert enriched["ai_payload"]["prediction"]["score"] == "BUF 24.2 - 19.7 HOU"


def test_slate_chat_prompt_requires_explicit_slate_line():
    context = {
        "slate": {"label": "2026 Week 1"},
        "favorites": [
            {
                "matchup": "BUF @ HOU",
                "predicted_winner": "BUF",
                "projected_score": "BUF 24.2 - 19.7 HOU",
                "favorite_win_probability": 0.702,
                "confidence_tier": "STRONG_EDGE",
            }
        ],
        "dataset_access": {"dataset_hash": "hash123"},
        "model_learning": {
            "plot": {"url": "/artifacts/models/training-metrics-plot.png"}
        },
    }

    prompt = svc._slate_chat_prompt("next week's favorites", context)

    assert "Start with this exact line: Slate: 2026 Week 1" in prompt
    assert "Do not say 'based on payloads processed in this session'" in prompt
    assert "training-metrics-plot.png" in prompt


def test_parse_expert_commentary_ignores_generated_numbers():
    expert = svc._parse_expert_commentary(
        '{"home_score": 55, "home_win_probability": 1, "reasoning": ["Model edge.", "Recent form.", "Not certain."]}'
    )
    assert expert["used_llm"]
    assert len(expert["reasoning_sentences"]) == 3
    assert "home_score" not in expert
    assert "home_win_probability" not in expert


def test_expert_commentary_preserves_model_fields(monkeypatch):
    async def fake_context(**_kwargs):
        return {
            "sources": ["backend dataset", "ESPN Core API"],
            "dataset_matchup_context": {"nn_home_win_proba": 0.61},
            "current_records": {},
            "previous_season_standings": {},
            "injuries": {},
        }

    async def fake_expert(**_kwargs):
        return {
            "used_llm": True,
            "home_score": 28.0,
            "away_score": 21.0,
            "home_win_probability": 0.7,
            "away_win_probability": 0.3,
            "confidence": 0.7,
            "confidence_percentage": 70,
            "predicted_winner": "HOU",
            "reasoning": (
                "Houston gets the final edge after the model and context are combined. "
                "The raw neural-assisted model still anchors the score. "
                "The confidence is capped because the matchup context is not a blowout."
            ),
            "model": "gemma4:31b-cloud",
            "host": "https://ollama.com",
        }

    monkeypatch.setattr(svc, "EXPERT_PREDICTION_ENABLED", True)
    monkeypatch.setattr(svc, "_build_expert_matchup_context", fake_context)
    monkeypatch.setattr(svc, "_generate_expert_prediction", fake_expert)
    monkeypatch.setattr(
        svc.state,
        "models_metadata",
        {
            "generated_features": {
                "nn_home_win_proba": {"source": "winner_model_predict_proba"}
            },
            "metrics": {
                "regression": {
                    "component_models": {
                        "home": {"mlp": {"mae": 7.1}},
                        "away": {"mlp": {"mae": 6.9}},
                    }
                },
                "classification": {"accuracy": 0.67},
                "calibration": {"expected_calibration_error": 0.07},
            },
        },
    )
    prediction = {
        "season": 2026,
        "week": 1,
        "home_team": "HOU",
        "away_team": "BUF",
        "game_id": "2026_1_HOU_BUF",
        "home_score": 24.0,
        "away_score": 23.0,
        "home_win_probability": 0.58,
        "away_win_probability": 0.42,
        "point_diff": 1.0,
        "prediction_source": "pipeline_primary",
        "win_classifier_used": True,
    }
    row_df = pd.DataFrame([{"home_prior_win_pct_5": 0.6}])
    score_df = pd.DataFrame([{"nn_home_win_proba": 0.61}])

    result = asyncio.run(
        svc._apply_expert_prediction_layer(prediction, row_df=row_df, score_full_df=score_df, request=None)
    )

    assert result["home_score"] == result["expert_prediction"]["home_score"] == 24.0
    assert result["away_score"] == 23.0
    assert result["home_win_probability"] == result["expert_prediction"]["home_win_probability"] == 0.58
    assert result["prediction_source"] == "pipeline_primary"
    assert result["model_prediction"]["home_score"] == 24.0
    assert result["model_prediction"]["neural_network_used"] is True
    assert result["expert_prediction"]["used_llm"] is True
    assert result["expert_model_used"] == "gemma4:31b-cloud"


def test_optional_commentary_timeout_failure_and_disabled_fall_back(monkeypatch):
    async def broken_context(**kwargs):
        calls.append("context")
        if scenario == "slow":
            await asyncio.sleep(60)
        return {"sources": []}

    async def broken_provider(**kwargs):
        calls.append("provider")
        raise RuntimeError("unavailable")

    data = {"home_team":"BUF","away_team":"KC","season":2026,"week":1,
            "home_score":21.0,"away_score":18.0,"home_win_probability":0.62,
            "away_win_probability":0.38,"prediction_source":"v1"}
    monkeypatch.setattr(svc, "EXPERT_PREDICTION_BUDGET_S", 0.01)
    monkeypatch.setattr(svc, "_build_expert_matchup_context", broken_context)
    monkeypatch.setattr(svc, "_generate_expert_prediction", broken_provider)

    for scenario, expected in (("disabled", []), ("slow", ["context"]), ("error", ["context", "provider"])):
        calls = []
        monkeypatch.setattr(svc, "EXPERT_PREDICTION_ENABLED", scenario != "disabled")
        out = asyncio.run(svc._apply_expert_prediction_layer(
            dict(data), row_df=pd.DataFrame(), score_full_df=pd.DataFrame(), request=None))
        assert calls == expected
        assert all(out[k] == v for k, v in data.items())
        assert not out["expert_prediction"]["used_llm"]
        assert out["expert_reasoning"] is None
        if scenario == "slow":
            assert "timed out" in out["expert_prediction"]["reason"]


def test_predict_http_keeps_v1_numbers_with_or_without_commentary(monkeypatch):
    from fastapi.testclient import TestClient
    from backend import main

    # Real bundled v1 estimator and dataset; no external fetch or history write.
    state = main.AppState()
    monkeypatch.setattr(main, "state", state)
    monkeypatch.setattr(svc, "state", state)
    monkeypatch.setattr(svc, "PREDICT_CACHE_TTL_SEC", 0)
    monkeypatch.setattr(main, "PREDICT_CACHE_TTL_SEC", 0)
    monkeypatch.setattr(svc, "_ensure_training_metrics_plot", lambda: pytest.fail("Charts must be lazy"))
    state._load_dataset()
    state._load_models()
    assert state.models_metadata["bundle_version"] == "v1"

    async def fake_context(**_kwargs):
        return {"sources": ["fixture"]}

    async def fake_provider(**_kwargs):
        return {"used_llm": True, "model": "fixture", "home_score": 59,
                "away_score": 1, "home_win_probability": .99,
                "reasoning": "The model has an edge. Form matters. The game is uncertain."}

    monkeypatch.setattr(svc, "_build_expert_matchup_context", fake_context)
    monkeypatch.setattr(svc, "_generate_expert_prediction", fake_provider)
    body = {"home_team": "PHI", "away_team": "DAL", "season": 2025, "week": 1}
    client = TestClient(main.app)
    monkeypatch.setattr(svc, "EXPERT_PREDICTION_ENABLED", False)
    baseline = client.post("/predict", json=body)
    monkeypatch.setattr(svc, "EXPERT_PREDICTION_ENABLED", True)
    commentary = client.post("/predict", json=body)

    assert baseline.status_code == commentary.status_code == 200, commentary.text
    raw, explained = baseline.json(), commentary.json()
    assert explained["win_classifier_used"] is True
    assert explained["expert_prediction"]["used_llm"] is True
    assert explained["expert_reasoning"]
    assert not raw["expert_prediction"]["used_llm"]
    for key in ("home_score", "away_score", "home_win_probability", "away_win_probability",
                "predicted_winner", "predicted_total", "point_diff", "prediction_source"):
        assert raw[key] == explained[key]
