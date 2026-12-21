"""Temporal isolation, calibration and the actual public scoring routes."""
import asyncio

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pandas as pd
import pytest

from backend.services import api_runtime as svc, matchup_runtime as runtime
from backend.services.matchup_scores import FEATURES, KEY, parameters, project, replay, schedule_frame


def schedule():
    return pd.DataFrame([
        dict(game_id=f"game-{i}", week=i, season=2026, game_type="REG",
             gameday=f"2026-09-{i*7:02d}", gametime="13:00", location="Home",
             home_team="PHI", away_team="HOU", total_line=40., spread_line=-4.,
             home_score=points, away_score=17)
        for i, points in enumerate([38, 12, 28], start=1)
    ])


def features(raw):
    return replay(schedule_frame(raw), pd.Timestamp("2026-12-20T00:00:00Z"))


def test_own_and_later_scores_cannot_change_pregame_inputs():
    raw = schedule()
    before = features(raw)
    raw.loc[1:, "home_score"] = 55
    changed = features(raw)
    pd.testing.assert_frame_equal(before.iloc[:2], changed.iloc[:2])
    assert before.off_edge.iloc[2] != changed.off_edge.iloc[2]
    assert list(before.home_games) == [0, 1, 2]
    assert (before.cutoff == before.kickoff_utc - pd.Timedelta(hours=1)).all()


def test_outcome_lag_and_stale_prior_detection():
    games = schedule_frame(schedule())
    edge = games.iloc[0].kickoff_utc + pd.Timedelta(hours=24)
    assert replay(games, edge).iloc[1].home_games == 0
    assert replay(games, edge + pd.Timedelta(seconds=1)).iloc[1].home_games == 1
    games.loc[0, "home_score"] = np.nan
    assert not replay(games, edge + pd.Timedelta(seconds=1)).iloc[1].complete_history
    with pytest.raises(ValueError, match="timezone"):
        replay(games, pd.Timestamp("2026-10-01"))


def test_missing_bad_lines_and_aliases_preserve_team_model():
    raw = schedule()
    raw["away_team"] = "LA"
    raw["spread_line"] = -300
    frame = features(raw.drop(columns="total_line"))
    assert set(frame.away_team) == {"LAR"}
    assert frame.margin_line.isna().all() and frame.total_line.isna().all()
    row = frame.iloc[1]
    h, a, p, used = project(row, 22., 23., parameters())
    assert used == {"total": 0., "margin": 0.}
    assert (h, a, p) == project(row, 22., 23., parameters(), allow_lines=False)[:3]
    assert np.isfinite([h, a, p]).all() and (h > a) == (p > .5)


def test_independent_heads_and_calibration_without_forced_gap():
    row = features(schedule()).iloc[2].to_dict()
    model = parameters()
    h, a, p, _ = project(row, 22., 22., model)
    h2, a2, p2, _ = project(dict(row, total_line=60.), 22., 22., model)
    assert h2+a2 > h+a and p2 == pytest.approx(p)
    h3, a3, p3, _ = project(dict(row, margin_line=8.), 22., 22., model)
    assert h3+a3 == pytest.approx(h+a) and p3 > p
    close = {**model, "margin": dict(intercept=.25, weights={}, line_share=0)}
    h, a, p, _ = project(row, 22., 22., close)
    assert 0 < h-a < 1 and .5 < p < .52
    assert not {"home_score", "away_score", "winner", "result"} & set(sum(FEATURES.values(), []))


def test_last_good_snapshot_is_bounded_and_retries_are_throttled(monkeypatch):
    calls = []
    def offline():
        calls.append(True)
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(runtime.profile_scores, "_games_snapshot", offline)
    monkeypatch.setattr(runtime, "_rows", {"prior": 1})
    monkeypatch.setattr(runtime, "_refresh_at", 0.)
    monkeypatch.setattr(runtime, "_expires_at", 120.)
    monkeypatch.setattr(runtime, "monotonic", lambda: 100.)
    assert runtime.current_rows() == {"prior": 1}
    assert runtime.current_rows() == {"prior": 1}
    monkeypatch.setattr(runtime, "monotonic", lambda: 130.)
    assert runtime.current_rows() == {}
    assert len(calls) == 1


def test_missing_fixture_and_rollback_retain_original_estimates(monkeypatch):
    monkeypatch.setattr(runtime, "current_rows", lambda: {})
    assert asyncio.run(runtime.adjust(2026, 16, "PHI", "HOU", 21, 22)) is None
    monkeypatch.setattr(runtime, "current_rows", lambda: pytest.fail("Should bypass external data"))
    assert asyncio.run(runtime.adjust(2025, 16, "PHI", "HOU", 21, 22)) is None
    monkeypatch.setenv("NFL_MATCHUP_SCORES", "0")
    assert asyncio.run(runtime.adjust(2026, 16, "PHI", "HOU", 21, 22)) is None


def test_preview_slate_and_main_pick_share_calibrated_scores(monkeypatch):
    from backend import main
    monkeypatch.setenv("NFL_MATCHUP_SCORES", "1")
    state = main.AppState()
    monkeypatch.setattr(main, "state", state)
    monkeypatch.setattr(svc, "state", state)
    monkeypatch.setattr(main, "PREDICT_CACHE_TTL_SEC", 0)
    monkeypatch.setattr(svc, "PREDICT_CACHE_TTL_SEC", 0)
    monkeypatch.setattr(svc, "EXPERT_PREDICTION_ENABLED", False)
    state._load_dataset()
    state._load_models()
    row = features(schedule()).iloc[-1].to_dict()
    row.update(week=16)
    body = {k: row[k] for k in KEY}
    monkeypatch.setattr(runtime, "current_rows", lambda: {(2026, 16, "PHI", "HOU"): row})
    monkeypatch.setattr(svc, "_schedule_response", lambda **kwargs: [body])
    stored = []
    monkeypatch.setattr(svc, "_persist_prediction_for_request", lambda *_: stored.append(True))
    client = TestClient(main.app)
    preview = client.post("/predict/preview", json=body)
    assert preview.status_code == 200, preview.text
    pick = preview.json()
    summary, = client.get("/schedule/forecasts?season=2026&week=16").json()["favorites"]
    assert not stored
    saved = client.post("/predict", json=body).json()
    assert stored == [True]
    assert summary["prediction_source"] == pick["prediction_source"] == saved["prediction_source"]
    assert pick["prediction_source"].endswith("+matchup-v2")
    assert pick["explanation_fields"]["matchup"]["total_line_share"] <= .595
    assert summary["projected_margin"] == pytest.approx(abs(pick["point_diff"]))
    assert summary["predicted_winner"] == pick["predicted_winner"] == saved["predicted_winner"]
    assert pick["home_score"] + pick["away_score"] == pytest.approx(pick["predicted_total"])
    for k in ["home_score", "away_score", "home_win_probability"]:
        assert pick[k] == saved[k] == pick["model_prediction"][k]


def test_line_history_lags_and_never_uses_a_games_own_reference_as_a_prior():
    raw = schedule()
    before = features(raw)
    raw.loc[1:, ["total_line", "spread_line"]] = [54., 8.]
    after = features(raw)
    fields = ["prior_total_sum", "prior_margin_edge", "prior_depth"]
    pd.testing.assert_frame_equal(before[fields].iloc[:2], after[fields].iloc[:2])
    assert after.prior_total_sum.iloc[2] > before.prior_total_sum.iloc[2]
    assert after.prior_margin_edge.iloc[2] > before.prior_margin_edge.iloc[2]
    assert list(before.prior_depth) == [0, 1, 2]
    # At the exact release boundary the result and its context are still quarantined.
    frame = schedule_frame(raw)
    cutoff = frame.iloc[0].kickoff_utc + pd.Timedelta(hours=24)
    assert replay(frame, cutoff).iloc[1].prior_depth == 0
    assert replay(frame, cutoff + pd.Timedelta(seconds=1)).iloc[1].prior_depth == 1


def test_missing_context_does_not_count_as_a_fresh_observation():
    raw = schedule()
    raw.loc[0, "spread_line"] = np.nan
    rows = features(raw)
    assert list(rows.prior_depth) == [0, 0, 1]
    assert list(rows.prior_available) == [False, False, True]
    assert rows.prior_total_sum.iloc[1] != 0 and rows.prior_margin_edge.iloc[1] == 0
    assert np.isfinite(rows[["prior_total_sum", "prior_margin_edge"]]).all().all()
