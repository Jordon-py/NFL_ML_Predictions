from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from backend.scripts.train_weekly_shadow import F, eligible, fit, forecast, pregame_slate, read_snapshot

AS_OF = pd.Timestamp("2026-12-20T23:00:00.123456Z")


def mini():
    times = [AS_OF - pd.Timedelta(hours=24, seconds=1), AS_OF.ceil("s") - pd.Timedelta(hours=24),
             AS_OF - pd.Timedelta(hours=3), AS_OF + pd.Timedelta(minutes=30),
             AS_OF + pd.Timedelta(days=1), AS_OF + pd.Timedelta(days=8)]
    scores = [20, 21, None, None, None, None]
    return pd.DataFrame(dict(game_id=[f"game{i}" for i in range(len(times))],
                             kickoff_utc=[t.floor("s") for t in times], home_points_for=scores, away_points_for=scores,
                             feature_cutoff_utc=[min(t.floor("s") - pd.Timedelta(hours=1), AS_OF) for t in times]))


def test_labels_mature_strictly_before_snapshot_and_capture_is_pregame():
    data = mini()
    assert eligible(data, AS_OF).game_id.tolist() == ["game0"]
    assert pregame_slate(data, AS_OF).game_id.tolist() == ["game4"]


def test_snapshot_requires_checksum_and_exact_point_in_time_features(tmp_path):
    path = tmp_path / "nfl_enhanced.csv"
    manifest = tmp_path / "nfl_enhanced_manifest.json"
    frame = mini()
    def store():
        frame.to_csv(path, index=False)
        manifest.write_text(json.dumps(dict(dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            feature_columns=F, as_of_utc=AS_OF.isoformat(), results_lag_hours=24, lead_minutes=60)))
    store()
    assert len(read_snapshot(path)[0]) == len(frame)
    frame.loc[0, "feature_cutoff_utc"] = frame.loc[0, "kickoff_utc"]
    store()
    with pytest.raises(ValueError, match="cutoff"):
        read_snapshot(path)
    path.write_text("wrong data")
    with pytest.raises(ValueError, match="checksum"):
        read_snapshot(path)


def test_candidate_emits_valid_probability_and_coherent_scores():
    rng = np.random.default_rng(2026)
    games = pd.DataFrame(rng.normal(size=(520, len(F))), columns=F)
    games["home_points_for"] = 22 + np.round(5 * games.elo_diff_pre)
    games["away_points_for"] = 20 - np.round(4 * games.elo_diff_pre)
    outcome = games.home_points_for - games.away_points_for
    games["home_win"] = np.where(outcome.eq(0), np.nan, outcome.gt(0).astype(int))
    model = fit(games)
    p, s = forecast(model, games.head(16))
    assert model["hgb_share"] == 0.4
    assert p.shape == (16,) and ((0 <= p) & (p <= 1)).all()
    assert s.shape == (16, 2) and np.isfinite(s).all()
