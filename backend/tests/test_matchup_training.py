"""Production coefficients, chronology and model selection for the two score heads."""
import asyncio
import copy
import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.scripts.fit_matchup_scores import fit, fit_head, train_bundle
from backend.services import matchup_runtime
from backend.services.matchup_scores import (
    BASE_SHARE, FEATURES, PREVIOUS, THROUGH, VERSION, base_share, parameters, project, validate_bundle,
)


@pytest.fixture(scope="module")
def frozen():
    path = Path(__file__).resolve().parents[1] / "data/datasets/matchup_v2_2010_2025.csv.gz"
    assert hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest() == parameters()["training_sha256"]
    return pd.read_csv(path, float_precision="round_trip", parse_dates=["kickoff_utc", "cutoff"])


def test_frozen_dataset_recreates_both_heads_and_probability_calibration(frozen):
    assert frozen.season.max() == THROUGH
    assert (frozen.cutoff < frozen.kickoff_utc).all()
    live = parameters()
    trained = train_bundle(frozen)
    assert trained["training_sha256"] == live["training_sha256"]
    assert trained["fit_games"] == live["fit_games"] == len(frozen)
    assert trained["logit_slope"] == pytest.approx(live["logit_slope"], abs=1e-6)
    for name in FEATURES:
        assert trained[name]["weights"] == pytest.approx(live[name]["weights"], abs=1e-8)
        for key in ["intercept", "line_share", "anchor_share"]:
            assert trained[name][key] == pytest.approx(live[name][key], abs=1e-8)


def test_held_season_cannot_tune_its_own_anchor(frozen):
    for name, fields in FEATURES.items():
        _, before = fit_head(frozen, name, fields, True)
        altered = frozen.copy()
        altered.loc[altered.season == THROUGH, name] += 17
        _, after = fit_head(altered, name, fields, True)
        np.testing.assert_allclose(before.to_numpy(), after.to_numpy())
        assert not {name, "total_line", "margin_line", "home_score", "away_score"}.intersection(fields)


def test_bad_tables_and_invalid_coefficients_are_rejected(frozen):
    with pytest.raises(ValueError, match="duplicate"):
        fit(pd.concat([frozen, frozen.iloc[:1]]))
    with pytest.raises(ValueError, match="in-window"):
        train_bundle(frozen.assign(season=THROUGH + 1))
    with pytest.raises(ValueError, match="history"):
        fit(frozen.assign(prior_available=False))
    invalid = copy.deepcopy(parameters())
    invalid["total"]["weights"]["prior_total_sum"] = np.inf
    with pytest.raises(ValueError, match="coefficients"):
        validate_bundle(invalid)
    invalid["update_rate"] = 0.
    with pytest.raises(ValueError, match="update rates"):
        validate_bundle(invalid)


def test_preseason_weight_fades_without_increasing_current_line_influence(frozen):
    row = frozen.iloc[-1].to_dict()
    model = parameters()
    start = dict(row, prior_depth=0)
    assert base_share(start, model) == BASE_SHARE
    assert base_share(row, model) < BASE_SHARE / 10
    assert base_share(row, parameters(PREVIOUS)) == BASE_SHARE
    for r in (start, row):
        h, a, _, used = project(r, 20., 18., model)
        h2, a2, _, _ = project(dict(r, total_line=r["total_line"] + 1), 20., 18., model)
        assert h2 + a2 - h - a == pytest.approx(used["total"])
        assert max(used.values()) <= .595
        h3, a3, _, _ = project(r, 21., 19., model)
        assert h3 - h == pytest.approx(base_share(r, model))
        assert a3 - a == pytest.approx(base_share(r, model))


def test_rollback_and_missing_prior_history_use_preserved_v1(monkeypatch, frozen):
    row = frozen.iloc[-1].to_dict()
    key = (2026, 2, "PHI", "HOU")
    monkeypatch.setattr(matchup_runtime, "current_rows", lambda: {key: row})
    for mode, available, expected in [("v1", True, PREVIOUS), ("1", False, PREVIOUS), ("1", True, VERSION)]:
        monkeypatch.setenv("NFL_MATCHUP_SCORES", mode)
        row["prior_available"] = available
        h, a, p, details = asyncio.run(matchup_runtime.adjust(*key, 22., 22.))
        assert details["version"] == expected
        assert (h, a, p) == pytest.approx(project(row, 22., 22., parameters(expected), allow_lines=False)[:3])
