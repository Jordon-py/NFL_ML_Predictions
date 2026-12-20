"""Train the Week-3-validated challengers without touching the serving bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

from backend.scripts.baseline_enhanced_models import score_metrics, win_metrics
from backend.scripts.build_enhanced_dataset import FEATURES, TARGETS, atomic_write
from backend.scripts.optimize_enhanced_scores import hgb, linear

VERSION = "logistic-total-margin-shadow-v1"
# Fixed before the 2026 Week 3 backtest; no weekly search on held-out results.
HGB_SHARE = 0.4
F = list(FEATURES)
S = list(TARGETS[:2])
LAG = pd.Timedelta(hours=24)
HORIZON = pd.Timedelta(days=7)
MIN_TRAIN_ROWS = 500


def read_snapshot(path: Path):
    data = path.read_bytes()
    manifest = json.loads(path.with_name(path.stem + "_manifest.json").read_text())
    if hashlib.sha256(data).hexdigest() != manifest["dataset_sha256"] or F != manifest["feature_columns"]:
        raise ValueError("Snapshot checksum or feature allowlist mismatch")
    if manifest["results_lag_hours"] != 24 or manifest["lead_minutes"] != 60:
        raise ValueError("Expected the tested 24-hour lag and 60-minute lead")
    as_of = pd.Timestamp(manifest["as_of_utc"])
    if pd.isna(as_of) or as_of.tz is None:
        raise ValueError("Expected timezone-aware snapshot timestamp")
    as_of = as_of.tz_convert("UTC")
    games = pd.read_csv(path)
    for col in ("kickoff_utc", "feature_cutoff_utc"):
        games[col] = pd.to_datetime(games[col], utc=True, errors="raise", format="ISO8601")
    if (games.game_id.isna().any() or not games.game_id.is_unique
        or games[["kickoff_utc", "feature_cutoff_utc"]].isna().any().any()
        or not games.feature_cutoff_utc.eq((games.kickoff_utc - pd.Timedelta(hours=1)).clip(upper=as_of)).all()):
        raise ValueError("Failed game ID or exact pregame feature cutoff check")
    return games.sort_values(["kickoff_utc", "game_id"]), manifest, as_of


def eligible(games, cutoff):
    known = games[S].notna().all(axis=1) & games.kickoff_utc.add(LAG).lt(cutoff)
    return games.loc[known]


def fit(games):
    if len(games) < MIN_TRAIN_ROWS or not games.home_win.dropna().isin([0, 1]).all():
        raise ValueError("Training needs enough complete games and valid binary labels")
    binary = games.home_win.isin([0, 1])
    winner = linear(LogisticRegression(C=0.2, random_state=42)).fit(
        games.loc[binary, F], games.loc[binary, "home_win"].astype(int)
    )
    scores = games[S].to_numpy()
    targets = [scores.sum(axis=1), scores[:, 0] - scores[:, 1]]
    return {
        "features": F, "winner": winner,
        "hgb": [hgb().fit(games[F], y) for y in targets],
        "ridge": [linear(Ridge(alpha=50)).fit(games[F], y) for y in targets],
        "hgb_share": HGB_SHARE, "version": VERSION,
    }


def forecast(bundle, games):
    x = games.loc[:, bundle["features"]]
    p_home = bundle["winner"].predict_proba(x)[:, 1]
    w = bundle["hgb_share"]
    total, margin = [w * a.predict(x) + (1 - w) * b.predict(x)
                     for a, b in zip(bundle["hgb"], bundle["ridge"], strict=True)]
    scores = np.clip(np.column_stack(((total + margin) / 2, (total - margin) / 2)), 0, 60)
    if not np.isfinite(p_home).all() or not np.isfinite(scores).all():
        raise ValueError("Nonfinite forecast")
    return p_home, scores


def pregame_slate(games, as_of):
    mask = (
        games.kickoff_utc.gt(as_of)
        & games.kickoff_utc.le(as_of + HORIZON)
        & games.feature_cutoff_utc.eq(as_of)
        & games[S].isna().all(axis=1)
    )
    return games.loc[mask]


def walk_forward(games, completed):
    """Measure latest 8 kickoff weeks, fitting only on matured prior outcomes."""
    week = completed.kickoff_utc.dt.strftime("%G-%V")
    blocks = []
    for name in sorted(week.unique())[-8:]:
        test = completed.loc[week.eq(name)]
        cutoff = test.feature_cutoff_utc.min()
        train = eligible(games, cutoff)
        if len(train) < MIN_TRAIN_ROWS:
            continue
        p_home, scores = forecast(fit(train), test)
        blocks.append(test.assign(model_p=p_home, model_home=scores[:, 0], model_away=scores[:, 1]))
    if not blocks:
        raise ValueError("Insufficient chronological validation")
    oof = pd.concat(blocks)
    y = oof[S].to_numpy()
    scores = oof[["model_home", "model_away"]].to_numpy()
    binary = oof.home_win.isin([0, 1]).to_numpy()
    if not binary.any():
        raise ValueError("No decisive validation games")
    close = (oof.elo_diff_pre + 55 * (1 - oof.is_neutral)).abs().lt(75).to_numpy()
    return dict(
        games=len(oof), decisive=int(binary.sum()), close_games=int(close.sum()),
        first_game=oof.kickoff_utc.min().isoformat(), last_game=oof.kickoff_utc.max().isoformat(),
        **win_metrics(oof.home_win.to_numpy()[binary].astype(int), oof.model_p.to_numpy()[binary]),
        **score_metrics(y, scores),
        close_total_mae=score_metrics(y[close], scores[close])["total_mae"] if close.any() else None,
    )


def run(dataset, output):
    games, manifest, as_of = read_snapshot(dataset)
    completed = eligible(games, as_of)
    if games.loc[~games.index.isin(completed.index), S].notna().any().any():
        raise ValueError("Snapshot exposes scores outside the eligible result window")
    with threadpool_limits(limits=1):
        diagnostics = walk_forward(games, completed)
        bundle = fit(completed)
        bundle.update(as_of=as_of.isoformat(), dataset_sha256=manifest["dataset_sha256"],
                      sklearn_version=sklearn.__version__)
        future = pregame_slate(games, as_of)
        capture = future[["game_id", "season", "week", "kickoff_utc", "home_team", "away_team"]].copy()
        capture["snapshot_as_of_utc"] = as_of.isoformat()
        capture["candidate_version"] = VERSION
        if len(future):
            probability, scores = forecast(bundle, future)
            capture["candidate_home_win_probability"] = probability
            capture["candidate_home_score"] = scores[:, 0]
            capture["candidate_away_score"] = scores[:, 1]
        else:
            for c in ("candidate_home_win_probability", "candidate_home_score", "candidate_away_score"):
                capture[c] = pd.Series(dtype=float)
    # A fresh folder only: prevents overwriting any serving or prior shadow bundle.
    output.mkdir(parents=True, exist_ok=False)
    candidate = output / "challenger.joblib"
    joblib.dump(bundle, candidate, compress=3)
    with threadpool_limits(limits=1):
        probe = future if len(future) else completed.tail(5)
        for before, after in zip(forecast(bundle, probe), forecast(joblib.load(candidate), probe), strict=True):
            np.testing.assert_allclose(before, after, atol=1e-12, rtol=1e-12)
    atomic_write(output / "pregame_shadow.csv", capture.to_csv(index=False).encode())
    report = dict(
        candidate_version=VERSION, as_of_utc=as_of.isoformat(), sklearn_version=sklearn.__version__,
        dataset_sha256=manifest["dataset_sha256"],
        artifact_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
        training_games=len(completed), last_training_kickoff=completed.kickoff_utc.max().isoformat(),
        feature_coverage=manifest["coverage"], captured_pregame=len(capture),
        validation={"method": "offline chronological kickoff-week refits", **diagnostics},
        serving_changed=False, promotion="manual; separate live shadow gate required",
    )
    atomic_write(output / "report.json", (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(json.dumps(report, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.dataset, args.output)


if __name__ == "__main__":
    main()
