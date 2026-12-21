"""Replay both production releases against the same base forecasts without writing picks."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
from pathlib import Path
from unittest.mock import patch

from fastapi import Request
import numpy as np
import pandas as pd

from backend.scripts.fit_matchup_scores import fit, training_rows, training_table
from backend.scripts.optimize_enhanced_scores import paired_block_interval
from backend.services import api_runtime as svc
from backend.services.matchup_runtime import build_rows
from backend.services.matchup_scores import PREVIOUS, THROUGH, VERSION, parameters, project, schedule_frame


def score_metrics(actual, forecast):
    decisive = actual[:, 0] != actual[:, 1]
    scores, p = forecast[:, :2], forecast[decisive, 2]
    errors = scores - actual
    losses = {"team": abs(errors).mean(axis=1), "total": abs(errors.sum(axis=1)),
              "margin": abs(errors[:, 0] - errors[:, 1])}
    metrics = {name + "_mae": float(values.mean()) for name, values in losses.items()}
    metrics["team_rmse"] = float(np.sqrt(np.mean(errors ** 2)))
    metrics["score_22_or_23"] = float(np.isin(np.floor(scores + .5), [22, 23]).mean())
    metrics["total_40_to_50"] = float(((scores.sum(1) >= 40) & (scores.sum(1) <= 50)).mean())
    if len(p):
        y = actual[decisive, 0] > actual[decisive, 1]
        metrics.update(correct=int(((p >= .5) == y).sum()), win_accuracy=float(((p >= .5) == y).mean()),
                       brier=float(((p - y) ** 2).mean()))
    return metrics, losses


def summarize(records):
    if not records:
        raise ValueError("No eligible games")
    week = np.array([r[0] for r in records])
    actual = np.array([r[1] for r in records])
    report = dict(games=len(records), covered=sum(r[2] for r in records),
                  weeks=len(np.unique(week)), decisive=int((actual[:, 0] != actual[:, 1]).sum()))
    losses = {}
    for name in records[0][3]:
        forecast = np.array([r[3][name] for r in records])
        if not np.isfinite(forecast).all():
            raise ValueError("Nonfinite replay")
        report[name], losses[name] = score_metrics(actual, forecast)
    report["v2_minus_v1_week_bootstrap_95"] = {
        key: paired_block_interval(week, loss, losses[PREVIOUS][key])
        for key, loss in losses[VERSION].items()
    }
    return report


async def predictions(games, now, season, training):
    if season <= THROUGH or now.tzinfo is None:
        raise ValueError("Require a post-training season and timezone-aware snapshot")
    if svc.state.dataset is None:
        svc.state._load_dataset()
        svc.state._load_models()
    if svc._prediction_readiness_payload()["blockers"]:
        raise RuntimeError("The base bundle is not ready")
    frame = build_rows(games, now, THROUGH)
    old, new = parameters(PREVIOUS), parameters()
    if hashlib.sha256(training_table(training)).hexdigest() != new["training_sha256"]:
        raise ValueError("Training history changed. Use the original snapshot for paired comparisons.")
    data_only = fit(training, anchored=False)
    output = []
    request = Request({"type": "http", "headers": [], "method": "GET", "path": "/schedule/forecasts"})
    # Predict once per fixture. Bypass prediction caching, commentary and user history.
    with patch.object(svc, "PREDICT_CACHE_TTL_SEC", 0), patch.object(svc.matchup_runtime, "enabled", return_value=False):
        for g in games.loc[games.season.eq(season)].itertuples(index=False):
            if pd.isna(g.home_score) or pd.isna(g.away_score) or g.kickoff_utc + pd.Timedelta(hours=6) >= now:
                continue
            payload = svc.PredictRequest(season=season, week=g.week, home_team=g.home_team, away_team=g.away_team)
            result = await svc._run_prediction(payload, request, summary_only=True)
            base = (result["home_score"], result["away_score"], result["home_win_probability"])
            row = frame.get((season, g.week, g.home_team, g.away_team))
            def blend(model, lines=True):
                if not row:
                    return base
                return project(row, *base[:2], model if row["prior_available"] else old, allow_lines=lines)[:3]
            forecasts = {PREVIOUS: blend(old), "dataset_only": blend(data_only), VERSION: blend(new),
                         "v1_no_current_lines": blend(old, False), "v2_no_current_lines": blend(new, False)}
            output.append((g.week, (g.home_score, g.away_score), bool(row and row["prior_available"]), forecasts))
    return output


def forward_diagnostic(data):
    """Compare team models without lines for the target game or any in-sample legacy scores."""
    rows = []
    for year in range(2019, THROUGH + 1):
        held = data[data.season == year]
        for variant, anchored, priors in ((PREVIOUS, False, False), ("dataset_only", False, True),
                                          (VERSION, True, True)):
            trained = fit(data, year - 1, anchored=anchored, use_priors=priors)
            def predict(name):
                head = trained[name]
                weights = head["weights"]
                return head["intercept"] + held[list(weights)].to_numpy() @ list(weights.values())
            total, margin = predict("total"), predict("margin")
            residual = np.maximum(abs(held.total - total), abs(held.margin - margin)) / 2
            rows.append(dict(season=year, variant=variant, games=len(held), team_mae=residual.mean()))
    by_year = pd.DataFrame(rows)
    return {
        "scope": "Development diagnostic, refit yearly. Excludes target-game lines and legacy pipelines.",
        "games": int(by_year[by_year.variant == VERSION].games.sum()),
        "team_mae": {k: float(np.average(v.team_mae, weights=v.games)) for k, v in by_year.groupby("variant")},
        "annual_team_mae": by_year.pivot(index="season", columns="variant", values="team_mae").to_dict("index"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--season", type=int, default=2026)
    args = parser.parse_args()
    logging.getLogger().setLevel(logging.ERROR)
    games = schedule_frame(pd.read_csv(args.schedule, low_memory=False))
    training = training_rows(games)
    rows = asyncio.run(predictions(games, pd.Timestamp(args.as_of), args.season, training))
    result = summarize(rows)
    result.update(as_of=args.as_of, season=args.season, historical=forward_diagnostic(training),
                  schedule_sha256=hashlib.sha256(args.schedule.read_bytes()).hexdigest(),
                  training_sha256=parameters()["training_sha256"],
                  limitation="Retrospective comparison. Model variants were examined on the same season. "
                             "Archived pregame lines can be newer than the ones available to early users.")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
