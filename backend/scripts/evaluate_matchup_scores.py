"""Replay the checked-in serving stack against post-training results without network or history writes."""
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

from backend.scripts.optimize_enhanced_scores import paired_block_interval
from backend.services import api_runtime as svc
from backend.services.matchup_runtime import build_rows
from backend.services.matchup_scores import THROUGH, parameters, project, schedule_frame


async def predictions(games, now, season):
    if season <= THROUGH or now.tzinfo is None:
        raise ValueError("Require a post-training season and timezone-aware snapshot")
    if svc.state.dataset is None:
        svc.state._load_dataset()
        svc.state._load_models()
    if svc._prediction_readiness_payload()["blockers"]:
        raise RuntimeError("The base bundle is not ready")
    frame = build_rows(games, now, THROUGH)
    output = []
    request = Request({"type": "http", "headers": [], "method": "GET", "path": "/schedule/forecasts"})
    # Only public model outputs. Bypass prediction caching, commentary and history.
    with patch.object(svc, "PREDICT_CACHE_TTL_SEC", 0), patch.object(svc.matchup_runtime, "enabled", return_value=False):
        for g in games.loc[games.season.eq(season)].itertuples(index=False):
            if pd.isna(g.home_score) or pd.isna(g.away_score) or g.kickoff_utc + pd.Timedelta(hours=6) >= now:
                continue
            payload = svc.PredictRequest(season=season, week=g.week, home_team=g.home_team, away_team=g.away_team)
            result = await svc._run_prediction(payload, request, summary_only=True)
            base = (result["home_score"], result["away_score"], result["home_win_probability"])
            row = frame.get((season, g.week, g.home_team, g.away_team))
            def blend(lines):
                return project(row, *base[:2], parameters(), allow_lines=lines)[:3] if row else base
            output.append((g.week, (g.home_score, g.away_score), base, blend(False), blend(True), row is not None))
    return output


def summarize(rows):
    if not rows:
        raise ValueError("No eligible games")
    week = np.array([r[0] for r in rows])
    actual = np.array([r[1] for r in rows])
    decisive = actual[:, 0] != actual[:, 1]
    report = {"games": len(rows), "covered": sum(r[-1] for r in rows),
              "weeks": len(np.unique(week)), "decisive": int(decisive.sum())}
    for idx, name in enumerate(("v1", "without_new_lines", "matchup"), 2):
        arr = np.array([r[idx] for r in rows])
        scores, p = arr[:, :2], arr[decisive, 2]
        y = actual[decisive, 0] > actual[decisive, 1]
        errors = scores - actual
        losses = {"team": abs(errors).mean(axis=1), "total": abs(errors.sum(axis=1)),
                  "margin": abs(errors[:, 0]-errors[:, 1])}
        metrics = {k+"_mae": float(v.mean()) for k, v in losses.items()}
        metrics["score_22_or_23"] = float(np.isin(np.floor(scores + .5), [22, 23]).mean())
        metrics["total_40_to_50"] = float(((scores.sum(1) >= 40) & (scores.sum(1) <= 50)).mean())
        if len(p):
            metrics.update(win_accuracy=float(((p >= .5) == y).mean()), brier=float(((p-y)**2).mean()))
        if idx == 2:
            baseline = losses
        else:
            metrics["mae_change_vs_v1_week_bootstrap_95"] = {
                k: paired_block_interval(week, loss, baseline[k]) for k, loss in losses.items()
            }
        report[name] = metrics
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--season", type=int, default=2026)
    args = parser.parse_args()
    logging.getLogger().setLevel(logging.ERROR)
    games = schedule_frame(pd.read_csv(args.schedule, low_memory=False))
    rows = asyncio.run(predictions(games, pd.Timestamp(args.as_of), args.season))
    result = summarize(rows)
    result.update(as_of=args.as_of, season=args.season,
                  schedule_sha256=hashlib.sha256(args.schedule.read_bytes()).hexdigest(),
                  limitation="Retrospective. Archived lines may reflect later pregame information.")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
