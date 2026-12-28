"""Offline challengers only. No imports from this package in the serving path."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from backend.research.forward_lab import contextual
from backend.research.forward_lab.inputs import require
from backend.services.availability import (
    SIDES,
    VARIANTS,
    availability,
    compare,
    index_reports,
)
from backend.services.matchup_scores import LAG

__all__ = [
    "SIDES",
    "VARIANTS",
    "availability",
    "compare",
    "fit",
    "index_reports",
    "training_rows",
]

HISTORY = Path(__file__).with_name("reports.csv.gz")
DIGEST = "e4394a9f5206be43fd6da539d3d10493644e0bcca08b334b20dfdb7c50ebcda7"


def training_rows(train, bank, reports):
    """Remove prior-only v5 retrieval corrections before learning another total offset."""
    require(
        bank.game_id.is_unique
        and (bank.observed <= bank.cutoff).all()
        and (bank.fitted_before <= bank.cutoff).all()
        and (bank.last_train + LAG < bank.fitted_before).all(),
        "Unsafe error history",
    )
    frame = bank.merge(
        train[["game_id", "rest_sum", "late"]], on="game_id", validate="1:1"
    )
    require(len(frame) == len(bank), "Missing pregame features")
    frame["error"] = frame.total - frame.E_total
    for _, group in frame.groupby("season"):
        cutoff = group.cutoff.min()
        prior = frame[frame.kickoff_utc + LAG < cutoff]
        if not prior.empty:
            ctx = contextual.fit_validated(prior, cutoff)
            frame.loc[group.index, "error"] -= contextual.apply(
                ctx, group[contextual.INPUTS]
            )[1]
    frame = frame.merge(reports, on="game_id", how="left", validate="1:1")
    for side in SIDES:
        stamp = pd.to_datetime(frame[side + "_asof"], utc=True, format="mixed")
        require(
            (
                stamp.isna()
                | (
                    stamp.le(frame.cutoff)
                    & stamp.gt(frame.kickoff_utc - pd.Timedelta(days=7))
                )
            ).all(),
            "Injury evidence outside forecast window",
        )
    return frame


def fit(history, cutoff):
    past = history[history.kickoff_utc + LAG < cutoff].copy()
    return fit_released(past, cutoff)


def fit_released(past, cutoff):
    """Only use after label maturity filtering or independent final verification."""
    require(past.kickoff_utc.lt(cutoff).all(), "Future result")
    require(
        past.game_id.is_unique and len(past) >= 500, "Insufficient earlier forecasts"
    )
    # Shrink small schedule effects toward zero without a second global intercept.
    design = np.column_stack([past.rest_sum.clip(-7, 7) / 4, past.late])
    totals = Ridge(alpha=1000.0, fit_intercept=False).fit(design, past.error)
    complete = past.dropna(subset=["home_asof", "away_asof"])
    require(len(complete) >= 400, "Insufficient timestamped reports")
    x, y = [], []
    for side, opponent, sign in [("home", "away", 1), ("away", "home", -1)]:
        # Standardize the rarer QB event with its own regularization penalty.
        x.append(
            np.column_stack(
                [
                    -complete[side + "_off"],
                    complete[opponent + "_def"],
                    -math.sqrt(10) * complete[side + "_qb"].eq("Out"),
                ]
            )
        )
        y.append((complete.error + sign * (complete.margin - complete.E_margin)) / 2)
    injury = Ridge(alpha=400.0, positive=True, fit_intercept=False).fit(
        np.vstack(x), np.concatenate(y)
    )
    weights = injury.coef_ * [1.0, 1.0, math.sqrt(10)]
    return {
        "rest": float(totals.coef_[0]),
        "late": float(totals.coef_[1]),
        "offense": float(weights[0]),
        "defense": float(weights[1]),
        "quarterback": float(weights[2]),
        "fit_games": len(past),
        "report_games": len(complete),
        "cutoff": cutoff.isoformat(),
    }
