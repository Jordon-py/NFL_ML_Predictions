"""Evaluate experimental, pregame NFL forecast candidates without deploying them.

Run: python -m backend.scripts.benchmark_forecasts
The command appends metrics to the shared CSV; it uses no network or serving artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from backend.utils.experiment_ledger import DEFAULT_LEDGER, append_results, benchmark_rows

DEFAULT_DATASET = (
    Path(__file__).resolve().parents[1] / "data/datasets/game_features_20260531_clean.csv"
)
SPORT_FEATURES = (
    "elo_diff_pre", "rest_diff", "home_prior_pf_avg_5", "away_prior_pf_avg_5",
    "home_prior_pa_avg_5", "away_prior_pa_avg_5", "home_prior_win_pct_5",
    "away_prior_win_pct_5",
)
MARKET_FEATURES = ("home_moneyline_prob_norm", "spread_line", "total_line")
TARGETS = ("home_points_for", "away_points_for", "home_win")
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
TOLERANCE = 1e-12


def season_blocks(frame: pd.DataFrame, validation_season: int, holdout_start: int):
    """Split whole seasons; omit rows without completed outcomes."""
    if validation_season >= holdout_start:
        raise ValueError("Validation season must precede the holdout.")
    played = frame.dropna(subset=["season", *TARGETS]).copy()
    if played["game_id"].duplicated().any() or played["game_id"].isna().any():
        raise ValueError("Completed games must have unique game IDs.")
    fit = played.loc[played["season"] < validation_season]
    validation = played.loc[played["season"] == validation_season]
    holdout = played.loc[played["season"] >= holdout_start]
    if any(block.empty for block in (fit, validation, holdout)):
        raise ValueError("Fit, validation, and holdout must each contain completed games.")
    return fit, validation, holdout


def _sport_features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[:, list(SPORT_FEATURES)].replace([np.inf, -np.inf], np.nan)


def market_inputs(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a de-vig home probability and the supplied home-positive line."""
    p, margin, total = frame.loc[:, list(MARKET_FEATURES)].to_numpy(dtype=float).T
    p = np.where(np.isfinite(p) & (p > 0) & (p < 1), p, np.nan)
    margin = np.where(np.isfinite(margin), margin, np.nan)
    total = np.where(np.isfinite(total) & (total > 0), total, np.nan)
    return p, margin, total


def _scorecard(frame, win, scores):
    y = frame["home_win"].astype(int).to_numpy()
    actual = frame.loc[:, list(TARGETS[:2])].to_numpy()
    return {
        "win_brier": float(brier_score_loss(y, win)),
        "win_log_loss": float(log_loss(y, win, labels=[0, 1])),
        "win_accuracy": float(np.mean((win >= 0.5) == y)),
        "combined_score_mae": float(mean_absolute_error(actual, scores)),
        "margin_mae": float(mean_absolute_error(actual[:, 0] - actual[:, 1],
                                                scores[:, 0] - scores[:, 1])),
        "total_mae": float(mean_absolute_error(actual.sum(axis=1), scores.sum(axis=1))),
    }


def paired_scores(total_margin: np.ndarray) -> np.ndarray:
    total, margin = total_margin.T
    return np.clip(np.column_stack(((total + margin) / 2, (total - margin) / 2)), 0, 60)


def _wins(frame: pd.DataFrame) -> np.ndarray:
    return frame["home_win"].astype(int).to_numpy()


def _score_targets(frame: pd.DataFrame) -> np.ndarray:
    home, away = frame.loc[:, list(TARGETS[:2])].to_numpy().T
    return np.column_stack((home + away, home - away))


def _select(weights, loss):
    # Prefer the simpler baseline on ties.
    return min(weights, key=lambda weight: (loss(weight), weight))


def _preprocessing_steps():
    return SimpleImputer(strategy="median", add_indicator=True), StandardScaler()


def _log_odds(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


@dataclass(frozen=True)
class WinnerBlend:
    """Logistic market recalibration with a separately fitted sporting model."""

    calibrated_market_model: LogisticRegression
    sport_model: Pipeline
    training_prior: float

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> WinnerBlend:
        y = _wins(frame)
        market, _, _ = market_inputs(frame)
        observed = np.isfinite(market)
        if not observed.any() or len(np.unique(y[observed])) != 2:
            raise ValueError("Training requires valid market probabilities for wins and losses.")
        return cls(
            LogisticRegression(C=1.0).fit(_log_odds(market[observed]), y[observed]),
            make_pipeline(*_preprocessing_steps(), LogisticRegression(C=0.1)).fit(
                _sport_features(frame), y
            ),
            float(y.mean()),
        )

    def components(self, frame):
        p, _, _ = market_inputs(frame)
        available = np.isfinite(p)
        sport = self.sport_model.predict_proba(_sport_features(frame))[:, 1]
        calibrated = sport.copy()
        if available.any():
            calibrated[available] = self.calibrated_market_model.predict_proba(
                _log_odds(p[available])
            )[:, 1]
        return np.where(available, p, self.training_prior), calibrated, sport

    def predict_home_win(self, frame, *, sport_weight: float):
        if not 0 <= sport_weight <= 1:
            raise ValueError("sport_weight must be between zero and one.")
        _, calibrated, sport = self.components(frame)
        return (1 - sport_weight) * calibrated + sport_weight * sport


@dataclass(frozen=True)
class TotalMarginResidual:
    """Regularized joint regression around the implied game total and margin."""

    regressor: Pipeline
    fallback_total_margin: np.ndarray

    @staticmethod
    def _features(frame):
        cols = (*SPORT_FEATURES, "spread_line", "total_line")
        return frame.loc[:, list(cols)].replace([np.inf, -np.inf], np.nan)

    @staticmethod
    def _market_pair(frame):
        _, margin, total = market_inputs(frame)
        return np.column_stack((total, margin))

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> TotalMarginResidual:
        market = cls._market_pair(frame)
        observed = np.isfinite(market).all(axis=1)
        targets = _score_targets(frame)
        if not observed.any():
            raise ValueError("Training requires valid market totals and spreads.")
        regressor = make_pipeline(*_preprocessing_steps(), Ridge(alpha=50.0)).fit(
            cls._features(frame).loc[observed], targets[observed] - market[observed]
        )
        return cls(regressor, targets.mean(axis=0))

    def components(self, frame):
        market = self._market_pair(frame)
        available = np.isfinite(market).all(axis=1)
        baseline = np.where(available[:, None], market, self.fallback_total_margin)
        residuals = self.regressor.predict(self._features(frame))
        residuals[~available] = 0.0
        return baseline, residuals

    def predict_scores(self, frame, *, residual_weight: float):
        if not 0 <= residual_weight <= 1:
            raise ValueError("residual_weight must be between zero and one.")
        baseline, residuals = self.components(frame)
        return paired_scores(baseline + residual_weight * residuals)


def forecast_benchmark(frame: pd.DataFrame, validation_season=2023, holdout_start=2024) -> dict:
    fit, validation, holdout = season_blocks(frame, validation_season, holdout_start)
    winner = WinnerBlend.fit(fit)
    score = TotalMarginResidual.fit(fit)

    def predict_components(block):
        return (*winner.components(block), *score.components(block))

    def metrics(block, components, weight_win, weight_score):
        _, calibrated, sport, base, corrections = components
        return _scorecard(
            block, (1 - weight_win) * calibrated + weight_win * sport,
            paired_scores(base + weight_score * corrections),
        )

    val = predict_components(validation)
    win_weight = _select(WEIGHTS, lambda w: metrics(validation, val, w, 0.0)["win_brier"])
    score_weight = _select(WEIGHTS, lambda w: metrics(validation, val, 0.0, w)["combined_score_mae"])

    def compare(block, components):
        market, calibrated, sport, base, _ = components
        baseline_scores = paired_scores(base)
        return {
            "training_prior_and_means": _scorecard(
                block, np.full(len(block), winner.training_prior),
                paired_scores(np.tile(score.fallback_total_margin, (len(block), 1))),
            ),
            "unadjusted_market": _scorecard(block, market, baseline_scores),
            "calibrated_market": _scorecard(block, calibrated, baseline_scores),
            "sports_only": _scorecard(block, sport, baseline_scores),
            "candidate": metrics(block, components, win_weight, score_weight),
            "full_sport_and_residual_comparison": metrics(block, components, 1.0, 1.0),
        }

    hold = predict_components(holdout)
    metrics_holdout = compare(holdout, hold)
    c, m, cm = (metrics_holdout[key] for key in ("candidate", "unadjusted_market", "calibrated_market"))
    win_pass = all(
        c[key] < min(m[key], cm[key]) - TOLERANCE
        for key in ("win_brier", "win_log_loss")
    )
    score_pass = (
        score_weight > 0
        and c["combined_score_mae"] < m["combined_score_mae"] - TOLERANCE
        and c["margin_mae"] <= m["margin_mae"] + TOLERANCE
        and c["total_mae"] <= m["total_mae"] + TOLERANCE
    )
    return {
        "split": {label: {"rows": len(block), "seasons": sorted(map(int, block["season"].unique()))}
                  for label, block in (("train", fit), ("validation", validation), ("holdout", holdout))},
        "selected_on_validation": {"winner_sport_weight": win_weight, "score_residual_weight": score_weight},
        "validation": compare(validation, val),
        "holdout": metrics_holdout,
        "holdout_by_season": {str(season): compare(part, predict_components(part))
                              for season, part in holdout.groupby("season")},
        "holdout_market_coverage": {
            "moneyline": int(np.isfinite(market_inputs(holdout)[0]).sum()),
            "spread_and_total": int(np.isfinite(score._market_pair(holdout)).all(axis=1).sum()),
        },
        "passes_holdout_gate": {"winner": bool(win_pass), "score": bool(score_pass)},
        "promotion": "not performed; a future prospective evaluation is required before any model replacement",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--validation-season", type=int, default=2023)
    parser.add_argument("--holdout-start", type=int, default=2024)
    parser.add_argument("--csv", type=Path, default=DEFAULT_LEDGER)
    args = parser.parse_args()
    append_results(args.csv)
    frame = pd.read_csv(args.data, usecols=list(dict.fromkeys(
        ("season", "game_id", *TARGETS, *SPORT_FEATURES, *MARKET_FEATURES)
    )))
    result = forecast_benchmark(frame, args.validation_season, args.holdout_start)
    result["dataset_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    append_results(args.csv, benchmark_rows(result))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
