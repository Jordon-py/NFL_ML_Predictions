"""Fixed-configuration baselines for the enhanced, market-free NFL dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.scripts.build_enhanced_dataset import FEATURES, TARGETS
from backend.utils.experiment_ledger import DEFAULT_LEDGER, append_results, run_metadata

SEED = 42
FIXED_PARAMS = {"seed": SEED, "train": "2018–24", "validation": 2025, "holdout": 2026}


def load_blocks(path, manifest_path):
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if digest != manifest["dataset_sha256"] or tuple(manifest["feature_columns"]) != FEATURES:
        raise ValueError("Input checksum or pregame feature allowlist does not match the manifest.")
    frame = pd.read_csv(path)
    if frame.game_id.isna().any() or frame.game_id.duplicated().any():
        raise ValueError("Missing or duplicate game ID.")
    kickoff = pd.to_datetime(frame.kickoff_utc, utc=True, errors="raise")
    cutoff = pd.to_datetime(frame.feature_cutoff_utc, utc=True, errors="raise")
    if kickoff.isna().any() or cutoff.isna().any() or (cutoff > kickoff).any():
        raise ValueError("Invalid pregame cutoff.")
    frame = frame.assign(kickoff_utc=kickoff).sort_values(["kickoff_utc", "game_id"])
    labeled = frame.dropna(subset=list(TARGETS[:2]))
    blocks = {"train": labeled[labeled.season.between(2018, 2024)],
              "validation": labeled[labeled.season.eq(2025)],
              "holdout": labeled[labeled.season.eq(2026)]}
    if any(block.empty for block in blocks.values()):
        raise ValueError("The required chronological season blocks must be nonempty.")
    return blocks, digest


def x(block, columns=FEATURES):
    return block.loc[:, list(columns)].replace([np.inf, -np.inf], np.nan)


def score_target(block):
    return block.loc[:, list(TARGETS[:2])].to_numpy()


def win_block(block):
    return block.loc[block.home_win.isin([0, 1])]


def win_metrics(actual, estimates):
    p = np.asarray(estimates, dtype=float)
    if p.shape != actual.shape or not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid probability output.")
    return {"win_brier": float(brier_score_loss(actual, p)),
            "win_log_loss": float(log_loss(actual, p, labels=[0, 1])),
            "win_accuracy": float(np.mean((p >= .5) == actual))}


def score_metrics(actual, estimates):
    p = np.asarray(estimates, dtype=float)
    if p.shape != actual.shape or not np.isfinite(p).all():
        raise ValueError("Invalid score output.")
    return {"combined_score_mae": float(np.abs(p - actual).mean()),
            "margin_mae": float(np.abs((p[:, 0] - p[:, 1]) - (actual[:, 0] - actual[:, 1])).mean()),
            "total_mae": float(np.abs(p.sum(axis=1) - actual.sum(axis=1)).mean())}


def configs():
    from catboost import CatBoostClassifier, CatBoostRegressor
    from lightgbm import LGBMClassifier, LGBMRegressor

    cb_params = dict(depth=2, iterations=250, learning_rate=.035, l2_leaf_reg=10,
                     random_seed=SEED, thread_count=2, allow_writing_files=False, verbose=False)
    hgb_params = dict(max_depth=2, max_iter=250, learning_rate=.035, l2_regularization=10,
                      min_samples_leaf=30, early_stopping=False, random_state=SEED)
    lgbm_params = dict(n_estimators=100, max_depth=5, num_leaves=7, min_child_samples=50,
                       learning_rate=.035, reg_lambda=5, random_state=SEED, n_jobs=1,
                       deterministic=True, force_col_wise=True, verbosity=-1)
    win = {
        "logistic": (lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                            LogisticRegression(C=.2, random_state=SEED)), "C=.2"),
        "catboost": (lambda: CatBoostClassifier(**cb_params), "depth=2; trees=250; LR=.035"),
        "histgb": (lambda: HistGradientBoostingClassifier(**hgb_params), "depth=2; trees=250; LR=.035"),
        "lightgbm": (lambda: LGBMClassifier(**lgbm_params), "leaves=7; trees=100; LR=.035"),
    }
    score = {
        "ridge": (lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                         Ridge(alpha=50)), "alpha=50"),
        "catboost": (lambda: CatBoostRegressor(**cb_params, loss_function="MAE"), "depth=2; trees=250; MAE"),
        "histgb": (lambda: HistGradientBoostingRegressor(**hgb_params, loss="absolute_error"),
                   "depth=2; trees=250; absolute error"),
        "lightgbm": (lambda: LGBMRegressor(**lgbm_params, objective="regression_l1"),
                    "leaves=7; trees=100; L1"),
        "mlp": (lambda: TransformedTargetRegressor(
            regressor=make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                     MLPRegressor(hidden_layer_sizes=(64,32), alpha=.05, max_iter=240,
                                                  random_state=SEED, early_stopping=False)),
            transformer=StandardScaler()), "64x32; alpha=.05; 240 max iterations"),
    }
    return win, score


def evaluate(blocks, digest, save):
    meta = run_metadata(digest, {split: {"seasons": sorted(map(int,b.season.unique()))}
                                 for split,b in blocks.items()})
    train = blocks["train"]
    wb = win_block(train)
    yt = score_target(train)
    wins, scores = configs()
    output = []
    # Keep holdout outcomes out of model fitting, preprocessing or selection.
    groups = [(name, blocks[name]) for name in ("validation", "holdout")]

    def record(model, params, task, predict):
        rows = []
        for split, block in groups:
            b = win_block(block) if task == "winner" else block
            targets = b.home_win.to_numpy(dtype=int) if task == "winner" else score_target(b)
            values = win_metrics(targets, predict(b)) if task == "winner" else score_metrics(targets, predict(b))
            rows.append(dict(meta, model=f"enhanced_{model}_{task}", configuration=params,
                             split=split, segment="all", games=len(b), status="evaluated", **values))
        save(rows)
        output.extend(rows)

    def fail(model, config, task, exc):
        rows = [dict(meta, model=f"enhanced_{model}_{task}", configuration=config,
                     status="failed", notes=f"{type(exc).__name__}: {exc}")]
        save(rows)
        output.extend(rows)

    record("home_prior", "2018–24 training home-win rate", "winner",
           lambda b: np.full(len(b), wb.home_win.mean()))
    record("elo", "55 home advantage; neutral 0; logistic scale 400", "winner",
           lambda b: 1/(1+10**(-(b.elo_diff_pre.to_numpy()+55*(1-b.is_neutral.to_numpy()))/400)))
    record("training_average", "fit seasons' mean points by side", "score",
           lambda b: np.tile(yt.mean(axis=0), (len(b),1)))
    record("recent_form", "average prior offense and opponent points allowed", "score",
           lambda b: np.where(
               np.isfinite(raw := np.column_stack(((b.home_prior_pf_avg_5 + b.away_prior_pa_avg_5)/2,
                                                    (b.away_prior_pf_avg_5 + b.home_prior_pa_avg_5)/2))),
               raw, yt.mean(axis=0)))
    for name, (make, params) in wins.items():
        try:
            model = make().fit(x(wb), wb.home_win.astype(int))
            record(name, params, "winner", lambda b: model.predict_proba(x(b))[:,1])
        except Exception as exc:
            fail(name, params, "winner", exc)
    trained = {}
    # Both targets are fit independently, like the repository's score trainer.
    for name, (make, params) in scores.items():
        try:
            models = [make().fit(x(train), yt[:,i]) for i in (0,1)]
            trained[name] = models
            record(name, params, "score", lambda b: paired(models, b))
        except Exception as exc:
            fail(name, params, "score", exc)
    if {"histgb","mlp"}.issubset(trained):
        record("hgb_mlp_ensemble", "fixed 65% histgb + 35% mlp; no stacking", "score",
               lambda b: .65*paired(trained["histgb"], b)+.35*paired(trained["mlp"], b))
    else:
        fail("hgb_mlp_ensemble", "65/35", "score", RuntimeError("A base estimator failed."))
    return output


def paired(models, block):
    return np.clip(np.column_stack([model.predict(x(block)) for model in models]), 0, 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--csv", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    manifest = args.manifest or args.data.with_name(args.data.stem+"_manifest.json")
    blocks, digest = load_blocks(args.data, manifest)
    append_results(args.csv)
    result = evaluate(blocks, digest, lambda rows: append_results(args.csv, rows))
    payload = json.dumps({"protocol": FIXED_PARAMS, "rows": result}, indent=2, allow_nan=False)+"\n"
    if args.report:
        args.report.write_text(payload, encoding="utf-8")
    print(payload)
    return 1 if any(r["status"] == "failed" for r in result) else 0


if __name__ == "__main__":
    raise SystemExit(main())
