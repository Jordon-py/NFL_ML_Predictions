"""Train and score Ridge/HGB challengers without changing prediction serving."""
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

from backend.scripts.baseline_enhanced_models import load_blocks, score_metrics, score_target, win_metrics, x
from backend.scripts.benchmark_forecasts import SPORT_FEATURES
from backend.scripts.optimize_enhanced_scores import hgb, linear, paired_block_interval
from backend.utils.experiment_ledger import DEFAULT_LEDGER, append_results, run_metadata

VERSION = "ridge-hgb-shadow-v1"
GRID = np.arange(1, 10) / 10  # HGB shares; neither learner receives zero weight.
LAG = pd.Timedelta(24,unit="h")
CONFIG = "12-week in-season half-life, 40-game shrinkage, 10%–90% HGB, close Elo <75"
TARGETS = ["home_points_for", "away_points_for"]
FIT_START = 2021


def predictor_frame(frame, columns):
    return x(frame, columns).apply(pd.to_numeric, errors="raise")


def close_games(frame):
    if "is_neutral" in frame:
        home_field = 55 * (1 - frame.is_neutral.to_numpy(dtype=float))
    elif "neutral_site" in frame:
        home_field = 55 * (1 - frame.neutral_site.to_numpy(dtype=float))
    else:
        raise ValueError("Venue required for close-game classification")
    return np.abs(frame.elo_diff_pre.to_numpy(dtype=float) + home_field) < 75


def fit(fit_rows, columns):
    X = predictor_frame(fit_rows, columns)
    y = score_target(fit_rows)
    decisive = fit_rows.home_win.isin([0, 1])
    return {
        "ridge": linear(Ridge(alpha=50)).fit(X, y),
        "hgb": [hgb().fit(X, y[:, i]) for i in (0, 1)],
        "logistic": linear(LogisticRegression(C=.2, random_state=42)).fit(
            X.loc[decisive], fit_rows.home_win.loc[decisive].astype(int)),
    }


def base_predictions(models, block, columns):
    X = predictor_frame(block, columns)
    return {
        "ridge": np.clip(models["ridge"].predict(X), 0, 60),
        "hgb": np.clip(np.column_stack([m.predict(X) for m in models["hgb"]]), 0, 60),
        "logistic": models["logistic"].predict_proba(X)[:, 1],
    }


def errors(actual, estimate):
    residual = estimate - actual
    return {
        "combined_score_mae": np.abs(residual).mean(axis=1),
        "margin_mae": np.abs(residual[:, 0] - residual[:, 1]),
        "total_mae": np.abs(residual.sum(axis=1)),
    }


def tune_weight(history, cutoff, close):
    # Only genuine earlier forecasts whose final score clears the availability lag.
    eligible = history.loc[history.kickoff_utc + LAG <= cutoff]
    if eligible.empty:
        return .5
    # Decay in NFL playing weeks; the off-season does not erase the prior season.
    observed_weeks = np.sort(eligible.kickoff_utc.dt.strftime("%G-%V").unique())
    age = len(observed_weeks) - 1 - np.searchsorted(
        observed_weeks, eligible.kickoff_utc.dt.strftime("%G-%V"))
    global_weight = np.exp2(-age / 12)
    local = eligible.close.to_numpy() == close
    y = eligible[["actual_home", "actual_away"]].to_numpy()
    a = eligible[["ridge_home", "ridge_away"]].to_numpy()
    b = eligible[["hgb_home", "hgb_away"]].to_numpy()
    strategy = []
    for w in GRID:
        e = errors(y, a + w * (b - a))
        loss = (.5 * (e["combined_score_mae"] + e["total_mae"])
                if close else e["combined_score_mae"])
        prior_mean = np.average(loss, weights=global_weight)
        objective = (np.dot(global_weight[local], loss[local]) + 40 * prior_mean) / (
            global_weight[local].sum() + 40)
        # Prefer stable 50/50 weights unless out-of-sample evidence matters.
        strategy.append(objective + .4 * (w - .5) ** 2)
    return float(GRID[np.argmin(strategy)])


def game_lock(frame):
    kickoff = pd.to_datetime(frame.kickoff_utc, utc=True)
    week_start = kickoff.dt.floor("D") - pd.to_timedelta((kickoff.dt.dayofweek + 2) % 7, unit="D")
    # Weekly (Saturday UTC) weight snapshots; cap by the earliest feature cutoff in each group.
    return pd.Series(np.minimum(week_start.to_numpy(),
                     frame.feature_cutoff_utc.to_numpy()), index=frame.index)


def walk_forward(data, columns):
    data = data.copy()
    data["feature_cutoff_utc"] = pd.to_datetime(data.feature_cutoff_utc, utc=True)
    history = pd.DataFrame(columns=["kickoff_utc", "close", "actual_home", "actual_away",
                                   "ridge_home", "ridge_away", "hgb_home", "hgb_away"])
    history["kickoff_utc"] = pd.to_datetime(history.kickoff_utc, utc=True)
    for year in sorted(data.loc[data.season >= FIT_START, "season"].unique()):
        test = data.loc[data.season.eq(year)].copy()
        first_cutoff = test.feature_cutoff_utc.min()
        train = data.loc[data.season.lt(year) & (data.kickoff_utc + LAG <= first_cutoff)]
        predict = base_predictions(fit(train, columns), test, columns)
        out = test[["game_id", "season", "kickoff_utc", "home_win"]].copy()
        out["close"] = close_games(test)
        out["weight_cutoff"] = game_lock(test)
        out[["actual_home", "actual_away"]] = score_target(test)
        for name in ("ridge", "hgb"):
            out[[name+"_home", name+"_away"]] = predict[name]
        out["logistic"] = predict["logistic"]
        # It is safe to store all OOF predictions at once: tune_weight filters by
        # timestamp before accessing outcomes; the base models never saw this season.
        history = pd.concat([history, out], ignore_index=True) if len(history) else out.reset_index(drop=True)
    history["hgb_weight"] = np.nan
    for (cutoff, close), group in history.groupby(["weight_cutoff", "close"]):
        history.loc[group.index, "hgb_weight"] = tune_weight(history, cutoff, close)
    for side in ("home", "away"):
        a, b = history["ridge_"+side], history["hgb_"+side]
        history["fixed_"+side] = (a+b)/2
        history["adaptive_"+side] = a + history.hgb_weight*(b-a)
    return history


def summarize(history, digest, vintage):
    rows, summary = [], {}
    for year, block in history.loc[history.season >= 2023].groupby("season"):
        meta = run_metadata(digest, {"train": {"seasons": list(range(2018, int(year)))},
                            "validation": {"seasons": list(range(FIT_START, int(year)))},
                            "holdout": {"seasons": [int(year)]}}, run_id=f"{vintage}-{digest[:8]}-{year}")
        for segment, b in (("all", block), ("close", block.loc[block.close])):
            if b.empty:
                continue
            y = b[["actual_home", "actual_away"]].to_numpy()
            weeks = b.kickoff_utc.dt.strftime("%G-%V").to_numpy()
            report = summary[f"{year}_{segment}"] = {"games": len(b), "hgb_weight_mean": float(b.hgb_weight.mean())}
            available = [k for k in ("ridge", "hgb", "fixed", "adaptive", "saved_v1") if k+"_home" in b]
            e = {k: errors(y, b[[k+"_home", k+"_away"]].to_numpy()) for k in available}
            for k in available:
                m = {metric: float(values.mean()) for metric, values in e[k].items()}
                report[k] = m
                rows.append(dict(meta,model=k,configuration=CONFIG, split="walk_forward",
                                 segment=f"{vintage}/{year}/{segment}", games=len(b), status="evaluated", **m))
            report["paired_adaptive_minus"] = {
                k: {m: {"delta": float(np.mean(e["adaptive"][m] - e[k][m])),
                         "week_95": paired_block_interval(weeks, e["adaptive"][m], e[k][m])}
                    for m in e[k]} for k in available if k != "adaptive"
            }
            wins = b[b.home_win.isin([0, 1])]
            if not wins.empty:
                ywin = wins.home_win.to_numpy(dtype=int)
                for k in ("logistic", "saved_v1_probability"):
                    if k not in wins:
                        continue
                    metrics = win_metrics(ywin, wins[k].to_numpy())
                    report[k] = metrics
                    rows.append(dict(meta,model=k,configuration="C=.2" if k=="logistic" else "saved v1 offline replay",
                                     split="walk_forward",segment=f"{vintage}/{year}/{segment}",games=len(wins),
                                     status="evaluated",**metrics))
                if "saved_v1_probability" in wins:
                    weeks_w = wins.kickoff_utc.dt.strftime("%G-%V")
                    loss = lambda p: -np.log(np.clip(np.where(ywin,p,1-p),1e-12,1))
                    p, q = wins.logistic.to_numpy(), wins.saved_v1_probability.to_numpy()
                    report["logistic_minus_saved_v1_week_95"] = {
                        "brier": paired_block_interval(weeks_w, (p-ywin)**2, (q-ywin)**2),
                        "log_loss": paired_block_interval(weeks_w, loss(p), loss(q)),
                        "accuracy": paired_block_interval(weeks_w, ((p>=.5)==ywin).astype(float),
                                                           ((q>=.5)==ywin).astype(float)),
                    }
    return rows, summary


def matched_legacy(path, pairs, schedule):
    from backend.scripts.replay_saved_bundle import add_key
    old = pd.read_csv(path, low_memory=False).set_index("game_id", verify_integrity=True)
    cohort = pd.read_csv(pairs).set_index("legacy_game_id", verify_integrity=True)
    hist = old.loc[old.season.lt(2026)].dropna(subset=TARGETS).copy()
    evaluation = old.loc[cohort.index].copy()
    if not evaluation.season.eq(2026).all() or evaluation[TARGETS].notna().any().any():
        raise ValueError("Expected historical archive rows without same-game outcomes")
    for name, target in (("actual_home","home_points_for"),("actual_away","away_points_for"),("actual_home_win","home_win")):
        evaluation[target] = cohort[name]
    historical = add_key(pd.concat([hist,evaluation]).reset_index(names="game_id"))
    names = ["is_neutral", "kickoff_utc", "feature_cutoff_utc"]
    meta = add_key(schedule.reset_index(drop=True))[names]
    merged = historical.drop(columns=[c for c in names if c in historical]).join(meta, validate="one_to_one")
    if merged.kickoff_utc.isna().any():
        raise ValueError("Archive game lacks a strict schedule match")
    out = walk_forward(merged, SPORT_FEATURES)
    out = out.loc[out.season.eq(2026)].set_index("game_id", verify_integrity=True)
    for name,value in [("saved_v1_home","prod_home"),("saved_v1_away","prod_away"),
                       ("saved_v1_probability","prod_home_prob")]:
        out[name] = cohort[value]
    return out.reset_index(), hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    from backend.scripts.build_enhanced_dataset import FEATURES
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("data","legacy","pairs","out"):
        p.add_argument("--"+flag, required=True, type=Path)
    p.add_argument("--csv", type=Path, default=DEFAULT_LEDGER)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    blocks, digest = load_blocks(args.data, args.data.with_name(args.data.stem + "_manifest.json"))
    data = pd.concat(blocks.values())
    with threadpool_limits(limits=1):
        out = walk_forward(data, FEATURES)
        old, old_digest = matched_legacy(args.legacy, args.pairs, data)
        trained = fit(data.loc[data.season.lt(2026)], FEATURES)
    rows, results = summarize(out, digest, "enhanced")
    legacy_rows, legacy_results = summarize(old, old_digest, "legacy")
    report = {"version": VERSION, "results": results, "legacy": legacy_results}
    (args.out/"comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    out.to_csv(args.out/"oof_predictions.csv", index=False)
    old.to_csv(args.out/"legacy_pairs.csv", index=False)
    path = args.out/"challengers.joblib"
    joblib.dump({"models": trained, "columns": FEATURES, "version": VERSION,
                 "dataset_sha256":digest,"sklearn_version":sklearn.__version__}, path, compress=3)
    append_results(args.csv, rows+legacy_rows)


if __name__ == "__main__":
    main()
