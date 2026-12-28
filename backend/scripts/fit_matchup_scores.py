"""Train the two matchup models on completed seasons and export a portable serving bundle."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from backend.scripts.build_enhanced_dataset import atomic_write
from backend.services.matchup_scores import (
    BASE_SHARE, FEATURES, KEY, PARAMS, THROUGH, UPDATE_RATE, VERSION, V1_FEATURES,
    replay, schedule_frame, validate_bundle,
)


def fit_pair(data, name, fields, anchored):
    """Fit both ordinary and prior-centered Ridge using the same training fold."""
    weight = np.exp2((data.season - data.season.max()).to_numpy() / 6)
    x = data[fields].to_numpy()
    scale = StandardScaler().fit(x, sample_weight=weight)
    prior = np.zeros(len(fields))
    if anchored:
        # Each prior is in points. The intercept learns league scoring or home advantage.
        key = "prior_total_sum" if name == "total" else "prior_margin_edge"
        prior[fields.index(key)] = 1.
    y = data[name].to_numpy()
    targets = np.column_stack([y, y - x @ prior])
    reg = Ridge(alpha=1500 if anchored else 100).fit(scale.transform(x), targets, sample_weight=weight)
    coef = reg.coef_ / scale.scale_
    intercept = reg.intercept_ - coef @ scale.mean_
    coef[1] += prior
    return np.column_stack([intercept, coef])


def anchor_share(gap, residual):
    """Learn the prior strength from forward errors, bounded to avoid extrapolation."""
    energy = gap @ gap
    if energy < 1e-9:
        return 0.
    return float(np.clip((gap @ residual) / energy, 0., 1.))


def fit_head(train, name, fields, anchored, *, separate_blend=False):
    # Nested forward splits. Every held-out prediction uses only *earlier* seasons
    # to fit both the regressions and the mix between their training targets.
    parts = []
    share = 0.
    for year in range(2018, int(train.season.max()) + 1):
        held = train[train.season == year]
        pair = fit_pair(train[train.season < year], name, fields, anchored)
        outcome, anchored_fit = (held[fields].to_numpy() @ pair[:, 1:].T + pair[:, 0]).T
        gap = anchored_fit - outcome
        parts.append(pd.DataFrame({
            "estimate": outcome + share * gap, "gap": gap,
            "error": held[name].to_numpy() - outcome,
        }, index=held.index))
        if anchored:
            prior = pd.concat(parts)
            share = anchor_share(prior.gap.to_numpy(), prior.error.to_numpy())

    oof = pd.concat(parts).estimate
    # Newer scorers learn the blend separately on dated pregame snapshots.
    line_share = None
    if not separate_blend:
        line = train.loc[oof.index, name + "_line"].dropna()
        if len(line) < len(oof) * .75:
            raise ValueError("Insufficient reference coverage")
        error = train.loc[line.index, name] - oof.loc[line.index]
        gap = line - oof.loc[line.index]
        line_share = float(np.clip((gap @ error) / (gap @ gap + 1000.), 0., .70))
    # Fuse the two fits before serialization so inference remains a single dot product.
    outcome, anchored_fit = fit_pair(train, name, fields, anchored)
    w = outcome + share * (anchored_fit - outcome)
    head = dict(intercept=float(w[0]), weights=dict(zip(fields, w[1:].tolist())),
                line_share=line_share, anchor_share=share)
    return head, oof


def fit(data, through=THROUGH, *, anchored=True, use_priors=True):
    """Ablation flags are for evaluation. Only a full fit may enter production."""
    train = data.loc[data.season.between(2010, through)].dropna(subset=["total", "margin"])
    train = train.reset_index(drop=True)
    counts = train.groupby("season").size().reindex(range(2010, through + 1), fill_value=0)
    if not 2018 <= through <= THROUGH or not counts.ge(250).all() or train.duplicated(KEY).any():
        raise ValueError("Insufficient or duplicate season coverage")
    if anchored and not use_priors:
        raise ValueError("Anchored training requires prior features")
    features = FEATURES if use_priors else V1_FEATURES
    required = [*features, *(field for names in features.values() for field in names)]
    if not train.complete_history.all() or not np.isfinite(train[required].to_numpy()).all():
        raise ValueError("Incomplete matchup history or non-finite training inputs")
    if use_priors and not train.prior_available.all():
        raise ValueError("Insufficient history to initialize team priors")
    bundle = dict(version=VERSION if anchored and use_priors else "comparison", update_rate=UPDATE_RATE,
                  through=through, fit_games=len(train))
    oof = {}
    for name, fields in features.items():
        bundle[name], oof[name] = fit_head(train, name, fields, anchored)
    bundle["calibration_games"] = len(oof["margin"])
    # Keep a projected tie at exactly 50%. Never treat a tied final as a loss.
    held = train.loc[oof["margin"].index]
    decisive = held.loc[held.margin != 0]
    x = oof["margin"].loc[decisive.index]
    # Calibrate the learned component without feeding the old pipeline in-sample scores.
    share = bundle["margin"]["line_share"] * (1 - BASE_SHARE if anchored else 1.)
    calibrated = x + share * (decisive.margin_line - x).fillna(0)
    slope = LogisticRegression(fit_intercept=False).fit(calibrated.to_numpy()[:, None], decisive.margin > 0)
    bundle["logit_slope"] = float(slope.coef_[0, 0])
    return bundle


def training_rows(games, through=THROUGH):
    past = games[games.season <= through]
    cutoff = pd.Timestamp(f"{through + 1}-04-01", tz="UTC")
    if past.kickoff_utc.ge(cutoff).any():
        raise ValueError("Game beyond training cutoff")
    x = replay(past, cutoff)
    targets = past[KEY].assign(total=past.home_score + past.away_score, margin=past.home_score - past.away_score)
    return x.merge(targets, on=KEY, validate="one_to_one")


def training_table(data):
    # Use a round-trippable representation and stable line endings across OSes.
    return data.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()


def train_bundle(data):
    if not data.season.between(2010, THROUGH).all() or data[["total", "margin"]].isna().any().any():
        raise ValueError("Expected a completed, in-window training table")
    bundle = fit(data)
    bundle["training_sha256"] = hashlib.sha256(training_table(data)).hexdigest()
    return validate_bundle(bundle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", type=Path, help="nflverse games.csv or a frozen training table")
    parser.add_argument("--from-table", action="store_true", help="Fit from the exported table instead of replaying a schedule")
    parser.add_argument("--out", type=Path, default=PARAMS)
    parser.add_argument("--dataset-out", type=Path, help="Optional audit copy of the training table")
    args = parser.parse_args()
    if args.from_table:
        data = pd.read_csv(args.schedule, float_precision="round_trip", parse_dates=["kickoff_utc", "cutoff"])
    else:
        data = training_rows(schedule_frame(pd.read_csv(args.schedule, low_memory=False)))
    bundle = train_bundle(data)
    if args.dataset_out:
        content = training_table(data)
        if args.dataset_out.suffix == ".gz":
            content = gzip.compress(content, mtime=0)
        atomic_write(args.dataset_out, content)
    atomic_write(args.out, (json.dumps(bundle, indent=2, allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    main()
