"""Build a portable, pre-season calibration from the network-free nflverse games CSV."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from backend.scripts.build_enhanced_dataset import atomic_write
from backend.services.matchup_scores import FEATURES, KEY, PARAMS, THROUGH, VERSION, replay, schedule_frame


def fit_head(data, name):
    fields = FEATURES[name]
    # Discount older seasons and regularize correlated short/long team strengths.
    weight = np.exp2((data.season - data.season.max()).to_numpy()/6)
    scale = StandardScaler().fit(data[fields], sample_weight=weight)
    model = Ridge(alpha=100).fit(scale.transform(data[fields]), data[name], sample_weight=weight)
    w = model.coef_ / scale.scale_
    return {"intercept": float(model.intercept_ - scale.mean_ @ w), "weights": dict(zip(fields, w.tolist()))}


def fit(data, through=THROUGH):
    train = data.loc[data.season.between(2010, through)].dropna(subset=["total", "margin"])
    if len(train) < 2000 or not train.groupby("season").size().reindex(range(2010, through+1), fill_value=0).ge(250).all():
        raise ValueError("Insufficient season coverage")
    # Whole seasons, always forecasting the next year from earlier games.
    folds = []
    for year in range(2018, through + 1):
        before = train[train.season < year]
        held = train[train.season == year].copy()
        for name, fields in FEATURES.items():
            head = fit_head(before, name)
            held[name+"_oof"] = head["intercept"] + held[fields].to_numpy() @ list(head["weights"].values())
        folds.append(held)
    oof = pd.concat(folds)
    bundle = dict(version=VERSION, through=through, fit_games=len(train), calibration_games=len(oof))
    for name in FEATURES:
        # Learn how much of the residual is explained by pregame context on unseen seasons.
        subset = oof.dropna(subset=[name+"_line"])
        if len(subset) < len(oof) * .75:
            raise ValueError("Insufficient reference coverage")
        error = subset[name] - subset[name+"_oof"]
        gap = subset[name+"_line"] - subset[name+"_oof"]
        share = float(np.clip((gap @ error) / ((gap @ gap) + 1000), 0., .70))
        bundle[name] = dict(**fit_head(train, name), line_share=share)
    # A zero intercept makes probability exactly 50% at a projected tie.
    decisive = oof[oof.margin != 0]
    x = decisive.margin_oof
    calibrated = x + bundle["margin"]["line_share"] * (decisive.margin_line - x).fillna(0)
    slope = LogisticRegression(fit_intercept=False).fit(calibrated.to_numpy()[:, None], decisive.margin > 0)
    bundle["logit_slope"] = float(slope.coef_[0, 0])
    return bundle


def training_rows(games, through=THROUGH):
    past = games[games.season <= through]
    cutoff = pd.Timestamp(f"{through + 1}-04-01", tz="UTC")
    x = replay(past, cutoff)
    targets = past[KEY].assign(total=past.home_score + past.away_score, margin=past.home_score - past.away_score)
    return x.merge(targets, on=KEY, validate="one_to_one")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("--out", type=Path, default=PARAMS)
    args = parser.parse_args()
    data = training_rows(schedule_frame(pd.read_csv(args.schedule, low_memory=False)))
    bundle = fit(data)
    bundle["training_sha256"] = hashlib.sha256(data.to_csv(index=False, float_format="%.10g").encode()).hexdigest()
    atomic_write(args.out, (json.dumps(bundle, indent=2, allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    main()
