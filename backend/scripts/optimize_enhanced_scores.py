"""Chronological controlled experiments for enhanced NFL team scores."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, QuantileRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.scripts.baseline_enhanced_models import load_blocks, score_metrics, score_target, x
from backend.utils.experiment_ledger import DEFAULT_LEDGER, append_results, run_metadata

CANDIDATES = {
    "hgb_reference": "Independent team HGB, absolute-error, depth 2 / 250 iterations",
    "ridge_reference": "Independent team ridge, alpha 50",
    "shared_hgb": "One side-aware HGB model, team-relative features, absolute-error",
    "shared_huber": "One side-aware Huber model, 3-season half-life",
    "shared_median": "One side-aware median regression, L1=0.015, 3-season half-life",
    "total_margin_huber": "Separate robust total/margin targets, 3-season half-life",
    "hgb_ridge_blend": "Fixed 50/50 independent HGB and ridge",
    "shared_hybrid": "Fixed 50/50 side-aware Huber and HGB",
}
VALIDATION = (2023, 2024, 2025)


def team_view(block, side):
    home = side == "home"
    own, opp = ("home", "away") if home else ("away", "home")
    direction = 1 if home else -1
    view = {
        "venue": direction * (1 - block.is_neutral),
        "elo_edge": direction * block.elo_diff_pre,
        "rest_edge": direction * block.rest_diff,
        "turnover_edge": direction * block.prior_turnover_margin_diff_5,
    }
    for side_label, key in (("own", own), ("opp", opp)):
        for label, tail in (("pf", "pf_avg_5"), ("pa", "pa_avg_5"),
                            ("off_epa", "off_epa_per_recorded_play_5"),
                            ("def_epa", "def_epa_per_recorded_play_5")):
            view[f"{side_label}_{label}"] = block[f"{key}_prior_{tail}"]
    view["team_scoring_context"] = (view["own_pf"] + view["opp_pa"])/2
    view["opponent_scoring_context"] = (view["opp_pf"] + view["own_pa"])/2
    view["epa_matchup"] = view["own_off_epa"] - view["opp_def_epa"]
    view["opponent_epa_matchup"] = view["opp_off_epa"] - view["own_def_epa"]
    return pd.DataFrame(view, index=block.index).replace([np.inf,-np.inf],np.nan)


def hgb(depth=2):
    return HistGradientBoostingRegressor(loss="absolute_error", max_depth=depth,
        max_iter=250, learning_rate=.035, l2_regularization=10, min_samples_leaf=30,
        early_stopping=False, random_state=42)


def linear(estimator):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)


def predict_all(train, evaluate):
    y = score_target(train)
    X, Z = x(train), x(evaluate)
    pred = {}
    for name, factory in (("hgb_reference", hgb), ("ridge_reference", lambda: linear(Ridge(alpha=50)))):
        pred[name] = np.column_stack([factory().fit(X,y[:,i]).predict(Z) for i in range(2)])
    weights = np.exp2((train.season.to_numpy() - train.season.max())/3)
    Xs = pd.concat([team_view(train, "home"), team_view(train, "away")], ignore_index=True)
    Ys = np.r_[y[:,0],y[:,1]]
    Zs = [team_view(evaluate,s) for s in ("home","away")]
    for name, estimator, params in (
        ("shared_hgb", hgb(), {}),
        ("shared_huber", linear(HuberRegressor(epsilon=1.35, alpha=5., max_iter=400)),
         {"huberregressor__sample_weight": np.tile(weights,2)}),
        ("shared_median", linear(QuantileRegressor(quantile=.5, alpha=.015, solver="highs")),
         {"quantileregressor__sample_weight": np.tile(weights,2)})):
        estimator.fit(Xs,Ys,**params)
        pred[name] = np.column_stack([estimator.predict(z) for z in Zs])
    ytm = np.column_stack((y.sum(axis=1), y[:,0]-y[:,1]))
    total,margin = (linear(HuberRegressor(epsilon=1.35,alpha=5.,max_iter=400))
                    .fit(X,ytm[:,i],huberregressor__sample_weight=weights).predict(Z)
                    for i in range(2))
    pred["total_margin_huber"] = np.column_stack(((total+margin)/2,(total-margin)/2))
    pred["hgb_ridge_blend"] = (pred["hgb_reference"]+pred["ridge_reference"])/2
    pred["shared_hybrid"] = (pred["shared_hgb"]+pred["shared_huber"])/2
    return {key:np.clip(vals,0,60) for key,vals in pred.items()}


def paired_block_interval(week, candidate, reference, samples=3000):
    """Resample entire kickoff weeks, weighting each sampled game equally."""
    blocks, inv = np.unique(week, return_inverse=True)
    sums = np.bincount(inv,weights=candidate-reference)
    counts = np.bincount(inv)
    take = np.random.default_rng(42).integers(len(blocks),size=(samples,len(blocks)))
    draws = sums[take].sum(axis=1)/counts[take].sum(axis=1)
    return np.quantile(draws,[.025,.975]).tolist()


def error_slices(block, forecasts, chosen):
    actual = score_target(block)
    # Fit-free fixed slices based on pregame Elo, not the realized margin.
    neutral = block.is_neutral.to_numpy().astype(bool)
    edge = block.elo_diff_pre.to_numpy()+55*(~neutral)
    masks = {"close_elo_0_to_75": abs(edge)<75,
             "mid_elo_75_to_150": (abs(edge)>=75)&(abs(edge)<150),
             "clear_elo_150_plus": abs(edge)>=150}
    result = {}
    for name,mask in masks.items():
        if mask.any():
            result[name] = {"games":int(mask.sum()), **{
                model:score_metrics(actual[mask], forecasts[model][mask])
                for model in dict.fromkeys(("hgb_reference","ridge_reference",chosen))}}
    for model in dict.fromkeys(("hgb_reference","ridge_reference",chosen)):
        residual = forecasts[model]-actual
        result[f"bias_{model}"] = {
            "home_pred_minus_actual":float(residual[:,0].mean()),
            "away_pred_minus_actual":float(residual[:,1].mean()),
            "total_pred_minus_actual":float(residual.sum(axis=1).mean())}
    return result


def evaluate(blocks, digest):
    pre = pd.concat([blocks["train"],blocks["validation"]],ignore_index=True)
    test = blocks["holdout"]
    stage = {"train":{"seasons":list(range(2018,2023))},
             "validation":{"seasons":list(VALIDATION)},"holdout":{"seasons":[2026]}}
    meta = run_metadata(digest, stage)
    rows = []
    val_predictions = {k:[] for k in CANDIDATES}
    val_actual = []
    for year in VALIDATION:
        fit, val = pre[pre.season<year],pre[pre.season==year]
        results = predict_all(fit,val)
        y = score_target(val)
        val_actual.append(y)
        for name,p in results.items():
            val_predictions[name].append(p)
            rows.append(dict(meta,train_seasons="|".join(map(str,sorted(fit.season.unique()))),
                             model=f"peak_score_{name}",configuration=CANDIDATES[name],
                             split="validation",segment=str(year),games=len(y),
                             status="evaluated", **score_metrics(y,p)))
    val_y = np.concatenate(val_actual)
    ranking = {k:score_metrics(val_y,np.concatenate(ps)) for k,ps in val_predictions.items()}
    chosen = min(ranking,key=lambda k:ranking[k]["combined_score_mae"])
    # Refit all predeclared variants after selection; use 2026 only for retrospective evaluation.
    pred = predict_all(pre,test)
    actual = score_target(test)
    holdout = {}
    for name,values in pred.items():
        holdout[name] = score_metrics(actual,values)
        rows.append(dict(meta,train_seasons="|".join(map(str,sorted(pre.season.unique()))),
                         model=f"peak_score_{name}",configuration=CANDIDATES[name],
                         split="holdout",segment="all",games=len(actual),status="evaluated",
                         notes="Chosen on 2023–25 rolling MAE." if name==chosen else "Retrospective diagnostic only.",
                         **holdout[name]))
    week = test.kickoff_utc.dt.strftime("%G-%V").to_numpy()
    errors = lambda k:np.abs(pred[k]-actual).mean(axis=1)
    # Also compare with the exact prior HGB on its original fit period so refitting does not get sole credit.
    X = x(blocks["train"]); y = score_target(blocks["train"])
    original = np.clip(np.column_stack([hgb().fit(X,y[:,i]).predict(x(test)) for i in (0,1)]),0,60)
    original_metrics = score_metrics(actual,original)
    rows.append(dict(meta,train_seasons="|".join(map(str,sorted(blocks["train"].season.unique()))),
        model="peak_score_original_hgb_fit_period",configuration=CANDIDATES["hgb_reference"],
        split="holdout",segment="all",games=len(actual),status="evaluated",**original_metrics))
    return {"chosen":chosen,"validation_ranking":ranking,"holdout":holdout,
            "original_reference_holdout":original_metrics,
            "selected_minus_refit_hgb_week_bootstrap_95":paired_block_interval(
                week,errors(chosen),errors("hgb_reference")),
            "selected_minus_original_hgb_week_bootstrap_95":paired_block_interval(
                week,errors(chosen),np.abs(original-actual).mean(axis=1)),
            "slices":error_slices(test,pred,chosen),"rows":rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--csv",type=Path,default=DEFAULT_LEDGER)
    args=parser.parse_args()
    blocks,digest=load_blocks(args.data,args.manifest or args.data.with_name(args.data.stem+"_manifest.json"))
    append_results(args.csv)
    result=evaluate(blocks,digest)
    append_results(args.csv,result["rows"])
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
