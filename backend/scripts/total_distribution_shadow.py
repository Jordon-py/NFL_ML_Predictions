"""Research-only straight-up NFL total forecast and calibrated scoring range."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from backend.scripts.build_enhanced_dataset import FEATURES
from backend.scripts.optimize_enhanced_scores import hgb, linear
from backend.scripts.train_weekly_shadow import eligible, pregame_slate, read_snapshot

F=list(FEATURES)
S=["home_points_for","away_points_for"]
ALPHA=.20
HISTORY=(2023,2024,2025)
VERSION="total-distribution-shadow-v1"
LAG=pd.Timedelta(hours=24)


def gap(frame):
    return (frame.elo_diff_pre+55*(1-frame.is_neutral)).abs().to_numpy()


def context(frame):
    x=frame[F].copy()
    g=gap(frame)/100
    h=x.home_prior_pf_avg_5+x.away_prior_pa_avg_5
    a=x.away_prior_pf_avg_5+x.home_prior_pa_avg_5
    o_h=x.home_prior_off_epa_per_recorded_play_5
    o_a=x.away_prior_off_epa_per_recorded_play_5
    d_h=x.home_prior_def_epa_per_recorded_play_5
    d_a=x.away_prior_def_epa_per_recorded_play_5
    return x.assign(scoring_mismatch=abs(h-a),elo_gap=g,
                    scoring_script_interaction=g*((h+a)/2-44),
                    epa_mismatch=abs(o_h+d_a-o_a-d_h),
                    epa_interaction=o_h*d_a+o_a*d_h,
                    rest_magnitude=x.rest_diff.abs())


def fit_points(train):
    y=train[S].sum(axis=1).to_numpy()
    base=train[F]
    rich=context(train)
    weight=np.exp2((train.season.to_numpy()-train.season.max())/3.)
    return dict(
        std_ridge=linear(Ridge(alpha=50)).fit(base,y),
        std_hgb=hgb().fit(base,y),
        recent_ridge=linear(Ridge(alpha=120)).fit(rich,y,ridge__sample_weight=weight),
        recent_hgb=hgb().fit(rich,y,sample_weight=weight),
    )


def predict_points(models,test):
    base=test[F];rich=context(test)
    orig=.6*models["std_ridge"].predict(base)+.4*models["std_hgb"].predict(base)
    ridge=models["recent_ridge"].predict(rich)
    tree=models["recent_hgb"].predict(rich)
    # Candidate shapes are fixed before evaluation; no forced min/max expansion.
    return {"reference":orig,"matchup_ridge":ridge,"matchup_blend":.75*ridge+.25*tree,
            "matchup_shrink":.5*orig+.5*ridge}


def past_predictions(frame):
    parts=[]
    for yr in HISTORY:
        test=frame.loc[frame.season.eq(yr)&frame[S].notna().all(axis=1)]
        if len(test)<200:raise ValueError("Cannot calibrate without all three historical seasons")
        train=eligible(frame.loc[frame.season.lt(yr)],test.feature_cutoff_utc.min())
        if len(train)<500:raise ValueError("Too little pre-validation training data")
        p=predict_points(fit_points(train),test)
        parts.append(pd.DataFrame(dict(season=yr,close=gap(test)<75,y=test[S].sum(axis=1).to_numpy(),**p)))
    return pd.concat(parts,ignore_index=True)


def choose_point(oof):
    def criterion(name):
        e=abs(oof[name]-oof.y)
        return float(.6*e.mean()+.4*e[oof.close].mean())
    scores={k:criterion(k) for k in oof.columns if k not in ("season","close","y")}
    return min(scores,key=scores.get),scores


def empirical_tail(values,p,upper):
    a=np.sort(np.asarray(values,dtype=float))
    if len(a)<30 or not np.isfinite(a).all():
        raise ValueError("Too few historical residuals or non-finite residuals")
    rank=math.ceil((len(a)+1)*p) if upper else math.floor((len(a)+1)*p)
    return float(a[max(0,min(len(a)-1,rank-1))])


def residual_bands(oof,head,alpha=ALPHA):
    residual=(oof.y-oof[head]).to_numpy()
    def band(v):return np.array([empirical_tail(v,alpha/2,False),empirical_tail(v,1-alpha/2,True)])
    pooled=band(residual)
    results={}
    for name,mask in (("close",oof.close.to_numpy()),("other",~oof.close.to_numpy())):
        n=mask.sum()
        w=n/(n+120)
        results[name]=((1-w)*pooled+w*band(residual[mask])).tolist() if n>=80 else pooled.tolist()
    return results


def interval(points,close,bands):
    pair=np.array([bands["close"] if z else bands["other"] for z in close])
    points=np.asarray(points,dtype=float)
    if not np.isfinite(points).all() or not np.isfinite(pair).all() or np.any(pair[:,0]>pair[:,1]):
        raise ValueError("Invalid total forecast or band")
    # Do not clip to the previous week's score envelope.
    lo=np.maximum(0,np.floor(points+pair[:,0])).astype(int)
    hi=np.maximum(lo,np.ceil(points+pair[:,1])).astype(int)
    return lo,hi


def metrics(y,p,close):
    loss=abs(p-y)
    return dict(games=len(y),close_games=int(close.sum()),total_mae=float(loss.mean()),
        close_total_mae=float(loss[close].mean()) if close.any() else None,
        bias=float((p-y).mean()),forecast_min=float(min(p)),forecast_max=float(max(p)))


def band_metrics(y,lo,hi,close):
    good=(lo<=y)&(y<=hi)
    loss=(hi-lo)+2/ALPHA*(np.maximum(0,lo-y)+np.maximum(0,y-hi))
    return dict(coverage=float(good.mean()),coverage_n=int(good.sum()),close_coverage=float(good[close].mean()),
                mean_width=float(np.mean(hi-lo)),interval_score=float(np.mean(loss)),
                missed_low=int((y<lo).sum()),missed_high=int((y>hi).sum()))


def paired(weeks,change):
    b=pd.DataFrame(dict(week=np.asarray(weeks),d=np.asarray(change))).groupby("week").d.agg(["sum","count"]).to_numpy()
    rng=np.random.default_rng(2026)
    res=b[rng.integers(len(b),size=(12000,len(b)))].sum(1)
    return np.quantile(res[:,0]/res[:,1],[.025,.975]).tolist()


def retrospective(data,existing):
    frame,m,now=read_snapshot(data)
    known=eligible(frame,now)
    train=known.loc[known.season.lt(2026)|(known.season.eq(2026)&known.week.le(2))]
    test=known.loc[known.season.eq(2026)&known.week.between(3,14)].copy()
    cutoff=test.feature_cutoff_utc.min()
    if not len(train) or not len(test) or train.kickoff_utc.max()+LAG>=cutoff:
        raise ValueError("Bad train/test chronology")
    hist=past_predictions(train)
    head,validation=choose_point(hist)
    # Even when reference wins historical selection, test all research variants; never tune on this test.
    points=predict_points(fit_points(train),test)
    y=test[S].sum(axis=1).to_numpy(); close=gap(test)<75
    out=test[["game_id","season","week","home_team","away_team","kickoff_utc"]+S].copy()
    out["actual_total"]=y;out["close"]=close
    result={n:metrics(y,p,close) for n,p in points.items()}
    imported=pd.read_csv(existing)
    imported.kickoff_utc=pd.to_datetime(imported.kickoff_utc,utc=True,format="ISO8601")
    keys=["game_id","season","week","home_team","away_team","kickoff_utc"]
    k=test[keys+S].merge(imported[keys+S+["baseline_pred_home","baseline_pred_away"]],
                     on=keys,how="left",validate="one_to_one",suffixes=("","_baseline"))
    if not all(k[c].eq(k[c+"_baseline"]).all() for c in S):raise ValueError("Unmatched production-family comparator")
    mlp=k.baseline_pred_home.to_numpy()+k.baseline_pred_away.to_numpy()
    out["production_family_refit"]=mlp
    result["production_family_refit"]=metrics(y,mlp,close)
    for n,p in points.items():out[n]=p
    research_bands=residual_bands(hist,head)
    lo,hi=interval(points[head],close,research_bands)
    base_bands=residual_bands(hist,"reference")
    base_lo,base_hi=interval(points["reference"],close,base_bands)
    out["range_lower"]=lo;out["range_upper"]=hi
    out["reference_range_lower"]=base_lo;out["reference_range_upper"]=base_hi
    measure={k:{"total_mae_delta":float(np.mean(abs(z-y)-abs(points["reference"]-y))),
               "overall_ci95":paired(test.week,abs(z-y)-abs(points["reference"]-y)),
               "close_ci95":paired(test.week.to_numpy()[close],(abs(z-y)-abs(points["reference"]-y))[close])}
             for k,z in points.items() if k!="reference"}
    summary=dict(version=VERSION,dataset_sha256=m["dataset_sha256"],train_games=len(train),holdout_games=len(test),
                 calibration_games=len(hist),selected_head=head,validation_objective=validation,
                 point_results=result,paired_against_reference=measure,band_config=research_bands,
                 range_compare={"challenger_asymmetric_80":band_metrics(y,lo,hi,close),
                     "reference_asymmetric_80":band_metrics(y,base_lo,base_hi,close),
                     "fixed_26_65":band_metrics(y,np.full(len(y),26),np.full(len(y),65),close)},
                 observed_total_range=[float(min(y)),float(max(y))],serving_changed=False)
    return summary,out


def capture(data):
    frame,m,now=read_snapshot(data)
    completed=eligible(frame,now)
    slate=pregame_slate(frame,now)
    if slate.empty:
        return dict(version=VERSION,rows=[],reason="No fixture in next seven days",serving_changed=False)
    # Research schema: ranges only; independent of served scores / winner.
    if slate[F].isna().any(axis=None):raise ValueError("Missing features; shadow totals require all inputs")
    hist=past_predictions(completed)
    head,val=choose_point(hist)
    curves=predict_points(fit_points(completed),slate)
    pred=curves["reference"]
    lo,hi=interval(pred,gap(slate)<75,residual_bands(hist,"reference"))
    rows=slate[["game_id","season","week","home_team","away_team","kickoff_utc","feature_cutoff_utc"]].copy()
    for k in ("kickoff_utc","feature_cutoff_utc"):rows[k]=rows[k].map(pd.Timestamp.isoformat)
    rows=rows.assign(projected_total=pred,lower_80=lo,upper_80=hi,
                     research_challenger_total=curves[head])
    return dict(version=VERSION,dataset_sha256=m["dataset_sha256"],as_of_utc=now.isoformat(),
                model="reference",research_challenger=head,nominal_coverage=.8,selection=val,serving_changed=False,rows=rows.to_dict("records"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--compare",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    with threadpool_limits(limits=1):
        if a.compare:
            r,p=retrospective(a.dataset,a.compare)
        else:
            r=capture(a.dataset)
    with a.output.open("x") as stream:json.dump(r,stream,indent=2,allow_nan=False)
    if a.compare:p.to_csv(a.output.with_name(a.output.stem+"_games.csv"),index=False)
    print(json.dumps({k:v for k,v in r.items() if k!="rows"},indent=2))

if __name__=="__main__":main()
