"""One shadow-only upgrade: scale total-score uncertainty using recent team volatility."""
from __future__ import annotations

import argparse
from bisect import bisect_left
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from backend.scripts.total_distribution_shadow import (
    ALPHA, S, band_metrics, empirical_tail, fit_points, gap, paired, past_predictions,
    predict_points, residual_bands, interval,
)
from backend.scripts.train_weekly_shadow import eligible, pregame_slate, read_snapshot

VERSION="volatility-total-range-shadow-v1"
LAG=pd.Timedelta(hours=24)
PRIOR_SD=13.0


def pregame_volatility(frame, fixtures):
    """Lookup prior results strictly before each individual feature cutoff."""
    times=defaultdict(list)
    values=defaultdict(list)
    past=frame.loc[frame[S].notna().all(axis=1)].sort_values(["kickoff_utc","game_id"])
    for g in past.itertuples(index=False):
        ts=g.kickoff_utc+LAG
        tot=g.home_points_for+g.away_points_for
        for team in (g.home_team,g.away_team):
            times[team].append(ts);values[team].append(tot)
    result=[]
    for g in fixtures.itertuples(index=False):
        sd=[]
        for team in (g.home_team,g.away_team):
            i=bisect_left(times[team],g.feature_cutoff_utc)
            sample=values[team][max(0,i-5):i]
            # Shrink small samples toward a fixed prior variance.
            v=np.var(sample,ddof=1) if len(sample)>1 else PRIOR_SD**2
            w=(len(sample)-1)/(len(sample)+2) if len(sample)>1 else 0
            sd.append((w*v+(1-w)*PRIOR_SD**2)**.5)
        result.append(np.mean(sd))
    return np.asarray(result)


def tiers(calibration_volatility,volatility):
    cv=np.asarray(calibration_volatility,dtype=float)
    v=np.asarray(volatility,dtype=float)
    if len(cv)<240 or not np.isfinite(cv).all() or not np.isfinite(v).all():
        raise ValueError("Need sufficient finite historical volatility scores")
    cuts=np.quantile(cv,[1/3,2/3])
    return np.searchsorted(cuts,v,side="right"),cuts


def offsets(history,volatility):
    tier,cuts=tiers(history.volatility,volatility)
    train_tier=np.searchsorted(cuts,history.volatility,side="right")
    r=history.y.to_numpy()-history.reference.to_numpy()
    def tail(a):
        return np.array([empirical_tail(a,ALPHA/2,False),empirical_tail(a,1-ALPHA/2,True)])
    overall=tail(r)
    adj=[]
    counts=[]
    for n in range(3):
        sample=r[train_tier==n]
        w=len(sample)/(len(sample)+220) if len(sample)>=80 else 0.
        adj.append(w*(tail(sample)-overall) if w>0 else np.zeros(2))
        counts.append(len(sample))
    return np.array(adj)[tier],cuts,counts,tier


def adjusted_bounds(history,total,close,v):
    changes,cuts,counts,tier=offsets(history,v)
    base=residual_bands(history,"reference")
    pair=np.array([base["close"] if b else base["other"] for b in close],dtype=float)+changes
    if not np.isfinite(total).all() or not np.isfinite(pair).all():
        raise ValueError("Nonfinite interval inputs")
    # Preserve the old center exactly; the new band may change only its endpoints.
    lo=np.maximum(0,np.floor(total+np.minimum(pair[:,0],0))).astype(int)
    hi=np.maximum(lo,np.ceil(total+np.maximum(pair[:,1],0))).astype(int)
    return lo,hi,dict(cutoffs=cuts.tolist(),calibration_tier_counts=counts),tier


def history_with_volatility(train):
    oof=past_predictions(train)
    historical=train.loc[train.season.isin(oof.season.unique())&train[S].notna().all(axis=1)]
    # The original function concatenates seasons chronologically and preserves order within a season.
    historical=pd.concat([historical.loc[historical.season.eq(yr)] for yr in sorted(historical.season.unique())])
    if not np.array_equal(oof.y.to_numpy(),historical[S].sum(axis=1).to_numpy()):
        raise ValueError("Historical forecasts and volatility features no longer align")
    return oof.assign(volatility=pregame_volatility(train,historical))


def interval_loss(actual,lo,hi):
    return (hi-lo)+2/ALPHA*(np.maximum(0,lo-actual)+np.maximum(0,actual-hi))


def render_metrics(test,p,v,hist):
    close=gap(test)<75
    y=test[S].sum(axis=1).to_numpy()
    lo0,hi0=interval(p,close,residual_bands(hist,"reference"))
    lo,hi,params,tier=adjusted_bounds(hist,p,close,v)
    loss=interval_loss(y,lo,hi)-interval_loss(y,lo0,hi0)
    result={"n":len(y),"point_mae":float(abs(p-y).mean()),"close_point_mae":float(abs(p[close]-y[close]).mean()),
            "baseline":band_metrics(y,lo0,hi0,close),"conditional":band_metrics(y,lo,hi,close),
            "interval_delta":float(loss.mean()),"paired_week_ci95":paired(test.week,loss),
            "calibration":params,"slices":[]}
    for j,name in enumerate(("steadier","middle","more_variable")):
        mask=tier==j
        good0=(lo0[mask]<=y[mask])&(y[mask]<=hi0[mask])
        good=(lo[mask]<=y[mask])&(y[mask]<=hi[mask])
        result["slices"].append(dict(label=name,games=int(mask.sum()),original_covered=int(good0.sum()),
                            conditional_covered=int(good.sum()),original_mean_width=float(np.mean(hi0[mask]-lo0[mask])),
                            conditional_mean_width=float(np.mean(hi[mask]-lo[mask]))))
    z=test[["game_id","season","week","away_team","home_team","kickoff_utc"]].copy()
    return result,z.assign(projected_total=p,actual_total=y,close=close,volatility=v,tier=tier,
                           lower_current=lo0,upper_current=hi0,lower_proposed=lo,upper_proposed=hi)


def evaluate(dataset,previous):
    frame,m,now=read_snapshot(dataset)
    known=eligible(frame,now)
    train=known.loc[known.season.lt(2026)|(known.season.eq(2026)&known.week.le(2))]
    test=known.loc[known.season.eq(2026)&known.week.between(3,14)]
    if train.kickoff_utc.max()+LAG>=test.feature_cutoff_utc.min():raise ValueError("Training crosses test cutoff")
    hist=history_with_volatility(train)
    p=predict_points(fit_points(train),test)["reference"]
    v=pregame_volatility(frame,test)
    r,z=render_metrics(test,p,v,hist)
    prev=pd.read_csv(previous).set_index("game_id",verify_integrity=True).loc[z.game_id]
    np.testing.assert_allclose(p,prev.reference,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(z.lower_current,prev.reference_range_lower)
    np.testing.assert_array_equal(z.upper_current,prev.reference_range_upper)
    # Secondary confirmation: previous full season using 2023/24 calibration, without 2026 outcomes.
    t25=known.loc[known.season.eq(2025)]
    tr25=eligible(known.loc[known.season.lt(2025)],t25.feature_cutoff_utc.min())
    mid,z25=render_metrics(t25,predict_points(fit_points(tr25),t25)["reference"],
                           pregame_volatility(frame,t25),hist.loc[hist.season.lt(2025)])
    return dict(version=VERSION,dataset_sha256=m["dataset_sha256"],holdout_2026=r,secondary_2025=mid,
                point_forecast_unchanged=True,serving_changed=False),z,z25


def weekly(dataset):
    frame,m,now=read_snapshot(dataset)
    done=eligible(frame,now)
    test=pregame_slate(frame,now)
    if test.empty:return dict(version=VERSION,rows=[],serving_changed=False)
    hist=history_with_volatility(done)
    center=predict_points(fit_points(done),test)["reference"]
    v=pregame_volatility(frame,test); close=gap(test)<75
    lo0,hi0=interval(center,close,residual_bands(hist,"reference"))
    lo,hi,config,tier=adjusted_bounds(hist,center,close,v)
    out=[]
    for g,p,a,b,c,d,k in zip(test.itertuples(index=False),center,lo0,hi0,lo,hi,tier,strict=True):
        out.append(dict(game_id=g.game_id,season=int(g.season),week=int(g.week),
                        home_team=g.home_team,away_team=g.away_team,kickoff_utc=g.kickoff_utc.isoformat(),
                        feature_cutoff_utc=g.feature_cutoff_utc.isoformat(),point_total=float(p),
                        current_range=[int(a),int(b)],alternative_range=[int(c),int(d)],tier=int(k)))
    return dict(version=VERSION,dataset_sha256=m["dataset_sha256"],as_of_utc=now.isoformat(),
                range_target=.8,research_only=True,point_forecast_unchanged=True,serving_changed=False,rows=out)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--dataset",type=Path,required=True)
    a.add_argument("--previous",type=Path)
    a.add_argument("--output",type=Path,required=True)
    a=a.parse_args()
    with threadpool_limits(limits=1):
        if a.previous:
            r,z,z25=evaluate(a.dataset,a.previous)
            z.to_csv(a.output.with_name(a.output.stem+"_2026_games.csv"),index=False)
            z25.to_csv(a.output.with_name(a.output.stem+"_2025_games.csv"),index=False)
        else:
            r=weekly(a.dataset)
    with a.output.open("x") as s:json.dump(r,s,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in r.items() if k!="rows"},indent=2))


if __name__=="__main__":main()
