"""Train winner-only candidates, evaluate and capture predictions without serving changes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from backend.scripts.baseline_enhanced_models import win_metrics
from backend.scripts.build_enhanced_dataset import FEATURES
from backend.scripts.build_fresh_winner_feed import stamp
from backend.scripts.optimize_enhanced_scores import linear
from backend.scripts.train_weekly_shadow import eligible, read_snapshot

F=list(FEATURES)
LAG=pd.Timedelta(hours=24)

def fit(train):
    b=train.home_win.isin([0,1])
    return linear(LogisticRegression(C=.2,random_state=42)).fit(train.loc[b,F],train.loc[b,"home_win"].astype(int))

def elo(rows):
    v=rows.elo_diff_pre + 55*(1-rows.is_neutral)
    return (1/(1+10**(-v/400))).to_numpy()

def paired(weeks,new,old,seed=42):
    blocks=pd.DataFrame(dict(week=np.asarray(weeks),delta=np.asarray(new)-np.asarray(old))).groupby("week").delta.agg(["sum","size"]).to_numpy()
    rng=np.random.default_rng(seed)
    t=blocks[rng.integers(len(blocks),size=(10000,len(blocks)))].sum(1)
    return np.quantile(t[:,0]/t[:,1],[.025,.975]).tolist()

def replay(dataset, comparator):
    frame,manifest,now=read_snapshot(dataset)
    known=eligible(frame,now)
    train=known.loc[known.season.lt(2026)|(known.season.eq(2026)&known.week.le(2))]
    test=known.loc[known.season.eq(2026)&known.week.between(3,14)]
    base=pd.read_csv(comparator)
    base.kickoff_utc=pd.to_datetime(base.kickoff_utc,utc=True,format="ISO8601")
    keys=["game_id","kickoff_utc","home_team","away_team","week","season"]
    merged=test.merge(base[keys+["baseline_p_home","home_points_for","away_points_for"]],
                      on=keys,validate="one_to_one",suffixes=("","_actual_check"))
    if len(merged)!=len(test) or not all(merged[c].eq(merged[c+"_actual_check"]).all()
                                         for c in ["home_points_for","away_points_for"]):
        raise ValueError("Comparator not paired with fresh replay fixtures or results")
    if train.kickoff_utc.max()+LAG>=test.feature_cutoff_utc.min():
        raise ValueError("Training overlap")
    binary=merged.home_win.notna()
    z=merged.loc[binary].copy()
    y=z.home_win.to_numpy().astype(int)
    p=fit(train).predict_proba(z[F])[:,1]
    q=z.baseline_p_home.to_numpy()
    return dict(dataset_sha256=manifest["dataset_sha256"],train=len(train),test=len(test),decisive=len(z),
        logistic=win_metrics(y,p),production_family_refit=win_metrics(y,q),elo=win_metrics(y,elo(z)),
        paired_brier_ci95=paired(z.week,(p-y)**2,(q-y)**2),p=p,z=z,train_frame=train)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--dataset",required=True,type=Path)
    a.add_argument("--comparator",required=True,type=Path)
    a.add_argument("--output",required=True,type=Path)
    a=a.parse_args()
    r=replay(a.dataset,a.comparator)
    for n in ["p","z","train_frame"]:r.pop(n)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print(json.dumps(r,indent=2))
if __name__=="__main__":
    with threadpool_limits(limits=1):main()
