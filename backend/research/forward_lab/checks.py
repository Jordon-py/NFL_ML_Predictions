"""Independent scoring reconstruction, later-input sensitivity and forward lock grading."""
import argparse
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from backend.services.matchup_scores import schedule_frame
from .inputs import LAG, digest, load, require, KEY
from .models import FEATURES, predict
from .evaluate import summarize
from .train import dump


def independent(out):
    # Standard-library implementation independent of pandas grouping and vectorized errors.
    groups = defaultdict(list)
    with (out/"predictions.csv").open() as f:
        for r in csv.DictReader(f):
            a,b,u,v,p,lo,hi = [float(r[c]) for c in
                ("home_score","away_score","pred_home","pred_away","p_home","lo80","hi80")]
            y = a>b
            t = a+b
            require(lo<=hi and abs(u+v-float(r["pred_total"]))<1e-10,"Forecast reconciliation failure")
            groups[r["protocol"],r["model"]].append(dict(
                team_mae=(abs(a-u)+abs(b-v))/2,total_mae=abs(t-u-v),margin_mae=abs((a-b)-(u-v)),
                team_rmse=((a-u)**2+(b-v)**2)/2,margin_rmse=(a-b-u+v)**2,total_rmse=(t-u-v)**2,
                accuracy=int((p>=.5)==y) if a!=b else None,brier=(p-y)**2 if a!=b else None,
                log_loss=-math.log(p if y else 1-p) if a!=b else None,coverage=int(lo<=t<=hi),
                width=hi-lo,interval_score=hi-lo+10*max(lo-t,0,t-hi)))
    errors = []
    for row in csv.DictReader((out/"model_comparison.csv").read_text().splitlines()):
        block = groups[(row["protocol"],row["model"])]
        require(len(block)==int(row["games"]),"Independent game count differs")
        for name in block[0]:
            vals = [r[name] for r in block if r[name] is not None]
            value = math.fsum(vals)/len(vals)
            if name.endswith("_rmse"):
                value = math.sqrt(value)
            errors.append(abs(float(row[name])-value))
    require(max(errors)<1e-10,"Independent summary mismatch")
    return {"groups":len(groups),"checks":len(errors),"max_difference":max(errors)}


def refresh(data,out):
    """Post-hoc diagnostic, changing ONLY spread and total for Sunday or later games."""
    data,out=Path(data),Path(out)
    model_path = out/"models/fold_2026.joblib"
    expected = json.loads((out/"manifest.json").read_text())["folds"][-1]["model_hash"]
    require(digest(model_path)==expected, "Saved model checksum mismatch")
    packs = joblib.load(model_path)
    rows=load(data,verify=False)
    rows=rows[rows.season.eq(2026)&rows.week.between(3,15)&rows.total.notna()].copy()
    snaps=[]
    for f in sorted((data/"sunday").glob("*.json")):
        packet=json.loads(f.read_text())
        snap=pd.read_csv(io.StringIO(packet["header"]+"\n"+"\n".join(packet["rows"])))
        require(snap[["home_score","away_score"]].isna().all().all(),"Scored Sunday fixture")
        snaps.append(snap[["game_id","total_line","spread_line"]].rename(
            columns={"total_line":"late_total","spread_line":"late_margin"}).assign(
                update=pd.Timestamp(packet["asof"]),source=packet["sha"],sunday=pd.Timestamp(packet["cutoff"])))
    joined=rows.merge(pd.concat(snaps),on="game_id",how="inner",validate="one_to_one")
    joined=joined.loc[(joined.sunday<=joined.cutoff)&(joined["update"]>joined.observed)].copy()
    require((joined["update"]<=joined.cutoff).all(),"Late information")
    fresh=joined.copy()
    for key in ["total","margin"]:
        fresh["pre_"+key]=fresh["late_"+key].fillna(fresh["pre_"+key])
    history=[]
    pairs=[]
    for label,s in [("week_open",joined),("sunday",fresh)]:
        forecasts,_=predict(packs,s[FEATURES])
        for k in ["A","B","E","Reference"]:
            xy=forecasts[k]
            r=s[["game_id","block","week","total","margin","home_score","away_score","home_win",
                 "close","pre_total","pre_margin","observed","update","source"]].copy()
            r[["pred_home","pred_away","p_home"]]=xy
            r["pred_total"],r["pred_margin"]=xy[:,0]+xy[:,1],xy[:,0]-xy[:,1]
            r["lo80"]=r.pred_total+packs["intervals"][k][0]
            r["hi80"]=r.pred_total+packs["intervals"][k][1]
            pairs.append(r.assign(model=k,vintage=label))
            for kind,g in r.groupby(r.week.eq(15)):
                history.append(dict(protocol="partial" if kind else "replication",vintage=label,
                                    model=k,**summarize(g)))
    pd.concat(pairs).to_csv(out/"sensitivity_games.csv",index=False)
    pd.DataFrame(history).to_csv(out/"sensitivity.csv",index=False)
    x=fresh.loc[fresh.week.le(14)]
    return dict(games=len(x),totals_changed=int(x.pre_total.ne(joined.loc[x.index,"pre_total"]).sum()),
                margins_changed=int(x.pre_margin.ne(joined.loc[x.index,"pre_margin"]).sum()),
                sunday_snapshots={f.name:digest(f) for f in sorted((data/"sunday").glob("*.json"))})


def grade(out,raw_file,as_of,output):
    """Only grade after the last scheduled kickoff plus 24h. No regeneration or partial joins."""
    path=out/"week16_lock.csv"
    manifest=json.loads((out/"manifest.json").read_text())
    require(digest(path)==manifest["lock_sha256"],"Changed forecast lock")
    locked=pd.read_csv(path,parse_dates=["kickoff_utc"])
    require(locked.game_id.nunique()==16 and not locked.duplicated(["game_id","model"]).any(),"Invalid lock")
    require((locked.kickoff_utc+LAG<as_of).all(),"The slate has not matured")
    g=schedule_frame(pd.read_csv(raw_file,low_memory=False))
    g=g[g.season.eq(2026)&g.week.eq(16)]
    keys=["game_id",*KEY,"kickoff_utc"]
    require(len(g)==16 and g[["home_score","away_score"]].notna().all().all(),"Incomplete results")
    z=locked.merge(g[keys+["home_score","away_score"]],on=keys,validate="many_to_one",how="left")
    require(z.home_score.notna().all(),"Changed kickoff or fixture. Quarantine for manual reconciliation.")
    z["total"]=z.home_score+z.away_score
    z["margin"]=z.home_score-z.away_score
    z["home_win"]=z.margin.gt(0).astype(float).where(z.margin.ne(0))
    report=pd.DataFrame([dict(model=k,**summarize(group)) for k,group in z.groupby("model")])
    report.to_csv(output,index=False,mode="x")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--grade",nargs=3,metavar=("RESULTS_CSV","AS_OF_UTC","DEST"))
    args=p.parse_args()
    if args.grade:
        file,now,dest=args.grade
        grade(args.out,file,pd.Timestamp(now),dest)
    else:
        with threadpool_limits(limits=1):
            report=dict(independent=independent(args.out),sensitivity=refresh(args.data,args.out))
            dump(args.out/"checks.json",report)
            print(report["independent"])
