"""Score a checksum-pinned live-input shadow lock without modifying the lock."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backend.scripts.adaptive_score_shadow import errors
from backend.scripts.baseline_enhanced_models import score_metrics, win_metrics
from backend.scripts.build_enhanced_dataset import GAME_COLUMNS, SCHEDULE_URL, clean_games, fetch_csv
from backend.scripts.optimize_enhanced_scores import paired_block_interval
from backend.scripts.replay_saved_bundle import sha
from backend.utils.team_codes import normalize_team_code

SCORE_NAMES = ("saved_v1","ridge","hgb","fixed","adaptive")
MIN_GAMES, MIN_CLOSE, MIN_WEEKS = 100, 35, 6


def score(report, final, now):
    if not report["games"]:
        raise ValueError("Empty forecast lock")
    rows = pd.DataFrame(report["games"])
    rows["kickoff_utc"] = pd.to_datetime(rows.kickoff, utc=True)
    capture = pd.to_datetime(rows.captured_at, utc=True)
    if rows.game_id.duplicated().any() or (capture > rows.kickoff_utc-pd.Timedelta(1,unit="h")).any():
        raise ValueError("Duplicate or late prospective forecast")
    known = final.dropna(subset=["home_score","away_score"])
    known = known.loc[known.kickoff_utc + pd.Timedelta(24,unit="h") <= now].copy()
    identity = known.game_id.str.split("_", expand=True)
    if not known.empty:
        away = identity[2].map(normalize_team_code)
        home = identity[3].map(normalize_team_code)
        if not (away.eq(known.away_team) & home.eq(known.home_team)).all():
            raise ValueError("Public schedule identity mismatch")
        known["game_id"] = identity[0] + "_" + identity[1].str.zfill(2) + "_" + away + "_" + home
    joined=rows.merge(known[["game_id","kickoff_utc","home_score","away_score"]],
                      on=["game_id","kickoff_utc"],validate="one_to_one")
    segments={}
    for name,b in (("all",joined),("close",joined.loc[joined.close])):
        report_out=segments[name]={"games":len(b)}
        if b.empty:
            continue
        y=b[["home_score","away_score"]].to_numpy()
        decisive=y[:,0]!=y[:,1]
        yd=(y[decisive,0]>y[decisive,1]).astype(int)
        weeks=b.kickoff_utc.dt.strftime("%G-%V").to_numpy()
        report_out["weeks"]=len(np.unique(weeks))
        p={k:np.array([v[k][-2:] for v in b.forecasts]) for k in SCORE_NAMES}
        p0=np.array([v["saved_v1"][0] for v in b.forecasts])[decisive]
        p1=np.array([v["logistic"] for v in b.forecasts])[decisive]
        report_out["scores"]={k:score_metrics(y,v) for k,v in p.items()}
        if decisive.any():
            report_out["winner"]={"saved_v1":win_metrics(yd,p0),"logistic":win_metrics(yd,p1)}
            loss = lambda p: -np.log(np.clip(np.where(yd,p,1-p),1e-12,1))
            report_out["winner_week_95"]={
                "brier": paired_block_interval(weeks[decisive],(p1-yd)**2,(p0-yd)**2),
                "log_loss":paired_block_interval(weeks[decisive],loss(p1),loss(p0)),
                "accuracy":paired_block_interval(weeks[decisive],((p1>=.5)==yd).astype(float),
                                                    ((p0>=.5)==yd).astype(float))}
        report_out["adaptive_minus_comparator"]={}
        target=errors(y,p["adaptive"])
        for k in ("saved_v1","fixed","ridge","hgb"):
            baseline=errors(y,p[k])
            report_out["adaptive_minus_comparator"][k]={
                metric: {"delta": float(np.mean(target[metric]-baseline[metric])),
                         "week_95": paired_block_interval(weeks,target[metric],baseline[metric])}
                for metric in target}
    return {"locked":len(rows),"ungraded":len(rows)-len(joined),"segments":segments,
            "size_gate_met": bool(len(joined)>=MIN_GAMES and segments["close"]["games"]>=MIN_CLOSE
                                  and segments["all"].get("weeks",0)>=MIN_WEEKS),
            "note":"Descriptive shadow statistics. No deployment switch; the endpoint replay is raw v1."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock",required=True,type=Path)
    p.add_argument("--sha256",required=True)
    p.add_argument("--cache",required=True,type=Path)
    args=p.parse_args()
    if sha(args.lock)!=args.sha256:
        raise ValueError("Prospective lock digest mismatch")
    lock=json.loads(args.lock.read_text())
    seasons=[int(x["game_id"].split("_")[0]) for x in lock["games"]]
    fetch_csv(SCHEDULE_URL,args.cache,offline=False,max_age=0,required_columns=GAME_COLUMNS)
    final,_=clean_games(pd.read_csv(args.cache,usecols=list(GAME_COLUMNS)),min(seasons),max(seasons))
    print(json.dumps(score(lock,final,pd.Timestamp.now("UTC")),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
