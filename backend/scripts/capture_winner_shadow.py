"""Write immutable pregame winner-only comparisons and test calibration offline."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from backend.scripts.baseline_enhanced_models import win_metrics
from backend.scripts.build_fresh_winner_feed import MAX_SOURCE_AGE
from backend.scripts.train_weekly_shadow import eligible, read_snapshot
from backend.scripts.winner_calibration import CAL_SEASONS, calibration, logodds, uncertainty
from backend.scripts.winner_only_shadow import F, LAG, elo, fit, paired, replay, stamp

VERSION="fresh-logistic-winner-shadow-v1"


def load_feed(path, manifest, now):
    d=json.loads(path.read_text())
    if d["schema"]!="fresh-winner-feed-v1" or d["snapshot_sha256"]!=manifest["dataset_sha256"]:
        raise ValueError("Feed and training snapshot do not match")
    if not stamp(d["as_of_utc"])<=stamp(d["built_utc"])<=now or now-stamp(d["built_utc"])>MAX_SOURCE_AGE:
        raise ValueError("Capture requires a current, valid feed")
    if len({r["game_id"] for r in d["rows"]})!=len(d["rows"]):
        raise ValueError("Duplicate fixture in the feed")
    return d


def capture(dataset, feedpath, now):
    frame,m,as_of=read_snapshot(dataset)
    d=load_feed(feedpath,m,now)
    train=eligible(frame,as_of)
    winner=fit(train)
    cal,n=calibration(train)
    index=frame.set_index("game_id",verify_integrity=True)
    rows=[]
    rejected=0
    for r in d["rows"]:
        if not r["ready"] or stamp(r["kickoff_utc"])-pd.Timedelta(hours=1)<=now:
            rejected+=1
            continue
        g=index.loc[r["game_id"]]
        if (any(r[k]!=g[k] for k in ("season","week","home_team","away_team"))
            or stamp(r["kickoff_utc"])!=g.kickoff_utc
            or stamp(r["feature_cutoff_utc"])!=g.feature_cutoff_utc
            or not g.feature_cutoff_utc<=now<g.kickoff_utc):
            raise ValueError("Pregame fixture identity does not match the hashed snapshot")
        features=r["features"]
        if set(features)!=set(F) or any(features[k]!=g[k] for k in F):
            raise ValueError("Feed feature values do not match the snapshot")
        x=pd.DataFrame([features],columns=F)
        p=float(winner.predict_proba(x)[0,1]); q=float(elo(x)[0])
        c=float(cal.predict_proba(logodds([p]))[0,1])
        row_hash=hashlib.sha256(json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        rows.append({k:r[k] for k in ("game_id","season","week","home_team","away_team","kickoff_utc","feature_cutoff_utc")}
                    |dict(row_sha256=row_hash,raw_logistic=p,calibrated_logistic=c,elo_reference=q,review_flags=uncertainty(p,q)))
    if not rows:
        raise ValueError("No eligible fixtures; previous lock was not reused")
    return dict(version=VERSION,captured_utc=now.isoformat(),as_of_utc=as_of.isoformat(),
                snapshot_sha256=m["dataset_sha256"],feed_sha256=hashlib.sha256(feedpath.read_bytes()).hexdigest(),
                training_completed=len(train),last_training_kickoff=train.kickoff_utc.max().isoformat(),
                calibration_n=n,calibration_seasons=list(CAL_SEASONS),rejected=rejected,
                serving_changed=False,rows=rows)


def calibrated_replay(dataset,baseline):
    r=replay(dataset,baseline)
    z,p,train=r.pop("z"),r.pop("p"),r.pop("train_frame")
    model,n=calibration(train)
    c=model.predict_proba(logodds(p))[:,1]
    q=elo(z); y=z.home_win.to_numpy().astype(int)
    flags=np.asarray([bool(uncertainty(a,b)) for a,b in zip(p,q,strict=True)])
    return {**r,"calibration":{"samples":n,"slope":float(model.coef_[0,0]),"intercept":float(model.intercept_[0]),
               **win_metrics(y,c),"paired_brier_ci95":paired(z.week,(c-y)**2,(p-y)**2)},
            "review_groups":{name:{"games":int(mask.sum()),**win_metrics(y[mask],p[mask])}
                             for name,mask in [("flagged",flags),("unflagged",~flags)] if mask.any()}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--feed",type=Path)
    parser.add_argument("--comparator",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    if not (bool(a.feed)^bool(a.comparator)):
        parser.error("Pass exactly one of --feed (pregame capture) or --comparator (retrospective)")
    with threadpool_limits(limits=1):
        o=capture(a.dataset,a.feed,pd.Timestamp.now("UTC")) if a.feed else calibrated_replay(a.dataset,a.comparator)
    with a.output.open("x") as f:json.dump(o,f,indent=2,allow_nan=False)
    print(f'{VERSION}: {len(o["rows"])} locked' if a.feed else json.dumps(o,indent=2))


if __name__=="__main__":
    main()
