"""Grade one pinned winner-only capture; this never writes serving or lock files."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from backend.scripts.baseline_enhanced_models import win_metrics
from backend.scripts.build_enhanced_dataset import GAME_COLUMNS, clean_games
from backend.scripts.capture_winner_shadow import VERSION
from backend.scripts.winner_only_shadow import LAG, paired, stamp

COLUMNS=("raw_logistic","calibrated_logistic","elo_reference")
MIN_DECISIVE=100
MIN_WEEKS=6


def grade(lock_path, expected_sha256, scores, now):
    blob=lock_path.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=expected_sha256:
        raise ValueError("Lock digest mismatch")
    r=json.loads(blob);captured=stamp(r["captured_utc"])
    if r["version"]!=VERSION or not r["rows"] or stamp(r["last_training_kickoff"])+LAG>=captured or now<=captured:
        raise ValueError("Invalid frozen capture or clock")
    lock=pd.DataFrame(r["rows"])
    lock.kickoff_utc=lock.kickoff_utc.map(stamp)
    lock.feature_cutoff_utc=lock.feature_cutoff_utc.map(stamp)
    if (not lock.game_id.is_unique or (lock.feature_cutoff_utc>captured).any()
            or (lock.kickoff_utc-pd.Timedelta(hours=1)<=captured).any()):
        raise ValueError("Duplicate or non-pregame lock row")
    p=lock[list(COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(p).all() or np.any(p<0) or np.any(p>1):
        raise ValueError("Invalid frozen probability")
    games,_=clean_games(pd.read_csv(scores,usecols=list(GAME_COLUMNS)),int(lock.season.min()),int(lock.season.max()))
    exact=["game_id","season","week","home_team","away_team","kickoff_utc"]
    partial=lock.merge(games[exact+["home_score","away_score"]],on=exact,how="left",indicator=True,validate="one_to_one")
    matched=partial._merge.eq("both")
    matured=matched&partial.kickoff_utc.add(LAG).lt(now)&partial.home_score.notna()&partial.away_score.notna()
    decisive=matured&partial.home_score.ne(partial.away_score)
    z=partial.loc[decisive].copy()
    summary=dict(locked=len(lock),matched=int(matched.sum()),unknown_identity=int((~matched).sum()),
        matured=int(matured.sum()),ungraded=int((~matured).sum()),ties=int((matured&~decisive).sum()),
        decisive=len(z),captured_utc=captured.isoformat(),graded_utc=now.isoformat(),
        lock_sha256=expected_sha256,serving_changed=False,production_comparator_present=False)
    summary["status"]="research_only_no_matched_production_comparator"
    if z.empty: return summary
    y=z.home_score.gt(z.away_score).to_numpy().astype(int)
    weeks=(z.season.astype(str)+"-"+z.week.astype(str)).to_numpy()
    n_weeks=len(set(weeks));summary["weeks"]=n_weeks
    summary["minimum_sample_met"]=bool(len(y)>=MIN_DECISIVE and n_weeks>=MIN_WEEKS and matured.all())
    summary["metrics"]={c:win_metrics(y,z[c].to_numpy(float)) for c in COLUMNS}
    summary["paired"]={}
    for candidate,base in (("raw_logistic","elo_reference"),("calibrated_logistic","raw_logistic")):
        d=(z[candidate].to_numpy()-y)**2;b=(z[base].to_numpy()-y)**2
        summary["paired"][candidate+"_minus_"+base]=dict(
            delta_brier=float((d-b).mean()),ci95=paired(weeks,d,b) if n_weeks>=2 else None)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock",required=True,type=Path)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--results",required=True,type=Path)
    parser.add_argument("--as-of",required=True)
    parser.add_argument("--output",required=True,type=Path)
    a=parser.parse_args()
    o=grade(a.lock,a.sha256,a.results,stamp(a.as_of))
    with a.output.open("x") as f:json.dump(o,f,indent=2,allow_nan=False)
    print(json.dumps(o,indent=2))


if __name__=="__main__":
    main()
