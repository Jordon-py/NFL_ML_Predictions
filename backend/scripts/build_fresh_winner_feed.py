"""Build a read-only, timestamped feed for prospective winner comparisons."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from backend.scripts.build_enhanced_dataset import (
    FEATURES, GAME_COLUMNS, STATS_COLUMNS, SCHEDULE_URL, TEAM_URL, atomic_write, clean_games, clean_stats,
)
from backend.scripts.train_weekly_shadow import read_snapshot, pregame_slate

MAX_SOURCE_AGE = pd.Timedelta(hours=2)
RESULT_LAG = pd.Timedelta(hours=24)
MIN_RECENT_STATS = 3
MAX_TEAM_PRIOR_AGE = pd.Timedelta(days=28)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stamp(s):
    t = pd.Timestamp(s)
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError("A timezone-aware timestamp is required.")
    return t.tz_convert("UTC")


def verify_source(receipt, url, path, as_of, built, require_recent):
    if receipt["url"] != url or digest(path) != receipt["sha256"]:
        raise ValueError(f"Source digest or URL mismatch: {path.name}")
    captured = stamp(receipt["cached_at_utc"])
    modified = pd.Timestamp(path.stat().st_mtime_ns,unit="ns",tz="UTC")
    if abs(captured - modified) > pd.Timedelta(seconds=1):
        raise ValueError(f"Cache timestamp mismatch: {path.name}")
    if captured > built or (require_recent and built-captured>MAX_SOURCE_AGE):
        raise ValueError(f"Stale or future source receipt: {path.name}")
    # The builder records its cutoff before pulling its sources. Keep the gap small.
    if require_recent and abs(captured-as_of)>MAX_SOURCE_AGE:
        raise ValueError(f"Source/cutoff capture gap: {path.name}")
    return captured.isoformat()


def feed(dataset, cache, now):
    frame, manifest, as_of = read_snapshot(dataset)
    built = stamp(now)
    if not pd.Timedelta(0) <= built-as_of <= MAX_SOURCE_AGE:
        raise ValueError("Stale or future snapshot.")
    receipts = {row["url"]:row for row in manifest["sources"]}
    fresh = lambda url,name: verify_source(receipts[url],url,cache/name,as_of,built,True)
    schedule_time=fresh(SCHEDULE_URL,"games.csv")
    slate=pregame_slate(frame,as_of)
    slate=slate.loc[slate.kickoff_utc.sub(pd.Timedelta(hours=1)).gt(built)]
    if slate.empty:
        raise ValueError("No future fixtures remain at the one-hour capture cutoff.")
    first_year = int(slate.season.min())
    seasons=sorted(set(slate.season.astype(int)))
    history,_=clean_games(pd.read_csv(cache/"games.csv",usecols=list(GAME_COLUMNS)),first_year,max(seasons))
    keys=["game_id","season","week","game_type","home_team","away_team","kickoff_utc"]
    if len(slate.merge(history[keys],on=keys,validate="one_to_one"))!=len(slate):
        raise ValueError("Schedule identity mismatch")
    history=history.loc[history.home_score.notna() & history.kickoff_utc.add(RESULT_LAG).lt(as_of)]
    stats={}
    for year in sorted(history.season.astype(int).unique()):
        url=TEAM_URL.format(year=year)
        filename=f"team_week_{year}.csv"
        verify_source(receipts[url],url,cache/filename,as_of,built,year in seasons)
        stats.update(clean_stats(pd.read_csv(cache/filename,usecols=list(STATS_COLUMNS))))
    def per_team(team):
        prior=history.loc[history.home_team.eq(team)|history.away_team.eq(team)].tail(5)
        valid=0
        for g in prior.itertuples(index=False):
            opposite=g.away_team if team==g.home_team else g.home_team
            tw=stats.get((g.game_id,team)); opp=stats.get((g.game_id,opposite))
            if (tw is not None and opp is not None and all(math.isfinite(v) for v in (*tw,*opp))
                    and 0<tw[1]<=130 and 0<opp[1]<=130):
                valid+=1
        return valid, prior.kickoff_utc.max()
    rows=[]
    for g in slate.itertuples(index=False):
        features={k:float(getattr(g,k)) if math.isfinite(getattr(g,k)) else None for k in FEATURES}
        h, ht=per_team(g.home_team); a, at=per_team(g.away_team)
        reasons=[]
        if any(v is None for v in features.values()): reasons.append("missing_feature")
        if min(h,a)<MIN_RECENT_STATS: reasons.append("incomplete_recent_box_scores")
        if pd.isna(ht) or pd.isna(at) or as_of-min(ht,at)>MAX_TEAM_PRIOR_AGE: reasons.append("stale_team_history")
        rows.append(dict(game_id=g.game_id,season=int(g.season),week=int(g.week),
                         kickoff_utc=g.kickoff_utc.isoformat(),home_team=g.home_team,away_team=g.away_team,
                         feature_cutoff_utc=g.feature_cutoff_utc.isoformat(),features=features,
                         team_box_coverage=[h,a],ready=not reasons,reasons=reasons))
    return dict(schema="fresh-winner-feed-v1",snapshot_sha256=manifest["dataset_sha256"],
                as_of_utc=as_of.isoformat(),built_utc=built.isoformat(),schedule_capture_utc=schedule_time,
                source_receipts=list(receipts.values()),rows=rows,
                clock_note="Source capture times are fetch receipts, not publication times. Outcomes use a 24h assumed lag.")


def main():
    a=argparse.ArgumentParser(description=__doc__)
    for name in ("dataset","cache","output"):a.add_argument(f"--{name}",required=True,type=Path)
    a=a.parse_args()
    o=feed(a.dataset,a.cache,pd.Timestamp.now("UTC"))
    a.output.parent.mkdir(exist_ok=True,parents=True)
    with a.output.open("x") as f: json.dump(o,f,indent=2,allow_nan=False)
    print("feed",len(o["rows"]),"eligible",sum(r["ready"] for r in o["rows"]))

if __name__=="__main__":
    main()
