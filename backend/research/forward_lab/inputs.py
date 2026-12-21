"""Point-in-time NFL Predict reconstruction. Target-game fields are explicitly allowlisted."""
import hashlib
import io
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from backend.scripts.build_enhanced_dataset import FEATURES as SPORTS, normalize_team
from backend.scripts.fit_matchup_scores import train_bundle, training_rows
from backend.services.matchup_scores import FEATURES, KEY, LAG, parameters, replay, schedule_frame

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CFG = json.loads((HERE / "protocol.json").read_text())
NOW = pd.Timestamp(CFG["as_of"])
SEED = CFG["seed"]
QBS = ["home_qb_id", "away_qb_id"]
HEADS = ["total", "margin"]
SIDES = ["home", "away"]
BASE = list(dict.fromkeys(sum(FEATURES.values(), [])))


def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def require(flag, reason):
    if not flag:
        raise ValueError(reason)


def pregame(folder, raw, games):
    """Join only schedule-matched, result-free pregame vintages. No closing-price substitution."""
    batches = []
    for path in sorted((folder/"asof").glob("*.json")):
        x = json.loads(path.read_text())
        snap = pd.read_csv(io.StringIO(x["header"] + "\n" + "\n".join(x["rows"])))
        require(snap[["home_score","away_score"]].isna().all().all(), "Snapshot contains scores")
        stamp = pd.Timestamp(x["asof"])
        require(stamp <= pd.Timestamp(x["cutoff"]), "Late snapshot")
        batches.append(snap.assign(observed=stamp, commit=x["sha"]))
    future = raw[raw.season.eq(2026) & raw.week.ge(16)].copy()
    require(future[["home_score","away_score"]].isna().all().all(), "Expected future games")
    batches.append(future.assign(observed=NOW, commit=CFG["feed"]))
    vintage = pd.concat(batches, ignore_index=True)
    for t in ["away_team","home_team"]:
        vintage[t] = normalize_team(vintage[t])
    cols = ["game_id", *KEY, "observed","commit","total_line","spread_line",*QBS]
    vintage = vintage[cols].rename(columns={"total_line":"pre_total","spread_line":"pre_margin",
                                           **{q:"pre_"+q for q in QBS}})
    match = games.loc[games.season.ge(2020), ["game_id",*KEY,"kickoff_utc"]].merge(
        vintage, on=["game_id",*KEY], validate="one_to_one", how="left")
    require(match.observed.notna().all(), "Unmatched pregame fixture")
    require((match.observed <= match.kickoff_utc-pd.Timedelta(hours=1)).all(), "Pregame timestamp violated")
    for col,lo,hi in [("pre_total",20,80),("pre_margin",-30,30)]:
        match[col] = match[col].where(match[col].between(lo,hi))
    return match.drop(columns="kickoff_utc")


def qb_state(rows):
    """Quarterback continuity uses only historical starters released after the result lag."""
    prior = defaultdict(lambda: deque(maxlen=5))
    starts = defaultdict(deque)
    pending = deque()
    result = []
    for r in rows.sort_values(["kickoff_utc","game_id"]).itertuples():
        while pending and pending[0].kickoff_utc + LAG < r.cutoff:
            old = pending.popleft()
            for side in SIDES:
                team = getattr(old, side+"_team")
                qb = getattr(old, side+"_qb_id")
                if pd.notna(qb):
                    prior[team].append(qb)
                    starts[qb].append(old.kickoff_utc)
        out = {}
        for side in SIDES:
            team = getattr(r, side+"_team")
            qb = getattr(r, "pre_"+side+"_qb_id")
            hist = list(prior[team])
            ok = pd.notna(qb) and bool(hist)
            new = ok and qb != hist[-1]
            # A returning starter or long-time veteran gets a smaller disruption term.
            n = sum(t > r.cutoff-pd.Timedelta(days=730) for t in starts[qb]) if ok else 0
            diff = float(np.average([v != qb for v in hist], weights=.7**np.arange(len(hist))[::-1])) if ok else 0.
            out[side+"_switch"] = int(new)
            out[side+"_known"] = int(ok)
            out[side+"_starts"] = n if ok else np.nan
            out[side+"_shock"] = (float(new)*.5 + diff*.5) * 8/(8+n)
        result.append(out)
        if r.kickoff_utc + LAG < NOW and pd.notna(r.total):
            pending.append(r)
    res = pd.DataFrame(result, index=rows.index)
    res["switch"] = res.home_switch.astype(bool) | res.away_switch.astype(bool)
    res["qb_known"] = (res.home_known+res.away_known)==2
    res["qb_total"] = res.home_shock + res.away_shock
    res["qb_margin"] = res.home_shock - res.away_shock
    return res


def load(folder, verify=True):
    folder = Path(folder)
    raw = pd.read_csv(folder/"games.csv", low_memory=False)
    games = schedule_frame(raw)
    require(games.game_id.is_unique and not games.duplicated(KEY).any(), "Duplicate fixture")
    official = pd.read_csv(folder/"league_2026.csv")
    current = games.query("season == 2026").merge(official, on=KEY, validate="one_to_one", how="outer")
    require(len(current)==272 and current.game_id.notna().all() and current.status.notna().all(), "Missing team join")
    known = current.status.eq("FINAL")
    for side in SIDES:
        actual = current[side+"_score"]
        require(actual.notna().equals(known) and actual[known].eq(current.loc[known,side+"_points_for"]).all(),
                "Official score mismatch")
    require(known.sum()==223 and len(current[known & current.week.between(3,14)])==176, "Unexpected cohort")
    # Matchup v2 ingests past references and results strictly after their 24-hour delay.
    rows = replay(games, NOW)
    joined = games[["game_id",*KEY,"home_score","away_score"]].join(raw[QBS])
    df = rows.merge(joined, on=KEY, validate="one_to_one")
    df["total"] = df.home_score+df.away_score
    df["margin"] = df.home_score-df.away_score
    df["home_win"] = df.margin.gt(0).astype(float).where(df.margin.notna() & df.margin.ne(0))
    if verify:
        path = ROOT / "backend/data/datasets/matchup_v2_2010_2025.csv.gz"
        table = pd.read_csv(path, float_precision="round_trip", parse_dates=["kickoff_utc","cutoff"])
        ref = parameters()
        for source in (table, training_rows(games)):
            rebuilt = train_bundle(source)
            require(rebuilt["training_sha256"] == ref["training_sha256"], "Frozen source changed")
            for key in HEADS:
                a,b = rebuilt[key],ref[key]
                for s in ["line_share","anchor_share","intercept"]:
                    require(abs(a[s]-b[s])<1e-8, "Head mismatch")
                for f,v in b["weights"].items():
                    require(abs(a["weights"][f]-v)<1e-8, "Feature mismatch")
            require(abs(rebuilt["logit_slope"]-ref["logit_slope"])<1e-7, "Calibration drift")
    vintages = pregame(folder,raw,games)
    df = df.merge(vintages,on=["game_id",*KEY],validate="one_to_one",how="left")
    df = df.sort_values(["kickoff_utc","game_id"]).reset_index(drop=True)
    df = pd.concat([df,qb_state(df)],axis=1).drop(columns=QBS)
    legacy = pd.read_csv(folder/"legacy.csv")
    require(len(legacy)==272 and legacy.season.eq(2026).all(), "Unexpected legacy coverage")
    df = df.merge(legacy,on=KEY,how="left",validate="one_to_one")
    require(df.legacy_home.notna().eq(df.season.eq(2026)).all(), "Legacy year mismatch")
    f = folder/"nfl_enhanced_v2.csv"
    require(digest(f)==json.loads((folder/"nfl_enhanced_v2_manifest.json").read_text())["dataset_sha256"], "Bad sports data")
    sports = pd.read_csv(f,parse_dates=["kickoff_utc","feature_cutoff_utc"])
    df = df.merge(sports[["game_id",*KEY,"kickoff_utc","feature_cutoff_utc",*SPORTS]],
                  on=["game_id",*KEY,"kickoff_utc"],how="left",validate="one_to_one")
    eligible = df.season.ge(2018)
    require(df.loc[eligible,list(SPORTS)].notna().all().all(), "Missing shadow row")
    require((df.loc[eligible,"feature_cutoff_utc"]<=df.loc[eligible,"cutoff"]).all(), "Future sports data")
    df["close"] = abs(df.elo_diff_pre+55*(1-df.is_neutral))<75
    df["block"] = df.season*100+df.week
    df["env"] = df.prior_total_sum+2*df.league
    df["mismatch"] = abs(df.prior_margin_edge+1.7*(1-df.neutral))
    df["change"] = abs(df.fast_off_edge+df.fast_def_edge-df.off_edge-df.def_edge)
    df["cross"] = abs(df.off_edge-df.def_edge)
    df["early"] = df.week.le(4)
    require((df.cutoff<df.kickoff_utc).all() and df.complete_history.all() and df.prior_available.all(),"Unsafe row")
    return df


if __name__ == "__main__":
    import sys
    x = load(sys.argv[1])
    print(x.shape, x[x.season>=2020].groupby("season")[["game_id","pre_total","pre_margin","pre_home_qb_id"]].count())
    print(x.loc[x.qb_known].groupby("season").switch.agg(["sum","size"]))
