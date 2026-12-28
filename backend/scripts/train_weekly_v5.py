"""Weekly matchup-v5 candidate training. No write to serving models or forecast locks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from backend.research.forward_lab import verified as v
from backend.research.forward_lab.inputs import require
from backend.research.forward_lab.train import dump
from backend.scripts.build_enhanced_dataset import ALIASES, SCHEDULE_URL
from backend.services import forward_matchup as fm, verified_matchup as vm
from backend.services.matchup_scores import FEATURES, KEY, LAG, LEAD, replay, schedule_frame

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "research/weekly_v5_seed"
REFERENCE = ROOT / "data/datasets/matchup_v2_2010_2025.csv.gz"
HASHES = {
    "train.csv.gz": "678fee990f83bb0683b0d18ea671f34a28c69b8819bf141186c6bb71a86a56da",
    "bank.csv.gz": "67755522eaa2deb0aed08c89c0398f2b062141b104640d4bcac22aa0635f7342",
    "vintages.csv.gz": "5bbe9e32cdb2c7a800d53b19762fd66bbda9f13f3d5f3354b47ce7a244ceac3e",
    REFERENCE.name: "2c51f7900c0d9ca1d1f79610797ad0c4c4c9a021782a8e5e95e2503834d6743e",
}
IDENTITY = ["game_id", *KEY, "kickoff_utc"]
SCORES = ["home_score", "away_score"]
TIMES = ["kickoff_utc", "cutoff", "observed", "last_train", "fitted_before"]
PRED_FIELDS = ["pre_total", "pre_margin", "qb_total", "qb_margin", "E_total", "E_margin", "E_p",
               "team_total", "team_margin", "gap_total", "gap_margin", "share_total", "share_margin",
               "base_total", "base_margin"]
CAPTURE_FIELDS = [*IDENTITY, "cutoff", "observed", "last_train", "fitted_before", "total_noise",
                  *PRED_FIELDS, "close", "candidate_h", "candidate_a", "candidate_p", "candidate_lo",
                  "candidate_hi", "reference_h", "reference_a", "reference_p", "reference_lo",
                  "reference_hi", "candidate_sha256", "reference_sha256"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    data = pd.read_csv(path, float_precision="round_trip")
    for col in TIMES:
        if col in data:
            data[col] = pd.to_datetime(data[col], utc=True, format="mixed")
    return data


def targets(data):
    return data.assign(total=data.home_score+data.away_score,
                       margin=data.home_score-data.away_score,
                       home_win=(data.home_score>data.away_score).astype(float).where(
                           data[SCORES].notna().all(axis=1) & data.home_score.ne(data.away_score)),
                       block=data.season*100+data.week)


def regimes(data):
    return data.assign(env=data.prior_total_sum+2*data.league,
                       mismatch=abs(data.prior_margin_edge+1.7*(1-data.neutral)),
                       change=abs(data.fast_off_edge+data.fast_def_edge-data.off_edge-data.def_edge))


def seed():
    for path in [REFERENCE, *(SEED/n for n in HASHES if n != REFERENCE.name)]:
        require(sha(path) == HASHES[path.name], "Frozen v5 seed changed: " + path.name)
    latest, bank, vintages = [read(SEED/n) for n in ("train.csv.gz","bank.csv.gz","vintages.csv.gz")]
    old = read(REFERENCE).merge(bank[KEY+["game_id"]], on=KEY, how="left", validate="1:1")
    old["game_id"] = old.game_id.fillna(old[KEY].astype(str).agg("_".join, axis=1))
    old["home_score"], old["away_score"] = (old.total+old.margin)/2, (old.total-old.margin)/2
    old = regimes(targets(old))
    train = pd.concat([old[latest.columns.intersection(old.columns)], latest], ignore_index=True)
    # The frozen historical seed is exactly the v5 training cohort; only error-bank
    # games need archived observation and volatility values.
    bank = bank.merge(train[[*IDENTITY,"cutoff","home_score","away_score","home_win","total",
                             "margin","block","env","mismatch","change"]], on=["game_id",*KEY],
                      validate="1:1")
    require(len(train)==4602 and len(bank)==1900 and train.game_id.is_unique and bank.game_id.is_unique,
            "Wrong v5 seed cohort")
    return train, bank, vintages


def fetch(url):
    with urlopen(Request(url, headers={"User-Agent":"NFL-Predict-Weekly/5"}), timeout=35) as response:
        return response.read(32*1024*1024+1)


def official_events(season, week, game_type):
    phase = 2 if game_type=="REG" else 3
    espn_week = week if phase==2 else {"WC":1,"DIV":2,"CON":3,"SB":5}[game_type]
    query = urlencode(dict(dates=season,seasontype=phase,week=espn_week,limit=100))
    result = json.loads(fetch("https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?"+query))
    events = result["events"]
    lookup = {str(e["id"]):e for e in events}
    require(len(lookup)==len(events), "Duplicate ESPN event")
    return lookup


def verify_new(raw, games, train, as_of, event_loader=official_events):
    """Verify every matured post-release label against both feeds; do not silently skip."""
    # Match the frozen training cohort by canonical fixture identity, not mutable IDs.
    joined = train.merge(games[KEY+["kickoff_utc",*SCORES]], on=KEY, suffixes=("", "_fresh"),
                         validate="1:1", how="left")
    require((joined.kickoff_utc==joined.kickoff_utc_fresh).all() and
            all(joined[k].eq(joined[k+"_fresh"]).all() for k in SCORES),
            "Historical fixture or result revision; review required")
    known = pd.MultiIndex.from_frame(train[KEY])
    new = games.loc[~pd.MultiIndex.from_frame(games[KEY]).isin(known) & games.season.ge(2026) &
                    (games.kickoff_utc+LAG<as_of)].copy()
    require(new[SCORES].notna().all().all(), "Mature fixture not final in schedule feed")
    cache = {}
    for g in new.itertuples():
        group = (g.season,g.week,g.game_type)
        if group not in cache:
            cache[group] = event_loader(*group)
        event_id = str(int(raw.loc[g.Index,"espn"]))
        event = cache[group].get(event_id)
        require(event is not None and pd.Timestamp(event["date"])==g.kickoff_utc, "ESPN fixture mismatch")
        status = event["status"]["type"]
        require(status["completed"] is True and status["name"]=="STATUS_FINAL", "ESPN final not confirmed")
        sides = event["competitions"][0]["competitors"]
        require(len(sides)==2 and {s["homeAway"] for s in sides}=={"home","away"}, "Invalid ESPN teams")
        for side in sides:
            prefix = side["homeAway"]
            code = side["team"]["abbreviation"]
            require(ALIASES.get(code,code)==getattr(g,prefix+"_team") and
                    int(side["score"])==getattr(g,prefix+"_score"), "ESPN final mismatch")
    return new


def source_rows(raw, games, verified, seed_train, as_of):
    # Ignore any non-verified new results, including recently finished games.
    known = pd.MultiIndex.from_frame(pd.concat([seed_train[KEY],verified[KEY]]))
    allowed = pd.MultiIndex.from_frame(games[KEY]).isin(known) | games.season.lt(2010)
    data = games.copy()
    data.loc[~allowed,SCORES] = np.nan
    frame = replay(data,as_of,include_noise=True)
    rows = frame.merge(data[IDENTITY+SCORES],on=[*KEY,"kickoff_utc"],validate="1:1")
    return regimes(targets(rows)), data


def validate_archive(archive, as_of):
    require(list(archive.columns)==CAPTURE_FIELDS and archive.game_id.is_unique, "Invalid capture archive schema")
    require((archive.observed<=archive.cutoff).all() and
            (archive.fitted_before<=archive.observed).all() and
            (archive.cutoff<=archive.kickoff_utc-LEAD).all() and
            (archive.last_train+LAG<archive.fitted_before).all() and
            (archive.observed<as_of).all(), "Late or in-sample shadow capture")
    require(np.isfinite(archive[["E_total","E_margin","E_p","candidate_h","candidate_a","candidate_p",
                     "candidate_lo","candidate_hi","reference_h","reference_a","reference_p",
                     "reference_lo","reference_hi"]].to_numpy(dtype=float)).all(),
            "Incomplete shadow archive")
    return archive


def grade(archive, train, bank, as_of):
    """Only genuine stored pregame forecasts become new correction/calibration labels."""
    if archive.empty:
        return bank, {"games":0,"note":"No matured prospective weekly captures yet."}
    valid = archive.merge(train[[*IDENTITY,*SCORES,"home_win","total","margin","block",
                                 "env","mismatch","change"]],on=IDENTITY,validate="1:1")
    valid = valid.loc[valid.kickoff_utc+LAG<as_of].copy()
    if valid.empty:
        return bank, {"games":0,"note":"No matured prospective weekly captures yet."}
    fresh = valid.loc[~valid.game_id.isin(bank.game_id)]
    bank = pd.concat([bank,fresh[bank.columns]],ignore_index=True)
    report = {"games":len(valid)}
    for name in ("candidate","reference"):
        frame = valid.rename(columns={name+"_"+k:k for k in ("h","a","p","lo","hi")})
        metrics = v.metrics(frame)
        metrics = {k: (None if isinstance(value,float) and not np.isfinite(value) else value)
                   for k,value in metrics.items()}
        binary = frame.home_win.notna()
        p = frame.loc[binary,"p"].clip(1e-12,1-1e-12)
        y = frame.loc[binary,"home_win"]
        metrics["log_loss"] = float(-(y*np.log(p)+(1-y)*np.log1p(-p)).mean()) if len(y) else None
        close = frame.loc[frame.close]
        metrics["close_total_mae"] = float(abs(close.h+close.a-close.total).mean()) if len(close) else None
        report[name] = metrics
    return bank, report


def capture(rows, data, raw, vintages, model, as_of, digest):
    future = rows.loc[(rows.kickoff_utc-LEAD>as_of)&(rows.kickoff_utc<=as_of+pd.Timedelta(days=7))&
                      rows[SCORES].isna().all(axis=1)].copy()
    require(future.complete_history.all() and future.prior_available.all(),"Incomplete future team's history")
    # Match the exact live snapshot. Use the original frozen preseason fallback
    # only when available for the release season; later seasons are team-only.
    # Current target-game prices/QB IDs are only read before their cutoff.
    games = data.join(raw[["home_qb_id","away_qb_id"]])
    contexts = fm.attach_context(future.set_index(KEY).to_dict("index"),games,as_of)
    baseline = vm.parameters()
    legacy = vintages.set_index(IDENTITY)
    out = []
    for r in future.to_dict("records"):
        ix=tuple(r[k] for k in IDENTITY)
        key=tuple(r[k] for k in KEY)
        base = legacy.loc[ix] if ix in legacy.index else None
        bh,ba = (float(base.legacy_home),float(base.legacy_away)) if base is not None else (None,None)
        r["forward"] = contexts[key]["forward"]
        r.update(pre_total=r["total_line"],pre_margin=r["margin_line"],
                 qb_total=r["forward"]["qb_total"],qb_margin=r["forward"]["qb_margin"])
        (h,a,p,_),team = fm.project_with_team(r,bh,ba,model=model)
        result = {k:r[k] for k in [*IDENTITY,"cutoff","total_noise","pre_total","pre_margin","qb_total","qb_margin"]}
        result.update(observed=as_of,last_train=pd.Timestamp(model["last_training_kickoff"]),
                      fitted_before=pd.Timestamp(model["forecast_cutoff"]),E_total=h+a,E_margin=h-a,E_p=p,
                      close=abs(r["elo_edge"]+55*(1-r["neutral"]))<75,candidate_sha256=digest,
                      reference_sha256=vm.EXPECTED)
        for head in ("total","margin"):
            coef=model[head]
            gap=r["pre_"+head]-(coef["intercept"]+sum(r[k]*w for k,w in coef["weights"].items()))
            gap=float(gap) if pd.notna(gap) else 0.
            result.update({"team_"+head:team[head],"gap_"+head:gap,"share_"+head:.595,
                           "base_"+head:team[head]+.595*gap})
        for name,bundle in (("candidate",model),("reference",baseline)):
            home,away,prob,info=vm.project(r,bh,ba,model=bundle)
            for k,val in zip(("h","a","p","lo","hi"),(home,away,prob,*info["total_interval_80"])):
                result[name+"_"+k]=val
        out.append(result)
    return pd.DataFrame(out,columns=CAPTURE_FIELDS)


def run(raw, as_of, output, previous=None, event_loader=official_events):
    require(as_of.tzinfo is not None and as_of>v.AS_OF, "Weekly fit must postdate frozen v5")
    output=Path(output).resolve()
    require(not output.exists() and ROOT not in output.parents, "Use a new offline output outside backend")
    train,bank,vintages=seed()
    games=schedule_frame(raw)
    require(games.game_id.is_unique and not games.duplicated(KEY).any(), "Duplicate schedule fixture")
    new=verify_new(raw,games,train,as_of,event_loader)
    rows,data=source_rows(raw,games,new,train,as_of)
    additions=rows.merge(new[IDENTITY],on=IDENTITY,validate="1:1")
    require(len(additions)==len(new) and additions.complete_history.all() and additions.prior_available.all() and
            np.isfinite(additions[list(dict.fromkeys(sum(FEATURES.values(),[])))].to_numpy(dtype=float)).all(),
            "Incomplete verified training history")
    train=pd.concat([train,additions[train.columns.intersection(additions.columns)]],ignore_index=True)
    train=train.loc[train.kickoff_utc+LAG<as_of].copy()
    # Historical immutable v5 labels that are not mature yet cannot enter weekly fit.
    bank=bank.loc[bank.game_id.isin(train.game_id)].copy()
    archive=validate_archive(read(previous),as_of) if previous else pd.DataFrame(columns=CAPTURE_FIELDS)
    bank,validation=grade(archive,train,bank,as_of)
    require((bank.observed<=bank.cutoff).all() and (bank.fitted_before<=bank.cutoff).all() and
            (bank.last_train+LAG<bank.fitted_before).all(), "Unsafe correction bank")
    model=v.fit(train,bank,as_of)
    fm.validate(model,identity=(vm.VERSION,(model["season"],model["through_week"]),len(train)))
    output.mkdir(parents=True,exist_ok=False)
    artifact=output/"candidate-matchup-v5.json"
    dump(artifact,model)
    model=json.loads(artifact.read_text())
    digest=sha(artifact)
    current=capture(rows,data,raw,vintages,model,as_of,digest)
    # Retain the first immutable pregame observation per game; do not rewrite older locks.
    accumulated=(current.copy() if archive.empty else pd.concat(
        [archive,current.loc[~current.game_id.isin(archive.game_id)]],ignore_index=True))
    current.to_csv(output/"pregame_shadow.csv",index=False)
    accumulated.to_csv(output/"capture_archive.csv",index=False)
    new[IDENTITY+SCORES].to_csv(output/"verified_new_finals.csv",index=False)
    report=dict(candidate_version=vm.VERSION,as_of_utc=as_of.isoformat(),artifact_sha256=digest,
                reference_sha256=vm.EXPECTED,training_games=len(train),new_verified_games=len(additions),
                last_training_kickoff=model["last_training_kickoff"],season=model["season"],
                through_week=model["through_week"],calibration_games=model["calibration_games"],
                error_bank_games=len(bank),captured_pregame=len(current),archive_games=len(accumulated),
                validation=validation,serving_changed=False,promotion="manual; separate prospective gate",
                note="Same-input frozen v5 reference, not a live API replay. New error labels require stored pregame captures.")
    dump(output/"report.json",report)
    print(json.dumps(report,indent=2,allow_nan=False))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--previous",type=Path)
    args=parser.parse_args()
    from io import BytesIO
    raw=pd.read_csv(BytesIO(fetch(SCHEDULE_URL)),low_memory=False)
    as_of=pd.Timestamp.now(tz="UTC")
    with threadpool_limits(limits=1):
        run(raw,as_of,args.output,args.previous)


if __name__=="__main__":
    main()
