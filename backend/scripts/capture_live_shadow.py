"""Capture paired v1 and challenger forecasts from the production debug input.

The debug POST is read-only: it inspects an input, not /predict, does not add
history, and does not call an LLM. v1 outputs here are raw artifact outputs,
not public /predict responses. This runner never writes to the pace trial.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from backend.scripts.adaptive_score_shadow import VERSION, LAG, base_predictions, close_games, fit, tune_weight
from backend.scripts.baseline_enhanced_models import load_blocks
from backend.scripts.benchmark_forecasts import SPORT_FEATURES
from backend.scripts.replay_saved_bundle import FILENAMES, add_key, model_predict, sha
from backend.utils.team_codes import normalize_team_code

BASE = "https://nfl-predict-ecf5a5bd34fe.herokuapp.com"


def request(path, payload=None):
    req = Request(BASE+path, data=(json.dumps(payload).encode() if payload else None),
                  headers={"Accept":"application/json","Content-Type":"application/json"})
    with urlopen(req, timeout=24) as r:
        return json.load(r)


def check_bundle(models_dir):
    local = json.loads((models_dir/"metadata.json").read_text())
    status = request("/metadata/model-bundle")
    live = status["provenance"]
    for a,b in (("bundle_version","bundle_version"),("dataset_hash","dataset_hash"),
                ("trained_at","training_timestamp_utc"),("sklearn_version","sklearn_version")):
        if live[a] != local[b]:
            raise ValueError(f"Production bundle metadata changed: {a}")
    if sklearn.__version__ != local["sklearn_version"]:
        raise ValueError("Artifact library version mismatch")
    for name in FILENAMES:
        if (models_dir/name).stat().st_size != status["artifacts"][name[:-7]]["size_bytes"]:
            raise ValueError(f"Production artifact size changed: {name}")
    return local


def identity(game):
    home = normalize_team_code(game["home_team"])
    away = normalize_team_code(game["away_team"])
    return f'{game["season"]}_{game["week"]:02}_{away}_{home}'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("data","legacy","models","out"):
        ap.add_argument("--"+key, required=True,type=Path)
    # The archive contains only pre-2026 labels; no test outcomes enter this fit.
    ap.add_argument("--season",required=True,type=int)
    ap.add_argument("--weeks",nargs="+",required=True,type=int)
    args=ap.parse_args()
    now = pd.Timestamp(datetime.now(timezone.utc))
    if args.out.exists():
        raise FileExistsError("Refusing to overwrite a prospective lock")
    audit=check_bundle(args.models)
    if sha(args.legacy)!=audit["dataset_hash"]:
        raise ValueError("Mismatched archived training CSV")
    blocks,_=load_blocks(args.data,args.data.with_name(args.data.stem+"_manifest.json"))
    completed=pd.concat(blocks.values())
    sched=pd.read_csv(args.data)
    sched=add_key(sched.loc[sched.season.eq(args.season)]).set_index("canonical_id")
    old=pd.read_csv(args.legacy,low_memory=False)
    candidates={}
    for week in args.weeks:
        for g in request(f"/schedule?season={args.season}&week={week}"):
            canonical=identity(g)
            kickoff=pd.Timestamp(g["kickoff"])
            if canonical not in sched.index or pd.Timestamp(sched.at[canonical,"kickoff_utc"]) != kickoff:
                continue
            if kickoff - pd.Timedelta(1,unit="h") > now and pd.isna(sched.at[canonical,"home_points_for"]):
                if canonical in candidates:
                    raise ValueError("Duplicate schedule game")
                candidates[canonical]=(g,kickoff)
    if not candidates:
        raise ValueError("No strictly matched, unplayed games")
    # Use sports-only inputs from this exact dataset vintage. The bias correction
    # history does not use retrospective 2026 outcomes from the frozen test on
    # a different capture vintage; evaluate this conservative prior separately.
    train=old.loc[old.season.lt(args.season)].dropna(subset=["home_points_for","away_points_for"])
    from backend.scripts.adaptive_score_shadow import walk_forward
    train=add_key(train).join(add_key(completed)[["kickoff_utc","feature_cutoff_utc","is_neutral"]],validate="one_to_one")
    if train.kickoff_utc.isna().any() or (train.kickoff_utc+LAG>now).any():
        raise ValueError("Unverified training cutoff")
    with threadpool_limits(limits=1):
        oof=walk_forward(train,SPORT_FEATURES)
        models=fit(train,SPORT_FEATURES)
        production=[joblib.load(args.models/f) for f in FILENAMES]
    model_hashes={f:sha(args.models/f) for f in FILENAMES}
    weights={close:tune_weight(oof,now,close) for close in (True,False)}
    def intake(entry):
        gid,(g,kickoff)=entry
        payload={k:g[k] for k in ("season","week","home_team","away_team")}
        reply=request("/debug/predict-input",payload)
        observed=pd.Timestamp(datetime.now(timezone.utc))
        if observed > kickoff-pd.Timedelta(1,unit="h"):
            raise ValueError("Capture window closed")
        if reply["selected_row_source"]!="dataset_exact" or reply["dataset_hash"]!=audit["dataset_hash"]:
            raise ValueError("Exact row or matching dataset not available")
        features=reply["constructed_row"]
        if any(k not in features or features[k] is None for k in SPORT_FEATURES):
            raise ValueError("Missing challenger inputs")
        return gid,kickoff,observed,features
    errors={}
    captured=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={key:pool.submit(intake,(key,value)) for key,value in candidates.items()}
        for key,future in futures.items():
            try:
                captured.append(future.result())
            except Exception as exc:
                errors[key]=str(exc)
    if not captured:
        raise ValueError(f"No exact captures: {errors}")
    # Recheck deployment after capture rather than silently mixing versions.
    check_bundle(args.models)
    lines=[]
    with threadpool_limits(limits=1):
        for gid,kickoff,observed,feature in captured:
            view=pd.DataFrame([feature]).assign(is_neutral=sched.at[gid,"is_neutral"])
            p,s=model_predict(production,view)
            pred=base_predictions(models,view,SPORT_FEATURES)
            close=bool(close_games(view)[0]); w=weights[close]
            a,b=pred["ridge"][0],pred["hgb"][0]
            forecasts={"saved_v1":[float(p[0]),*s[0].tolist()],
                       "ridge":a.tolist(),"hgb":b.tolist(),"fixed":((a+b)/2).tolist(),
                       "adaptive":(a+w*(b-a)).tolist(),"logistic":float(pred["logistic"][0])}
            digest=hashlib.sha256(json.dumps(feature,sort_keys=True,allow_nan=False).encode()).hexdigest()
            lines.append(dict(game_id=gid, kickoff=kickoff.isoformat(),captured_at=observed.isoformat(),
                              dataset_hash=audit["dataset_hash"], input_sha256=digest,close=close,
                              hgb_weight=w,forecasts=forecasts,
                              common_pregame_inputs={k:feature[k] for k in SPORT_FEATURES}))
    report={"champion":"v1 raw saved artifacts on live debug snapshots",
            "challenger":VERSION,"artifact_sha256":model_hashes,
            "training_scope":"2018–2025 legacy archive with out-of-season OOF weights frozen at capture",
            "limitations":"Production still advertises its May archive. Capture time is not feature freshness. "
                          "Live artifact hashes not public; metadata and sizes matched. No numerical LLM.",
            "games":lines,"skipped":errors}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as f:
        f.write(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"Locked {len(lines)}/{len(candidates)} prospective forecasts; {sum(g['close'] for g in lines)} close.")
    print(sha(args.out))


if __name__=="__main__":
    main()
