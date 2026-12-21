"""Refit through 2026 Week 14 and export only the requested combined scorer."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .inputs import HEADS, LAG, NOW, digest, load, require
from .models import FEATURES, fit_models, predict
from .train import dump
from .evaluate import summarize

REFERENCE_ERRORS = "ce1588adf52dc0cb2f93534d58bc1f8baeb3051373e026a4762804655e39779c"
WEEK = 14


def portable(pack, rows):
    gate = pack["gate"]
    gmm, scaler, order = gate["gmm"], gate["scaler"], gate["order"]
    core = pack["core"]
    result = dict(
        version="matchup-v3", candidate="E", season=2026, through_week=WEEK,
        fit_games=len(rows), error_games=pack["error_rows"],
        last_training_kickoff=pack["last_train"].isoformat(),
        forecast_cutoff=pack["fitted_before"].isoformat(),
        calibration_games=core["calibration_games"],
        logit_slope=core["logit_slope"], update_rate=core["update_rate"],
        interval80=pack["intervals"]["E"],
        gate=dict(center=scaler.mean_, scale=scaler.scale_, means=gmm.means_[order],
                  variance=gmm.covariances_[order], weights=gmm.weights_[order]),
    )
    for name in HEADS:
        head, adj = core[name], pack["adjust"][name]
        result[name] = dict(intercept=head["intercept"], weights=head["weights"],
                            blend=adj["blend"], qb=adj["qb"], experts=adj["experts"])
    return result


def release(root, dest):
    require(not dest.exists(), "Release runs are immutable. Choose a new path.")
    dest.mkdir(parents=True)
    frame = load(root/"data")
    freeze = frame.loc[frame.block.eq(202615),"cutoff"].min()
    # Do not pass a partial Week 15 score or a pending game into any fit.
    eligible = frame.block.le(202614) & (frame.kickoff_utc+LAG<freeze) & frame.total.notna()
    train = frame.loc[eligible].copy()
    require(len(train)==4571 and train.season.eq(2026).sum()==208, "Incomplete Week 14 history")
    file = root/"output/out_of_fold.csv"
    require(digest(file)==REFERENCE_ERRORS, "Unexpected forward error archive")
    oof = pd.read_csv(file, parse_dates=["kickoff_utc","cutoff","last_train","fitted_before"])
    oof = oof[oof.block.le(202614) & (oof.kickoff_utc+LAG<freeze)].copy()
    require(len(oof)==1869 and oof.season.eq(2026).sum()==176, "Error bank mismatch")
    require(set(oof.game_id).issubset(set(train.game_id)), "Error labels outside the training window")
    pack = fit_models(train,oof,freeze,through_week=WEEK)
    pack["intervals"] = {"E":np.quantile(oof.total-oof.E_total,[.1,.9])}
    pack["through_week"] = WEEK
    joblib.dump(pack,dest/"combined_week14.joblib",compress=3)
    bundle = portable(pack,train)
    target = dest/"matchup_scores_v3.json"
    dump(target,bundle)
    cohort = frame.loc[frame.block.between(202615,202618)].copy()
    arr = predict(pack,cohort[FEATURES])[0]["E"]
    cohort[["pred_home","pred_away","p_home"]] = arr
    cohort["pred_total"],cohort["pred_margin"] = arr[:,0]+arr[:,1],arr[:,0]-arr[:,1]
    cohort["lo80"] = cohort.pred_total+bundle["interval80"][0]
    cohort["hi80"] = cohort.pred_total+bundle["interval80"][1]
    cols = ["game_id","season","week","home_team","away_team","kickoff_utc","cutoff","observed",
            "pred_home","pred_away","p_home","pred_total","pred_margin","lo80","hi80","close"]
    final = cohort[cohort.week.eq(15)&cohort.total.notna()]
    require(len(final)==15,"Week 15 sensitivity unexpectedly changed")
    final[cols+["home_score","away_score"]].to_csv(dest/"week15_partial.csv",index=False)
    future = cohort.loc[cohort.week.eq(16),cols]
    require(len(future)==16 and future.kickoff_utc.min()>NOW,"Invalid prospective cohort")
    future.to_csv(dest/"week16_combined_week14_lock.csv",index=False,mode="x")
    training_data = train[["game_id","kickoff_utc","cutoff",*FEATURES,"total","margin","total_line","margin_line"]]
    dump(dest/"release_manifest.json",dict(
        through="2026 W14", forecast_cutoff=freeze, observation_cutoff=NOW, last_kickoff=train.kickoff_utc.max(),
        training_games=len(train), sports_games=pack["sports_rows"], oof_games=len(oof), year_games=208,
        training_sha256=hashlib.sha256(training_data.to_csv(index=False).encode()).hexdigest(),
        oof_input_sha256=REFERENCE_ERRORS, generated_utc=pd.Timestamp.now(tz="UTC"),
        files={f.name:digest(f) for f in dest.iterdir()}, retrospective_partial_week15={k: v if pd.notna(v) else None for k,v in summarize(final).items()}))
    print("trained",len(train),"games, last kickoff",train.kickoff_utc.max(),"error bank",len(oof))
    print("Week 15 partial retrospective only",len(final),summarize(final)["team_mae"])
    print("Deployment SHA-256",digest(target))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    with threadpool_limits(limits=1):
        release(a.archive,a.destination)
