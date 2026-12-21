"""Offline empirical study. Run from project root with an isolated output folder."""
from pathlib import Path
import argparse
import json
import platform

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from backend.services.matchup_scores import parameters, project
from .baseline import check_archive, components, select
from .inputs import CFG, HEADS, HERE, KEY, NOW, ROOT, digest, load, require
from .models import FEATURES, TUNING, VARIANTS, calibrate_intervals, fit_models, predict

INFO = ["game_id",*KEY,"kickoff_utc","cutoff","feature_cutoff_utc","observed","commit","home_score",
        "away_score","home_win","total","margin","close","early","env","mismatch","change","cross",
        "qb_known","switch","qb_total","qb_margin","pre_total","pre_margin","block"]


def protocol(df):
    return np.select([df.season.lt(2023),df.season.lt(2026),df.week.le(14),df.week.eq(15)],
                     ["development","historical","replication","partial"],default="prospective")


def generate(folder,out,df):
    hist, records, fits = [],[],[]
    path = out/"models"
    path.mkdir(parents=True,exist_ok=True)
    for year in range(2020,2027):
        train,test,freeze = select(df,year)
        prior = pd.concat(hist) if hist else pd.DataFrame()
        pack = fit_models(train,prior,freeze)
        pack["intervals"] = calibrate_intervals(prior)
        pack["config"] = CFG
        file = path/f"fold_{year}.joblib"
        joblib.dump(pack,file,compress=3)
        replay = joblib.load(file)
        features = test[FEATURES].copy()
        predictions,c = predict(pack,features)
        again,_ = predict(replay,features)
        for k in VARIANTS:
            np.testing.assert_allclose(predictions[k],again[k],rtol=0,atol=1e-12)
        x = test[INFO].join(c)
        x["protocol"] = protocol(x)
        x["fitted_before"] = freeze
        x["last_train"] = pack["last_train"]
        x["actual_home"],x["actual_away"] = x.home_score,x.away_score
        for key in ["Ridge","HGB"]:
            x[[key.lower()+"_home",key.lower()+"_away"]] = predictions[key][:,:2]
        if year==2026:
            # Production kept its 2025 freeze. Distinguish that comparison from the W2 refit.
            prod = components(test,parameters())
            tt,mm = prod.base_total.to_numpy(),prod.base_margin.to_numpy()
            predictions["Deployed"] = np.column_stack([(tt+mm)/2,(tt-mm)/2,prod.base_p])
            for j,row in enumerate(test.to_dict("records")):
                row["total_line"],row["margin_line"] = row["pre_total"],row["pre_margin"]
                v = project(row,row["legacy_home"],row["legacy_away"],parameters())[:3]
                np.testing.assert_allclose(v,predictions["Deployed"][j],atol=1e-10,rtol=0)
        for k,arr in predictions.items():
            x[k+"_total"] = arr[:,0]+arr[:,1]
            x[k+"_margin"] = arr[:,0]-arr[:,1]
            x[k+"_p"] = arr[:,2]
            if year>=2023:
                # The deployed scorer has no native intervals. Use the paired v2 error archive.
                lo,hi = pack["intervals"]["A" if k=="Deployed" else k]
                f = x[INFO+["protocol","cluster","p_stable","p_even","p_gap","certainty","atypical",
                            "pc1","pc2","adaptive_hgb_share","learned_share_total","learned_share_margin",
                            "fitted_before","last_train"]].copy()
                f["model"] = k
                if k=="Deployed":
                    f["last_train"] = train.loc[train.season.le(2025),"kickoff_utc"].max()
                    f["fitted_before"] = pd.Timestamp("2026-04-01",tz="UTC")
                f[["pred_home","pred_away","p_home"]] = arr
                f["pred_total"] = arr[:,0]+arr[:,1]
                f["pred_margin"] = arr[:,0]-arr[:,1]
                f["lo80"],f["hi80"] = f.pred_total+lo,f.pred_total+hi
                records.append(f)
        hist.append(x)
        meta = {k:pack[k] for k in ["train_rows","sports_rows","error_rows","last_train","fitted_before"]}
        fits.append(dict(year=year,**meta,model_hash=digest(file),core=pack["core"],adjust=pack["adjust"],
                         intervals=pack["intervals"],adaptive=pack["adaptive"],gate_order=pack["gate"]["order"],
                         pca_explained=pack["gate"]["pca"].explained_variance_ratio_,n_test=len(test)))
        print(year,meta, [round(pack["adjust"][n]["blend"] or 0,4) for n in HEADS],flush=True)
    return pd.concat(records,ignore_index=True),pd.concat(hist),fits


def dump(path,data):
    path.write_text(json.dumps(data,indent=2,default=lambda x:x.tolist() if hasattr(x,"tolist") else str(x),
                               allow_nan=False)+"\n")


def run(folder,out):
    require(not out.exists() or not any(out.iterdir()), "Use a fresh output directory to preserve prior runs")
    out.mkdir(parents=True,exist_ok=True)
    files = {str(f.relative_to(folder)):digest(f) for f in sorted(folder.rglob("*")) if f.is_file()}
    proof = check_archive(folder)
    df = load(folder)
    forecasts,history,folds = generate(folder,out,df)
    records = forecasts.loc[forecasts.total.notna()].copy()
    records.to_csv(out/"predictions.csv",index=False)
    history.loc[history.total.notna()].to_csv(out/"out_of_fold.csv",index=False)
    # Save no actuals and never overwrite a prediction lock.
    shadow = forecasts[forecasts.protocol=="prospective"].drop(columns=["home_score","away_score","total","margin","home_win"])
    require(shadow.week.eq(16).all() and shadow.game_id.nunique()==16 and (shadow.kickoff_utc>NOW).all(),"Invalid prospective slate")
    with (out/"week16_lock.csv").open("x") as stream:
        shadow.to_csv(stream,index=False)
    features = df[["game_id",*KEY,"kickoff_utc","cutoff","observed","commit",*FEATURES]].copy()
    features.to_csv(out/"features.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    stamp = pd.Timestamp.now(tz="UTC")
    dump(out/"manifest.json",dict(protocol=CFG,tuning=TUNING,folds=folds,files=files,
        sha256_protocol=digest(HERE/"protocol.json"),max_locked_reproduction_difference=proof,
        production_parameter_hash=digest(ROOT/"backend/models/matchup_scores.json"),
        frozen_training_sha256=parameters()["training_sha256"],lock_sha256=digest(out/"week16_lock.csv"),
        generated_at_utc=stamp,simulation_feed_timestamp=NOW,outputs={f.name:digest(f) for f in out.glob("*.csv*")},
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,
        scipy=scipy.__version__,joblib=joblib.__version__))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.data,args.out)
