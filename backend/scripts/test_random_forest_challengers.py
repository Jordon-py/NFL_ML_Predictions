"""Fixed random-forest challengers using the same inputs and game IDs as the shadow tests."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from backend.scripts.adaptive_score_shadow import LAG, errors, predictor_frame
from backend.scripts.baseline_enhanced_models import load_blocks, score_metrics, score_target, win_metrics
from backend.scripts.benchmark_forecasts import SPORT_FEATURES
from backend.scripts.build_enhanced_dataset import FEATURES
from backend.scripts.optimize_enhanced_scores import paired_block_interval
from backend.scripts.replay_saved_bundle import add_key
from backend.utils.experiment_ledger import append_results, run_metadata

VARIANTS = {"regularized": {"max_depth":5,"min_samples_leaf":24},
            "deeper": {"max_depth":10,"min_samples_leaf":8}}


def strict_replay(data, paired):
    lookup = data.set_index("game_id",verify_integrity=True)
    if paired.game_id.duplicated().any():
        raise ValueError("Duplicate replay rows")
    block = lookup.loc[paired.game_id.to_numpy()].reset_index()
    if not block.season.to_numpy().tolist() == paired.season.to_numpy().tolist():
        raise ValueError("Season mismatch")
    return block


def run(data, columns, paired, kind, digest):
    report,rows={},[]
    for year, cohort in paired.groupby("season"):
        retained = strict_replay(data,cohort)
        test=retained
        train=data.loc[data.season.lt(year)&(data.kickoff_utc+LAG<=test.feature_cutoff_utc.min())]
        yr=score_target(train)
        decisive=train.home_win.isin([0,1])
        X = predictor_frame(train,columns)
        Z = predictor_frame(test,columns)
        y=cohort[["actual_home","actual_away"]].to_numpy()
        if kind=="enhanced" and not np.array_equal(y,score_target(test)):
            raise ValueError("Enhanced outcomes do not align")
        scores={k:cohort[[k+"_home",k+"_away"]].to_numpy()
                for k in ("ridge","hgb","fixed","adaptive","saved_v1") if k+"_home" in cohort}
        wins={"logistic":cohort.logistic.to_numpy()}
        if "saved_v1_probability" in cohort:
            wins["saved_v1"]=cohort.saved_v1_probability.to_numpy()
        for label,config in VARIANTS.items():
            props=dict(n_estimators=240,max_features=.75,random_state=42,n_jobs=2,**config)
            rs=make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(**props))
            rc=make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(**props))
            tag="rf_"+label
            scores[tag]=np.clip(rs.fit(X,yr).predict(Z),0,60)
            wins[tag]=rc.fit(X.loc[decisive],train.home_win.loc[decisive].astype(int)).predict_proba(Z)[:,1]
        weeks=pd.to_datetime(cohort.kickoff_utc,utc=True).dt.strftime("%G-%V").to_numpy()
        win=cohort.home_win.to_numpy()
        meta=run_metadata(digest,{"train":{"seasons":sorted(map(int,train.season.unique()))},
             "validation":{"seasons":[]},"holdout":{"seasons":[int(year)]}},
             run_id=f"rf-{kind}-{digest[:8]}-{year}")
        for segment, m in (("all",np.ones(len(cohort),dtype=bool)),("close",cohort.close.to_numpy(dtype=bool))):
            if not m.any():
                continue
            wm=m&np.isin(win,[0,1]); yw=win[wm].astype(int)
            rep=report[f"{year}_{segment}"]={"games":int(m.sum()),"decisive":int(wm.sum()),
                "scores":{k:score_metrics(y[m],v[m]) for k,v in scores.items()},
                "winners":{k:win_metrics(yw,v[wm]) for k,v in wins.items()}}
            err={k:errors(y[m],v[m]) for k,v in scores.items()}
            eps=1e-12
            def winerrors(p):
                p=p[wm]
                return {"brier": (p-yw)**2, "log_loss": -np.log(np.clip(np.where(yw,p,1-p),eps,1.)),
                        "accuracy": ((p>=.5)==yw).astype(float)}
            werr={k:winerrors(p) for k,p in wins.items()}
            refs=("saved_v1","ridge","hgb","adaptive")
            rep["score_intervals"]={k:{ref:{metric:paired_block_interval(weeks[m],err[k][metric],err[ref][metric])
                    for metric in err[k]} for ref in refs if ref in err}
                    for k in scores if k.startswith("rf_")}
            rep["winner_intervals"]={k:{ref:{metric:paired_block_interval(weeks[wm],werr[k][metric],werr[ref][metric])
                   for metric in werr[k]} for ref in ("logistic","saved_v1") if ref in wins}
                    for k in wins if k.startswith("rf_")}
            for k in (k for k in scores if k.startswith("rf_")):
                config=json.dumps(VARIANTS[k.removeprefix("rf_")],sort_keys=True)
                common=dict(meta,configuration=f"240 trees; max_features=.75; seed=42; {config}",
                            split="walk_forward",segment=f"{kind}/{year}/{segment}",status="evaluated")
                rows.append(dict(common,model=k+"_scores",games=int(m.sum()),**rep["scores"][k]))
                rows.append(dict(common,model=k+"_winner",games=int(wm.sum()),**rep["winners"][k]))
    return report,rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("enhanced","legacy","comparison","csv","report"):
        p.add_argument("--"+f,required=True,type=Path)
    a=p.parse_args()
    blocks,digest=load_blocks(a.enhanced,a.enhanced.with_name(a.enhanced.stem+"_manifest.json"))
    data=pd.concat(blocks.values())
    data["feature_cutoff_utc"]=pd.to_datetime(data.feature_cutoff_utc,utc=True)
    oof=pd.read_csv(a.comparison/"oof_predictions.csv")
    old=pd.read_csv(a.legacy,low_memory=False)
    meta=add_key(data)[["kickoff_utc","feature_cutoff_utc"]]
    legacy=add_key(old).join(meta,validate="one_to_one").reset_index(drop=True)
    lp=pd.read_csv(a.comparison/"legacy_pairs.csv")
    with threadpool_limits(limits=1):
        e,er=run(data,FEATURES,oof[oof.season>=2023],"enhanced",digest)
        l,lr=run(legacy,SPORT_FEATURES,lp,"legacy",hashlib.sha256(a.legacy.read_bytes()).hexdigest())
    a.report.write_text(json.dumps({"enhanced":e,"legacy":l},indent=2,allow_nan=False)+"\n")
    append_results(a.csv,er+lr)


if __name__=="__main__":
    main()
