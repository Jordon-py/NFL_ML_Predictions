"""Offline regression checks. Set NFL_LAB_ROOT to test the supplied run archive as well."""
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from .baseline import select
from .checks import grade, independent
from .evaluate import bootstrap, losses, summarize
from .inputs import LAG, NOW, digest, load, pregame, qb_state
from .models import FEATURES, VARIANTS, fit_models, gate_eval, gate_fit, predict
from .train import run


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(scope="module")
def root():
    if "NFL_LAB_ROOT" not in os.environ:
        pytest.skip("Set NFL_LAB_ROOT for offline integration checks")
    return Path(os.environ["NFL_LAB_ROOT"]).resolve()


@pytest.fixture(scope="module")
def df(root):
    return load(root/"data")


def test_feature_boundary():
    forbidden={"home_score","away_score","home_win","margin","total","spread_line","total_line",
               "margin_line","home_qb_id","away_qb_id","actual_home","actual_away","error_group"}
    assert not forbidden.intersection(FEATURES)
    assert len(FEATURES)==len(set(FEATURES))


def test_qb_inputs_use_only_released_starters():
    start=pd.Timestamp("2024-01-01T00:00Z")
    data=pd.DataFrame([dict(kickoff_utc=start+pd.Timedelta(days=i), cutoff=start+pd.Timedelta(days=i,hours=-1),
        home_team="SEA",away_team="DAL",home_qb_id="q1",away_qb_id="q2",pre_home_qb_id="q3",
        pre_away_qb_id="q2",total=34,game_id=str(i)) for i in [0,1,7]])
    results=qb_state(data)
    assert not results.qb_known.iloc[1] and results.home_shock.iloc[2]==1.
    changed=data.copy()
    changed.loc[2,"home_qb_id"]="q3"
    pd.testing.assert_frame_equal(results,qb_state(changed))
    changed.loc[2,"pre_home_qb_id"]=np.nan
    assert qb_state(changed).home_shock.iloc[2]==0.


def test_score_rules_and_tie():
    f=pd.DataFrame(dict(home_score=[20,10],away_score=[20,9],total=[40,19],margin=[0,1],home_win=[np.nan,1.],
        pred_home=[20,10],pred_away=[20,10],pred_total=[40,20],pred_margin=[0,0],close=[True,True],
        p_home=[.2,.7],lo80=[30,20],hi80=[50,30],block=[1,2]))
    assert losses(f).interval_score.tolist()==[20,20]
    s=summarize(f)
    assert s["decisive"]==1 and s["accuracy"]==1 and s["team_mae"]==.25
    assert s["brier"]==pytest.approx(.09) and s["ece"]==pytest.approx(.3)
    assert s["team_rmse"]==pytest.approx(.5) and s["coverage"]==.5


def test_do_not_overwrite(tmp_path):
    (tmp_path/"week16_lock.csv").write_text("original")
    with pytest.raises(ValueError,match="fresh output"):
        run(tmp_path,tmp_path)
    assert (tmp_path/"week16_lock.csv").read_text()=="original"


def test_commit_timestamp_and_no_target_final(root, tmp_path):
    route=tmp_path/"asof"
    route.mkdir()
    item=json.loads((root/"data/asof/2026_04.json").read_text())
    item["asof"]="2027-01-01T00:00:00Z"
    (route/"test.json").write_text(json.dumps(item))
    with pytest.raises(ValueError,match="Late snapshot"):
        pregame(tmp_path,None,None)
    parts=item["rows"][0].split(",")
    parts[8]="51"
    item["rows"][0]=",".join(parts)
    (route/"test.json").write_text(json.dumps(item))
    with pytest.raises(ValueError,match="contains scores"):
        pregame(tmp_path,None,None)


def test_safe_windows_and_maturity(df):
    train,test,cutoff=select(df,2026)
    assert train.kickoff_utc.max()+LAG<cutoff and len(train)==4395
    assert test.week.min()==3 and train.query("season==2026").week.max()==2
    assert (test.observed<=test.cutoff).all()
    assert len(test.query("week<=14"))==176 and test.query("week<=14").home_win.count()==175
    for year in range(2020,2027):
        a,b,_=select(df,year)
        assert a.kickoff_utc.max()+LAG<b.cutoff.min()
        assert not set(a.game_id)&set(b.game_id)


def test_future_markets_outcomes_cannot_affect_predict(df,root):
    f=joblib.load(root/"output/models/fold_2026.joblib")
    _,g,_=select(df,2026)
    original=predict(f,g)[0]
    altered=g.assign(home_score=-105,away_score=150,margin_line=29,total_line=75,total=200,home_win=1)
    for k,v in predict(f,altered)[0].items():
        np.testing.assert_array_equal(original[k],v)


def test_missing_prices_return_to_team_component(df,root):
    pack=joblib.load(root/"output/models/fold_2026.joblib")
    _,g,_=select(df,2026)
    blind=g.iloc[:10].assign(pre_total=np.nan,pre_margin=np.nan)
    pred,c=predict(pack,blind)
    np.testing.assert_allclose(pred["A"],pred["B"])
    np.testing.assert_allclose(pred["Reference"],pred["A"])
    np.testing.assert_allclose(pred["A"][:,0]+pred["A"][:,1],c.team_total)


def test_fold_gate_and_scaler_do_not_see_holdout(df,root):
    tr,g,_=select(df,2026)
    pack=joblib.load(root/"output/models/fold_2026.joblib")
    other=gate_fit(tr)
    np.testing.assert_allclose(other["scaler"].mean_,pack["gate"]["scaler"].mean_)
    p,c,_=gate_eval(other,g)
    assert np.allclose(p.sum(1),1.) and ((0<=c)&(c<=1)).all()
    np.testing.assert_allclose(other["gmm"].means_,pack["gate"]["gmm"].means_)
    assert pack["gate"]["scaler"].n_samples_seen_==len(tr)


def test_scope_guards(df):
    tr,g,freeze=select(df,2026)
    with pytest.raises(ValueError,match="Training crosses"):
        fit_models(g,pd.DataFrame(),freeze)
    with pytest.raises(ValueError,match="Unsafe prior errors"):
        fit_models(tr,g,freeze)


def test_frozen_bundle_and_saved_results(root,df):
    out=root/"output"
    manifest=json.loads((out/"manifest.json").read_text())
    for filename,sha in manifest["outputs"].items():
        assert digest(out/filename)==sha
    for filename,sha in manifest["files"].items():
        assert digest(root/"data"/filename)==sha
    for fold in manifest["folds"]:
        assert digest(out/"models"/('fold_%d.joblib'%fold["year"]))==fold["model_hash"]
    assert manifest["max_locked_reproduction_difference"]<1e-7
    raw=pd.read_csv(out/"predictions.csv")
    assert raw.total.notna().all() and not raw.duplicated(["game_id","model"]).any()
    for label,n in [("historical",855),("replication",176),("partial",15)]:
        d=raw[raw.protocol==label]
        assert d.game_id.nunique()==n and d.groupby("model").size().eq(n).all()
    assert independent(out)["max_difference"]<1e-10


def test_empirical_interval_and_week_pairing(root):
    out=root/"output"
    prev=pd.read_csv(out/"out_of_fold.csv").query("season < 2026")
    test=pd.read_csv(out/"predictions.csv").query("protocol == 'replication'")
    for name in VARIANTS:
        interval=np.quantile(prev.total-prev[name+"_total"],[.1,.9])
        t=test[test.model==name]
        assert np.allclose(t.lo80-t.pred_total,interval[0]) and np.allclose(t.hi80-t.pred_total,interval[1])
    a=test[test.model=="A"]
    pair=pd.concat([a,a.assign(model="B")],ignore_index=True)
    deltas=bootstrap(pair,n=100)
    assert (deltas[["delta","delta_low","delta_high"]]==0).all().all()
    with pytest.raises(ValueError,match="Unpaired"):
        bootstrap(pair.iloc[:-1],n=100)


def test_prospective_grading_guards(root,tmp_path):
    out=root/"output"
    lock=pd.read_csv(out/"week16_lock.csv")
    assert "home_score" not in lock and lock.game_id.nunique()==16
    assert pd.to_datetime(lock.kickoff_utc,utc=True).min()>NOW
    with pytest.raises(ValueError,match="matured"):
        grade(out,root/"data/games.csv",NOW,tmp_path/"wrong.csv")
    (tmp_path/"week16_lock.csv").write_text("changed")
    (tmp_path/"manifest.json").write_bytes((out/"manifest.json").read_bytes())
    with pytest.raises(ValueError,match="Changed forecast"):
        grade(tmp_path,root/"data/games.csv",NOW,tmp_path/"wrong.csv")
    assert not (tmp_path/"wrong.csv").exists()


def test_contextual_model_reproduction_and_cutoffs(root):
    from . import contextual as ctx
    from backend.services import contextual_matchup as cm
    bank = ctx.history(root)
    model = ctx.fit(bank, ctx.HOLDOUT)
    assert model == cm.parameters()
    assert model["through_block"] == 202614
    with pytest.raises(ValueError, match="Unreleased label"):
        ctx.fit(bank, bank.kickoff_utc.max() + LAG)
    contaminated = bank.copy()
    contaminated.loc[0,"last_train"] = contaminated.loc[0,"cutoff"]
    with pytest.raises(ValueError, match="Invalid source cutoff"):
        ctx.fit(contaminated,ctx.HOLDOUT)
    with pytest.raises(ValueError, match="pregame"):
        ctx.apply(model,bank[ctx.INPUTS+["total"]])


def test_contextual_held_out_parity(root):
    from . import contextual as ctx
    from backend.services import contextual_matchup as cm
    bank = ctx.history(root)
    for year in (2023,2024,2025,2026):
        test = bank.loc[bank.season.eq(year)]
        train = bank.loc[bank.season.lt(year)]
        model = ctx.fit(train,test.cutoff.min())
        probs, shifts = ctx.apply(model,test[ctx.INPUTS])
        for i, r in enumerate(test.itertuples()):
            projected = cm.calibrated(r.E_p,r.E_margin,
                dict(total=r.team_total,margin=r.team_margin),dict(model,blend=1.))
            assert projected == pytest.approx(probs[i], abs=1e-12)
            assert cm.retrieve(r.E_margin,model) == pytest.approx(shifts[i],abs=1e-12)
            assert cm.retrieve(-r.E_margin,model) == pytest.approx(shifts[i],abs=1e-12)
