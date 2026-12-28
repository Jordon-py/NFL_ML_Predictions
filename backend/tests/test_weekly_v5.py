
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from backend.research.forward_lab import verified
from backend.scripts import train_weekly_v5 as weekly
from backend.services import verified_matchup as vm


def test_seed_reproduces_frozen_v5():
    train, bank, _ = weekly.seed()
    with threadpool_limits(limits=1):
        model = verified.fit(train, bank, verified.AS_OF)
    production = vm.parameters()
    assert model["fit_games"] == 4602
    assert model["error_games"] == 1900
    for head in ("margin","total"):
        np.testing.assert_allclose(list(model[head]["weights"].values()),
                                   list(production[head]["weights"].values()), atol=1e-10)
        for k in ("blend","qb","intercept"):
            assert model[head][k] == pytest.approx(production[head][k],abs=1e-10)
    for k in ("team_slope","logit_slope","bands","noise_centers"):
        np.testing.assert_allclose(model[k],production[k],atol=1e-10)


def test_new_labels_require_matching_independent_final():
    kick = pd.Timestamp("2026-12-29T01:15:00Z")
    games = pd.DataFrame([dict(game_id="test",season=2026,week=16,game_type="REG",
                               home_team="DET",away_team="NYG",kickoff_utc=kick,
                               home_score=24,away_score=17)])
    raw = pd.DataFrame({"espn":[123]})
    train = games.iloc[:0]
    event = {"id":"123","date":kick.isoformat(),
             "status":{"type":{"name":"STATUS_FINAL","completed":True}},
             "competitions":[{"competitors":[
                 {"homeAway":"home","team":{"abbreviation":"DET"},"score":"24"},
                 {"homeAway":"away","team":{"abbreviation":"NYG"},"score":"17"}]}]}
    loader = lambda *args: {"123":event}
    assert weekly.verify_new(raw,games,train,kick+pd.Timedelta(hours=23),loader).empty
    assert len(weekly.verify_new(raw,games,train,kick+pd.Timedelta(hours=25),loader))==1
    event["status"]["type"]["completed"]=False
    with pytest.raises(ValueError,match="final not confirmed"):
        weekly.verify_new(raw,games,train,kick+pd.Timedelta(hours=25),loader)
    event["status"]["type"]["completed"]=True
    event["competitions"][0]["competitors"][0]["score"]="25"
    with pytest.raises(ValueError,match="final mismatch"):
        weekly.verify_new(raw,games,train,kick+pd.Timedelta(hours=25),loader)


def test_archive_rejects_late_capture():
    kick=pd.Timestamp("2027-01-03T18:00:00Z")
    row={k:1.0 for k in weekly.CAPTURE_FIELDS}
    row.update(game_id="new",kickoff_utc=kick,cutoff=kick-pd.Timedelta(hours=1),
               observed=kick-pd.Timedelta(hours=2),fitted_before=kick-pd.Timedelta(hours=3),
               last_train=kick-pd.Timedelta(days=3))
    archive=pd.DataFrame([row],columns=weekly.CAPTURE_FIELDS)
    assert len(weekly.validate_archive(archive,kick))==1
    archive["observed"]=kick
    with pytest.raises(ValueError, match="Late"):
        weekly.validate_archive(archive,kick+pd.Timedelta(days=1))


def test_candidate_cannot_write_into_serving_models():
    with pytest.raises(ValueError,match="offline output"):
        weekly.run(None,pd.Timestamp("2027-01-04T06:00Z"),weekly.ROOT/"models"/"candidate")


def test_prospective_grade_only_after_maturity():
    train, bank, _ = weekly.seed()
    kick = pd.Timestamp("2027-01-03T18:00:00Z")
    r = bank.iloc[-1].to_dict()
    r.update(game_id="new",season=2026,week=17,home_team="DET",away_team="NYG",
             kickoff_utc=kick,cutoff=kick-pd.Timedelta(hours=2),
             observed=kick-pd.Timedelta(hours=2),fitted_before=kick-pd.Timedelta(hours=3),
             last_train=kick-pd.Timedelta(days=3),close=True,
             candidate_h=24.,candidate_a=17.,candidate_p=.7,candidate_lo=27.,candidate_hi=57.,
             reference_h=23.,reference_a=20.,reference_p=.6,reference_lo=26.,reference_hi=60.,
             candidate_sha256="candidate",reference_sha256="reference")
    capture=pd.DataFrame([r],columns=weekly.CAPTURE_FIELDS)
    label = {k:r[k] for k in weekly.IDENTITY}
    label.update(home_score=24,away_score=17,home_win=1.,total=41.,margin=7.,block=202617,
                 env=r["env"],mismatch=r["mismatch"],change=r["change"])
    labels=pd.concat([train,pd.DataFrame([label])],ignore_index=True)
    unchanged, report=weekly.grade(capture,labels,bank,kick+pd.Timedelta(hours=23))
    assert len(unchanged)==1900 and report["games"]==0
    grown, report=weekly.grade(capture,labels,bank,kick+pd.Timedelta(hours=25))
    assert len(grown)==1901 and report["games"]==1
    assert report["candidate"]["team_mae"]==0 and report["reference"]["team_mae"]==2
    grown_again,_=weekly.grade(capture,labels,grown,kick+pd.Timedelta(hours=25))
    assert len(grown_again)==1901
