"""Release checks for the partial-week model and late-feed boundaries."""
import asyncio
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.services import matchup_runtime as rt, verified_matchup as vm
from backend.services.matchup_scores import LEAD, replay, schedule_frame
from backend.research.forward_lab.verified import AS_OF, robust_share, slope, verify_results
from backend.tests.test_forward_matchup import BASE, frozen
from backend.tests.test_matchup_scores import schedule
from scripts.verify_production_release import check_verified


def test_final_ledger_matches_model():
    root = Path(__file__).resolve().parents[2]
    report = json.loads((root/"docs/matchup-v5-validation.json").read_text())
    path = root/"backend/data/datasets/verified_w15_w16.csv"
    assert report["verified_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["artifact_sha256"] == vm.EXPECTED
    ledger = pd.read_csv(path,parse_dates=["kickoff_utc"])
    assert ledger.game_id.is_unique and ledger.espn.is_unique
    assert ledger.week.value_counts().to_dict() == {15:16,16:15}
    assert "2026_16_NYG_DET" not in set(ledger.game_id)
    assert ledger.home_score.eq(ledger.away_score).sum() == 1
    model = vm.parameters()
    assert ledger.kickoff_utc.max() == pd.Timestamp(model["last_training_kickoff"])
    assert model["fit_games"] == 4571 + len(ledger)
    assert model["context"]["games"] == 1869 + len(ledger)


def test_feed_disagreement_rejected():
    games, events = [], []
    for i in range(32):
        week = 15 + i//16
        team = "ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC".split()[i%16]
        games.append(dict(game_id=str(i), espn=i, season=2026, week=week, game_type="REG",
                          gameday="2026-12-20", gametime="13:00", location="Home",
                          home_team=team,away_team="LV",home_score=10,away_score=7))
        teams = [dict(homeAway=s, team=dict(abbreviation=t), score=p)
                 for s,t,p in [("home",team,10),("away","LV",7)]]
        events.append(dict(id=i,date="2026-12-20T18:00Z",competitions=[dict(competitors=teams)],
                           status=dict(type=dict(completed=True,name="STATUS_FINAL"))))
    raw = pd.DataFrame(games)
    assert len(verify_results(raw,events,AS_OF)) == 32
    events[0]["competitions"][0]["competitors"][0]["score"] = 11
    with pytest.raises(ValueError,match="score mismatch"):
        verify_results(raw,events,AS_OF)
    events[0]["status"]["type"]["completed"] = False
    with pytest.raises(ValueError,match="Unconfirmed"):
        verify_results(raw,events,AS_OF)


def test_noise_is_lagged_and_intervals_follow_corrected_total():
    raw = schedule()
    def noise():
        return replay(schedule_frame(raw),AS_OF,include_noise=True).total_noise
    before = noise()
    raw.loc[1:,"home_score"] = 50
    after = noise()
    assert before[:2].equals(after[:2]) and before[2] != after[2]
    low, high = [vm.project(dict(frozen(),total_noise=v),*BASE) for v in (8.,14.)]
    assert low[:3] == high[:3]
    for result, band in zip([low,high],vm.parameters()["bands"]):
        assert np.array(result[3]["total_interval_80"]) - sum(result[:2]) == pytest.approx(band)
    assert low[:3] == pytest.approx((15.826248757538119,22.320746605860176,.2729545082580961))


def test_late_cache_and_rollback(monkeypatch):
    key = (2026,16,"DET","NYG")
    row = dict(frozen(),kickoff_utc=pd.Timestamp.now(tz="UTC")+pd.Timedelta(days=1), total_noise=11.)
    monkeypatch.setattr(rt,"current_rows",lambda:{key:row})
    def pick(mode):
        monkeypatch.setenv("NFL_MATCHUP_SCORES",mode)
        return asyncio.run(rt.adjust(*key,*BASE))[3]
    assert pick("1")["version"] == "matchup-v5"
    assert pick("v4")["version"] == "matchup-v4"
    row["kickoff_utc"] = pd.Timestamp.now(tz="UTC")+pd.Timedelta(minutes=30)
    for mode in ("1","v4","v3","v2","v1"):
        result = pick(mode)
        assert result["spread_line_share"] == result["total_line_share"] == 0
        assert not result.get("pregame_qb_pair")
    assert row["forward"]["timely"]  # The shared cache is immutable.
    assert not rt.cache_valid({"explanation_fields":{"matchup":{"valid_until":"2020-01-01T00:00Z"}}})
    assert not vm.eligible(dict(row,kickoff_utc=AS_OF+LEAD),vm.parameters())
    assert vm.eligible(dict(row,kickoff_utc=AS_OF+LEAD+pd.Timedelta(seconds=1)),vm.parameters())


def test_outlier_influence_and_tie_exclusion():
    assert robust_share([2]*100+[3],[1]*100+[50]) == pytest.approx(
        robust_share([2]*100+[3],[1]*100+[100]))
    prior = pd.DataFrame(dict(margin=[2.,-3.,4.,-4.],home_win=[1.,1.,1.,0.]))
    tied = pd.concat([prior,pd.DataFrame(dict(margin=[90.],home_win=[np.nan]))])
    assert slope(prior,"margin") == slope(tied,"margin")


def test_verified_probe_and_checksum(monkeypatch,tmp_path):
    monkeypatch.delenv("NFL_MATCHUP_SCORES",raising=False)
    slate = [dict(game_id=str(i),prediction_source="v1+matchup-v5") for i in range(16)]
    def read(_):
        return dict(matchup_scorer=rt.scorer_status(),favorites=slate)
    assert check_verified(read)["v5_games"] == 16
    slate[0]["prediction_source"] = "v1+matchup-v4"
    with pytest.raises(ValueError,match="mixed"):
        check_verified(read)
    bad = tmp_path/"corrupt.json"
    bad.write_bytes(vm.FILE.read_bytes()+b" ")
    monkeypatch.setattr(vm,"FILE",bad)
    vm.parameters.cache_clear()
    assert rt.scorer_status()["configured"] == "matchup-v4"
    with pytest.raises(ValueError,match="incorrect"):
        check_verified(read)
