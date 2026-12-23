"""Week 14 production parity, cutoff enforcement and rollback."""
import asyncio

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from backend.services import api_runtime as svc, forward_matchup as fm, matchup_runtime as rt
from scripts.verify_production_release import check_forward

KEY = (2026, 16, "PHI", "HOU")
BASE = (21.595123579441747, 22.595123579441747)


def frozen():
    # As-of features only. The expected outputs were exported by the offline fit.
    return dict(cutoff=pd.Timestamp('2026-12-21T20:35:19Z'), home_games=14, away_games=14,
                off_sum=-3.989058754214369, allowed_sum=-.8786013710831975,
                fast_off_sum=-7.345773080495392, fast_allowed_sum=.8286749922722914,
                off_edge=-3.0756514852674206, def_edge=-3.7707763754210912,
                fast_off_edge=-.8495110087123132, fast_def_edge=-9.655940108541682,
                rest_edge=.8333333333333339, rest_sum=-4.5625, neutral=0, late=1, playoff=0,
                elo_edge=-29.31422023117397, strength_gap=29.31422023117397,
                league=22.97963178976789, prior_depth=14, prior_available=True,
                prior_total_sum=-3.8474589730245716, prior_margin_edge=-10.131680296901916,
                total_line=36.5, margin_line=-7.,
                forward=dict(qb_total=0., qb_margin=0., timely=True, qb_pair_known=True))


def test_export_matches_fitted_week14_model():
    h,a,p,d = fm.project(frozen(), *BASE)
    assert (h,a,p,*d["total_interval_80"]) == pytest.approx(
        (15.62312130944718,22.088367122332727,.2758742426466057,
         22.37880405862175,55.34541025340121), abs=1e-10)
    assert d["fit_games"] == 4571 and d["trained_through_week"] == 14
    assert d["artifact_sha256"] == fm.EXPECTED


def test_prior_starters_lag_and_late_lines_are_excluded():
    now = frozen()["cutoff"]
    def context(delta):
        games = pd.DataFrame([
            dict(game_id="prior",season=2026,week=15,kickoff_utc=now-delta,home_team="PHI",
                 away_team="HOU",home_qb_id="a",away_qb_id="b",home_score=21,away_score=9),
            dict(game_id="next",season=2026,week=16,kickoff_utc=now+pd.Timedelta(hours=4),
                 home_team="PHI",away_team="HOU",home_qb_id="c",away_qb_id="b")])
        return fm.attach_context({KEY:frozen()}, games, now)[KEY]
    assert context(fm.LAG)["forward"]["qb_total"] == 0
    row = context(fm.LAG + pd.Timedelta(seconds=1))
    assert row["forward"]["qb_total"] == row["forward"]["qb_margin"] == 1
    row["forward"].update(timely=False, qb_total=0, qb_margin=0)
    assert fm.project(row,*BASE)[:3] == fm.project(dict(row,total_line=70.,margin_line=20.),*BASE)[:3]


def test_eligibility_checksum_and_rollback(monkeypatch,tmp_path):
    past = (2026,14,"PHI","HOU")
    monkeypatch.setattr(rt,"current_rows",lambda:{KEY:frozen(), past:frozen()})
    monkeypatch.delenv("NFL_MATCHUP_SCORES",raising=False)
    def version(key):
        return asyncio.run(rt.adjust(*key,*BASE))[3]["version"]
    assert version(past) == "matchup-v2"
    assert version(KEY) == "matchup-v4"
    monkeypatch.setenv("NFL_MATCHUP_SCORES","v3")
    assert version(KEY) == fm.VERSION
    monkeypatch.setenv("NFL_MATCHUP_SCORES","v2")
    assert version(KEY) == "matchup-v2"
    monkeypatch.setenv("NFL_MATCHUP_SCORES","1")
    bad = tmp_path/"bad.json"
    bad.write_bytes(fm.FILE.read_bytes()+b" ")
    monkeypatch.setattr(fm,"FILE",bad)
    fm.parameters.cache_clear()
    with pytest.raises(ValueError,match="checksum"):
        fm.parameters()
    assert not rt.scorer_status()["forward_enabled"]
    assert version(KEY) == "matchup-v2"


def test_live_routes_and_read_only_deployment_probe(monkeypatch):
    from backend import main
    monkeypatch.setenv("NFL_MATCHUP_SCORES","1")
    state = main.AppState()
    for module in (main,svc):
        monkeypatch.setattr(module,"state",state)
        monkeypatch.setattr(module,"PREDICT_CACHE_TTL_SEC",0)
    monkeypatch.setattr(svc,"EXPERT_PREDICTION_ENABLED",False)
    state._load_dataset()
    state._load_models()
    body = dict(zip(fm.KEY, KEY))
    monkeypatch.setattr(rt,"current_rows",lambda:{KEY:frozen()})
    monkeypatch.setattr(svc,"_schedule_response",lambda **kw:[body])
    monkeypatch.setattr(svc,"_persist_prediction_for_request",lambda *_:pytest.fail("unexpected write"))
    client = TestClient(main.app)
    pick = client.post("/predict/preview",json=body).json()
    assert pick["prediction_source"].endswith("+matchup-v4")
    assert pick["explanation_fields"]["matchup"]["trained_through_week"] == 14
    result = check_forward(lambda path:client.get(path).json(), probe=True)
    assert result["v4_games"] == result["games"] == 1
    with pytest.raises(ValueError,match="Week 14"):
        check_forward(lambda path: {"matchup_scorer":dict(rt.scorer_status(),through_week=15)})

    class Coach:
        async def respond(self, question, facts, **kwargs):
            assert facts["favorite"] == "HOU"
            return {"ok": True, "host": "https://ollama.com", "model": "fixture",
                    "content": "Houston has the advantage."}

    monkeypatch.setattr(svc, "_nfl_agent", Coach())
    answer = client.post("/premium/chat", json={
        "message": "Houston Texans at Philadelphia Eagles", "season": 2026, "week": 16
    }).json()
    assert answer["used_llm"]
    for key in ("home_team", "away_team", "home_score", "away_score", "home_win_probability",
                "away_win_probability", "predicted_winner", "prediction_source"):
        assert answer["prediction"][key] == pick[key]


def test_contextual_preserves_direction_and_quantiles():
    from backend.services import contextual_matchup as cm
    row = frozen()
    h0,a0,p0,d0 = fm.project(row, *BASE)
    h,a,p,d = cm.project(row, *BASE)
    assert (h,a,p) == pytest.approx((15.888279733051615,22.353525545937163,.2771520330700387),abs=1e-11)
    assert h-a == pytest.approx(h0-a0)
    assert h+a-h0-a0 == pytest.approx(d["total_correction"])
    assert (p0 < .5) == (p < .5) == (h < a)
    assert d["total_interval_80"] == d0["total_interval_80"]
    assert d["adaptive_temperature"] and d["artifact_sha256"] == cm.EXPECTED
    assert d["parent_sha256"] == fm.EXPECTED


def test_late_or_absent_prices_skip_new_calibrator():
    from backend.services import contextual_matchup as cm
    for late in (True, False):
        row = frozen()
        if late:
            row["forward"]["timely"] = False
        else:
            row["margin_line"] = float("nan")
        _,_,p,info = cm.project(row,*BASE)
        assert p == fm.project(row,*BASE)[2]
        assert not info["adaptive_temperature"]


def test_contextual_corruption_and_past_games_use_parent(monkeypatch,tmp_path):
    from backend.services import contextual_matchup as cm
    monkeypatch.delenv("NFL_MATCHUP_SCORES",raising=False)
    previous = (2026,15,"PHI","HOU")
    monkeypatch.setattr(rt,"current_rows",lambda:{KEY:frozen(),previous:frozen()})
    assert asyncio.run(rt.adjust(*previous,*BASE))[3]["version"] == fm.VERSION
    bad = tmp_path / "corrupt.json"
    bad.write_bytes(cm.FILE.read_bytes() + b" ")
    monkeypatch.setattr(cm,"FILE",bad)
    cm.parameters.cache_clear()
    with pytest.raises(ValueError,match="checksum"):
        cm.parameters()
    assert rt.scorer_status()["configured"] == fm.VERSION
    assert asyncio.run(rt.adjust(*KEY,*BASE)) == fm.project(frozen(),*BASE)


def test_v4_probe_rejects_stale_artifact_or_mixed_slate(monkeypatch):
    monkeypatch.delenv("NFL_MATCHUP_SCORES",raising=False)
    status = rt.scorer_status()
    with pytest.raises(ValueError,match="Week 14"):
        check_forward(lambda _:{"matchup_scorer":dict(status,sha256=fm.EXPECTED)})
    mixed = [{"prediction_source":f"v1+matchup-{key}"} for key in ("v3","v4")]
    with pytest.raises(ValueError,match="Week 16"):
        check_forward(lambda path:{"matchup_scorer":status,"favorites":mixed},probe=True)
