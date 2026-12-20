from datetime import timezone
import numpy as np
import pandas as pd
import pytest
from backend.scripts.adaptive_score_shadow import close_games, tune_weight
from backend.scripts.score_live_shadow import score


def test_regime_split_keeps_venue_adjustment():
    f=pd.DataFrame(dict(elo_diff_pre=[30,30,-160,74,75],is_neutral=[0,1,0,1,1]))
    assert close_games(f).tolist()==[False,True,False,True,False]


def test_weights_do_not_access_late_finals():
    cut=pd.Timestamp("2026-10-16",tz=timezone.utc)
    old = [cut-pd.Timedelta(8,unit="d")]*60
    late = [cut-pd.Timedelta(23,unit="h")]*400
    f=pd.DataFrame(dict(kickoff_utc=old+late,close=True,actual_home=[20]*60+[40]*400,
        actual_away=[20]*60+[40]*400,ridge_home=20,ridge_away=20,hgb_home=40,hgb_away=40))
    assert tune_weight(f,cut,True)==tune_weight(f.iloc[:60],cut,True)==.1
    assert tune_weight(f,cut-pd.Timedelta(9,unit="d"),True)==.5


def test_scoring_rejects_late_capture_and_waits_for_final():
    k=pd.Timestamp("2026-12-20T18:00Z")
    f={"saved_v1":[.6,24.,14.],"ridge":[23,14],"hgb":[21,14],"fixed":[22.,14.],
       "adaptive":[22.,14.],"logistic":.7}
    row={"game_id":"2026_15_ATL_WAS","kickoff":k.isoformat(),"captured_at":(k-pd.Timedelta(60,unit="min")).isoformat(),
         "close":True,"forecasts":f}
    final=pd.DataFrame([dict(game_id=row["game_id"],kickoff_utc=k,home_team="WAS",away_team="ATL",
                             home_score=22.,away_score=14.)])
    assert score({"games":[row]},final,k+pd.Timedelta(23,unit="h"))["ungraded"]==1
    result=score({"games":[row]},final,k+pd.Timedelta(24,unit="h"))
    assert result["segments"]["all"]["scores"]["adaptive"]["combined_score_mae"]==0.
    assert not result["size_gate_met"]
    row["captured_at"]=k.isoformat()
    with pytest.raises(ValueError,match="late"):
        score({"games":[row]},final,k+pd.Timedelta(24,unit="h"))

def test_scoring_normalizes_published_team_aliases():
    k=pd.Timestamp("2026-12-20T18:00Z")
    f={"saved_v1":[.6,24.,14.],"ridge":[23,14],"hgb":[21,14],"fixed":[22.,14.],
       "adaptive":[22.,14.],"logistic":.7}
    row={"game_id":"2026_15_LAR_WAS","kickoff":k.isoformat(),
         "captured_at":(k-pd.Timedelta(2,unit="h")).isoformat(),"close":True,"forecasts":f}
    final=pd.DataFrame([dict(game_id="2026_15_LA_WAS",kickoff_utc=k,home_team="WAS",away_team="LAR",
                             home_score=22.,away_score=14.)])
    assert score({"games":[row]},final,k+pd.Timedelta(24,unit="h"))["segments"]["all"]["games"]==1
