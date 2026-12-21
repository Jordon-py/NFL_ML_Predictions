import numpy as np
import pandas as pd
import pytest

from backend.scripts.volatility_total_range import (
    PRIOR_SD, adjusted_bounds, interval_loss, pregame_volatility, tiers,
)


def test_future_scores_and_exact_availability_cutoff_do_not_leak():
    start=pd.Timestamp("2026-11-01T18:00Z")
    scores=pd.DataFrame(dict(
        kickoff_utc=[start,start+pd.Timedelta(days=7),start+pd.Timedelta(days=14)],
        game_id=["a","b","c"],home_team=["BUF"]*3,away_team=["KC"]*3,
        home_points_for=[14,70,0],away_points_for=[10,5,0]))
    exact=pd.DataFrame(dict(home_team=["BUF"],away_team=["KC"],
                     feature_cutoff_utc=[start+pd.Timedelta(days=8)]))
    np.testing.assert_allclose(pregame_volatility(scores,exact),[PRIOR_SD])
    later=exact.assign(feature_cutoff_utc=exact.feature_cutoff_utc+pd.Timedelta(seconds=1))
    greater=pregame_volatility(scores,later)
    assert greater[0]>PRIOR_SD
    scores.loc[2,"home_points_for"]=100
    np.testing.assert_allclose(pregame_volatility(scores,later),greater)


def test_volatility_changes_endpoints_not_center():
    x=np.linspace(8,18,300)
    e=np.tile([-1,0,1],100)*x
    h=pd.DataFrame(dict(volatility=x,close=np.arange(300)%2==0,y=44+e,reference=44.))
    center=np.array([44.,44.])
    a,b,meta,groups=adjusted_bounds(h,center,np.array([True,True]),np.array([8.5,17.5]))
    np.testing.assert_array_equal(groups,[0,2])
    assert b[1]-a[1]>b[0]-a[0] and np.all(a<=center) and np.all(b>=center)
    np.testing.assert_array_equal(center,[44,44])
    assert sum(meta["calibration_tier_counts"])==300
    with pytest.raises(ValueError):tiers(x,[float("nan")])


def test_interval_score_penalizes_uncovered_actuals_not_only_width():
    np.testing.assert_allclose(interval_loss(np.array([30,50,70]),np.array([27,27,27]),np.array([65,65,65])),[38,38,88])
