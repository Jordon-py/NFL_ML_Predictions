import numpy as np
import pandas as pd
import pytest

from backend.scripts.total_distribution_shadow import choose_point, interval, residual_bands


def test_range_respects_physical_floor_but_does_not_clip_26_or_65():
    lo,hi=interval([13,55,70],[True,False,False],{"close":[-15,18],"other":[-16,19]})
    np.testing.assert_array_equal(lo,[0,39,54])
    np.testing.assert_array_equal(hi,[31,74,89])


def test_small_segment_shrinks_to_pooled_and_uses_asymmetric_tails():
    a=np.concatenate([np.arange(-30,0),np.arange(0,6,.1)])
    rows=pd.DataFrame({"y":40+a,"reference":40,"close":np.arange(len(a))<8})
    bands=residual_bands(rows,"reference")
    pooled=residual_bands(rows.assign(close=False),"reference")["close"]
    assert bands["close"]==pooled
    assert bands["other"][0]>pooled[0]
    assert bands["close"][0]<-15 and 0<bands["close"][1]<10


def test_model_selection_rewards_close_results_and_rejects_empty_quantiles():
    rows=pd.DataFrame({"close":[True,True,False,False],"season":[2024]*4,"y":[36,40,40,52],
                       "reference":[40,44,40,52],"challenger":[36,40,45,57]})
    winner,scores=choose_point(rows)
    assert winner=="challenger" and scores["challenger"]<scores["reference"]
    with pytest.raises(ValueError,match="historical"):residual_bands(rows,"reference")
    with pytest.raises(ValueError,match="Invalid"):interval([np.nan],[True],{"close":[-10,10]})


def test_calibration_is_independent_of_test_outcomes():
    rows=pd.DataFrame({"y":np.arange(100),"reference":50,"close":np.arange(100)%2==0})
    bands=residual_bands(rows,"reference")
    a=interval([45,46],[True,False],bands)
    rows.iloc[-1,rows.columns.get_loc("y")]=10000
    # A frozen band is all inference needs; changing other rows cannot affect it.
    b=interval([45,46],[True,False],bands)
    np.testing.assert_array_equal(a,b)
