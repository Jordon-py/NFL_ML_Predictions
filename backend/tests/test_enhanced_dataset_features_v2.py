from types import SimpleNamespace

import pandas as pd
from pandas.testing import assert_frame_equal

from backend.scripts.build_enhanced_dataset import FEATURES, build_dataset
from backend.scripts.enhanced_dataset_features import HistoryV2, V2_FEATURES


def make_fixture():
    start = pd.Timestamp("2025-10-01T17:00:00Z")
    rows = [dict(game_id=str(i), home_team="BUF", away_team="KC", season=2025, week=i+1,
                 game_type="REG", location="Home", home_score=24, away_score=17,
                 kickoff_utc=start + pd.Timedelta(days=i*7)) for i in range(8)]
    stats = {(str(i), team): (epa, plays, 0) for i in range(8)
             for team, epa, plays in [("BUF", 9, 65), ("KC", -2, 61)]}
    return pd.DataFrame(rows), stats


def build(games, stats, version=2):
    return build_dataset(games, stats, start=2025, as_of=pd.Timestamp("2025-12-20T00:00:00Z"),
                         lead_minutes=60, results_lag_hours=24, feature_version=version)


def test_v2_additive_and_signal_values():
    g, s = make_fixture()
    old, new = build(g, s, 1), build(g, s)
    assert_frame_equal(old, new[old.columns])
    assert list(c for c in new.columns if c not in old) == list(V2_FEATURES)
    assert set(FEATURES).isdisjoint(V2_FEATURES)
    assert pd.isna(new.prior_recorded_play_volume.iloc[2])
    assert new.prior_recorded_play_volume.iloc[3] == 126
    assert new.home_season_form_games.iloc[-1] == 7
    assert abs(new.home_prior_adj_off_epa.iloc[-1]) < 1e-10


def test_no_same_game_or_immature_stats_used():
    g, s = make_fixture()
    snapshot = build(g, s)
    g.loc[6, "home_score"] = 55
    s[("6", "BUF")] = (80, 113, 0)
    assert_frame_equal(snapshot.loc[:6, list(V2_FEATURES)], build(g, s).loc[:6, list(V2_FEATURES)])
    assert build(g,s).prior_recorded_play_volume.iloc[7] > snapshot.prior_recorded_play_volume.iloc[7]
    g.loc[7,"kickoff_utc"] = g.kickoff_utc.iloc[6] + pd.Timedelta(hours=25)
    immature = build(g, s).iloc[7]
    assert immature.home_season_form_games == 6
    assert immature.prior_recorded_play_volume == 126


def test_form_resets_at_season_boundary():
    g, s = make_fixture()
    hist = HistoryV2()
    games = [SimpleNamespace(**r) for r in g.to_dict("records")]
    for game in games[:5]:
        hist.observe(game, s, hist.expectation(game))
    future = SimpleNamespace(**{**vars(games[-1]), "season": 2026})
    values = hist.snapshot(future)
    assert values["home_season_form_games"] == 0
    assert values["home_season_score_form"] == 3.5
    assert values["away_season_score_form"] == -3.5
