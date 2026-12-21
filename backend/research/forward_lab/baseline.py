"""Use the checked-in head fitter, extending its season loop to partial 2026 only in research."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from backend.scripts.fit_matchup_scores import fit_head, fit
from backend.services.matchup_scores import BASE_SHARE, FEATURES, UPDATE_RATE, parameters, project, replay, schedule_frame
from .inputs import KEY, HEADS, LAG, require, ROOT, digest


def train_v2(train, *, through_week=2):
    if train.season.max()<=2025:
        return fit(train,int(train.season.max()))
    # Same objective and chronological calibration for a partial season.
    require(through_week in (2, 14) and train.loc[train.season.eq(2026),"week"].max()==through_week, "Unexpected freeze")
    data = train.reset_index(drop=True)
    bundle = dict(version="matchup-v2",through=2026,update_rate=UPDATE_RATE,fit_games=len(data))
    for name in HEADS:
        bundle[name],oof = fit_head(data,name,FEATURES[name],True)
    valid = data.loc[oof.index].query("margin != 0")
    x = oof.loc[valid.index]
    share = (1-BASE_SHARE)*bundle["margin"]["line_share"]
    mix = x+share*(valid.margin_line-x).fillna(0)
    slope = LogisticRegression(fit_intercept=False).fit(mix.to_numpy()[:,None],valid.margin>0)
    bundle.update(logit_slope=float(slope.coef_[0,0]),calibration_games=len(oof))
    return bundle


def components(frame, model):
    """Only pregame snapshot prices enter a target prediction. Never read that game's closing value."""
    legacy = np.where(frame.legacy_home.notna(),BASE_SHARE*(1-UPDATE_RATE)**frame.prior_depth.to_numpy(),0.)
    vals = {}
    for name,sign in zip(HEADS,[1,-1]):
        head = model[name]
        w = head["weights"]
        team = frame[list(w)].to_numpy() @ list(w.values()) + head["intercept"]
        old = (frame.legacy_home+sign*frame.legacy_away).fillna(0).to_numpy()
        live = frame["pre_"+name].to_numpy()
        gap = np.where(np.isfinite(live),live-team,0.)
        share = (1-BASE_SHARE)*head["line_share"]
        vals["team_"+name] = team + legacy*(old-team)
        vals["gap_"+name] = gap
        vals["base_"+name] = vals["team_"+name]+share*gap
        vals["share_"+name] = np.full(len(frame),share)
    vals["base_p"] = expit(model["logit_slope"]*vals["base_margin"])
    return pd.DataFrame(vals,index=frame.index)


def select(df, year):
    test = df[df.season.eq(year)]
    if year==2026:
        test = test[test.week.between(3,16)]
    cutoff = test.cutoff.min()
    train = df[df.kickoff_utc.add(LAG).lt(cutoff) & df.total.notna()]
    require(not len(set(train.game_id)&set(test.game_id)) and train.kickoff_utc.max()+LAG<cutoff,"Unreleased training row")
    if year==2026:
        require(len(train)==4395 and (train.season==2026).sum()==32,"Week 2 training mismatch")
    return train,test,cutoff


def check_archive(folder):
    snap = json.loads((ROOT/"docs/matchup-week16.json").read_text())
    path = folder/"production_snapshot.csv"
    require(digest(path)==snap["schedule_sha256"],"Production vintage mismatch")
    raw = schedule_frame(pd.read_csv(path,low_memory=False))
    live = replay(raw,pd.Timestamp(snap["snapshot_cutoff_utc"]),2026)
    games = pd.DataFrame(snap["games"]).merge(live,on=KEY,validate="one_to_one").merge(
        pd.read_csv(folder/"legacy.csv"),on=KEY,validate="one_to_one")
    delta = []
    for r in games.to_dict("records"):
        h,a,p,_=project(r,r["legacy_home"],r["legacy_away"],parameters())
        delta.extend([h-r["matchup-v2"]["home_score"],a-r["matchup-v2"]["away_score"],p-r["matchup-v2"]["home_win_probability"]])
    require(len(games)==16 and max(abs(np.array(delta)))<1e-7,"Locked reference replay mismatch")
    return float(max(abs(np.array(delta))))
