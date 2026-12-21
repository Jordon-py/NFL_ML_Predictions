"""Fit a probability calibrator on forward-only predictions, not training predictions."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from backend.scripts.winner_only_shadow import F, LAG, fit

CAL_SEASONS = (2023, 2024, 2025)


def logodds(p):
    p=np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)


def calibration(frame):
    probs=[];y=[]
    for season in CAL_SEASONS:
        validate=frame.loc[frame.season.eq(season)&frame.home_win.isin([0,1])]
        if validate.empty:
            raise ValueError("Missing one of the fixed calibration seasons")
        cutoff=validate.feature_cutoff_utc.min()
        train=frame.loc[frame.season.lt(season)&frame.kickoff_utc.add(LAG).lt(cutoff)]
        if len(train)<500:
            raise ValueError("Too few earlier games for probability calibration")
        probs.extend(fit(train).predict_proba(validate[F])[:,1])
        y.extend(validate.home_win.astype(int))
    model=LogisticRegression(C=1.0,random_state=42).fit(logodds(probs),y)
    if model.coef_[0,0] <= 0:
        raise ValueError("Calibration would reverse the probability order")
    return model,len(y)


def uncertainty(raw, reference):
    """Diagnostic flags only; no edits to the model probability or to score outputs."""
    p,q=float(raw),float(reference)
    if not all(np.isfinite(x) and 0<=x<=1 for x in (p,q)):
        raise ValueError("Nonfinite or invalid probability")
    flags=[]
    if abs(p-.5)<.05: flags.append("near_even")
    if abs(p-q)>=.12: flags.append("elo_disagreement")
    return flags
