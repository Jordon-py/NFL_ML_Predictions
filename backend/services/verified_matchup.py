"""Serve the refitted total, margin and probability models as one atomic bundle."""
from functools import lru_cache
import hashlib
import json
import math

import pandas as pd

from backend.services.matchup_scores import LEAD
from backend.services import contextual_matchup as cm, forward_matchup as fm

VERSION = "matchup-v5"
FILE = fm.FILE.with_name("matchup_scores_v5.json")
EXPECTED = "3cf26502927fc2f06326932d22f8fa5c757e76dd6907fb886f7b99f3c96e7a9b"


@lru_cache(maxsize=1)
def parameters():
    raw = FILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Verified scorer checksum mismatch")
    model = json.loads(raw)
    if (model["version"] != VERSION or model["fit_games"] != 4602
            or model["through_week"] != 16 or model["season"] != 2026
            or model["context"]["games"] != 1900
            or not .03 <= model["team_slope"] <= .25
            or not pd.Timestamp(model["last_training_kickoff"]) < pd.Timestamp(model["forecast_cutoff"])):
        raise ValueError("Invalid verified scorer")
    fm.validate(model, identity=(VERSION, (2026, 16), 4602))
    return model


def eligible(row, model):
    # A partial week is valid. Its remaining fixtures must be after the fit cutoff.
    return row["kickoff_utc"] - LEAD > pd.Timestamp(model["forecast_cutoff"])


def project(row, base_home, base_away, *, model=None):
    model = parameters() if model is None else model
    raw, team = fm.project_with_team(row, base_home, base_away, model=model)
    h, a, p, info = cm.correct(*raw, team, model["context"])
    # Calibrate on errors after the total correction. Interpolate smoothly between
    # shrunken conditional quantiles to avoid jumps at a volatility boundary.
    noise = row["total_noise"]
    low, high = model["noise_centers"]
    weight = min(1., max(0., (noise-low)/(high-low)))
    narrow, wide = model["bands"]
    interval = [h+a+x+weight*(y-x) for x, y in zip(narrow, wide)]
    if not math.isfinite(noise) or not 0 < interval[0] < h+a < interval[1]:
        raise ValueError("Invalid conditional interval")
    info.pop("parent_sha256")
    info.update(version=VERSION, artifact_sha256=EXPECTED, total_interval_80=interval,
                total_noise=noise, training_cutoff=model["forecast_cutoff"],
                last_training_kickoff=model["last_training_kickoff"],
                season_finals=model["season_finals"])
    return h, a, p, info
