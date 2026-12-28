"""Small, immutable score-retrieval and confidence models layered on matchup-v3."""
from functools import lru_cache
import hashlib
import json
import math

from backend.services import forward_matchup as parent

VERSION = "matchup-v4"
FIRST_GAME = (2026, 16)
FILE = parent.FILE.with_name("matchup_scores_v4.json")
EXPECTED = "1c7e880c6f2f0f04d4f4b536e512d00c6c775beeff41f75dced61ac4fed0a4da"


@lru_cache(maxsize=1)
def parameters():
    raw = FILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Contextual model checksum mismatch")
    model = json.loads(raw)
    if (model["version"] != VERSION or model["parent_sha256"] != parent.EXPECTED
            or model["through_block"] != 202614 or model["games"] != 1869
            or model["calibrated"] != 1853 or model["forecast_before"] != parent.parameters()["forecast_cutoff"]
            or not 0 <= model["blend"] <= 1 or len(model["temperature"]) != 2
            or any(not math.isfinite(v) for v in model["temperature"])
            or min(model["bandwidth"], model["prior"]) <= 0):
        raise ValueError("Invalid contextual fit")
    bank = model["memory"]
    if (sum(n for _, n, _ in bank) != model["games"]
            or any(k < 0 or n < 1 or not math.isfinite(e) for k, n, e in bank)):
        raise ValueError("Invalid retrieval bank")
    return model


def retrieve(margin, model):
    """Attention over prior absolute-margin keys, with a zero-correction prior."""
    mass, residual = model["prior"], 0.
    for key, count, error_sum in model["memory"]:
        distance = (abs(margin) - key) / model["bandwidth"]
        weight = math.exp(-.5 * distance * distance)
        mass += count * weight
        residual += error_sum * weight
    return residual / mass


def calibrated(probability, margin, team, model):
    """Scale log odds without changing the direction of the winner pick."""
    level = math.tanh((team["total"] - 45.) / 6.)
    gap = math.tanh(abs(team["margin"] - margin) / 4.)
    a, b = model["temperature"]
    inverse = math.exp(a * level - b * gap)
    factor = 1. + model["blend"] * (inverse - 1.)
    z = math.log(probability) - math.log1p(-probability)
    return 1. / (1. + math.exp(-z * factor))


def project(row, base_home, base_away):
    model = parameters()
    (home, away, p, info), team = parent.project_with_team(row, base_home, base_away)
    return correct(home, away, p, info, team, model)


def correct(home, away, p, info, team, model):
    margin = home - away
    shift = retrieve(margin, model)
    # The correction changes the total only. Keep the parent's calibrated quantiles.
    home, away = home + shift / 2, away + shift / 2
    available = info["spread_line_share"] > 0
    if available:
        p = calibrated(p, margin, team, model)
    if not (0 < p < 1 and math.isfinite(home + away) and min(home, away) >= 0
            and (p > .5) == (home > away)):
        raise ValueError("Inconsistent calibrated forecast")
    details = dict(info, version=VERSION, artifact_sha256=EXPECTED, parent_sha256=parent.EXPECTED,
                   retrieval_games=model["games"], total_correction=shift,
                   adaptive_temperature=available, calibration_games=model["calibrated"])
    return home, away, p, details
