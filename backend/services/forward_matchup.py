"""Portable inference for the approved Week 14 combined model. No unpickling at runtime."""
from collections import defaultdict, deque
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from backend.services.matchup_scores import BASE_SHARE, FEATURES, KEY, LAG, LEAD, UPDATE_RATE

VERSION = "matchup-v3"
FILE = Path(__file__).resolve().parents[1] / "models" / "matchup_scores_v3.json"
EXPECTED = "80419607b1b6f954d9af053d002faf848417f2f971890bd45c52ff78b727d0fd"
THROUGH = (2026, 14)
QB_FIELDS = ("home_qb_id", "away_qb_id")


def validate(model, *, identity=(VERSION, THROUGH, 4571)):
    version, through, games = identity
    if (model["version"] != version or model["candidate"] != "E" or
            (model["season"], model["through_week"]) != through or
            model["update_rate"] != UPDATE_RATE or model["fit_games"] != games):
        raise ValueError("Invalid forward model identity")
    gate = model["gate"]
    vectors = [gate["center"], gate["scale"], gate["weights"], *gate["means"], *gate["variance"]]
    if len(gate["means"]) != 3 or len(gate["variance"]) != 3:
        raise ValueError("Invalid Gaussian gate size")
    for name, keys in FEATURES.items():
        head = model[name]
        if set(head["weights"]) != set(keys) or not 0 <= head["blend"] <= 1:
            raise ValueError("Invalid regression specification")
        vectors.append(head["experts"])
        if not all(math.isfinite(x) for x in [head["qb"], head["intercept"], *head["weights"].values()]):
            raise ValueError("Invalid regression coefficient")
    if any(len(v) != 3 or not all(math.isfinite(x) for x in v) for v in vectors):
        raise ValueError("Invalid Gaussian parameters")
    if (not math.isclose(sum(gate["weights"]), 1) or
            any(min(v) <= 0 for v in [gate["weights"], gate["scale"], *gate["variance"]])):
        raise ValueError("Invalid mixture distribution")
    lower, upper = model["interval80"]
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < 0 < upper and
            .03 <= model["logit_slope"] <= .25):
        raise ValueError("Invalid calibration")
    return model


@lru_cache(maxsize=1)
def parameters():
    raw = FILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Week 14 scorer checksum mismatch")
    return validate(json.loads(raw))


def attach_context(rows, games, as_of):
    """Use earlier released QB identities. Never substitute a target game's actual starter."""
    teams = defaultdict(lambda: deque(maxlen=5))
    starts = defaultdict(list)
    projected = {}
    mature = games.kickoff_utc.add(LAG).lt(as_of) & games.home_score.notna() & games.away_score.notna()
    observed = games.loc[mature & games.season.ge(2023)].sort_values(["kickoff_utc", "game_id"])
    for g in observed.itertuples(index=False):
        for side in ("home", "away"):
            qb = getattr(g, side + "_qb_id", None)
            if pd.notna(qb):
                teams[getattr(g, side + "_team")].append(qb)
                starts[qb].append(g.kickoff_utc)
    for game in games.loc[games.kickoff_utc.gt(as_of)].itertuples(index=False):
        key = tuple(getattr(game, col) for col in KEY)
        projected[key] = tuple(getattr(game, col, None) for col in QB_FIELDS)

    def shock(code, qb):
        hist = list(teams[code])
        if pd.isna(qb) or not hist:
            return 0.
        weights = [.7 ** i for i in range(len(hist))]
        difference = sum(w for old, w in zip(reversed(hist), weights) if old != qb) / sum(weights)
        n = sum(t > as_of - pd.Timedelta(days=730) for t in starts[qb])
        return .5 * (float(qb != hist[-1]) + difference) * 8 / (8 + n)

    for key, row in rows.items():
        if key[:2] <= THROUGH or key not in projected:
            continue
        # Past or late schedule pulls cannot supply time-travelled prices or starters.
        timely = as_of <= row["cutoff"]
        qh, qa = projected[key] if timely else (None, None)
        row["pre_home_qb_id"], row["pre_away_qb_id"] = qh, qa
        h, a = shock(key[2], qh), shock(key[3], qa)
        row["forward"] = dict(qb_total=h+a, qb_margin=h-a, timely=timely,
                              qb_pair_known=pd.notna(qh) and pd.notna(qa))
    return rows


def membership(row, gate):
    """Stable diagonal Gaussian posterior in the trained component order."""
    edge = abs(row["prior_margin_edge"] + 1.7 * (1 - row["neutral"]))
    change = abs(row["fast_off_edge"] + row["fast_def_edge"] - row["off_edge"] - row["def_edge"])
    raw = (2 * row["league"] + row["prior_total_sum"], math.log1p(edge), math.log1p(change))
    z = [(x - mu) / sigma for x, mu, sigma in zip(raw, gate["center"], gate["scale"])]
    logs = []
    for weight, means, variances in zip(gate["weights"], gate["means"], gate["variance"]):
        distance = sum(math.log(v) + (x-m)**2/v for x,m,v in zip(z, means, variances))
        logs.append(math.log(weight) - .5 * distance)
    likelihood = [math.exp(v-max(logs)) for v in logs]
    probs = [v/sum(likelihood) for v in likelihood]
    certainty = 1 + sum(p*math.log(p) for p in probs if p > 0) / math.log(3)
    return probs, max(0., min(1., certainty))


def project_with_team(row, base_home, base_away, *, model=None):
    model = parameters() if model is None else model
    context = row["forward"]
    probs, certainty = membership(row, model["gate"])
    legacy = BASE_SHARE * (1 - UPDATE_RATE) ** row["prior_depth"]
    if base_home is None and base_away is None:
        # Historical evaluation must not use an in-sample legacy prediction.
        legacy = base_home = base_away = 0.
    values, shares, inputs = {}, {}, {}
    for name, base in (("total", base_home + base_away), ("margin", base_home - base_away)):
        head = model[name]
        team = head["intercept"] + sum(row[k]*v for k,v in head["weights"].items())
        inputs[name] = legacy * base + (1 - legacy) * team
        reference = row.get(name + "_line") if context["timely"] else None
        share = min(1 - legacy, head["blend"]) if pd.notna(reference) else 0.
        shares[name] = share
        team += head["qb"] * context["qb_" + name]
        correction = certainty * sum(p*v for p,v in zip(probs, head["experts"]))
        estimate = legacy*base + (1-legacy-share)*team + correction
        values[name] = estimate + share*reference if share else estimate
    t, m = values["total"], values["margin"]
    if not (math.isfinite(t) and math.isfinite(m) and t >= abs(m)):
        raise ValueError("Invalid forward estimate")
    slope = model["logit_slope"]
    if not shares["margin"]:
        slope = model.get("team_slope", slope)
    probability = 1 / (1 + math.exp(-slope * m))
    details = {
        "version": VERSION, "trained_through": model["season"], "trained_through_week": model["through_week"],
        "fit_games": model["fit_games"], "artifact_sha256": EXPECTED, "reference": "nflverse",
        "team_form_cutoff": row["cutoff"].isoformat(), "base_share": round(legacy, 8),
        "home_prior_games": row["home_games"], "away_prior_games": row["away_games"],
        "prior_depth": row["prior_depth"], "total_line_share": round(shares["total"], 6),
        "spread_line_share": round(shares["margin"], 6), "pregame_qb_pair": context["qb_pair_known"],
        "total_interval_80": [t + v for v in model["interval80"]],
    }
    if "kickoff_utc" in row:
        expiry = row["kickoff_utc"] - LEAD if context["timely"] else row["kickoff_utc"]
        details["valid_until"] = expiry.isoformat()
    return ((t+m)/2, (t-m)/2, probability, details), inputs


def project(row, base_home, base_away):
    return project_with_team(row, base_home, base_away)[0]
