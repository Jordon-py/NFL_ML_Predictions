"""Paired pregame adjustments shared by replay, shadow capture and production."""

import math

import pandas as pd
from scipy.special import expit, logit

from backend.scripts.build_enhanced_dataset import ALIASES
from backend.services.matchup_scores import LEAD


def require(condition, message):
    if not condition:
        raise ValueError(message)


ROLES = {
    "off": {"T", "G", "C", "OL", "WR", "RB", "TE", "FB"},
    "def": {"CB", "DT", "LB", "S", "DE", "DB", "DL"},
}
SIDES = ("home", "away")
VARIANTS = ("v5", "w1", "w2", "combined")


def index_reports(raw, *, received=None):
    """Historical estimates require a source timestamp. Live data uses actual receipt time."""
    fields = ["season", "week", "team", "gsis_id", "position", "report_status"]
    if received is None and "date_modified" not in raw:
        return {}
    data = raw[fields].copy()
    if received is not None:
        require(received.tzinfo is not None, "Timezone required")
        data["available"] = received
        if "date_modified" in raw:
            modified = pd.to_datetime(
                raw.date_modified, utc=True, errors="coerce", format="mixed"
            )
            data = data[modified.notna() & modified.le(received)]
    else:
        data["available"] = pd.to_datetime(
            raw.date_modified, utc=True, errors="coerce", format="mixed"
        )
    data["team"] = data.team.replace(ALIASES)
    data["report_status"] = data.report_status.fillna("Unlisted")
    data = data.dropna(subset=["available", "gsis_id", "position"])
    data = data[data.gsis_id.astype(str).str.fullmatch(r"\d{2}-\d{7}")]
    result = {}
    for row in data.sort_values("available").itertuples(index=False):
        key = (int(row.season), int(row.week), row.team)
        result.setdefault(key, []).append(row)
    return result


def availability(game, reports):
    """Match the scheduled team and the projected starter, never a postgame starter."""
    cutoff = min(game["cutoff"], game["kickoff_utc"] - LEAD)
    result = {}
    for side in SIDES:
        key = (game["season"], game["week"], game[side + "_team"])
        players = {}
        for row in reports.get(key, []):
            if not game["kickoff_utc"] - pd.Timedelta(days=7) < row.available <= cutoff:
                continue
            previous = players.get(row.gsis_id)
            if (
                previous
                and previous.available == row.available
                and (previous.position, previous.report_status)
                != (row.position, row.report_status)
            ):
                return None
            players[row.gsis_id] = row
        if not players:
            return None  # An absent team feed is not evidence of a healthy lineup.
        out = [r for r in players.values() if r.report_status == "Out"]
        for role, positions in ROLES.items():
            result[side + "_" + role] = sum(r.position in positions for r in out)
        qb = game.get("pre_" + side + "_qb_id")
        projected = players.get(qb)
        status = "Unknown" if pd.isna(qb) else "Unlisted"
        if projected and projected.position == "QB":
            status = projected.report_status
        result[side + "_qb"] = status
        result[side + "_asof"] = max(p.available for p in players.values()).isoformat()
    return result


def compare(game, baseline, status, model, slope):
    """Four paired projections. W1 preserves the margin. W2 updates both odds and scores."""
    h, a, p, info = baseline
    lo, hi = info["total_interval_80"]
    total = (
        model["rest"] * max(-7.0, min(7.0, game["rest_sum"])) / 4
        + model["late"] * game["late"]
    )
    half = max(-2.0, min(2.0, total)) / 2

    def adjust(side, other):
        if not status:
            return 0.0
        # An already-projected replacement does not incur another QB absence.
        change = (
            model["defense"] * status[other + "_def"]
            - model["offense"] * status[side + "_off"]
            - model["quarterback"] * (status[side + "_qb"] == "Out")
        )
        return max(-2.5, min(2.5, change))

    home, away = adjust("home", "away"), adjust("away", "home")
    output = {}
    for variant in VARIANTS:
        offset = half if variant in ("w1", "combined") else 0.0
        dh, da = (home, away) if variant in ("w2", "combined") else (0.0, 0.0)
        ph, pa = h + dh + offset, a + da + offset
        # Retain the reference's effective calibrated log-odds per point.
        factor = logit(p) / (h - a) if abs(h - a) > 1e-8 else slope
        probability = float(expit(factor * (ph - pa))) if dh != da else p
        shift = dh + da + 2 * offset
        values = (ph, pa, probability, lo + shift, hi + shift)
        require(
            all(math.isfinite(x) for x in values)
            and min(ph, pa) >= 0
            and 0 < probability < 1
            and lo + shift < ph + pa < hi + shift
            and (ph > pa) == (probability > 0.5),
            "Invalid paired forecast",
        )
        output[variant] = dict(zip(("h", "a", "p", "lo", "hi"), values))
    return output
