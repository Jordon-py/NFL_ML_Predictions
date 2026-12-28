"""Pregame team strengths and transparent total/margin inference, shared with training."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path

import pandas as pd

from backend.scripts.build_enhanced_dataset import clean_games

VERSION = "matchup-v2"
PREVIOUS = "matchup-v1"
UPDATE_RATE = .30
BASE_SHARE = .15
THROUGH = 2025
PARAMS = Path(__file__).resolve().parents[1] / "models" / "matchup_scores.json"
LAG = pd.Timedelta(hours=24)
LEAD = pd.Timedelta(hours=1)
KEY = ["season", "week", "home_team", "away_team"]
LINES = {"total": ("total_line", 20, 80), "margin": ("spread_line", -30, 30)}
V1_FEATURES = {
    "total": ["off_sum", "allowed_sum", "fast_off_sum", "fast_allowed_sum",
              "rest_sum", "neutral", "late", "playoff", "strength_gap", "league"],
    "margin": ["off_edge", "def_edge", "fast_off_edge", "fast_def_edge",
               "rest_edge", "neutral", "elo_edge", "playoff"],
}

# Learned only from earlier fixtures. The target game's own lines stay out of X.
FEATURES = {
    "total": [*V1_FEATURES["total"], "prior_total_sum"],
    "margin": [*V1_FEATURES["margin"], "prior_margin_edge"],
}


def schedule_frame(raw):
    games, _ = clean_games(raw, 1990, 2100)
    for name, (column, low, high) in LINES.items():
        values = pd.to_numeric(raw.reindex(index=games.index, columns=[column])[column], errors="coerce")
        games[name + "_line"] = values.where(values.between(low, high))
    return games


@dataclass
class Strength:
    season: int
    offense: float = 0
    allowed: float = 0
    fast_offense: float = 0
    fast_allowed: float = 0
    elo: float = 0
    prior_total: float = 0
    prior_margin: float = 0
    prior_games: int = 0
    has_reference: bool = False
    last: pd.Timestamp | None = None
    games: int = 0
    total_noise: float = 10.

    def enter(self, season):
        if season > self.season:
            carry = 0.55 ** (season - self.season)
            self.offense *= carry
            self.allowed *= carry
            self.elo *= carry
            self.total_noise = 10. + carry * (self.total_noise - 10.)
            self.prior_total *= carry
            self.prior_margin *= carry
            self.fast_offense, self.fast_allowed = self.offense, self.allowed
            self.season = season
            self.games = self.prior_games = 0
        return self

    def update(self, for_error, against_error, elo_change, kickoff):
        # Limit one blowout's influence on the following games, never the forecast range.
        attack, defense = (min(21, max(-21, x)) for x in (for_error, against_error))
        self.offense += .085 * attack
        self.allowed += .065 * defense
        self.fast_offense += .22 * (attack + self.offense - self.fast_offense)
        self.fast_allowed += .22 * (defense + self.allowed - self.fast_allowed)
        # EWMA of absolute opponent-adjusted total surprises, shrunk toward 10 points.
        self.total_noise += .12 * (min(35., abs(for_error + against_error)) - self.total_noise)
        self.elo += elo_change
        self.last = kickoff
        self.games += 1

    def rest(self, kickoff):
        if self.last is None:
            return 0.
        days = (kickoff - self.last).total_seconds() / 86400
        return min(days, 14) - 7 if days < 30 else 0.


def update_expectations(home, away, game, home_edge, reference):
    """Decompose a past matchup into team ratings, sharing the innovation symmetrically."""
    if pd.notna(game.total_line) and pd.notna(game.margin_line):
        for side in (home, away):
            side.prior_games += 1
            side.has_reference = True
    # A team that faced a very strong opponent need not have been weak itself.
    # Both estimates move 30% of the gap, leaving 40% as game-specific noise.
    if pd.notna(game.total_line):
        gap = game.total_line - reference - home.prior_total - away.prior_total
        home.prior_total += UPDATE_RATE * gap
        away.prior_total += UPDATE_RATE * gap
        reference += .004 * (game.total_line - reference)
    if pd.notna(game.margin_line):
        gap = game.margin_line - home_edge - home.prior_margin + away.prior_margin
        home.prior_margin += UPDATE_RATE * gap
        away.prior_margin -= UPDATE_RATE * gap
    return reference


def replay(games, as_of, start=2010, *, include_noise=False):
    """Read targets only after their release time. The same loop serves future fixtures."""
    if as_of.tzinfo is None:
        raise ValueError("Need a timezone-aware cutoff")
    teams, pending, rows = {}, deque(), []
    league = 22.
    reference = 44.
    missing = set()

    def team(code, year):
        return teams.setdefault(code, Strength(year)).enter(year)

    for g in games.loc[games.season >= 2006].sort_values(["kickoff_utc", "game_id"]).itertuples(index=False):
        cutoff = min(g.kickoff_utc - LEAD, as_of)
        while pending and pending[0].kickoff_utc + LAG < cutoff:
            p = pending.popleft()
            if pd.isna(p.home_score) or pd.isna(p.away_score):
                missing.update(((p.season, p.home_team), (p.season, p.away_team)))
                continue
            h, a = team(p.home_team, p.season), team(p.away_team, p.season)
            home_edge = 0. if p.location == "Neutral" else 1.7
            reference = update_expectations(h, a, p, home_edge, reference)
            # Update both sides against the same pre-update opponent strengths.
            he = p.home_score - (league + home_edge/2 + h.offense + a.allowed)
            ae = p.away_score - (league - home_edge/2 + a.offense + h.allowed)
            expected = 1 / (1 + 10 ** ((a.elo - h.elo - 20 * home_edge) / 400))
            outcome = .5 if p.home_score == p.away_score else float(p.home_score > p.away_score)
            shift = 24 * (outcome - expected)
            h.update(he, ae, shift, p.kickoff_utc)
            a.update(ae, he, -shift, p.kickoff_utc)
            league += .004 * ((p.home_score + p.away_score)/2 - league)
        if g.season >= start:
            # Season carry is applied once. Scheduled games never update team performance.
            h, a = team(g.home_team, g.season), team(g.away_team, g.season)
            rh, ra = h.rest(g.kickoff_utc), a.rest(g.kickoff_utc)
            rows.append(dict(
                season=int(g.season), week=int(g.week), home_team=g.home_team, away_team=g.away_team,
                kickoff_utc=g.kickoff_utc, cutoff=cutoff, home_games=h.games, away_games=a.games,
                complete_history=not any((g.season, code) in missing for code in (g.home_team, g.away_team)),
                off_sum=h.offense+a.offense, allowed_sum=h.allowed+a.allowed,
                fast_off_sum=h.fast_offense+a.fast_offense, fast_allowed_sum=h.fast_allowed+a.fast_allowed,
                off_edge=h.offense-a.offense, def_edge=a.allowed-h.allowed,
                fast_off_edge=h.fast_offense-a.fast_offense, fast_def_edge=a.fast_allowed-h.fast_allowed,
                rest_edge=rh-ra, rest_sum=rh+ra, neutral=int(g.location == "Neutral"),
                late=int(g.week >= 13), playoff=int(g.game_type != "REG"), elo_edge=h.elo-a.elo,
                strength_gap=abs(h.elo-a.elo), league=league,
                prior_depth=min(h.prior_games, a.prior_games),
                prior_available=h.has_reference and a.has_reference,
                prior_total_sum=h.prior_total+a.prior_total,
                prior_margin_edge=h.prior_margin-a.prior_margin,
                total_line=g.total_line, margin_line=g.margin_line,
            ))
            if include_noise:
                rows[-1]["total_noise"] = (h.total_noise + a.total_noise) / 2
        if g.kickoff_utc + LAG < as_of:
            pending.append(g)
    return pd.DataFrame(rows)


@lru_cache(maxsize=2)
def parameters(version=VERSION):
    path = PARAMS if version == VERSION else PARAMS.with_name("matchup_scores_v1.json")
    return validate_bundle(json.loads(path.read_text()), version)


def validate_bundle(bundle, version=VERSION):
    if version not in {VERSION, PREVIOUS} or bundle["version"] != version or bundle["through"] != THROUGH:
        raise ValueError("Unknown matchup calibration")
    if version == VERSION and bundle["update_rate"] != UPDATE_RATE:
        raise ValueError("Training and serving update rates differ")
    features = FEATURES if version == VERSION else V1_FEATURES
    for name, fields in features.items():
        head = bundle[name]
        if version == VERSION and not 0 <= head["anchor_share"] <= 1.:
            raise ValueError("Invalid prior strength")
        if set(head["weights"]) != set(fields) or not 0 <= head["line_share"] <= .70:
            raise ValueError("Invalid score model contract")
        if not all(math.isfinite(v) for v in [head["intercept"], *head["weights"].values()]):
            raise ValueError("Invalid score coefficients")
    if not .03 <= bundle["logit_slope"] <= .25:
        raise ValueError("Invalid margin calibration")
    return bundle


def base_share(row, bundle):
    """Retain the preseason estimate in proportion to its remaining weight in both priors."""
    if bundle["version"] != VERSION:
        return BASE_SHARE
    return BASE_SHARE * (1. - bundle["update_rate"]) ** row["prior_depth"]


def project(row, base_home, base_away, bundle, *, allow_lines=True):
    """Continuous score reconciliation. No minimum winning margin or fixed total band."""
    predictions, used = {}, {}
    legacy = base_share(row, bundle)
    for name, base in (("total", base_home + base_away), ("margin", base_home - base_away)):
        head = bundle[name]
        estimate = head["intercept"] + sum(row[k]*w for k, w in head["weights"].items())
        line = row.get(name + "_line")
        # Only the team model inherits the fading preseason share. The current
        # reference still contributes at most 0.85 * 0.70 = 59.5% of either output.
        share = (1 - BASE_SHARE) * head["line_share"] if allow_lines and pd.notna(line) else 0.
        used[name] = share
        predictions[name] = legacy * base + (1 - legacy - share) * estimate
        if share:
            predictions[name] += share * line
    total, margin = predictions["total"], predictions["margin"]
    if not (math.isfinite(total) and math.isfinite(margin)):
        raise ValueError("Invalid projection")
    home, away = (min(60., max(0., (total + sign * margin)/2)) for sign in (1, -1))
    p_home = 1 / (1 + math.exp(-bundle["logit_slope"] * (home - away)))
    return home, away, p_home, used
