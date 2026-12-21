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

VERSION = "matchup-v1"
BASE_SHARE = .15
THROUGH = 2025
PARAMS = Path(__file__).resolve().parents[1] / "models" / "matchup_scores.json"
LAG = pd.Timedelta(hours=24)
LEAD = pd.Timedelta(hours=1)
KEY = ["season", "week", "home_team", "away_team"]
LINES = {"total": ("total_line", 20, 80), "margin": ("spread_line", -30, 30)}
FEATURES = {
    "total": ["off_sum", "allowed_sum", "fast_off_sum", "fast_allowed_sum",
              "rest_sum", "neutral", "late", "playoff", "strength_gap", "league"],
    "margin": ["off_edge", "def_edge", "fast_off_edge", "fast_def_edge",
               "rest_edge", "neutral", "elo_edge", "playoff"],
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
    last: pd.Timestamp | None = None
    games: int = 0

    def enter(self, season):
        if season > self.season:
            carry = 0.55 ** (season - self.season)
            self.offense *= carry
            self.allowed *= carry
            self.elo *= carry
            self.fast_offense, self.fast_allowed = self.offense, self.allowed
            self.season = season
            self.games = 0
        return self

    def update(self, for_error, against_error, elo_change, kickoff):
        # Limit one blowout's influence on the following games, never the forecast range.
        attack, defense = (min(21, max(-21, x)) for x in (for_error, against_error))
        self.offense += .085 * attack
        self.allowed += .065 * defense
        self.fast_offense += .22 * (attack + self.offense - self.fast_offense)
        self.fast_allowed += .22 * (defense + self.allowed - self.fast_allowed)
        self.elo += elo_change
        self.last = kickoff
        self.games += 1

    def rest(self, kickoff):
        if self.last is None:
            return 0.
        days = (kickoff - self.last).total_seconds() / 86400
        return min(days, 14) - 7 if days < 30 else 0.


def replay(games, as_of, start=2010):
    """Read targets only after their release time. The same loop serves future fixtures."""
    if as_of.tzinfo is None:
        raise ValueError("Need a timezone-aware cutoff")
    teams, pending, rows = {}, deque(), []
    league = 22.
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
                total_line=g.total_line, margin_line=g.margin_line,
            ))
        if g.kickoff_utc + LAG < as_of:
            pending.append(g)
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def parameters():
    bundle = json.loads(PARAMS.read_text())
    if bundle["version"] != VERSION or bundle["through"] != THROUGH:
        raise ValueError("Unknown matchup calibration")
    for name, fields in FEATURES.items():
        head = bundle[name]
        if set(head["weights"]) != set(fields) or not 0 <= head["line_share"] <= .70:
            raise ValueError("Invalid score model contract")
        if not all(math.isfinite(v) for v in [head["intercept"], *head["weights"].values()]):
            raise ValueError("Invalid score coefficients")
    if not .03 <= bundle["logit_slope"] <= .25:
        raise ValueError("Invalid margin calibration")
    return bundle


def project(row, base_home, base_away, bundle, *, allow_lines=True):
    """Continuous score reconciliation. No minimum winning margin or fixed total band."""
    predictions, used = {}, {}
    for name, base in (("total", base_home + base_away), ("margin", base_home - base_away)):
        head = bundle[name]
        estimate = head["intercept"] + sum(row[k]*w for k, w in head["weights"].items())
        line = row.get(name + "_line")
        share = head["line_share"] if allow_lines and pd.notna(line) else 0.
        if share:
            estimate += share * (line - estimate)
        used[name] = share
        # A fixed minority weight preserves the original pipelines' matchup information.
        predictions[name] = BASE_SHARE * base + (1 - BASE_SHARE) * estimate
    total, margin = predictions["total"], predictions["margin"]
    if not (math.isfinite(total) and math.isfinite(margin)):
        raise ValueError("Invalid projection")
    home, away = (min(60., max(0., (total + sign * margin)/2)) for sign in (1, -1))
    p_home = 1 / (1 + math.exp(-bundle["logit_slope"] * (home - away)))
    return home, away, p_home, used
