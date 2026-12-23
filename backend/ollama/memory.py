"""Optional, bounded CSV context for offline analyst sessions."""

from __future__ import annotations

import logging
import re
import os
from pathlib import Path
from typing import Optional

import pandas as pd
from backend.ollama.coach import SYSTEM, team_mentions

log = logging.getLogger(__name__)

DEFAULT_CSV = Path(__file__).resolve().parents[1] / "data" / "datasets" / "game_features_20260531_clean.csv"


class NFLMemory:
    """Load the NFL feature dataset and build bounded prompt context."""

    def __init__(self, csv_path: Optional[str] = None):
        path = csv_path or os.getenv("NFL_DATASET_PATH", str(DEFAULT_CSV))
        self.csv_path = Path(path)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"NFL dataset not found: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path)
        log.info("Loaded %s NFL games from %s", f"{len(self.df):,}", self.csv_path.name)
        self.data_summary = self.summarize_data()
        self.system_prompt = self.build_system_prompt()

    def summarize_data(self) -> str:
        """Build a concise schema and key-stat summary for the system prompt."""
        df = self.df
        teams = sorted(df["home_team"].dropna().unique()) if "home_team" in df.columns else []
        seasons = sorted(df["season"].dropna().unique()) if "season" in df.columns else []

        key_cols = [
            "season", "week", "game_id", "home_team", "away_team",
            "home_points_for", "away_points_for", "point_diff", "winner",
            "home_prior_win_pct_3", "home_prior_pf_avg_3", "home_prior_pa_avg_3",
            "away_prior_win_pct_3", "away_prior_pf_avg_3", "away_prior_pa_avg_3",
            "home_prior_off_epa_per_play_3", "away_prior_off_epa_per_play_3",
            "spread_line", "total_line", "game_type",
            "home_win_prob_spread", "away_win_prob_spread",
            "surface", "roof", "temp", "wind",
        ]
        available = [c for c in key_cols if c in df.columns]

        return (
            f"DATASET: NFL game features ({len(df):,} rows, {len(df.columns)} columns)\n"
            f"SEASONS: {seasons[0] if seasons else 'unknown'}-{seasons[-1] if seasons else 'unknown'}\n"
            f"TEAMS ({len(teams)}): {', '.join(teams)}\n"
            f"KEY COLUMNS: {', '.join(available)}\n"
            f"ALL COLUMNS: {', '.join(df.columns[:60])}... ({len(df.columns)} total)\n"
        )

    def build_system_prompt(self) -> str:
        return SYSTEM

    def get_system_prompt(self):
        return self.system_prompt

    def get_relevant_context(self, question):
        return self.relevant_context(question)

    def relevant_context(self, question):
        """Give the CLI at most five prior games. Never attach data to generic questions."""
        teams = team_mentions(question)
        year = re.search(r"\b(19\d\d|20\d\d)\b", question)
        week = re.search(r"\b(?:week|w)\s*(\d{1,2})\b", question, re.I)
        fields = ["season", "week", "away_team", "home_team", "away_points_for", "home_points_for"]
        if not teams or not year or not week or not set(fields).issubset(self.df.columns):
            return "To look up prior results, include a team, season and week."
        df = self.df[fields].dropna()
        games = df.loc[df.season.eq(int(year[1])) & df.week.lt(int(week[1]))
                       & (df.home_team.isin(teams) | df.away_team.isin(teams))]
        return games.sort_values("week").tail(5).to_json(orient="records")
