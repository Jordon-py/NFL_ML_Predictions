"""Optional v2 signals; every update consumes only eligible game history."""
from collections import defaultdict, deque
from dataclasses import dataclass, field
import math

FEATURE_GROUPS = {
    "pace": ("prior_recorded_play_volume", "prior_recorded_play_volume_gap"),
    "opponent_adjusted": ("home_prior_adj_off_epa", "away_prior_adj_off_epa",
                          "home_prior_adj_def_epa", "away_prior_adj_def_epa"),
    "season_form": ("home_season_score_form", "away_season_score_form",
                    "home_season_form_games", "away_season_form_games"),
}
V2_FEATURES = tuple(column for group in FEATURE_GROUPS.values() for column in group)


@dataclass
class TeamHistory:
    recent: deque = field(default_factory=lambda: deque(maxlen=5))
    season: int | None = None
    margins: deque = field(default_factory=lambda: deque(maxlen=5))
    season_games: int = 0
    prior_margin: float = 0.0

    def advance(self, season):
        if self.season == season:
            return
        self.prior_margin = (sum(self.margins) / len(self.margins)
                             if self.margins and season == self.season + 1 else 0.0)
        self.season, self.season_games = season, 0
        self.margins.clear()

    def form(self):
        # Shrink small current-season samples toward half-strength prior season form.
        return (sum(self.margins) + 1.5 * self.prior_margin) / (len(self.margins) + 3)

    def epa(self, defense):
        i = 2 if defense else 0
        plays = [(r[i], r[i+1]) for r in self.recent
                 if math.isfinite(r[i]) and math.isfinite(r[i+1]) and r[i+1] > 0]
        return (sum(x for x, _ in plays) / sum(n for _, n in plays)
                if len(plays) >= 3 else math.nan)

    def mean(self, i):
        values = [r[i] for r in self.recent if math.isfinite(r[i])]
        return sum(values) / len(values) if len(values) >= 3 else math.nan


class HistoryV2:
    def __init__(self):
        self.teams = defaultdict(TeamHistory)

    def snapshot(self, game):
        h, a = self.teams[game.home_team], self.teams[game.away_team]
        h.advance(int(game.season))
        a.advance(int(game.season))
        return dict(zip(V2_FEATURES, (
            h.mean(4) / 2 + a.mean(4) / 2, h.mean(4) - a.mean(4),
            h.mean(5), a.mean(5), h.mean(6), a.mean(6),
            h.form(), a.form(), h.season_games, a.season_games,
        ), strict=True))

    def observe(self, game, stats, expected):
        h, a = self.teams[game.home_team], self.teams[game.away_team]
        h.advance(int(game.season))
        a.advance(int(game.season))
        he, hn, _ = stats.get((game.game_id, game.home_team), (math.nan,) * 3)
        ae, an, _ = stats.get((game.game_id, game.away_team), (math.nan,) * 3)
        if not 0 < hn <= 130:
            he = hn = math.nan
        if not 0 < an <= 130:
            ae = an = math.nan
        ho, ao, hd, ad = expected
        # Expectations come from the actual historical feature cutoff, never release time.
        h.recent.append((he, hn, ae, an, hn + an, he / hn - ad, ae / an - ao))
        a.recent.append((ae, an, he, hn, hn + an, ae / an - hd, he / hn - ho))
        margin = float(game.home_score - game.away_score)
        for team, points in ((h, margin), (a, -margin)):
            team.margins.append(points)
            team.season_games += 1

    def expectation(self, game):
        h, a = self.teams[game.home_team], self.teams[game.away_team]
        return h.epa(False), a.epa(False), h.epa(True), a.epa(True)
