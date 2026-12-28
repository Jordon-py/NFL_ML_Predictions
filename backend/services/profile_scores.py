"""Public season results. Never send the profile or its saved games to a provider."""
from io import BytesIO
from threading import Lock
from time import monotonic

import httpx
import pandas as pd

from backend.score_sync import extract_score_entries_from_dataframe
from backend.scripts.build_enhanced_dataset import GAME_COLUMNS, SCHEDULE_URL
from backend.services.matchup_scores import LAG, LEAD, LINES, schedule_frame
from backend.services.forward_matchup import QB_FIELDS

_lock = Lock()
_games = None
_refresh_after = 0.0


def _schedule_bytes(url: str) -> BytesIO:
    with httpx.stream("GET", url, timeout=5.0, follow_redirects=True) as response:
        response.raise_for_status()
        data = BytesIO()
        for chunk in response.iter_bytes():
            if data.tell() + len(chunk) > 12 * 1024 * 1024:
                raise ValueError("Unexpected schedule size")
            data.write(chunk)
    data.seek(0)
    return data


def _games_snapshot() -> pd.DataFrame:
    """Share one validated feed per worker, even across profiles and seasons."""
    global _games, _refresh_after
    with _lock:
        if monotonic() >= _refresh_after:
            try:
                data = _schedule_bytes(SCHEDULE_URL)
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500:
                    raise
                # A CDN edge can return a 503 for one path. Retry the same repo
                # and file at its default branch, with identical validation.
                data = _schedule_bytes(SCHEDULE_URL.replace("/master/", "/HEAD/"))
            # These optional fields are pregame context. The public results route still
            # serializes only completed scores, and works even if both fields disappear.
            columns = set(GAME_COLUMNS) | set(QB_FIELDS) | {spec[0] for spec in LINES.values()}
            raw = pd.read_csv(data, usecols=columns.__contains__)
            games = schedule_frame(raw)
            for field in QB_FIELDS:
                if field in raw:
                    games[field] = raw.loc[games.index, field]
            if games.empty:
                raise ValueError("No valid games")
            _games, _refresh_after = games, monotonic() + 900
        return _games


def completed_scores(season: int) -> list[dict]:
    # The source has no live/final flag. Use the project's minimum grading delay.
    games = _games_snapshot()
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=6)
    completed = games.loc[
        (games.season == season) & (games.kickoff_utc < cutoff)
        & games.home_score.notna() & games.away_score.notna()
    ]
    return extract_score_entries_from_dataframe(completed)


def previous_form(season: int, week: int, home: str, away: str) -> dict:
    """Read the scorer's existing feed only. Exclude this week, future and ungraded games."""
    frame = _games
    if frame is None or monotonic() >= _refresh_after:
        return {}
    games = frame.loc[frame.season.eq(season)]
    target = games.loc[games.week.eq(week) & games.home_team.eq(home) & games.away_team.eq(away)]
    if len(target) != 1 or pd.isna(target.iloc[0].kickoff_utc):
        return {}
    as_of = min(pd.Timestamp.now(tz="UTC"), target.iloc[0].kickoff_utc - LEAD)
    prior = games.loc[games.week.lt(week) & games.kickoff_utc.lt(as_of - LAG)
                      & games.home_score.notna() & games.away_score.notna()].sort_values("kickoff_utc")
    form = {}
    for team in (away, home):
        rows = prior.loc[prior.home_team.eq(team) | prior.away_team.eq(team)].tail(5)
        if rows.empty:
            continue
        at_home = rows.home_team.eq(team)
        scored = rows.home_score.where(at_home, rows.away_score)
        allowed = rows.away_score.where(at_home, rows.home_score)
        form[team] = {"games": len(rows), "through_week": int(rows.week.max()),
                      "points_scored_per_game": round(float(scored.mean()), 1),
                      "points_allowed_per_game": round(float(allowed.mean()), 1)}
    return form
