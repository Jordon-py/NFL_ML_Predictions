"""Public season results. Never send the profile or its saved games to a provider."""
from io import BytesIO
from threading import Lock
from time import monotonic

import httpx
import pandas as pd

from backend.score_sync import extract_score_entries_from_dataframe
from backend.scripts.build_enhanced_dataset import GAME_COLUMNS, SCHEDULE_URL
from backend.services.matchup_scores import LINES, schedule_frame
from backend.services.forward_matchup import QB_FIELDS

_lock = Lock()
_games = None
_refresh_after = 0.0


def _games_snapshot() -> pd.DataFrame:
    """Share one validated feed per worker, even across profiles and seasons."""
    global _games, _refresh_after
    with _lock:
        if monotonic() >= _refresh_after:
            with httpx.stream("GET", SCHEDULE_URL, timeout=5.0, follow_redirects=True) as response:
                response.raise_for_status()
                data = BytesIO()
                for chunk in response.iter_bytes():
                    if data.tell() + len(chunk) > 12 * 1024 * 1024:
                        raise ValueError("Unexpected schedule size")
                    data.write(chunk)
            data.seek(0)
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
