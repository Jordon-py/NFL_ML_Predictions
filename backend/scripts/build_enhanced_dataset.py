"""Collect NFL data and build one compact, pregame-only game table."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import heapq
import itertools
import json
import math
import os
from pathlib import Path
import tempfile
import time
from urllib.request import Request, urlopen

import pandas as pd

try:
    from .enhanced_dataset_features import FEATURE_GROUPS, V2_FEATURES, HistoryV2
except ImportError:  # direct CLI invocation
    from enhanced_dataset_features import FEATURE_GROUPS, V2_FEATURES, HistoryV2

SCHEDULE_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
TEAM_URL = "https://github.com/nflverse/nflverse-data/releases/download/stats_team/stats_team_week_{year}.csv"
GAME_COLUMNS = ("game_id", "season", "week", "game_type", "gameday", "gametime",
                "home_team", "away_team", "home_score", "away_score", "location")
STATS_COLUMNS = ("game_id", "team", "passing_epa", "rushing_epa", "attempts",
                 "sacks_suffered", "carries", "passing_interceptions", "fumbles_lost_total")
KEYS = ("game_id", "season", "week", "game_type", "kickoff_utc", "feature_cutoff_utc",
        "home_team", "away_team")
FEATURES = ("is_neutral", "elo_diff_pre", "rest_diff",
            "home_prior_pf_avg_5", "home_prior_pa_avg_5",
            "away_prior_pf_avg_5", "away_prior_pa_avg_5",
            "home_prior_off_epa_per_recorded_play_5", "away_prior_off_epa_per_recorded_play_5",
            "home_prior_def_epa_per_recorded_play_5", "away_prior_def_epa_per_recorded_play_5",
            "prior_turnover_margin_diff_5")
TARGETS = ("home_points_for", "away_points_for", "home_win")
ALIASES = {"OAK": "LV", "SD": "LAC", "STL": "LAR", "LA": "LAR", "JAC": "JAX", "WSH": "WAS"}
NFL_TEAMS = set("ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC "
                "LAC LAR LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS".split())
REG_POST = {"REG", "WC", "DIV", "CON", "SB"}


def atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(payload)
        os.replace(temp, path)
    finally:
        if temp:
            temp.unlink(missing_ok=True)


def fetch_csv(url, path, *, offline, max_age, required_columns):
    """Reuse recent validated snapshots; don't silently pass stale data on failure."""
    path = Path(path)
    if path.is_file() and (offline or (time.time() - path.stat().st_mtime) / 3600 < max_age):
        data = path.read_bytes()
    elif offline:
        raise FileNotFoundError(f"Offline cache is missing {path.name}.")
    else:
        for attempt in range(3):
            try:
                request = Request(url, headers={"User-Agent": "NFL-Predict-Dataset/1.0"})
                with urlopen(request, timeout=25) as response:
                    data = response.read(32 * 1024 * 1024 + 1)
                if len(data) > 32 * 1024 * 1024:
                    raise ValueError(f"Source is unexpectedly large: {url}")
                break
            except (OSError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(0.5 * 2**attempt)
        validate_schema(data, required_columns, url)
        atomic_write(path, data)
    validate_schema(data, required_columns, url)
    return {"url": url, "sha256": hashlib.sha256(data).hexdigest(),
            "cached_at_utc": pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC").isoformat()}


def validate_schema(data, columns, url):
    import csv
    line = data.split(b"\n", 1)[0].decode("utf-8-sig")
    names = next(csv.reader([line]), [])
    if not set(columns).issubset(names):
        raise ValueError(f"Unexpected CSV schema from {url}.")


def normalize_team(series):
    return series.astype("string").str.strip().str.upper().replace(ALIASES)


def numbers(frame, columns):
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame[column] = frame[column].where(frame[column].map(lambda n: pd.notna(n) and math.isfinite(n)))


def dedup(frame, key, name):
    frame = frame.drop_duplicates()
    if frame.duplicated(list(key)).any():
        raise ValueError(f"Conflicting duplicate {name} records detected.")
    return frame


def clean_games(raw, start, end):
    g = raw.loc[raw.game_type.isin(REG_POST), list(GAME_COLUMNS)].copy()
    numbers(g, ["season", "week", "home_score", "away_score"])
    g = g[g.season.between(start - 1, end)].copy()
    for field in ("home_team", "away_team"):
        g[field] = normalize_team(g[field])
    start_time = g.gameday.astype("string") + " " + g.gametime.astype("string")
    local = pd.to_datetime(start_time, format="%Y-%m-%d %H:%M", errors="coerce")
    g["kickoff_utc"] = local.dt.tz_localize("America/New_York", ambiguous="NaT",
                                           nonexistent="NaT").dt.tz_convert("UTC")
    valid = (g.kickoff_utc.notna() & g.game_id.notna() & g.week.notna()
             & g.home_team.notna() & g.away_team.notna() & g.home_team.ne(g.away_team)
             & g.home_team.isin(NFL_TEAMS)
             & g.away_team.isin(NFL_TEAMS)
             & g.location.isin(["Home", "Neutral"]))
    rejected = int((~valid).sum())
    g = dedup(g.loc[valid].drop(columns=["gameday", "gametime"]), ("game_id",), "schedule")
    pair = g[["home_score", "away_score"]]
    complete = (pair.notna() & pair.ge(0) & pair.le(100) & pair.mod(1).eq(0)).all(axis=1)
    g.loc[~complete, ["home_score", "away_score"]] = float("nan")
    return g.sort_values(["kickoff_utc", "game_id"]), rejected


def clean_stats(raw):
    s = raw.loc[:, list(STATS_COLUMNS)].copy()
    s["team"] = normalize_team(s["team"])
    fields = STATS_COLUMNS[2:]
    numbers(s, fields)
    s = dedup(s.dropna(subset=["game_id", "team"]), ("game_id", "team"), "team stats")
    s["recorded_plays"] = s.attempts + s.sacks_suffered + s.carries
    s["epa"] = (s.passing_epa + s.rushing_epa).where(s.recorded_plays.gt(0))
    s["giveaways"] = (s.passing_interceptions + s.fumbles_lost_total).where(
        s.passing_interceptions.ge(0) & s.fumbles_lost_total.ge(0))
    return {(r.game_id, r.team): (r.epa, r.recorded_plays, r.giveaways)
            for r in s.itertuples(index=False)}


def avg(values, min_games):
    good = [value for value in values if math.isfinite(value)]
    return sum(good) / len(good) if len(good) >= min_games else math.nan


def rate(events, index, min_games=3):
    pairs = [(e[index], e[index + 1]) for e in events
             if math.isfinite(e[index]) and math.isfinite(e[index + 1]) and e[index + 1] > 0]
    return sum(x for x, _ in pairs) / sum(n for _, n in pairs) if len(pairs) >= min_games else math.nan


def build_dataset(games, stats, *, start, as_of, lead_minutes, results_lag_hours, feature_version=1):
    """Replay kickoff and result availability separately, not current-game outcome rows."""
    history = defaultdict(lambda: deque(maxlen=5))
    extended = HistoryV2() if feature_version == 2 else None
    ratings = {}
    releases = []
    sequence = itertools.count()
    lag = pd.Timedelta(results_lag_hours, unit="h")
    lead = pd.Timedelta(lead_minutes, unit="min")

    def rating(team, season):
        previous, last = ratings.get(team, (1500.0, season))
        return 1500 + (previous - 1500) * (0.67 ** max(0, season - last))

    def release_until(cutoff):
        while releases and releases[0][0] < cutoff:
            _, _, game, expected = heapq.heappop(releases)
            if extended is not None:
                extended.observe(game, stats, expected)
            h, a = game.home_team, game.away_team
            season = int(game.season)
            hr, ar = rating(h, season), rating(a, season)
            expected = 1 / (1 + 10 ** ((ar - hr - (0 if game.location == "Neutral" else 55))/400))
            outcome = (1.0 if game.home_score > game.away_score else
                       0.0 if game.home_score < game.away_score else 0.5)
            delta = 20 * (outcome - expected)
            ratings[h], ratings[a] = (hr + delta, season), (ar - delta, season)
            missing = (math.nan,) * 3
            h_epa, h_plays, h_to = stats.get((game.game_id, h), missing)
            a_epa, a_plays, a_to = stats.get((game.game_id, a), missing)
            history[h].append((game.kickoff_utc, game.home_score, game.away_score,
                               h_epa, h_plays, a_epa, a_plays, a_to - h_to))
            history[a].append((game.kickoff_utc, game.away_score, game.home_score,
                               a_epa, a_plays, h_epa, h_plays, h_to - a_to))

    output = []
    for game in games.itertuples(index=False):
        kickoff = game.kickoff_utc
        cutoff = min(kickoff - lead, as_of)
        release_until(cutoff)
        h, a = game.home_team, game.away_team
        h_hist, a_hist = history[h], history[a]
        h_days = (kickoff - h_hist[-1][0]).total_seconds()/86400 if h_hist else math.nan
        a_days = (kickoff - a_hist[-1][0]).total_seconds()/86400 if a_hist else math.nan
        season = int(game.season)
        known = pd.notna(game.home_score) and pd.notna(game.away_score) and kickoff + lag < as_of
        if season >= start:
            output.append({
                "game_id": game.game_id, "season": season, "week": int(game.week),
                "game_type": game.game_type, "kickoff_utc": kickoff, "feature_cutoff_utc": cutoff,
                "home_team": h, "away_team": a, "is_neutral": int(game.location == "Neutral"),
                "elo_diff_pre": rating(h, season) - rating(a, season),
                "rest_diff": min(h_days, 21) - min(a_days, 21),
                "home_prior_pf_avg_5": avg((e[1] for e in h_hist), 3),
                "home_prior_pa_avg_5": avg((e[2] for e in h_hist), 3),
                "away_prior_pf_avg_5": avg((e[1] for e in a_hist), 3),
                "away_prior_pa_avg_5": avg((e[2] for e in a_hist), 3),
                "home_prior_off_epa_per_recorded_play_5": rate(h_hist, 3),
                "away_prior_off_epa_per_recorded_play_5": rate(a_hist, 3),
                "home_prior_def_epa_per_recorded_play_5": rate(h_hist, 5),
                "away_prior_def_epa_per_recorded_play_5": rate(a_hist, 5),
                "prior_turnover_margin_diff_5": avg((e[7] for e in h_hist), 3) - avg((e[7] for e in a_hist), 3),
                **(extended.snapshot(game) if extended is not None else {}),
                "home_points_for": game.home_score if known else math.nan,
                "away_points_for": game.away_score if known else math.nan,
                "home_win": int(game.home_score > game.away_score)
                if known and game.home_score != game.away_score else math.nan,
            })
        if known:
            heapq.heappush(releases, (kickoff + lag, next(sequence), game,
                                    extended.expectation(game) if extended is not None else None))
    features = (*FEATURES, *V2_FEATURES) if extended is not None else FEATURES
    return pd.DataFrame(output, columns=[*KEYS, *features, *TARGETS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=2018)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--as-of", help="Explicit snapshot time in ISO 8601 with timezone; defaults to now UTC.")
    parser.add_argument("--lead-minutes", type=int, default=60)
    parser.add_argument("--results-lag-hours", type=int, default=24)
    parser.add_argument("--cache-dir", type=Path, default=Path("backend/data/enhanced_cache"))
    parser.add_argument("--cache-hours", type=float, default=12)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--feature-version", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("backend/data/enhanced"))
    args = parser.parse_args()
    if not 2000 <= args.start <= args.end or args.lead_minutes < 0 or args.results_lag_hours < 6 or args.cache_hours < 0:
        parser.error("Use 2000 <= start <= end, a nonnegative lead/cache, and a results lag of at least 6 hours.")
    as_of = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.now("UTC")
    if as_of.tz is None or pd.isna(as_of):
        parser.error("--as-of requires an explicit timezone, such as Z.")
    as_of = as_of.tz_convert("UTC")
    if args.end > as_of.year + 1:
        parser.error("--end cannot be more than one year past the snapshot year.")
    schedule = args.cache_dir / "games.csv"
    def acquire(url, path, columns):
        return fetch_csv(url, path, offline=args.offline, max_age=args.cache_hours, required_columns=columns)
    sources = [acquire(SCHEDULE_URL, schedule, GAME_COLUMNS)]
    games, rejected = clean_games(pd.read_csv(schedule, usecols=list(GAME_COLUMNS)), args.start, args.end)
    if games.loc[games.season.ge(args.start)].empty:
        raise ValueError("No schedule rows in the requested season range.")
    stats_paths = [(int(y), args.cache_dir / f"team_week_{int(y)}.csv") for y in sorted(
        games.loc[games.kickoff_utc.add(pd.Timedelta(args.results_lag_hours, unit="h")).lt(as_of)
                  & games.home_score.notna() & games.away_score.notna(), "season"].unique())]
    with ThreadPoolExecutor(max_workers=4) as pool:
        sources.extend(pool.map(lambda yp: acquire(TEAM_URL.format(year=yp[0]), yp[1], STATS_COLUMNS),
                                stats_paths))
    team_rows = pd.concat([pd.read_csv(path, usecols=list(STATS_COLUMNS)) for _, path in stats_paths],
                          ignore_index=True) if stats_paths else pd.DataFrame(columns=STATS_COLUMNS)
    out = build_dataset(games, clean_stats(team_rows), start=args.start, as_of=as_of,
                        lead_minutes=args.lead_minutes, results_lag_hours=args.results_lag_hours,
                        feature_version=args.feature_version)
    features = (*FEATURES, *V2_FEATURES) if args.feature_version == 2 else FEATURES
    data = out.to_csv(index=False, float_format="%.7f", lineterminator="\n").encode("utf-8")
    manifest = {
        "dataset_sha256": hashlib.sha256(data).hexdigest(),
        "as_of_utc": as_of.isoformat(), "lead_minutes": args.lead_minutes,
        "results_lag_hours": args.results_lag_hours, "season_range": [args.start,args.end],
        "rows": len(out), "rejected_schedule_rows_including_warmup": rejected,
        "completed": int(out.home_points_for.notna().sum()),
        "decisive_labeled": int(out.home_win.notna().sum()),
        "unlabeled_scores": int(out.home_points_for.isna().sum()),
        "feature_columns": list(features), "target_columns": list(TARGETS),
        **({"feature_version": 2, "added_feature_groups": FEATURE_GROUPS}
           if args.feature_version == 2 else {}), "sources": sources,
        "coverage": {col: round(float(out[col].notna().mean()), 5) for col in features},
        "by_season": {str(y): {"rows": len(b), "completed": int(b.home_points_for.notna().sum())}
                      for y,b in out.groupby("season")},
        "limitations": ["Past box scores use a conservative assumed availability lag, not archived publication timestamps.",
                        "No market odds, starting-QB or injury data without independently timestamped pregame feeds.",
                        "Upcoming-game rows represent this snapshot; rebuild before kickoff."],
    }
    stem = "nfl_enhanced_v2" if args.feature_version == 2 else "nfl_enhanced"
    atomic_write(args.output_dir / f"{stem}.csv", data)
    atomic_write(args.output_dir / f"{stem}_manifest.json",
                 (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode())
    print(json.dumps({k: manifest[k] for k in ("rows","completed","unlabeled_scores","coverage","dataset_sha256")},
                     indent=2))


if __name__ == "__main__":
    main()
