"""Reproduce the manual Week 16 v6 release from the frozen seed and contemporaneous feeds."""

import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from backend.research.availability import model
from backend.research.forward_lab import verified
from backend.research.forward_lab.inputs import require
from backend.research.forward_lab.train import dump
from backend.scripts import train_weekly_v5 as weekly

AS_OF = pd.Timestamp("2026-12-28T23:01:30Z")


def fit(raw, events):
    train, bank, _ = weekly.seed()
    games = weekly.schedule_frame(raw)
    # Reject revised scores, new games (even inside the normal 24-hour lag) or a
    # missing final. This release is specific to the final 31 verified fixtures.
    require(weekly.verify_new(raw, games, train, AS_OF).empty, "New mature result")
    finals = games[games.season.ge(2026) & games[weekly.SCORES].notna().any(axis=1)]
    require(len(finals) == train.season.eq(2026).sum() == 239, "Changed 2026 cohort")
    recent = verified.verify_results(raw, events, AS_OF)
    require(
        len(recent) == 31 and recent.kickoff_utc.max() == train.kickoff_utc.max(),
        "Latest final missing",
    )
    require(weekly.sha(model.HISTORY) == model.DIGEST, "Changed report history")
    core = verified.fit(train, bank, verified.AS_OF)
    history = model.training_rows(train, bank, pd.read_csv(model.HISTORY))
    correction = model.fit_released(history, AS_OF)
    require(
        correction["fit_games"] == 1900 and correction["report_games"] == 1394,
        "Unexpected correction cohort",
    )
    return {
        "version": "matchup-v6",
        "forecast_cutoff": AS_OF.isoformat(),
        "latest_game": recent.loc[recent.kickoff_utc.idxmax(), "game_id"],
        "report_sha256": model.DIGEST,
        "core": core,
        "correction": correction,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("schedule", "week15", "week16", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    events = []
    for path in (args.week15, args.week16):
        feed = json.loads(path.read_bytes())
        events.extend(feed["events"] if isinstance(feed, dict) else feed)
    with threadpool_limits(1):
        bundle = fit(pd.read_csv(args.schedule, low_memory=False), events)
    dump(args.output, bundle)
    print(weekly.sha(args.output), bundle["latest_game"], bundle["correction"])
