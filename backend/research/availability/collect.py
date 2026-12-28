"""Collect immutable paired game-day forecasts. This job has no release permissions."""

from __future__ import annotations

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from backend.research.availability import model
from backend.research.availability.replay import paired_interval, summarize
from backend.research.forward_lab.inputs import require
from backend.scripts import train_weekly_v5 as weekly
from backend.services import forward_matchup as fm
from backend.services import verified_matchup as vm
from backend.services.matchup_scores import KEY, LAG, LEAD, schedule_frame

FIT_TIME = pd.Timestamp("2026-12-28T22:00:00Z")
WINDOW = pd.Timedelta(hours=7)
INJURIES = "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{}.csv"
STUDY = "v5-rest-availability-1"


def now():
    return pd.Timestamp.now(tz="UTC")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def frozen_model(train, bank):
    require(weekly.sha(model.HISTORY) == model.DIGEST, "Changed historical availability")
    history = model.training_rows(train, bank, pd.read_csv(model.HISTORY))
    fitted = model.fit(history, FIT_TIME)
    # Ignore platform-dependent last-bit differences in solver output.
    return {k: round(v, 10) if isinstance(v, float) else v for k, v in fitted.items()}


def injury_snapshot(year, fetch=weekly.fetch):
    try:
        content = fetch(INJURIES.format(year))
        received = now()
        require(0 < len(content) <= 8 * 1024 * 1024, "Unexpected injury download size")
        frame = pd.read_csv(BytesIO(content), low_memory=False)
        require(len(frame) > 0 and frame.season.eq(year).all(), "Wrong season")
        reports = model.index_reports(frame, received=received)
        require(bool(reports), "No usable reports")
        return reports, {"received": received.isoformat(), "sha256": hashlib.sha256(content).hexdigest()}
    except (OSError, ValueError, KeyError, AttributeError, TypeError, EOFError) as exc:
        # A feed failure must never imply that both teams are healthy.
        return {}, {"unavailable": type(exc).__name__}


def eligible(games, stamp):
    return games.loc[
        (games.kickoff_utc - LEAD > stamp)
        & (games.kickoff_utc <= stamp + WINDOW)
        & games[weekly.SCORES].isna().all(axis=1)
    ]


def capture(raw, games, train, new, vintages, stamp, snapshot, challenger):
    future = eligible(games, stamp)
    if future.empty:
        return []
    rows, data = weekly.source_rows(raw, games, new, train, stamp)
    rows = rows.merge(future[weekly.IDENTITY], on=weekly.IDENTITY, validate="1:1")
    require(
        len(rows) == len(future) and rows.complete_history.all() and rows.prior_available.all(),
        "Missing pregame context",
    )
    qbs = raw.reindex(columns=list(fm.QB_FIELDS))
    context = fm.attach_context(rows.set_index(KEY).to_dict("index"), data.join(qbs), stamp)
    legacy = vintages.set_index(weekly.IDENTITY)
    baseline = vm.parameters()
    out = []
    for index, match in future.iterrows():
        key = tuple(match[k] for k in KEY)
        row = context[key]
        require(row["forward"]["timely"] and vm.eligible(row, baseline), "Ineligible kickoff")
        ident = tuple(match[k] for k in weekly.IDENTITY)
        base = legacy.loc[ident] if ident in legacy.index else None
        bh, ba = (float(base.legacy_home), float(base.legacy_away)) if base is not None else (None, None)
        home, away, probability, info = vm.project(row, bh, ba, model=baseline)
        game = dict(
            row,
            **dict(zip(KEY, key)),
            pre_home_qb_id=qbs.at[index, "home_qb_id"],
            pre_away_qb_id=qbs.at[index, "away_qb_id"],
        )
        reports, source = snapshot.get(int(match.season), ({}, {"unavailable": "missing"}))
        if reports:
            received = pd.Timestamp(source["received"])
            require(stamp - pd.Timedelta(minutes=10) <= received <= stamp, "Stale or future snapshot")
        status = model.availability(game, reports)
        slope = baseline["logit_slope"] if info["spread_line_share"] else baseline["team_slope"]
        scores = model.compare(game, (home, away, probability, info), status, challenger, slope)
        record = {
            "study": STUDY,
            "reference": vm.EXPECTED,
            "challenger": fingerprint(challenger),
            "observed": stamp.isoformat(),
            "kickoff_utc": match.kickoff_utc.isoformat(),
            "game_id": match.game_id,
            "season": int(match.season),
            "week": int(match.week),
            "home_team": match.home_team,
            "away_team": match.away_team,
            "close": bool(abs(row["elo_edge"] + 55 * (1 - row["neutral"])) < 75),
            "report": status,
            "source": source,
            "results": scores,
        }
        out.append(record)
    return out


def check_archive(records, stamp, challenger):
    keys = set()
    for item in records:
        key = tuple(item[k] for k in KEY)
        require(
            key not in keys
            and item["study"] == STUDY
            and item["reference"] == vm.EXPECTED
            and item["challenger"] == fingerprint(challenger),
            "Duplicate or incompatible forecast",
        )
        keys.add(key)
        observed = pd.Timestamp(item["observed"])
        kickoff = pd.Timestamp(item["kickoff_utc"])
        require(
            FIT_TIME <= observed <= stamp and kickoff - WINDOW <= observed < kickoff - LEAD,
            "Invalid forecast time",
        )
        if item["report"] is not None:
            received = pd.Timestamp(item["source"]["received"])
            require(
                observed - pd.Timedelta(minutes=10) <= received <= observed
                and all(
                    pd.Timestamp(item["report"][side + "_asof"]) == received for side in model.SIDES
                ),
                "Mismatched injury snapshot",
            )
        require(set(item["results"]) == set(model.VARIANTS), "Missing forecast")
        for result in item["results"].values():
            require(
                set(result) == {"h", "a", "p", "lo", "hi"}
                and all(np.isfinite(list(result.values())))
                and 0 < result["p"] < 1
                and min(result["h"], result["a"]) >= 0
                and result["lo"] < result["h"] + result["a"] < result["hi"],
                "Invalid score",
            )
    require(len({item["game_id"] for item in records}) == len(records), "Duplicate game ID")


def grade(records, finals, stamp):
    labels = finals.set_index(weekly.IDENTITY)
    completed = []
    for item in records:
        game = {k: item[k] for k in weekly.IDENTITY}
        game["kickoff_utc"] = pd.Timestamp(game["kickoff_utc"])
        if game["kickoff_utc"] + LAG >= stamp:
            continue
        ident = tuple(game.values())
        require(ident in labels.index, "Missing or rescheduled final. Review capture identity")
        score = labels.loc[ident]
        game.update(
            close=item["close"],
            covered=item["report"] is not None,
            home_score=score.home_score,
            away_score=score.away_score,
        )
        for variant, values in item["results"].items():
            game.update({variant + "_" + k: z for k, z in values.items()})
        completed.append(game)
    if not completed:
        return {"graded": 0, "weeks": 0, "close_games": 0, "report_games": 0, "review_sample_met": False}
    data = weekly.targets(pd.DataFrame(completed))
    weeks = data.block.nunique()
    close = int(data.close.sum())
    covered = data[data.covered]
    return {
        "graded": len(data),
        "weeks": weeks,
        "close_games": close,
        "report_games": len(covered),
        "review_sample_met": len(data) >= 100 and weeks >= 6 and close >= 35,
        "pooled": summarize(data),
        "report_subset": summarize(covered) if len(covered) else None,
        "paired_total_mae_delta_95pct": paired_interval(data) if weeks >= 6 else None,
    }


def run(raw, stamp, snapshot, output, previous=None, event_loader=weekly.official_events, clock=now):
    require(stamp >= FIT_TIME and stamp.tzinfo is not None, "Invalid study time")
    output = Path(output).resolve()
    require(not output.exists() and weekly.ROOT not in output.parents, "Use a new isolated destination")
    train, bank, vintages = weekly.seed()
    challenger = frozen_model(train, bank)
    games = schedule_frame(raw)
    require(not games.duplicated(KEY).any() and games.game_id.is_unique, "Ambiguous schedule")
    new = weekly.verify_new(raw, games, train, stamp, event_loader)
    prior = []
    if previous:
        archive = Path(previous) / "archive.jsonl"
        manifest = json.loads((Path(previous) / "report.json").read_text())
        require(weekly.sha(archive) == manifest["archive_sha256"], "Changed archive")
        prior = [json.loads(s) for s in archive.read_text().splitlines()]
        require(len(prior) == manifest["locked"], "Incomplete archive")
        check_archive(prior, stamp, challenger)
    current = capture(raw, games, train, new, vintages, stamp, snapshot, challenger)
    known = {item["game_id"] for item in prior}
    added = [item for item in current if item["game_id"] not in known]
    # The lock time includes computation, not just receipt of the last feed.
    locked = clock()
    require(stamp <= locked <= stamp + pd.Timedelta(minutes=5), "Collection ran too long")
    for item in added:
        item["observed"] = locked.isoformat()
    records = prior + added
    check_archive(records, locked, challenger)
    metrics = grade(records, new, stamp)
    output.mkdir(parents=True)
    archive = output / "archive.jsonl"
    archive.write_text("".join(canonical(record) + "\n" for record in records))
    report = {
        "study": STUDY,
        "collected": locked.isoformat(),
        "reference": vm.EXPECTED,
        "serving_changed": False,
        "promotion": False,
        "locked": len(records),
        "added": len(added),
        "covered": sum(item["report"] is not None for item in records),
        "sources": {k: s for k, (_, s) in snapshot.items()},
        "challenger": fingerprint(challenger),
        "archive_sha256": weekly.sha(archive),
        "prospective": metrics,
    }
    (output / "challenger.json").write_text(canonical(challenger) + "\n")
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    raw = pd.read_csv(BytesIO(weekly.fetch(weekly.SCHEDULE_URL)), low_memory=False)
    years = eligible(schedule_frame(raw), now()).season.unique()
    snapshots = {int(year): injury_snapshot(int(year)) for year in years}
    with threadpool_limits(limits=1):
        run(raw, now(), snapshots, args.output, args.previous)


if __name__ == "__main__":
    main()
