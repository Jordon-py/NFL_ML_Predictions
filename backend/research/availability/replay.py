"""Reconstruct the five original v5 holdouts, independently of prospectively saved forecasts."""

import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from backend.research.availability import model
from backend.research.forward_lab import verified as v
from backend.research.forward_lab.inputs import require
from backend.research.forward_lab.train import dump
from backend.scripts import train_weekly_v5 as weekly
from backend.services import verified_matchup as vm
from backend.services.matchup_scores import LAG


def build_reports(data, folder):
    raw = pd.concat([pd.read_csv(folder / f"injuries_{year}.csv") for year in range(2020, 2025)])
    indexed = model.index_reports(raw)
    records = []
    for game in data.loc[data.season.between(2020, 2024)].to_dict("records"):
        status = model.availability(game, indexed)
        if status:
            records.append(dict(game_id=game["game_id"], **status))
    return pd.DataFrame(records).sort_values("game_id").reset_index(drop=True)


def summarize(rows):
    report = {}
    for variant in model.VARIANTS:
        d = rows.rename(columns={variant + "_" + key: key for key in ("h", "a", "p", "lo", "hi")})
        metrics = v.metrics(d)
        close = d[d.close]
        metrics["close_total_mae"] = (
            float(abs(close.total - close.h - close.a).mean()) if len(close) else None
        )
        report[variant] = {
            k: (None if isinstance(x, float) and not np.isfinite(x) else x) for k, x in metrics.items()
        }
    return report


def paired_interval(rows):
    # Sample entire weeks, keeping the four forecasts for each game together.
    rng = np.random.default_rng(172)
    result = {}
    for version in model.VARIANTS[1:]:
        gap = abs(rows.total - rows[version + "_h"] - rows[version + "_a"]) - abs(
            rows.total - rows.v5_h - rows.v5_a
        )
        blocks = gap.groupby(rows.block).agg(["sum", "size"]).to_numpy()
        sampled = blocks[rng.integers(len(blocks), size=(5000, len(blocks)))].sum(axis=1)
        result[version] = np.quantile(sampled[:, 0] / sampled[:, 1], [0.025, 0.975]).tolist()
    return result


def run(root, folder, dest):
    dest.mkdir(parents=True, exist_ok=False)
    ledger = weekly.ROOT / "data/datasets/verified_w15_w16.csv"
    require(weekly.sha(ledger) == v.LEDGER_SHA256, "Revised score ledger")
    data = v.dataset(root, pd.read_csv(ledger, parse_dates=["kickoff_utc"]))
    train, bank, _ = weekly.seed()
    reports = build_reports(data, folder)
    payload = gzip.compress(reports.to_csv(index=False, lineterminator="\n").encode(), mtime=0)
    dest.joinpath(model.HISTORY.name).write_bytes(payload)
    print("Report digest", hashlib.sha256(payload).hexdigest(), flush=True)
    history = model.training_rows(train, bank, reports)
    results = []
    for name, start, end in [
        ("2023", 202301, 202322),
        ("2024", 202401, 202422),
        ("2025", 202501, 202522),
        ("2026-W03-14", 202603, 202614),
        ("2026-W15-16", 202615, 202616),
    ]:
        held = data[data.block.between(start, end)]
        cutoff = held.cutoff.min()
        earlier = train[train.kickoff_utc + LAG < cutoff]
        prior = bank[bank.kickoff_utc + LAG < cutoff]
        require(not set(earlier.game_id).intersection(held.game_id), "Overlapping fold")
        reference = v.fit(earlier, prior, cutoff)
        challenger = model.fit(history, cutoff)
        lookup = reports.set_index("game_id").to_dict("index")
        for game in held.to_dict("records"):
            raw = vm.project(*v.inputs(game), model=reference)
            status = lookup.get(game["game_id"])
            scores = model.compare(game, raw, status, challenger, reference["logit_slope"])
            record = {
                k: game[k]
                for k in (
                    "game_id",
                    "block",
                    "close",
                    "total",
                    "margin",
                    "home_score",
                    "away_score",
                    "home_win",
                )
            }
            record.update(fold=name, covered=status is not None)
            for variant, values in scores.items():
                record.update({variant + "_" + k: t for k, t in values.items()})
            results.append(record)
    rows = pd.DataFrame(results)
    require(len(rows) == 1062 and rows.game_id.is_unique, "Unexpected holdout coverage")
    pooled = summarize(rows)
    require(abs(pooled["v5"]["total_mae"] - 10.218953613045638) < 1e-8, "Reference parity failed")
    evidence = {
        "pooled": pooled,
        "report_coverage": summarize(rows[rows.covered]),
        "by_fold": {k: summarize(d) for k, d in rows.groupby("fold")},
        "total_mae_delta_95pct": paired_interval(rows),
        "report_sources": {f.name: weekly.sha(f) for f in sorted(folder.glob("injuries_202[0-4].csv"))},
    }
    dump(dest / "evaluation.json", evidence)
    rows.to_csv(dest / "paired-replay.csv", index=False)
    print(pooled, evidence["total_mae_delta_95pct"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "injuries", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.archive, args.injuries, args.output)
