"""Single append-only CSV for comparable offline forecasting experiments."""
from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path

DEFAULT_LEDGER = Path(__file__).resolve().parents[1] / "experiments/model_results.csv"
BASE_FIELDS = (
    "run_id", "utc", "dataset_sha256", "train_seasons", "validation_seasons",
    "holdout_seasons", "model", "configuration", "split", "segment", "games",
    "win_brier", "win_log_loss", "win_accuracy", "combined_score_mae", "margin_mae",
    "total_mae", "status", "notes",
)
FIELDS = BASE_FIELDS + ("cluster_silhouette", "cluster_count", "cluster_sizes", "cluster_agreement_ari")


def append_results(path: Path, rows=()) -> None:
    """Add rows as one atomic batch; fail clearly if another writer is active."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(path.suffix + ".lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(f"Results ledger is locked: {lock}") from exc
    temp = None
    os.close(descriptor)
    try:
        existing = []
        if path.exists():
            with path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                if tuple(reader.fieldnames or ()) not in (BASE_FIELDS, FIELDS):
                    raise ValueError("Results CSV schema does not match the expected columns.")
                existing = list(reader)
                if any(None in row or None in row.values() for row in existing):
                    raise ValueError("Results CSV contains a malformed row.")
        with tempfile.NamedTemporaryFile("w", dir=path.parent, newline="",
                                         encoding="utf-8", delete=False) as stream:
            temp = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(existing)
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)


def run_metadata(dataset_sha256, split, run_id=None):
    from datetime import datetime, timezone
    from uuid import uuid4

    return {
        "run_id": run_id or uuid4().hex[:12],
        "utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "dataset_sha256": dataset_sha256,
        **{f"{name}_seasons": "|".join(map(str, split[name]["seasons"]))
           for name in ("train", "validation", "holdout")},
    }


def benchmark_rows(report, note=""):
    """Convert the linear baseline benchmark's JSON to the common CSV schema."""
    meta = run_metadata(report["dataset_sha256"], report["split"])
    sections = [(split, "all", report["split"][split]["rows"], report[split])
                for split in ("validation", "holdout")]
    for season, metrics in report.get("holdout_by_season", {}).items():
        # Older JSON has no per-season sample count; leave that cell blank.
        sections.append(("holdout", season, "", metrics))
    for split, segment, games, metrics in sections:
        for model, values in metrics.items():
            yield dict(meta, model=model, configuration="linear benchmark", split=split,
                       segment=segment, games=games, status="evaluated", notes=note, **values)
