"""Offline retrospective replay of trusted, checked-in NFL production artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, log_loss
from threadpoolctl import threadpool_limits

from backend.utils.team_codes import normalize_team_code
from backend.utils.experiment_ledger import run_metadata

OUTCOMES = ("home_points_for", "away_points_for", "home_win", "point_diff", "winner")
SCORES = ("home_points_for", "away_points_for")
FILENAMES = ("win_pipe.joblib", "home_pipe.joblib", "away_pipe.joblib")
STACK = "nn_home_win_proba"
NOTES = (
    "Exact saved joblib weights; frozen June 2026 legacy input snapshot; later labels joined by "
    "normalized ID. Historical feature capture times and live forecast outputs unavailable."
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_key(frame):
    def key(row):
        season, week, away, home = row.game_id.split("_")
        a, h = normalize_team_code(away), normalize_team_code(home)
        if (int(season), int(week), a, h) != (
            int(row.season), int(row.week),
            normalize_team_code(row.away_team), normalize_team_code(row.home_team),
        ):
            raise ValueError(f"Game ID and team/season/week values disagree: {row.game_id}")
        return f"{int(season)}_{int(week):02d}_{a}_{h}"

    out = frame.assign(canonical_id=[key(row) for row in frame.itertuples(index=False)])
    if out.canonical_id.duplicated().any():
        raise ValueError("Canonical game IDs are not one-to-one.")
    return out.set_index("canonical_id", drop=False)


def score_metrics(actual, scores):
    return {
        "combined_score_mae": float(np.abs(actual - scores).mean()),
        "margin_mae": float(np.abs(np.diff(actual, axis=1) - np.diff(scores, axis=1)).mean()),
        "total_mae": float(np.abs(actual.sum(axis=1) - scores.sum(axis=1)).mean()),
    }


def win_metrics(y, p):
    return {
        "win_brier": float(brier_score_loss(y, p)),
        "win_log_loss": float(log_loss(y, p, labels=[0, 1])),
        "win_accuracy": float(np.mean((p >= .5) == y)),
    }


def align_saved_features(model, data, medians=None):
    expected = list(model.feature_names_in_)
    missing = set(expected) - set(data)
    if missing:
        raise ValueError(f"Missing exact artifact inputs (never fabricated): {sorted(missing)}")
    leaked = set(expected) & set(OUTCOMES)
    if leaked:
        raise ValueError(f"Outcome columns in saved model contract: {leaked}")
    frame = data[expected].copy()
    if medians is not None:
        # Like legacy runtime, fill only existing numeric cells from the frozen
        # dataset. Missing columns still fail before reaching this branch.
        for col in expected:
            if col in medians and pd.notna(medians[col]):
                frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(float(medians[col]))
    return frame


def model_predict(models, data, medians=None):
    win, home, away = models
    positive = np.flatnonzero(np.asarray(win.classes_) == 1)
    if len(positive) != 1:
        raise ValueError("Saved model did not expose a single home-win class.")
    p = np.clip(win.predict_proba(align_saved_features(win, data, medians))[:, positive[0]], 1e-6, 1-1e-6)
    score_data = data.assign(**{STACK: p})
    scores = np.clip(np.column_stack([
        model.predict(align_saved_features(model, score_data, medians)) for model in (home, away)
    ]), 0, 60)
    if not np.isfinite(p).all() or not np.isfinite(scores).all():
        raise ValueError("Saved artifact yielded nonfinite outputs.")
    return p, scores


def runtime_postprocess(p, scores):
    def probability(margin):
        mixed = .75*p + .25*expit(.28*margin)
        return np.clip(.5 + .92*(mixed - .5), .02, .98)

    margin = scores[:, 0] - scores[:, 1]
    p_smoothed = probability(margin)
    adjust = ((p_smoothed > .5) & (margin <= 0)) | ((p_smoothed < .5) & (margin >= 0))
    target_margin = np.sign(p_smoothed - .5)*np.maximum(1., np.abs(logit(p_smoothed))/.28)
    total = scores.sum(axis=1)
    aligned = scores.copy()
    aligned[adjust, 0] = (total[adjust] + target_margin[adjust])/2
    aligned[adjust, 1] = (total[adjust] - target_margin[adjust])/2
    aligned = np.clip(aligned, 0, 60)
    return probability(aligned[:, 0] - aligned[:, 1]), aligned


def run(legacy, labels, model_dir, live_metadata=None):
    meta = json.loads((model_dir / "metadata.json").read_text())
    if sklearn.__version__ != meta["sklearn_version"]:
        raise ValueError(f"Requires scikit-learn {meta['sklearn_version']} to load the trusted old artifacts.")
    legacy_digest = sha(legacy)
    if legacy_digest != meta["dataset_hash"]:
        raise ValueError("Legacy input CSV checksum does not match the bundle's source checksum.")
    old = pd.read_csv(legacy, low_memory=False)
    feature_rows = add_key(old.loc[old.season.eq(2026)])
    if feature_rows[list(OUTCOMES)].notna().any().any():
        raise ValueError("Some purportedly future rows had observed same-game outcomes.")
    outcomes = pd.read_csv(labels, low_memory=False)
    actual = add_key(outcomes.loc[outcomes.season.eq(2026)].dropna(subset=list(SCORES)))
    paired = actual.index.intersection(feature_rows.index)
    skipped = sorted(set(actual.index) - set(paired))
    feature_rows = feature_rows.loc[paired]
    actual = actual.loc[paired]
    if len(paired) == 0:
        raise ValueError("No exact game matches.")
    trained_at = pd.Timestamp(meta["training_timestamp_utc"])
    if (pd.to_datetime(actual.kickoff_utc, utc=True) <= trained_at).any():
        raise ValueError("Some scored games were not after artifact training.")
    for col in ("season", "week"):
        if not np.array_equal(feature_rows[col], actual[col]):
            raise ValueError("Joined game records disagree on season or week.")

    # Only deserializes the project's trusted tracked production bundle.
    models = [joblib.load(model_dir / name) for name in FILENAMES]
    raw_p, raw_scores = model_predict(models, feature_rows)
    runtime_p, runtime_score = model_predict(models, feature_rows, old.select_dtypes(include=[np.number]).median())
    display_p, display_scores = runtime_postprocess(runtime_p, runtime_score)
    git_artifacts = {name: {"sha256": sha(model_dir / name), "size_bytes": (model_dir / name).stat().st_size}
                     for name in FILENAMES}
    live_compare = {}
    if live_metadata is not None:
        live_compare = {
            "provenance_matches": all(live_metadata["provenance"][name] == local
                                      for name, local in [
                ("trained_at", meta["training_timestamp_utc"]), ("dataset_hash", legacy_digest),
                ("bundle_version", meta["bundle_version"]), ("sklearn_version", meta["sklearn_version"]),
            ]),
            "artifact_sizes_match": all(live_metadata["artifacts"][name.removesuffix(".joblib")]["size_bytes"]
                                        == git_artifacts[name]["size_bytes"] for name in FILENAMES),
            "artifact_hashes_not_publicly_reported": True,
        }
    ledger = run_metadata(sha(labels), {
        "train": {"seasons": sorted(map(int, old.loc[old.home_win.notna(), "season"].unique()))},
        "validation": {"seasons": []}, "holdout": {"seasons": [2026]},
    })
    psets = {"saved_production_bundle_raw": (raw_p, raw_scores),
             "saved_production_runtime_approximation": (display_p, display_scores)}
    result = []
    has_market = feature_rows.home_moneyline_prob.notna().to_numpy()
    binary = actual.home_win.isin([0, 1]).to_numpy()
    for tag, (p, scores) in psets.items():
        for segment, mask in [("2026", np.ones(len(actual), dtype=bool)),
                              ("snapshot_has_moneyline", has_market),
                              ("snapshot_no_moneyline", ~has_market)]:
            take_binary = mask & binary
            if take_binary.any():
                result.append(dict(ledger, model=tag+"_winner", configuration=meta["bundle_version"],
                                   split="holdout", segment=segment, games=int(take_binary.sum()),
                                   status="evaluated", notes=NOTES,
                                   **win_metrics(actual.home_win.to_numpy()[take_binary].astype(int),p[take_binary])))
            if mask.any():
                result.append(dict(ledger, model=tag+"_score", configuration=meta["bundle_version"],
                                   split="holdout", segment=segment, games=int(mask.sum()),
                                   status="evaluated", notes=NOTES,
                                   **score_metrics(actual[list(SCORES)].to_numpy()[mask],scores[mask])))
    predictions = [{
        "canonical_id": row.canonical_id, "game_id": row.game_id, "week": int(row.week),
        "legacy_game_id": feature_rows.loc[row.canonical_id, "game_id"],
        "snapshot_has_moneyline": bool(has_market[i]),
        "home_win": int(row.home_win) if binary[i] else None,
        "actual_scores": [float(row.home_points_for), float(row.away_points_for)],
        "raw_win": float(raw_p[i]), "raw_scores": raw_scores[i].tolist(),
        "display_approx_win": float(display_p[i]), "display_approx_scores": display_scores[i].tolist(),
    } for i,row in enumerate(actual.itertuples(index=False))]
    counts = {"matched": len(actual), "binary": int(binary.sum()), "snapshot_has_moneyline": int(has_market.sum()),
              "skipped_ids": skipped}
    return {"counts": counts, "legacy_dataset_sha256": legacy_digest, "live_compare": live_compare,
            "artifacts": git_artifacts, "rows": result, "predictions": predictions,
            "limitations": ["No local or live refit; replay uses the exact old weights.",
                            "No network inference; deployed timestamps, versions and sizes are not artifact SHA proof.",
                            "Runtime approximation does not call live row selection, live schedule overrides, or Gemma.",
                            "Legacy data captured pre-season; not equivalent to week-of as-of inputs.",
                            "Per-field capture timestamps are unavailable; available old market odds can differ from candidate inputs."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("backend/models"))
    parser.add_argument("--live-metadata", type=Path)
    args = parser.parse_args()
    live_meta = json.loads(args.live_metadata.read_text()) if args.live_metadata else None
    with threadpool_limits(limits=1):
        result = run(args.legacy,args.labels,args.models,live_meta)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
