"""Reproducible matchup-v4 training on released, out-of-fold v3-family errors only."""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.special import expit, logit

from .evaluate import bootstrap, summarize
from .inputs import LAG, digest, require
from .release import REFERENCE_ERRORS
from .train import dump
from backend.services import forward_matchup as fm

HOLDOUT = pd.Timestamp("2026-12-18T00:15:00Z")
PENALTY = 60.
BANDWIDTH = 5.
PRIOR = 300.
INPUTS = ["team_total", "team_margin", "E_total", "E_margin", "E_p"]
SCENARIOS = ["V3", "Global temperature", "Global offset", "Unpooled", "Adaptive only", "Retrieval only", "V4"]
GRID = 4  # Group earlier forecasts by quarter point. Inference remains continuous.


def history(root):
    path = root / "output/out_of_fold.csv"
    require(digest(path) == REFERENCE_ERRORS, "Changed reference bank")
    data = pd.read_csv(path, parse_dates=["kickoff_utc", "last_train", "cutoff", "fitted_before", "observed"])
    data = data.loc[data.block <= 202614].copy()
    require(data.game_id.is_unique and len(data) == 1869, "Invalid forecast bank")
    require((data.observed <= data.cutoff).all() and (data.cutoff < data.kickoff_utc).all(), "Late observation")
    require((data.fitted_before <= data.cutoff).all() and
            (data.last_train + LAG < data.fitted_before).all(), "In-sample prediction")
    require(data[INPUTS].notna().all().all(), "Missing prediction input")
    return data


def temperature_features(data):
    """Only information known to the scorer before kickoff."""
    level = (data.team_total.to_numpy() - 45) / 6
    disagreement = abs(data.team_margin.to_numpy() - data.E_margin.to_numpy()) / 4
    return np.column_stack([np.tanh(level), -np.tanh(disagreement)])


def fit_temperature(data, constant=False):
    won = data.loc[data.home_win.notna() & data.pre_margin.notna()]
    y = won.home_win.to_numpy()
    z = logit(won.E_p.to_numpy())
    x = np.ones((len(won), 1)) if constant else temperature_features(won)

    def objective(w):
        # Positive inverse temperature preserves the winner even in close games.
        scaled = z * np.exp(x @ w)
        loss = np.logaddexp(0, scaled) - scaled * y
        gradient = x.T @ (scaled * (expit(scaled) - y)) + PENALTY * w
        return loss.sum() + PENALTY * (w @ w) / 2, gradient

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS")
    require(result.success or np.linalg.norm(result.jac) < 1e-5, "Calibration did not converge")
    return result.x.tolist()


def fit(data, before):
    require(data.game_id.is_unique and (data.kickoff_utc + LAG < before).all(), "Unreleased label")
    require((data.last_train + LAG < data.fitted_before).all() and
            (data.fitted_before <= data.cutoff).all(), "Invalid source cutoff")
    require(data.total.notna().all() and data.block.max() <= 202614, "Invalid training week")
    return fit_validated(data, before)


def fit_validated(data, before):
    """Fit after the caller has checked its release-specific label and cutoff rules."""
    # Each key represents a collection of earlier forecasts. Keep only sufficient statistics.
    bank = pd.DataFrame({"key": np.rint(abs(data.E_margin) * GRID).astype(int),
                         "error": data.total - data.E_total})
    bins = bank.groupby("key", sort=True).error.agg(["size", "sum"])
    return dict(version="matchup-v4", parent_sha256=fm.EXPECTED, forecast_before=before.isoformat(),
                through_block=int(data.block.max()), games=len(data), decisive=int(data.home_win.count()),
                calibrated=int((data.home_win.notna() & data.pre_margin.notna()).sum()), blend=.5,
                temperature=fit_temperature(data), penalty=PENALTY, bandwidth=BANDWIDTH,
                prior=PRIOR, memory=[[int(k)/GRID, int(n), float(e)] for k,n,e in bins.itertuples()])


def apply(model, x):
    require(list(x.columns) == INPUTS, "Only pregame projections may enter inference")
    p = expit(logit(x.E_p.to_numpy()) * np.exp(temperature_features(x) @ model["temperature"]))
    keys, counts, errors = np.asarray(model["memory"]).T
    distance = (abs(x.E_margin.to_numpy()[:, None]) - keys) / model["bandwidth"]
    weights = np.exp(-.5 * distance**2)
    offset = (weights @ errors) / (model["prior"] + weights @ counts)
    return p, offset


def score(data, prior, model, offsets):
    x = data[INPUTS]
    raw, delta = apply(model, x)
    # Logarithmic pooling halves the influence of uncertain calibration adjustments.
    share = model["blend"]
    p = expit((1-share) * logit(x.E_p.to_numpy()) + share * logit(raw))
    p = np.where(data.pre_margin.notna(), p, x.E_p)
    temp, = fit_temperature(prior, constant=True)
    global_probability = expit(logit(x.E_p) * np.exp(temp))
    global_shift = (prior.total - prior.E_total).sum() / (len(prior) + PRIOR)
    out = []
    for name in SCENARIOS:
        row = data[["game_id","season","week","block","kickoff_utc","cutoff","home_team","away_team",
                    "home_score","away_score","total","margin","home_win","close"] + INPUTS].copy()
        row["model"] = name
        row["training_cutoff"] = model["forecast_before"]
        row["p_home"] = p if name in {"V4","Adaptive only"} else (
            global_probability if name == "Global temperature" else raw if name == "Unpooled" else x.E_p)
        row["p_home"] = row.p_home.where(data.pre_margin.notna(), x.E_p)
        adjustment = delta if name in {"V4","Retrieval only"} else global_shift if name == "Global offset" else 0.
        row["pred_total"] = x.E_total + adjustment
        row["pred_margin"] = x.E_margin
        row["pred_home"] = (row.pred_total + row.pred_margin) / 2
        row["pred_away"] = (row.pred_total - row.pred_margin) / 2
        # Retain v3's calibrated total quantiles exactly. Their coverage is a separate target.
        row["lo80"], row["hi80"] = x.E_total + offsets[0], x.E_total + offsets[1]
        require(((row.p_home > .5) == (row.pred_home > row.pred_away)).all(), "Winner reversal")
        out.append(row)
    return pd.concat(out, ignore_index=True)


def partial(root, extra):
    """Rebuild the W14 baseline with frozen inputs, then attach W15 labels for evaluation."""
    from .inputs import load
    from .baseline import components
    from .models import FEATURES, predict
    import joblib
    path = root / "week14/combined_week14.joblib"
    require(digest(path) == "23cc4301448309018c7dd6df384084f809fa820a363747820ecf5a6429ef1474",
            "Use the original trusted Week 14 fit")
    pack = joblib.load(path)
    require(pack["last_train"] + LAG < HOLDOUT and pack["through_week"] == 14, "Unexpected parent fit")
    df = load(root / "data", verify=False).query("block == 202615").copy()
    pred = predict(pack, df[FEATURES])[0]["E"]
    df["E_total"], df["E_margin"], df["E_p"] = pred[:,0]+pred[:,1], pred[:,0]-pred[:,1], pred[:,2]
    before = components(df, pack["core"])
    df[["team_total","team_margin"]] = before[["team_total","team_margin"]]
    # Deliberately delayed outcome join. No updated lines or game-time starters get into inference.
    finals = pd.read_csv(extra / "week15_16.csv").query("week == 15").set_index("game_id")
    require(len(finals) == len(df) == 16 and set(finals.index)==set(df.game_id), "Wrong week")
    for col in ("home_score","away_score"):
        actual = df.game_id.map(finals[col])
        require((df[col].isna() | df[col].eq(actual)).all() and actual.notna().all(), "Score revision")
        df[col] = actual
    require(tuple(finals.loc["2026_15_NE_KC", ["home_score","away_score"]]) == (20,23), "New final changed")
    df["total"], df["margin"] = df.home_score + df.away_score, df.home_score - df.away_score
    df["home_win"] = (df.margin > 0).astype(float).where(df.margin != 0)
    return df


def later_vintage(root, bank):
    """Same fixtures and outcomes. Only the as-of pregame price snapshot changes."""
    frame = pd.read_csv(root / "output/sensitivity_games.csv")
    observed = frame.query("vintage == 'sunday' and model == 'E' and week <= 14")
    joined = bank[bank.season.eq(2026)].merge(observed[["game_id", "update", "pre_margin",
            "pred_total","pred_margin","p_home"]], on="game_id", validate="1:1", suffixes=("", "_late"))
    stamp = pd.to_datetime(joined["update"], utc=True)
    require(len(joined) == 160 and (stamp > joined.observed).all() and
            (stamp <= joined.cutoff).all(), "Bad sensitivity vintage")
    joined["pre_margin"] = joined.pre_margin_late
    joined["E_total"],joined["E_margin"],joined["E_p"] = joined.pred_total,joined.pred_margin,joined.p_home
    return joined


def run(root, source, dest):
    dest.mkdir(parents=True, exist_ok=False)
    data = history(root)
    results, pairs, rows, folds = [], [], [], []
    for year in [2023, 2024, 2025, 2026, None]:
        test = data.loc[data.season.eq(year)] if year else partial(root, source)
        cutoff = test.cutoff.min() if year else HOLDOUT
        train = data.loc[data.kickoff_utc + LAG < cutoff]
        require(not set(train.game_id).intersection(test.game_id), "Overlapping games")
        model = fit(train, cutoff)
        folds.append(model)
        q = np.quantile(train.total - train.E_total, [.1,.9])
        if not year:
            np.testing.assert_allclose(q, fm.parameters()["interval80"], atol=1e-10)
        predictions = score(test, train, model, q)
        predictions["protocol"] = str(year) if year else "W15"
        rows.append(predictions)
        if year == 2026:
            later = score(later_vintage(root, data), train, model, q)
            later["protocol"] = "Sunday"
            rows.append(later)
    full = pd.concat(rows, ignore_index=True)
    full.to_csv(dest / "retrospective.csv", index=False)
    for name, group in [*full.groupby("protocol"), ("2023-25", full[full.season < 2026])]:
        for key, subset in group.groupby("model"):
            results.append(dict(protocol=name, model=key, **summarize(subset)))
        if name != "W15":
            paired = bootstrap(group.replace({"model":{"V3":"A"}}))
            paired["reference"] = "V3"
            pairs.append(paired.assign(protocol=name))
    pd.concat(pairs).to_csv(dest / "paired.csv",index=False)
    pd.DataFrame(results).to_csv(dest / "comparison.csv", index=False)
    dump(dest/"folds.json", folds)
    dump(dest/"matchup_scores_v4.json", folds[-1])
    dump(dest/"manifest.json",dict(source_bank=REFERENCE_ERRORS, baseline=fm.EXPECTED,
          snapshot=digest(source/"week15_16.csv"),sunday=digest(root/"output/sensitivity_games.csv"),seed=20261221,week_bootstrap_draws=10000,
          python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
          files={p.name:digest(p) for p in sorted(dest.iterdir())}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","destination"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    run(a.root, a.source, a.destination)
