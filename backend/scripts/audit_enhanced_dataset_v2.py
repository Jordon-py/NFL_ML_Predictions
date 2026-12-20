"""Audit baseline pregame matchup clusters and test three data feature groups."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from backend.scripts.baseline_enhanced_models import score_metrics, win_metrics
from backend.scripts.build_enhanced_dataset import FEATURES
from backend.scripts.enhanced_dataset_features import FEATURE_GROUPS, V2_FEATURES
from backend.scripts.optimize_enhanced_scores import hgb, linear
from backend.scripts.train_weekly_shadow import eligible, forecast, read_snapshot

S = ["home_points_for", "away_points_for"]
VARIANTS = {"baseline": (), **FEATURE_GROUPS, "all_three": V2_FEATURES}


def compare(train, test, cohort):
    close = (test.elo_diff_pre + 55 * (1 - test.is_neutral)).abs().lt(75)
    binary = train.home_win.isin([0, 1])
    y = train[S].to_numpy()
    targets = (y.sum(axis=1), y[:, 0] - y[:, 1])
    data = []
    for name, extra in VARIANTS.items():
        cols = list((*FEATURES, *extra))
        xt = train[cols]
        bundle = dict(features=cols, hgb_share=.4,
                      winner=linear(LogisticRegression(C=.2, random_state=42)).fit(
                          xt.loc[binary], train.loc[binary, "home_win"].astype(int)),
                      hgb=[hgb().fit(xt, t) for t in targets],
                      ridge=[linear(Ridge(alpha=50)).fit(xt, t) for t in targets])
        p, score = forecast(bundle, test)
        data.append(test[["game_id", "season", "week", "home_win", *S]].assign(
            cohort=cohort, variant=name, train_games=len(train), close=close,
            adjusted_elo_gap=(test.elo_diff_pre + 55 * (1 - test.is_neutral)).abs(),
            probability=p, pred_home=score[:, 0], pred_away=score[:, 1]))
    return data


def metric(g):
    m = g.home_win.notna()
    result = dict(games=len(g), decisive=int(m.sum()), close=int(g.close.sum()))
    if m.any():
        result.update(win_metrics(g.loc[m, "home_win"].to_numpy().astype(int),
                                  g.loc[m, "probability"].to_numpy()))
    if len(g):
        pred = g[["pred_home", "pred_away"]].to_numpy()
        actual = g[S].to_numpy()
        result.update(score_metrics(actual, pred))
        result["total_bias"] = float((pred.sum(axis=1) - actual.sum(axis=1)).mean())
        result["close_total_mae"] = (score_metrics(actual[g.close], pred[g.close])["total_mae"]
                                     if g.close.any() else None)
    return result


def cluster(baseline, pred):
    z = pd.DataFrame({
        "elo_gap": abs(baseline.elo_diff_pre + 55*(1-baseline.is_neutral)),
        "recent_points_environment": baseline[[c for c in FEATURES if "_avg_5" in c]].mean(axis=1) * 2,
        "aggregate_off_epa": baseline.home_prior_off_epa_per_recorded_play_5 +
                             baseline.away_prior_off_epa_per_recorded_play_5,
        "aggregate_def_epa_allowed": baseline.home_prior_def_epa_per_recorded_play_5 +
                                     baseline.away_prior_def_epa_per_recorded_play_5,
        "rest_gap": abs(baseline.rest_diff)})
    train = baseline.season.lt(2024) & baseline.home_points_for.notna()
    dev = baseline.season.between(2024, 2025) & baseline.home_points_for.notna()
    pre = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(z.loc[train])
    x, d = pre.transform(z.loc[train]), pre.transform(z.loc[dev])
    obs = baseline.loc[dev, ["game_id"]].copy()
    all_profiles = {}
    for name, model in {
        "kmeans": lambda seed: KMeans(n_clusters=3, n_init=30, random_state=seed),
        "gaussian_mixture": lambda seed: GaussianMixture(n_components=3, n_init=8, random_state=seed)
    }.items():
        model_a = model(42).fit(x)
        labels = model_a.predict(d)
        seeds = [adjusted_rand_score(labels, model(seed).fit(x).predict(d)) for seed in (7, 19, 101)]
        obs[name] = labels
        joined = pred.query("cohort == 'dev_2024_25' and variant == 'baseline'").merge(
            obs[["game_id", name]], on="game_id", validate="one_to_one")
        profiles = joined.groupby(name)[["game_id"]].size()
        all_profiles[name] = dict(
            fit_games=len(x), evaluated_games=len(d),
            silhouette=float(silhouette_score(d, labels)), seed_min_ari=float(min(seeds)),
            groups=[dict(cluster=int(k), **metric(joined.loc[joined[name].eq(k)]),
                         profile_means=z.loc[dev].iloc[labels == k].mean().to_dict())
                    for k in profiles.index])
    all_profiles["cross_model_ari"] = float(adjusted_rand_score(obs.kmeans, obs.gaussian_mixture))
    return all_profiles


def paired(p):
    rng = np.random.default_rng(42)
    result = []
    for (cohort, variant), g in p.groupby(["cohort", "variant"], sort=False):
        if variant == "baseline":
            continue
        b = p.query("cohort == @cohort and variant == 'baseline'").set_index("game_id").loc[g.game_id]
        actual = g[S].to_numpy().sum(axis=1)
        total = abs(g[["pred_home","pred_away"]].to_numpy().sum(axis=1)-actual)
        base = abs(b[["pred_home","pred_away"]].to_numpy().sum(axis=1)-actual)
        y = g.home_win.to_numpy()
        for name, value, mask in [
            ("brier", (g.probability.to_numpy()-y)**2-(b.probability.to_numpy()-y)**2, np.isfinite(y)),
            ("total_mae", total-base, np.ones(len(g), dtype=bool)),
            ("close_total_mae", total-base, g.close.to_numpy()),
        ]:
            grouped = g[["season","week"]].assign(value=value).loc[mask].groupby(["season","week"]).value
            block = grouped.agg(["sum","size"]).to_numpy()
            draw = block[rng.integers(0, len(block), (4000, len(block)))].sum(axis=1)
            result.append(dict(cohort=cohort, variant=variant, metric=name,
                               games=int(mask.sum()), blocks=len(block),
                               delta=float(value[mask].mean()),
                               ci95=np.quantile(draw[:,0]/draw[:,1], [.025,.975]).tolist()))
    return result


def run(baseline, v2, output):
    base, manifest, as_of = read_snapshot(baseline)
    ext = pd.read_csv(v2)
    meta = json.loads(v2.with_name(v2.stem + "_manifest.json").read_text())
    if meta["dataset_sha256"] != hashlib.sha256(v2.read_bytes()).hexdigest():
        raise ValueError("V2 checksum mismatch")
    for c in ("kickoff_utc", "feature_cutoff_utc"):
        ext[c] = pd.to_datetime(ext[c], utc=True, errors="raise", format="ISO8601")
    pd.testing.assert_frame_equal(base.reset_index(drop=True), ext[list(base.columns)], check_exact=True)
    completed = eligible(ext, as_of)
    dev = completed.loc[completed.season.between(2024, 2025)]
    predict = []
    for _, block in dev.groupby(["season", (dev.week-1)//4]):
        predict += compare(eligible(ext, block.feature_cutoff_utc.min()), block, "dev_2024_25")
    train = completed.loc[completed.season.lt(2026) | completed.week.le(11)]
    test = completed.loc[completed.season.eq(2026) & completed.week.ge(12)]
    assert len(test) and train.kickoff_utc.add(pd.Timedelta(hours=24)).max() < test.feature_cutoff_utc.min()
    predict += compare(train, test, "week12_onward_2026")
    pred = pd.concat(predict, ignore_index=True)
    result = dict(
        as_of=as_of.isoformat(), baseline_sha256=manifest["dataset_sha256"], v2_sha256=meta["dataset_sha256"],
        rows=len(ext), labeled=len(completed), prospective_unlabeled_rows=int(ext[S[0]].isna().sum()),
        tied_labeled=int(completed.home_win.isna().sum()), v2_feature_missingness=ext[list(V2_FEATURES)].isna().mean().to_dict(),
        matchup_clusters=cluster(base, pred), week11_train_games=len(train),
        metrics=[dict(cohort=c, variant=v, **metric(g)) for (c,v), g in pred.groupby(["cohort","variant"], sort=False)],
        by_season=[dict(cohort=c, season=int(s), variant=v, **metric(g))
                   for (c,s,v),g in pred.groupby(["cohort","season","variant"],sort=False)],
        paired_week_block_intervals=paired(pred),
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "dataset_audit.json").write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "v2", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.baseline, args.v2, args.output)
