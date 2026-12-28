"""Build and evaluate a partial-week release from the frozen pregame archive plus verified results."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from backend.scripts.build_enhanced_dataset import ALIASES
from backend.scripts.fit_matchup_scores import fit_head
from backend.services import forward_matchup as fm, verified_matchup as vm
from backend.services.matchup_scores import FEATURES, KEY, LAG, LEAD, UPDATE_RATE, replay, schedule_frame
from . import contextual, models
from .inputs import NOW, digest, load, require
from .release import portable
from .train import dump

AS_OF = pd.Timestamp("2026-12-28T16:01:00Z")
SCORES = ["home_score", "away_score"]
LEDGER_SHA256 = "8b3de38cc9287e9aee30b746c86bee6acf87ee28cc2fda374685d6d1032549e3"


def verify_results(raw, events, as_of):
    """An event must agree on ID, participants, kickoff, final status and both scores."""
    raw = raw.loc[raw.season.eq(2026) & raw.week.isin([15, 16])].copy()
    games = schedule_frame(raw)
    games["espn"] = raw.loc[games.index, "espn"].astype(int).astype(str)
    lookup = {str(e["id"]): e for e in events}
    require(len(raw) == len(games) == len(events) == len(lookup) == 32 and
            set(games.espn) == set(lookup) and not games.duplicated(KEY).any(), "Bad fixture coverage")
    for g in games.itertuples():
        event = lookup[g.espn]
        require(pd.Timestamp(event["date"]) == g.kickoff_utc, "Kickoff mismatch")
        status = event["status"]["type"]
        final = status["completed"] is True and status["name"] == "STATUS_FINAL"
        require(final == pd.notna(g.home_score) and final == pd.notna(g.away_score)
                and (g.kickoff_utc < as_of if final else g.kickoff_utc > as_of), "Unconfirmed result")
        sides = event["competitions"][0]["competitors"]
        require(len(sides) == 2 and {x["homeAway"] for x in sides} == {"home", "away"}, "Invalid teams")
        for side in sides:
            prefix = side["homeAway"]
            team = side["team"]["abbreviation"]
            require(ALIASES.get(team, team) == getattr(g, prefix+"_team"), "Team mismatch")
            if final:
                require(int(side["score"]) == getattr(g, prefix+"_score"), "Final score mismatch")
    return games.dropna(subset=SCORES)[["game_id", *KEY, "kickoff_utc", "espn", *SCORES]]


def dataset(root, results):
    # Freeze feature inputs before joining any new labels. No revised closing lines or starters.
    require(digest(root/"data/games.csv") == "196b83031333af6c78170124a70b0de825d801dcfa280708e15613ebf274038d"
            and digest(root/"data/legacy.csv") == "0f915a437bc604a6be79793b2d2aba27309317ca535ecffa3d02d64690a18ef2",
            "Changed reference snapshot")
    data = load(root/"data")
    games = schedule_frame(pd.read_csv(root/"data/games.csv", low_memory=False))
    noise = replay(games, NOW, include_noise=True)[KEY+["total_noise"]]
    data = data.merge(noise, on=KEY, validate="1:1")
    new = data[data.block.ge(202615)].merge(results, on=["game_id", *KEY, "kickoff_utc"],
                                           validate="1:1", suffixes=("", "_verified"))
    require(len(new) == len(results) == 31 and new.week.value_counts().to_dict() == {15:16, 16:15},
            "Incomplete verified weeks")
    for key in SCORES:
        result = new[key+"_verified"]
        require((new[key].isna() | new[key].eq(result)).all() and result.between(0,100).all()
                and result.mod(1).eq(0).all(), "Conflicting final")
        new[key] = result
    new["total"] = new.home_score + new.away_score
    new["margin"] = new.home_score - new.away_score
    new["home_win"] = (new.margin > 0).astype(float).where(new.margin != 0)
    frame = pd.concat([data[data.block.le(202614)], new[data.columns]], ignore_index=True)
    require(len(frame) == 4602 and frame.game_id.is_unique and frame.total.notna().all()
            and frame.kickoff_utc.lt(AS_OF).all() and frame.cutoff.le(frame.kickoff_utc-LEAD).all()
            and frame.query("season >= 2020").observed.le(frame.query("season >= 2020").cutoff).all(),
            "Unsafe training cohort")
    return frame


def inputs(row):
    context = dict(timely=True, qb_pair_known=row["qb_known"], qb_total=row["qb_total"],
                   qb_margin=row["qb_margin"])
    live = dict(row, forward=context, total_line=row["pre_total"], margin_line=row["pre_margin"])
    if pd.isna(row["legacy_home"]):
        return live, None, None
    return live, row["legacy_home"], row["legacy_away"]


def error_bank(root, frame):
    old = contextual.history(root)
    fresh = []
    parent = fm.parameters()
    for r in frame[frame.block.gt(202614)].to_dict("records"):
        (h,a,p,_), team = fm.project_with_team(*inputs(r))
        r.update(E_total=h+a, E_margin=h-a, E_p=p,
                 last_train=pd.Timestamp(parent["last_training_kickoff"]),
                 fitted_before=pd.Timestamp(parent["forecast_cutoff"]))
        for name in FEATURES:
            r["team_"+name] = team[name]
            r["gap_"+name] = r["pre_"+name] - (parent[name]["intercept"] +
                              sum(r[k]*v for k,v in parent[name]["weights"].items()))
            if pd.isna(r["pre_"+name]):
                r["gap_"+name] = 0.  # No price: team-only, not a zero-point target.
            r["share_"+name] = .595
            r["base_"+name] = team[name] + .595*r["gap_"+name]
        fresh.append(r)
    bank = pd.concat([old, pd.DataFrame(fresh)[old.columns.intersection(fresh[0])]], ignore_index=True)
    bank = bank.merge(frame[["game_id","total_noise",*SCORES]], on="game_id", validate="1:1",
                      suffixes=("", "_label"))
    require(len(bank) == 1900 and (bank.last_train + LAG < bank.fitted_before).all()
            and (bank.fitted_before <= bank.cutoff).all() and (bank.observed <= bank.cutoff).all()
            and all(bank[k].eq(bank[k+"_label"]).all() for k in SCORES), "Unsafe error bank")
    return bank


def robust_share(gap, error, prior=.595):
    """Penalized Huber stacking. Bound the influence of a blowout on the next blend."""
    x, y = np.asarray(gap), np.asarray(error)
    beta = prior
    for _ in range(20):
        weights = np.minimum(1., 18. / np.maximum(1e-8, np.abs(y-beta*x)))
        beta = np.clip(((weights*x)@y + 1500*prior) / ((weights*x)@x + 1500), 0., 1.)
    return float(beta)


def slope(history, field):
    decisive = history[history.home_win.notna()]
    model = LogisticRegression(fit_intercept=False).fit(decisive[[field]], decisive.home_win)
    return float(np.clip(model.coef_[0,0], .03, .25))


def intervals(history):
    # Predict the retrieval shift with prior seasons only, never a game's own error.
    parts = []
    for year, held in history.groupby("season"):
        prior = history[history.kickoff_utc + LAG < held.cutoff.min()]
        shift = 0.
        if len(prior):
            ctx = contextual.fit_validated(prior, held.cutoff.min())
            shift = contextual.apply(ctx, held[contextual.INPUTS])[1]
        parts.append(held.assign(error=held.total-held.E_total-shift))
    errors = pd.concat(parts)
    quantiles = [.1,.9]
    pooled = errors.error.quantile(quantiles).to_numpy()
    centers, bands = [], []
    for _, group in errors.groupby(errors.total_noise.gt(errors.total_noise.median())):
        local = group.error.quantile(quantiles).to_numpy()
        centers.append(float(group.total_noise.mean()))
        bands.append(pooled + len(group)/(len(group)+1000) * (local-pooled))
    require(len(centers) == 2 and centers[1] > centers[0], "Missing volatility strata")
    return pooled, centers, bands


def fit(train, bank, cutoff, *, robust=True):
    # The final fit may include Sunday results already confirmed by both feeds.
    delay = pd.Timedelta(0) if cutoff == AS_OF else LAG
    require(train.game_id.is_unique and bank.game_id.is_unique and bank.game_id.isin(train.game_id).all()
            and (train.kickoff_utc+delay < cutoff).all() and (bank.kickoff_utc+delay < cutoff).all(),
            "Unreleased training game")
    gate = models.gate_fit(train)
    adjustments = models.corrections(bank, gate)
    core = dict(update_rate=UPDATE_RATE, calibration_games=int(bank.home_win.count()),
                logit_slope=slope(bank[bank.pre_margin.notna()], "E_margin"))
    for name, fields in FEATURES.items():
        core[name], _ = fit_head(train.reset_index(drop=True), name, fields, True, separate_blend=True)
        if robust and name == "margin":
            available = bank[bank["pre_"+name].notna()]
            adjustments[name]["blend"] = robust_share(available["gap_"+name],
                                                       available[name]-available["team_"+name])
    pooled, centers, bands = intervals(bank)
    pack = dict(gate=gate, core=core, adjust=adjustments, error_rows=len(bank), fitted_before=cutoff,
                last_train=train.kickoff_utc.max(), intervals={"E":pooled})
    result = portable(pack, train)
    calibrated = bank.assign(E_p=expit(core["logit_slope"]*bank.E_margin))
    ctx = contextual.fit_validated(calibrated, cutoff)
    ctx.pop("parent_sha256")
    ctx["version"] = vm.VERSION
    latest = train.loc[train.kickoff_utc.idxmax()]
    result.update(version=vm.VERSION, season=int(latest.season), through_week=int(latest.week),
                  season_finals=int(train.season.eq(latest.season).sum()), team_slope=slope(bank,"team_margin"),
                  noise_centers=centers, bands=bands, context=ctx)
    return result


def metrics(data):
    decisive = data[data.home_win.notna()]
    return dict(games=len(data), decisive=len(decisive),
                team_mae=float((abs(data.h-data.home_score)+abs(data.a-data.away_score)).mean()/2),
                total_mae=float(abs(data.h+data.a-data.total).mean()),
                margin_mae=float(abs(data.h-data.a-data.margin).mean()),
                accuracy=float(((decisive.p>.5)==decisive.home_win).mean()),
                brier=float(((decisive.p-decisive.home_win)**2).mean()),
                coverage=float(data.total.between(data.lo,data.hi).mean()),
                width=float((data.hi-data.lo).mean()),
                cluster_22_24=float(pd.concat([data.h,data.a]).round().between(22,24).mean()))


def evaluate(frame, bank):
    """Replay historical v4-family projections and refit v5 at the same five cutoffs."""
    runs = []
    for label in [2023, 2024, 2025, "2026_03_14", "2026_15_16"]:
        if isinstance(label, int):
            held = bank[bank.season.eq(label)]
        elif label == "2026_03_14":
            held = bank[bank.block.between(202603,202614)]
        else:
            held = bank[bank.block.ge(202615)]
        cutoff = held.cutoff.min()
        prior = bank[bank.kickoff_utc+LAG < cutoff]
        train = frame[frame.kickoff_utc+LAG < cutoff]
        require(not set(held.game_id).intersection(train.game_id), "Holdout overlap")
        baseline = contextual.fit(prior, cutoff)
        prob, offset = contextual.apply(baseline, held[contextual.INPUTS])
        p = expit(.5*contextual.logit(held.E_p)+.5*contextual.logit(prob))
        total = held.E_total + offset
        lo, hi = np.quantile(prior.total-prior.E_total, [.1,.9])
        runs.append(held.assign(h=(total+held.E_margin)/2, a=(total-held.E_margin)/2,
                                p=p.where(held.pre_margin.notna(),held.E_p), lo=held.E_total+lo,
                                hi=held.E_total+hi, fold=label, version="v4"))
        test = frame.set_index("game_id").loc[held.game_id].reset_index()
        for variant in ["v5","least_squares"]:
            model = fit(train, prior, cutoff, robust=variant=="v5")
            preds = []
            for row in test.to_dict("records"):
                h,a,p,info = vm.project(*inputs(row), model=model)
                preds.append([h,a,p,*info["total_interval_80"]])
            result = held.assign(fold=label, version=variant)
            result[["h","a","p","lo","hi"]] = preds
            runs.append(result)
    all_runs = pd.concat(runs,ignore_index=True)
    return {str(k): {name:metrics(group) for name,group in rows.groupby("version")}
            for k, rows in [*all_runs.groupby("fold",sort=False), ("pooled",all_runs)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--refresh", type=Path, help="Directory with games.csv, espn15.json and espn16.json")
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[2]/"data/datasets/verified_w15_w16.csv"
    require(digest(path) == LEDGER_SHA256, "Changed final ledger")
    if args.refresh:
        events = [event for week in (15,16)
                  for event in json.loads((args.refresh/f"espn{week}.json").read_text())["events"]]
        checked = verify_results(pd.read_csv(args.refresh/"games.csv", low_memory=False),events,AS_OF)
        require(checked.to_csv(index=False) == path.read_text(), "Finals differ from release")
    frame = dataset(args.archive,pd.read_csv(path,parse_dates=["kickoff_utc"]))
    bank = error_bank(args.archive,frame)
    report = evaluate(frame,bank)
    model = fit(frame,bank,AS_OF)
    args.out.mkdir(parents=True,exist_ok=False)
    target = args.out/vm.FILE.name
    dump(target,model)
    dump(args.out/"validation.json",dict(verified_sha256=digest(path), artifact_sha256=digest(target),
                                        cutoff=AS_OF, results=report))
    print(digest(target), report["pooled"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
