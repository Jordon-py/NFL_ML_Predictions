"""Offline forward training. Each forecast call consumes only a feature frame and frozen fits."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, xlogy
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from backend.scripts import adaptive_score_shadow as shadow
from backend.scripts import train_weekly_shadow as weekly
from backend.services.matchup_scores import BASE_SHARE, UPDATE_RATE
from .baseline import components, train_v2
from .inputs import SEED, BASE, SPORTS, HEADS, require, LAG

LABELS = ["Stable form", "Even, shifting form", "Wider gap"]
VARIANTS = ["A","B","C","D","E","Pool","Reference","Ridge","HGB","Fixed","Adaptive","Weekly","Logistic"]
# All features are measured at or before the game's recorded cutoff.
GATE = ["env", "mismatch", "change"]
FEATURES = list(dict.fromkeys([*BASE,*SPORTS,*GATE,"cross","pre_total","pre_margin","prior_depth",
                              "legacy_home","legacy_away","qb_total","qb_margin","close"]))
SHARED = [*BASE,"pre_total","pre_margin"]
TUNING = dict(blend_penalty=1500., qb_penalty=40., offset_penalty=125., local_mass=125.,
              gmm_components=3, gmm_restarts=8, histogram_depth=2, diagnostic_contamination=.05)


def regimes(frame):
    # Log transforms reduce right skew. Preserve the direction of the scoring environment.
    return np.column_stack([frame.env, np.log1p(frame.mismatch), np.log1p(frame.change)])


def gate_fit(train):
    scaler = StandardScaler().fit(regimes(train))
    z = scaler.transform(regimes(train))
    gmm = GaussianMixture(3, covariance_type="diag", reg_covar=.05, n_init=8,
                          max_iter=300, random_state=SEED).fit(z)
    require(gmm.converged_, "Gate failed to converge")
    # Match equivalent components across years without using outcomes.
    targets = np.array([[0,0,-1],[0,-1,.5],[0,1,.5]])
    _, order = linear_sum_assignment(((targets[:,None,:]-gmm.means_[None,:,:])**2).sum(2))
    return dict(scaler=scaler, gmm=gmm, order=order,
                pca=PCA(n_components=2,svd_solver="full").fit(z),
                iforest=IsolationForest(n_estimators=160,contamination=.05,random_state=SEED,n_jobs=1).fit(z))


def gate_eval(gate, frame):
    z = gate["scaler"].transform(regimes(frame))
    p = gate["gmm"].predict_proba(z)[:,gate["order"]]
    certainty = np.clip(1+xlogy(p,p).sum(axis=1)/np.log(p.shape[1]),0,1)
    return p,certainty,z


def corrections(history, gate):
    """Only earlier forward errors serve as labels. Missing history means the global forecast."""
    out = {}
    if len(history):
        resp = gate_eval(gate, history)[0]
    for name in HEADS:
        item = dict(blend=None,qb=0.,pool=0.,experts=np.zeros(3),mass=np.zeros(3))
        if len(history):
            y = history[name].to_numpy()
            # B. Regularized convex stacking using the vintage available to a forecaster.
            u = history["gap_"+name].to_numpy()
            prior = history["share_"+name].iloc[-1]
            err = y-history["team_"+name].to_numpy()
            penalty = TUNING["blend_penalty"]
            item["blend"] = float(np.clip((u@err+penalty*prior)/(u@u+penalty),0,1))
            # C. Model the part of the team prior that predates a quarterback change.
            q = history["qb_"+name].to_numpy()
            item["qb"] = float(q@err/(q@q+TUNING["qb_penalty"]))
            # D. Shrink local conditional means to zero. Retain a single offset as control.
            residual = y-history["base_"+name].to_numpy()
            item["pool"] = float(residual.sum()/(len(y)+TUNING["offset_penalty"]))
            item["mass"] = resp.sum(0)
            item["experts"] = (resp.T@residual)/(item["mass"]+TUNING["local_mass"])
        out[name] = item
    return out


def tune_adaptive(oof, cutoff):
    if not len(oof):
        return {False:.5, True:.5}
    return {side:shadow.tune_weight(oof, cutoff, side) for side in (False,True)}


def fit_models(train, oof, cutoff, *, through_week=2):
    require((train.kickoff_utc+LAG<cutoff).all(), "Training crosses forecast cutoff")
    if len(oof):
        require((oof.kickoff_utc+LAG<cutoff).all() and oof.game_id.is_unique, "Unsafe prior errors")
        require((oof.fitted_before<=oof.cutoff).all() and (oof.last_train+LAG<oof.fitted_before).all(),
                "In-sample correction labels")
    gate = gate_fit(train)
    sports = train.loc[train.season.ge(2018)].rename(columns={"home_score":"home_points_for","away_score":"away_points_for"})
    # A same-input supervised comparator gets current pregame lines from dated snapshots.
    ref = train[train.season>=2020]
    logistic = None
    if len(ref)>200:
        decisive = ref.loc[ref.home_win.notna()]
        logistic = make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
                        LogisticRegression(C=.2,max_iter=1000,random_state=42)).fit(
                            decisive[SHARED], decisive.home_win.astype(int))
    return dict(core=train_v2(train, through_week=through_week), gate=gate, adjust=corrections(oof,gate),
                sports=shadow.fit(sports,list(SPORTS)), weekly=weekly.fit(sports),
                adaptive=tune_adaptive(oof,cutoff), logistic=logistic,
                train_rows=len(train), sports_rows=len(sports), error_rows=len(oof),
                last_train=train.kickoff_utc.max(), fitted_before=cutoff, intervals={})


def predict(fitted, x):
    """Return unrounded team, total and margin projections. No forced scoring ranges."""
    x = x.loc[:,FEATURES]
    c = components(x,fitted["core"])
    gate = fitted["gate"]
    weights,certainty,z = gate_eval(gate,x)
    c[["p_stable","p_even","p_gap"]] = weights
    c["certainty"] = certainty
    c["cluster"] = np.array(LABELS)[weights.argmax(axis=1)]
    c[["pc1","pc2"]] = gate["pca"].transform(z)
    c["atypical"] = gate["iforest"].predict(z)==-1
    c["iso_score"] = gate["iforest"].decision_function(z)
    legacy = np.where(x.legacy_home.notna(), BASE_SHARE*(1-UPDATE_RATE)**x.prior_depth.to_numpy(),0.)
    heads = {}
    for name in HEADS:
        a = fitted["adjust"][name]
        base = c["base_"+name].to_numpy()
        gap = c["gap_"+name].to_numpy()
        present = x["pre_"+name].notna().to_numpy()
        b = np.where(present,c["share_"+name],0.)
        strength = np.where(present,np.minimum(1-legacy,a["blend"] if a["blend"] is not None else b),0.)
        trained = base+(strength-b)*gap
        qb = a["qb"]*x["qb_"+name].to_numpy()
        local = certainty*(weights@a["experts"])
        heads[name] = {"A":base,"B":trained,"C":base+(1-legacy-b)*qb,"D":base+local,
                       "E":trained+(1-legacy-strength)*qb+local,"Pool":base+a["pool"],
                       "Reference":np.where(present,x["pre_"+name],base)}
        c["learned_share_"+name] = strength
    result = {}
    for k,t in heads["total"].items():
        m = heads["margin"][k]
        result[k] = np.column_stack([(t+m)/2,(t-m)/2,expit(m*fitted["core"]["logit_slope"])])
    # Paired date-identical market-free benchmarks retain their original feature contract.
    b = shadow.base_predictions(fitted["sports"],x,list(SPORTS))
    r,h,p = b["ridge"],b["hgb"],b["logistic"]
    w = x.close.map(fitted["adaptive"]).to_numpy()
    c["adaptive_hgb_share"] = w
    for k,s in {"Ridge":r,"HGB":h,"Fixed":(r+h)*.5,"Adaptive":r+w[:,None]*(h-r)}.items():
        result[k] = np.column_stack([s,p])
    pp,ss = weekly.forecast(fitted["weekly"],x)
    result["Weekly"] = np.column_stack([ss,pp])
    if fitted["logistic"] is not None:
        p = fitted["logistic"].predict_proba(x[SHARED])[:,1]
    result["Logistic"] = np.column_stack([result["A"][:,:2],p])
    for k,arr in result.items():
        require(np.isfinite(arr).all() and ((arr[:,2]>0)&(arr[:,2]<1)).all(), "Invalid prediction")
        require(((arr[:,:2]>0)&(arr[:,:2]<60)).all(), "Investigate any inherited score clipping")
    return result,c


def calibrate_intervals(oof):
    """Central 80% total-error bands from predictions made before each fitting cutoff."""
    return {k:np.quantile(oof.total-oof[k+"_total"],[.1,.9]) for k in VARIANTS} if len(oof) else {}
