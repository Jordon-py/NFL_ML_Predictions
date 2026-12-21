"""Paired week bootstrap and independent probability, point and interval scorecards."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .inputs import BASE, CFG, SEED, require

PRIMARY = ["accuracy","brier","log_loss","ece","team_mae","team_rmse","total_mae","total_rmse",
           "margin_mae","margin_rmse","close_accuracy","close_total_mae","coverage","width","interval_score"]


def losses(g):
    p,y = g.p_home,g.home_win
    home,away = g.pred_home-g.home_score,g.pred_away-g.away_score
    terr,merr = g.pred_total-g.total,g.pred_margin-g.margin
    width = g.hi80-g.lo80
    require((width>0).all() and p.between(0,1,inclusive="neither").all(),"Unusable prediction")
    acc = ((p>=.5)==y).astype(float).where(y.notna())
    bins = (10*p).astype(int).clip(upper=9)
    gap = p-y
    cal = {"bin"+str(i):gap.where(bins==i,0).fillna(0) for i in range(10)}
    return pd.DataFrame(dict(accuracy=acc,brier=gap**2,log_loss=-y*np.log(p)-(1-y)*np.log1p(-p),
        team_mae=(home.abs()+away.abs())/2,team_rmse=(home**2+away**2)/2,total_mae=terr.abs(),
        total_rmse=terr**2,margin_mae=merr.abs(),margin_rmse=merr**2,
        close_accuracy=acc.where(g.close),close_total_mae=terr.abs().where(g.close),
        coverage=g.total.between(g.lo80,g.hi80).astype(float),width=width,
        interval_score=width+10*((g.lo80-g.total).clip(lower=0)+(g.total-g.hi80).clip(lower=0)),
        total_bias=terr,margin_bias=merr,**cal))


def aggregate(v,counts):
    result = np.divide(v,counts,out=np.full_like(v,np.nan),where=counts>0)
    result[:,[4,6,8]] = np.sqrt(result[:,[4,6,8]])
    ece = np.divide(abs(v[:,-10:]).sum(1),counts[:,0],out=np.full(len(counts),np.nan),where=counts[:,0]>0)
    return np.insert(result[:,:-10],3,ece,axis=1)


def summarize(g):
    m = losses(g)
    means = aggregate(m.sum().to_numpy()[None,:],m.count().to_numpy()[None,:])[0]
    s = dict(zip(PRIMARY+["total_bias","margin_bias"],means))
    decisive = g.home_win.notna()
    s.update(games=len(g),decisive=int(decisive.sum()),correct=int(m.accuracy.sum()),weeks=g.block.nunique(),
             close=int(g.close.sum()),close_decisive=int(m.close_accuracy.count()),
             p_mean=g.loc[decisive,"p_home"].mean(),home_rate=g.home_win.mean(),
             actual_total_std=g.total.std(),pred_total_std=g.pred_total.std(),
             actual_team_std=np.std(g[["home_score","away_score"]].to_numpy()),pred_team_std=np.std(g[["pred_home","pred_away"]].to_numpy()),
             actual_total_40_50=g.total.between(40,50).mean(),pred_total_40_50=g.pred_total.between(40,50).mean(),
             week_team_mae_sd=m.groupby(g.block).team_mae.mean().std(),week_total_mae_sd=m.groupby(g.block).total_mae.mean().std(),
             actual_total_mean=g.total.mean(),pred_total_mean=g.pred_total.mean(),coverage_gap=abs(s["coverage"]-.8))
    return s


def bootstrap(frame, n=CFG["bootstrap_draws"]):
    """Stratified resampling of whole season-week blocks. Preserve game weighting and ties."""
    ordered = frame[frame.model=="A"].sort_values("game_id")
    blocks = np.sort(ordered.block.unique())
    rng = np.random.default_rng(SEED)
    weights = np.hstack([rng.multinomial(len(b),np.ones(len(b))/len(b),size=n)
                         for year in np.unique(blocks//100) if len(b:=blocks[blocks//100==year])])
    all_models = {}
    for k,g in frame.groupby("model"):
        g = g.sort_values("game_id")
        require(g.game_id.tolist()==ordered.game_id.tolist() and g.game_id.is_unique,"Unpaired forecast")
        require(g[["home_score","away_score","block"]].reset_index(drop=True).equals(
            ordered[["home_score","away_score","block"]].reset_index(drop=True)),"Outcome mismatch")
        parts = losses(g).groupby(g.block)
        sums = parts.sum().loc[blocks].to_numpy(dtype=float)
        counts = parts.count().loc[blocks].to_numpy(dtype=float)
        all_models[k] = aggregate(np.vstack([sums.sum(0),weights@sums]),np.vstack([counts.sum(0),weights@counts]))
    report = []
    for ref in ["A","Deployed","B","Pool","Reference"]:
        if ref not in all_models:
            continue
        for k,values in all_models.items():
            if k==ref:
                continue
            base = all_models[ref]
            delta = values-base
            ci = np.nanquantile(delta[1:],[.025,.975],axis=0)
            for i,metric in enumerate(PRIMARY):
                direction = 1 if metric in ("accuracy","close_accuracy") else -1
                gain = direction*delta[0,i]/abs(base[0,i])*100 if base[0,i] else np.nan
                if metric in ("width","coverage"):
                    gain = np.nan
                report.append(dict(reference=ref,model=k,metric=metric,baseline=base[0,i],candidate=values[0,i],
                    delta=delta[0,i],delta_low=ci[0,i],delta_high=ci[1,i],relative_change_pct=100*delta[0,i]/base[0,i] if base[0,i] else np.nan,
                    improvement_pct=gain,weeks=len(blocks),draws=n))
    return pd.DataFrame(report)


def segments(g):
    return {"all":np.ones(len(g),bool),"close":g.close,"not_close":~g.close,"one_score":abs(g.margin)<=7,
        "high":g.total>=56,"low":g.total<=34,"middle":g.total.between(35,55),
        "early":g.early,"later":~g.early,"upset":(g.pre_margin*g.margin)<0,
        "favored_home":g.pre_margin>0,"underdog_home":g.pre_margin<0,"mismatch":g.mismatch>=6,
        "offense_defense_contrast":g.cross>=5,"fast_change":g.change>=5,
        "anomaly":g.atypical,"typical":~g.atypical,"new_qb":g.qb_known & g["switch"],
        "qb_disruption":g.qb_known & (g.qb_total>.25),"qb_other":g.qb_known & (g.qb_total<=.25),
        "missing_pre_line":g.pre_margin.isna()|g.pre_total.isna(),
        **{"cluster_"+name:g.cluster==name for name in sorted(g.cluster.unique())}}


def diagnostics(out):
    """Neither observed residual clusters nor held-out shifts feed back into any forecast."""
    o = pd.read_csv(out/"out_of_fold.csv")
    f = pd.read_csv(out/"features.csv.gz")
    drift, corr, groups, shape = [],[],[],[]
    for year in range(2023,2027):
        tr = f[(f.season<year)|((year==2026)&(f.season==2026)&(f.week<=2))]
        ev = o[(o.season==year)&(o.protocol!="partial")].copy()
        val = f[f.game_id.isin(ev.game_id)]
        prev = o[o.season<year]
        for name in BASE+["pre_margin","pre_total","qb_total","qb_margin"]:
            t = tr if name in BASE else tr[tr.season>= (2020 if name.startswith("pre") else 2021)]
            u,v = t[name].dropna(),val[name].dropna()
            drift.append(dict(year=year,feature=name,n_train=len(u),n_test=len(v),
                missing_train=t[name].isna().mean(),missing_test=val[name].isna().mean(),
                standardized_mean_delta=(v.mean()-u.mean())/max(u.std(),1e-9),ks=ks_2samp(u,v).statistic))
        cc = tr[BASE].corr()
        for i,k in enumerate(BASE):
            for name in BASE[:i]:
                corr.append(dict(year=year,a=k,b=name,correlation=cc.loc[k,name]))
        def residuals(d):
            return np.column_stack([d.total-d.A_total,abs(d.margin-d.A_margin)])
        sc = StandardScaler().fit(residuals(prev))
        model = GaussianMixture(n_components=3,covariance_type="full",reg_covar=.05,
                                random_state=SEED,n_init=6).fit(sc.transform(residuals(prev)))
        groups0 = model.predict(sc.transform(residuals(ev)))
        ev["error_group"] = model.means_[:,0].argsort().argsort()[groups0]
        groups.append(ev[["game_id","season","error_group"]].assign(total_residual=ev.total-ev.A_total,
                      margin_residual=ev.margin-ev.A_margin,earlier_errors=len(prev)))
        pack = joblib.load(out/"models"/f"fold_{year}.joblib")
        from .models import gate_eval
        p,cert,z = gate_eval(pack["gate"],ev)
        shape.append(dict(year=year,silhouette=silhouette_score(z,p.argmax(1)),
            mean_certainty=cert.mean(),uncertain_share=(p.max(1)<.6).mean(),atypical=int(ev.atypical.sum()),
            pca_share=pack["gate"]["pca"].explained_variance_ratio_.sum(),games=len(ev)))
    for name,rows in [("drift",drift),("feature_correlations",corr),("gate_quality",shape)]:
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    pd.concat(groups).to_csv(out/"residual_clusters.csv",index=False)
    evidence = []
    for label,g in o.groupby("protocol"):
        for target in ["total","margin"]:
            gap = g["gap_"+target]
            residual = g[target]-g["A_"+target]
            for key,mask in {"available":g["pre_"+target].notna(),"divergence":gap.abs()>=4,
                             "other":gap.abs()<4,"disruption":g.qb_known & (g.qb_total>.25),
                             "stable":g.qb_known & (g.qb_total<=.25)}.items():
                r,u = residual[mask],gap[mask]
                evidence.append(dict(protocol=label,target=target,segment=key,games=len(r),actual_minus_prediction=r.mean(),
                          mae=r.abs().mean(),mean_directional_error=(r*np.sign(u)).mean(),
                          B_mae=(g[target]-g["B_"+target])[mask].abs().mean(),
                          C_mae=(g[target]-g["C_"+target])[mask].abs().mean()))
    pd.DataFrame(evidence).to_csv(out/"weaknesses.csv",index=False)


def score(out):
    d = pd.read_csv(out/"predictions.csv")
    require(d.total.notna().all() and not d.duplicated(["game_id","model"]).any(),"Missing/duplicate result")
    overall, slices, weeks, cal, changes, seasons = [],[],[],[],[],[]
    for (kind,k),g in d.groupby(["protocol","model"]):
        s = summarize(g)
        dec = g[g.home_win.notna()].copy()
        if len(dec)>50:
            # Descriptive held-out slope only. Never transform predictions with these numbers.
            lr = LogisticRegression(C=1e6,max_iter=500,tol=1e-10).fit(logit(dec.p_home.to_numpy())[:,None],dec.home_win)
            s.update(observed_calibration_slope=lr.coef_[0,0],observed_calibration_intercept=lr.intercept_[0])
        overall.append(dict(protocol=kind,model=k,**s))
        for name,mask in segments(g).items():
            if mask.any():
                sub = g[mask]
                slices.append(dict(protocol=kind,model=k,segment=name,**summarize(sub)))
        for year,sub in g.groupby("season"):
            seasons.append(dict(protocol=kind,season=year,model=k,**summarize(sub)))
        week = losses(g).groupby(g.block).mean()[["team_mae","total_mae","margin_mae","brier","accuracy","interval_score"]]
        week["games"] = g.groupby("block").size()
        weeks.append(week.reset_index().assign(protocol=kind,model=k))
        for b,sub in dec.groupby((dec.p_home*10).astype(int)):
            cal.append(dict(protocol=kind,model=k,bin=int(b),n=len(sub),p=sub.p_home.mean(),observed=sub.home_win.mean()))
    for kind in ["historical","replication"]:
        changes.append(bootstrap(d[d.protocol==kind]).assign(protocol=kind))
    for name,rows in [("model_comparison",overall),("segments",slices),("by_season",seasons),("calibration",cal)]:
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    pd.concat(weeks).to_csv(out/"weekly.csv",index=False)
    pd.concat(changes).to_csv(out/"paired.csv",index=False)
    diagnostics(out)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    score(ap.parse_args().out)
