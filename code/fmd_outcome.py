"""MS-2026-014/015/016: frequent mental distress (FMD) and a chosen chronic-disease outcome in US adults, BRFSS 2011-2015.

Same design, decisions and code as MS-2026-013 (fmd_mi.py, run on Kaggle 19/12/2026); only the outcome changes:

    python fmd_outcome.py <folder with 2011.csv ... 2015.csv> <out folder> <outcome>

outcome (ever told by a health professional; 1 yes, 2 no; 7/9/missing excluded):
    stroke    CVDSTRK3   (MS-2026-014)
    cancer    CHCOCNCR   any cancer other than skin cancer (MS-2026-015)
    asthma    ASTHMA3    (MS-2026-016)
    copd      CHCCOPD1   COPD, emphysema or chronic bronchitis (MS-2026-016)
    arthritis HAVARTH3   (MS-2026-016)
    mi        CVDINFR4   (MS-2026-013, reproduces fmd_mi.py)
negative-control outcome kept as in 013: skin cancer (CHCSCNCR).

Doubly robust machine learning (AIPW with cross-fitted gradient boosting) for the survey-weighted adjusted prevalence
difference (PD) and ratio (PR); heterogeneity by a DR-learner (best linear projection, sorted group effects and
pre-specified subgroups); E-values; stability across the five survey years; a negative-control outcome.

    python fmd_mi.py <folder with 2011.csv ... 2015.csv> <out folder>

Fixed before any estimate is seen (decisions recorded in the project, 19/12/2026):
- exposure: FMD = 14 or more of the past 30 days with mental health not good (MENTHLTH 14-30; 88 = none = 0 days);
  77/99/missing excluded;
- outcome: ever told had a heart attack (CVDINFR4 1 yes, 2 no; 7/9/missing excluded);
- negative-control outcome: ever told had skin cancer (CHCSCNCR), expected to show little adjusted association;
- confounders (all years): age group, sex, race and ethnicity, education, household income, smoking status, BMI group,
  leisure-time physical activity, diabetes, health insurance, marital status, employment, survey year; missing
  answers kept as their own category;
- sensitivity: odd years only (2011, 2013, 2015) adding hypertension and high cholesterol (possible mediators);
  trimming of propensity scores outside 0.01-0.99 (main: 0.01-0.99; sensitivity: none and 0.05-0.95);
  logistic-regression nuisance models in place of gradient boosting; conventional survey-weighted logistic OR;
- weights: _LLCPWT divided by the number of pooled years; variance by Taylor linearization of the AIPW influence
  function with strata (_STSTR within year) and PSUs (_PSU);
- heterogeneity: pseudo-outcomes of the DR-learner; best linear projection on age, sex, income, smoking, diabetes,
  race, BMI (weighted least squares, cluster-robust by PSU); sorted group average effects by quintile of the
  out-of-fold CATE (GATES); subgroup AIPW effects for each pre-specified modifier; Holm over the modifiers' Wald tests.
Only aggregated numbers are written.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUTCOME = sys.argv[3] if len(sys.argv) > 3 else "mi"
OUTCOME_COLS = dict(mi="CVDINFR4", stroke="CVDSTRK3", cancer="CHCOCNCR", asthma="ASTHMA3", copd="CHCCOPD1",
                    arthritis="HAVARTH3")
OUT.mkdir(parents=True, exist_ok=True)
TAB = OUT / "tables"
TAB.mkdir(exist_ok=True)
SEED, K, TRIM = 20261219, 5, (0.01, 0.99)
YEARS = (2011, 2012, 2013, 2014, 2015)
LOG = open(OUT / "run_log.txt", "a", encoding="utf-8")

# name in the study -> candidates in the CDC files (first present is used)
VARS = dict(ment=["MENTHLTH"], mi=[OUTCOME_COLS[OUTCOME]], skin=["CHCSCNCR"], age=["_AGEG5YR"], sex=["SEX"],
            race=["_RACEGR3", "_RACEGR2"], edu=["_EDUCAG"], inc=["INCOME2"], smoke=["_SMOKER3"], bmi=["_BMI5CAT"],
            active=["_TOTINDA"], diab=["DIABETE3"], ins=["HLTHPLN1"], marital=["MARITAL"], employ=["EMPLOY1", "EMPLOY"],
            htn=["_RFHYPE5"], chol=["_RFCHOL"], psu=["_PSU"], strata=["_STSTR"], w=["_LLCPWT"])
COVARS = ["age", "sex", "race", "edu", "inc", "smoke", "bmi", "active", "diab", "ins", "marital", "employ"]
VALID = dict(age=range(1, 14), sex=(1, 2), race=range(1, 6), edu=range(1, 5), inc=range(1, 9), smoke=range(1, 5),
             bmi=range(1, 5), active=(1, 2), diab=range(1, 5), ins=(1, 2), marital=range(1, 7), employ=range(1, 9),
             htn=(1, 2), chol=(1, 2))
MODIFIERS = ["age", "sex", "inc", "smoke", "diab", "race", "bmi"]


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


# ------------------------------------------------------------------ data
def load():
    parts, flow = [], []
    for y in YEARS:
        f = next(SRC.rglob(f"{y}.csv"), None)
        if f is None:
            log(y, "file not found")
            continue
        head = pd.read_csv(f, nrows=0).columns
        pick = {k: next((c for c in v if c in head), None) for k, v in VARS.items()}
        miss = [k for k, c in pick.items() if c is None]
        log(y, "missing variables:", miss)
        t = pd.read_csv(f, usecols=[c for c in pick.values() if c], dtype=float)
        d = pd.DataFrame({k: (t[c] if c else np.nan) for k, c in pick.items()})
        d["year"] = y
        n0 = len(d)
        d["ment"] = d["ment"].replace(88, 0)
        d = d[d["ment"].between(0, 30) & d["mi"].isin([1, 2]) & d["w"].gt(0)]
        flow.append({"year": y, "records": n0, "analysed": len(d)})
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["A"] = (d["ment"] >= 14).astype(int)
    d["Y"] = (d["mi"] == 1).astype(int)
    d["NC"] = np.where(d["skin"].isin([1, 2]), (d["skin"] == 1).astype(float), np.nan)
    for v, ok in VALID.items():
        d[v] = np.where(d[v].isin(list(ok)), d[v], 0).astype(int)          # 0 = missing category
    d["yearcat"] = d["year"] - 2010
    d["w"] = d["w"] / d.groupby("year")["w"].transform("sum") * len(d) / d["year"].nunique()
    d["cluster"] = d["year"] * 10 ** 7 + d["strata"].fillna(0) * 10 + 0          # strata id within year
    d["psu_id"] = d["cluster"].astype(np.int64).astype(str) + "_" + d["psu"].fillna(-1).astype(np.int64).astype(str)
    pd.DataFrame(flow).to_csv(TAB / "T0_flow.csv", index=False)
    return d


class CatGB:
    """Histogram gradient boosting with every coded column declared categorical, so nominal codes (race, marital
    status, employment...) are not read as ordered numbers (review 20 Dec 2026)."""
    def __init__(self, binary=True):
        self.binary = binary

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, float)
        cat = np.array([bool(np.nanmin(c) >= 0 and np.nanmax(c) < 255 and np.allclose(c, np.round(c))) for c in X.T])
        cls = HistGradientBoostingClassifier if self.binary else HistGradientBoostingRegressor
        self.m = cls(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
                     categorical_features=cat, random_state=SEED)
        self.m.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(np.asarray(X, float))

    def predict(self, X):
        return self.m.predict(np.asarray(X, float))


def psu_folds(d, rng):
    """Cross-fitting folds drawn per primary sampling unit, so one PSU never sits on both sides of a split."""
    g = pd.factorize(d["psu_id"])[0]
    return rng.integers(0, K, g.max() + 1)[g]


# ------------------------------------------------------------------ AIPW
def features(d, cols):
    return d[cols].to_numpy()


def nuisance(kind, binary=True):
    if kind == "gb":
        return CatGB(binary)
    return LogisticRegression(max_iter=500, C=1.0)


class OneHotLR:
    def __init__(self, cats):
        self.enc = OneHotEncoder(handle_unknown="ignore")
        self.m = LogisticRegression(max_iter=500)

    def fit(self, X, y, sample_weight=None):
        self.m.fit(self.enc.fit_transform(X), y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self.enc.transform(X))


def model(kind):
    return OneHotLR(None) if kind == "lr" else nuisance("gb")


def aipw(d, cols, outcome="Y", kind="gb", trim=TRIM, seed=0):
    """Cross-fitted AIPW. Returns per-row potential-outcome terms (psi1, psi0) and the out-of-fold propensity."""
    rng = np.random.default_rng(SEED + seed)
    n = len(d)
    fold = psu_folds(d, rng)
    X, A, Y, w = features(d, cols), d["A"].to_numpy(), d[outcome].to_numpy(), d["w"].to_numpy()
    e, m1, m0 = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(K):
        tr, te = fold != k, fold == k
        e[te] = model(kind).fit(X[tr], A[tr], sample_weight=w[tr]).predict_proba(X[te])[:, 1]
        XA = np.column_stack([X[tr], A[tr]])
        mo = model(kind).fit(XA, Y[tr], sample_weight=w[tr])
        m1[te] = mo.predict_proba(np.column_stack([X[te], np.ones(te.sum())]))[:, 1]
        m0[te] = mo.predict_proba(np.column_stack([X[te], np.zeros(te.sum())]))[:, 1]
    keep = np.ones(n, bool) if trim is None else (e >= trim[0]) & (e <= trim[1])
    e = np.clip(e, 1e-3, 1 - 1e-3)
    psi1 = m1 + A * (Y - m1) / e
    psi0 = m0 + (1 - A) * (Y - m0) / (1 - e)
    return psi1, psi0, e, keep


def lin_var(z, d, keep):
    """Taylor linearization variance of a weighted mean of z (already centred influence values)."""
    t = pd.DataFrame({"z": z * d["w"].to_numpy() * keep, "psu": d["psu_id"].to_numpy(), "st": d["cluster"].to_numpy()})
    W = (d["w"].to_numpy() * keep).sum()
    p = t.groupby(["st", "psu"])["z"].sum().reset_index()
    v = 0.0
    for _, g in p.groupby("st"):
        nh = len(g)
        if nh > 1:
            v += nh / (nh - 1) * ((g["z"] - g["z"].mean()) ** 2).sum()
    return v / W ** 2


def effects(psi1, psi0, d, keep):
    w = d["w"].to_numpy() * keep
    mu1, mu0 = np.average(psi1, weights=w), np.average(psi0, weights=w)
    pd_ = mu1 - mu0
    v_pd = lin_var(psi1 - psi0 - pd_, d, keep)
    # PR on the log scale by the delta method
    z = (psi1 - mu1) / mu1 - (psi0 - mu0) / mu0
    v_lpr = lin_var(z, d, keep)
    pr = mu1 / mu0
    se_l = np.sqrt(v_lpr)
    out = dict(n=int(keep.sum()), risk_exposed=mu1, risk_unexposed=mu0, PD=pd_, PD_low=pd_ - 1.96 * np.sqrt(v_pd),
               PD_high=pd_ + 1.96 * np.sqrt(v_pd), PR=pr, PR_low=pr * np.exp(-1.96 * se_l), PR_high=pr * np.exp(1.96 * se_l),
               p_PD=float(2 * (1 - __import__("scipy").stats.norm.cdf(abs(pd_) / np.sqrt(v_pd)))))
    out.update(evalue(out["PR"], out["PR_low"], out["PR_high"]))
    return out


def evalue(rr, lo, hi):
    def ev(r):
        r = 1 / r if r < 1 else r
        return r + np.sqrt(r * (r - 1))
    e_point = ev(rr)
    near = lo if rr >= 1 else hi
    e_ci = 1.0 if (lo <= 1 <= hi) else ev(near)
    return dict(E_value=e_point, E_value_CI=e_ci)


# ------------------------------------------------------------------ heterogeneity
def blp(tau, d, keep):
    """Best linear projection of the DR pseudo-outcome on the modifiers (one-hot), WLS with PSU-robust SEs."""
    import statsmodels.api as sm
    Z = pd.get_dummies(d[MODIFIERS].astype(str), drop_first=True).astype(float)
    Z = sm.add_constant(Z)
    k = keep
    fit = sm.WLS(tau[k], Z[k], weights=d["w"].to_numpy()[k]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["psu_id"][k])[0]})
    out = pd.DataFrame({"term": fit.params.index, "coef": fit.params.values, "se": fit.bse.values, "p": fit.pvalues.values})
    tests = []
    for m in MODIFIERS:
        cols = [c for c in Z.columns if c.startswith(m + "_")]
        if not cols:
            continue
        R = np.zeros((len(cols), len(Z.columns)))
        for i, c in enumerate(cols):
            R[i, list(Z.columns).index(c)] = 1
        wt = fit.wald_test(R, scalar=True)
        tests.append({"modifier": m, "df": len(cols), "chi2": float(wt.statistic), "p": float(wt.pvalue)})
    t = pd.DataFrame(tests)
    p = t["p"].to_numpy()
    o = np.argsort(p)
    adj, run = np.empty_like(p), 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(p) - r) * p[i]))
        adj[i] = run
    t["p_holm"] = adj
    return out, t


def gates(tau, d, keep, cols):
    """Sorted group average effects: CATE from a cross-fitted regression of the pseudo-outcome, quintiles, AIPW mean
    of the pseudo-outcome within each quintile."""
    rng = np.random.default_rng(SEED + 99)
    fold = psu_folds(d, rng)
    X = features(d, cols)
    cate = np.zeros(len(d))
    for k in range(K):
        tr, te = (fold != k) & keep, fold == k
        cate[te] = nuisance("gb", binary=False).fit(X[tr], tau[tr], sample_weight=d["w"].to_numpy()[tr]).predict(X[te])
    q = pd.qcut(pd.Series(cate[keep]).rank(method="first"), 5, labels=False).to_numpy()
    rows = []
    sub = d[keep].reset_index(drop=True)
    tk = tau[keep]
    for g in range(5):
        s = q == g
        w = sub["w"].to_numpy() * s
        est = np.average(tk, weights=w)
        v = lin_var(tk - est, sub, s.astype(float))   # variance of the mean within the quintile
        rows.append({"quintile": g + 1, "mean_predicted_cate": float(cate[keep][s].mean()), "GATE_PD": est,
                     "low": est - 1.96 * np.sqrt(v), "high": est + 1.96 * np.sqrt(v)})
    # who is in the top versus bottom quintile (weighted shares)
    prof = []
    for m in MODIFIERS:
        for lvl in sorted(sub[m].unique()):
            prof.append({"modifier": m, "level": int(lvl),
                         "share_bottom": np.average(sub[m][q == 0] == lvl, weights=sub["w"][q == 0]),
                         "share_top": np.average(sub[m][q == 4] == lvl, weights=sub["w"][q == 4])})
    return pd.DataFrame(rows), pd.DataFrame(prof)


def subgroups(psi1, psi0, d, keep):
    rows = []
    for m in MODIFIERS:
        for lvl in sorted(d[m].unique()):
            s = keep & (d[m].to_numpy() == lvl)
            if s.sum() < 500 or d["A"][s].sum() < 50 or d["Y"][s].sum() < 30:
                continue
            e = effects(psi1, psi0, d, s)
            rows.append({"modifier": m, "level": int(lvl), **{k: e[k] for k in ("n", "risk_exposed", "risk_unexposed", "PD", "PD_low", "PD_high", "PR", "PR_low", "PR_high")}})
    return pd.DataFrame(rows)


def conventional(d, cols):
    import statsmodels.api as sm
    Z = pd.get_dummies(d[cols].astype(str), drop_first=True).astype(float)
    Z.insert(0, "FMD", d["A"].astype(float).to_numpy())
    Z = sm.add_constant(Z)
    fit = sm.GLM(d["Y"].to_numpy(), Z, family=sm.families.Binomial(), freq_weights=d["w"].to_numpy()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["psu_id"])[0]})
    b, s = fit.params["FMD"], fit.bse["FMD"]
    return dict(OR=np.exp(b), OR_low=np.exp(b - 1.96 * s), OR_high=np.exp(b + 1.96 * s))


def main():
    t0 = time.time()
    d = load()
    cols = COVARS + ["yearcat"]
    log("analysed", len(d), "FMD", round(np.average(d["A"], weights=d["w"]), 4), OUTCOME, round(np.average(d["Y"], weights=d["w"]), 4))
    # descriptive table
    rows = []
    for a in (0, 1):
        s = d["A"] == a
        r = {"group": "FMD" if a else "no FMD", "respondents": int(s.sum()), "weighted_share": d["w"][s].sum() / d["w"].sum(),
             "outcome_weighted": np.average(d["Y"][s], weights=d["w"][s])}
        for v in COVARS:
            for lvl, sh in (d[s].groupby(v)["w"].sum() / d["w"][s].sum()).items():
                r[f"{v}={int(lvl)}"] = sh
        rows.append(r)
    pd.DataFrame(rows).T.reset_index().to_csv(TAB / "T1_characteristics_by_FMD.csv", index=False)

    main_rows = []
    psi1, psi0, e, keep = aipw(d, cols)
    log("main AIPW", round((time.time() - t0) / 60, 1), "min; kept", int(keep.sum()))
    main_rows.append({"analysis": "main: GB, trim 0.01-0.99, all years", **effects(psi1, psi0, d, keep)})
    pd.DataFrame({"propensity_quantile": [0, .01, .05, .25, .5, .75, .95, .99, 1],
                  "FMD": np.quantile(e[d["A"] == 1], [0, .01, .05, .25, .5, .75, .95, .99, 1]),
                  "no_FMD": np.quantile(e[d["A"] == 0], [0, .01, .05, .25, .5, .75, .95, .99, 1])}).to_csv(TAB / "S1_overlap.csv", index=False)
    for tr, nm in ((None, "no trimming"), ((0.05, 0.95), "trim 0.05-0.95")):
        k2 = np.ones(len(d), bool) if tr is None else (e >= tr[0]) & (e <= tr[1])
        main_rows.append({"analysis": f"sensitivity: GB, {nm}", **effects(psi1, psi0, d, k2)})
    p1l, p0l, _, kl = aipw(d, cols, kind="lr", seed=1)
    main_rows.append({"analysis": "sensitivity: logistic nuisance models", **effects(p1l, p0l, d, kl)})
    odd = d[d["year"].isin([2011, 2013, 2015])].reset_index(drop=True)
    p1o, p0o, _, ko = aipw(odd, cols + ["htn", "chol"], seed=2)
    main_rows.append({"analysis": "sensitivity: odd years, + hypertension and cholesterol", **effects(p1o, p0o, odd, ko)})
    p1b, p0b, _, kb = aipw(odd, cols, seed=3)
    main_rows.append({"analysis": "reference: odd years, main confounders only", **effects(p1b, p0b, odd, kb)})
    nc = d[d["NC"].notna()].reset_index(drop=True)
    nc["Y"] = nc["NC"].astype(int)
    p1n, p0n, _, kn = aipw(nc, cols, seed=4)
    main_rows.append({"analysis": "negative control outcome: skin cancer", **effects(p1n, p0n, nc, kn)})
    try:
        conv = conventional(d, cols)
    except Exception as ex:
        conv = {"error": type(ex).__name__}
    main_rows.append({"analysis": "conventional: survey-weighted logistic OR", **conv})
    pd.DataFrame(main_rows).to_csv(TAB / "T2_main_and_sensitivity.csv", index=False)
    log("sensitivity done", round((time.time() - t0) / 60, 1), "min")

    # by year (stability)
    yr = []
    for y in YEARS:
        s = keep & (d["year"].to_numpy() == y)
        if s.sum():
            yr.append({"year": y, **effects(psi1, psi0, d, s)})
    yr = pd.DataFrame(yr)
    from scipy.stats import chi2
    se = (yr["PD_high"] - yr["PD_low"]) / 3.92
    wv = 1 / se ** 2
    fe = (wv * yr["PD"]).sum() / wv.sum()
    Q = float((wv * (yr["PD"] - fe) ** 2).sum())
    yr["Q_across_years"], yr["p_Q"] = Q, float(chi2.sf(Q, len(yr) - 1))
    yr.to_csv(TAB / "T3_by_year.csv", index=False)

    # heterogeneity
    tau = psi1 - psi0
    b, tests = blp(tau, d, keep)
    b.to_csv(TAB / "T4_best_linear_projection.csv", index=False)
    tests.to_csv(TAB / "T5_modifier_tests.csv", index=False)
    g, prof = gates(tau, d, keep, cols)
    g.to_csv(TAB / "T6_GATES_quintiles.csv", index=False)
    prof.to_csv(TAB / "S2_GATES_profile.csv", index=False)
    subgroups(psi1, psi0, d, keep).to_csv(TAB / "T7_subgroup_effects.csv", index=False)
    (TAB / "T0_run.json").write_text(json.dumps({"K": K, "trim": TRIM, "seed": SEED, "rows": int(len(d)),
                                                 "minutes": round((time.time() - t0) / 60, 1)}, indent=1))
    log("DONE", round((time.time() - t0) / 60, 1), "min")


if __name__ == "__main__":
    main()
