#!/usr/bin/env python3
"""Analysis of the unified re-analysis (frozen plan Section 3 and Section 6, Q1-Q8 and Q11 for the public outcomes).

Reads results/30_revision_unified/<source>/<arm>/ and writes results/35_revision_analysis/<source>_<arm>/:
  contrasts.csv        per outcome x n x contrast: mean paired dAUC, draw-level t interval (Monte Carlo), two-level bootstrap interval
                       (draws and test patients resampled jointly; patient-sampling within the source), bootstrap SE, R, share of draws > 0
  pooled.csv           random-effects pooling per n and outcome set (development k = 7, held-out k = 3, all k = 10): DerSimonian-Laird tau^2,
                       Hartung-Knapp t interval (k - 1 df), per-outcome SE from the bootstrap; also the unweighted mean
  calibration.csv      per outcome x n x model: Brier, log-loss, calibration intercept and slope (prevalence-corrected for the enriched arm)
  hyperparameters.csv  selected prior weight and alpha, with the share at the grid edges
  coefficients.csv     Q8: coefficient SD across draws, sign agreement with the reference coefficients, mean |beta - beta_ref|
  prior_reliability.csv Q5/Q6: elicited means vs univariable and multivariable reference coefficients; confidence and precision vs prior error
  setting_level.csv    Q7/Q11: per outcome, prior accuracy, literature density and the simple-anchoring and proposed-model gains (n = 80)
Usage (from codes/): ../.venv_ml/bin/python 35_revision_analysis.py [--source original] [--arm enriched] [--boot 2000]
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

import revision_framework as rf
from common import RESULTS

r30 = importlib.import_module("30_revision_unified")
IN = RESULTS / "30_revision_unified"
OUT = Path(os.environ.get("ART3_ANALYSIS_OUT", RESULTS / "35_revision_analysis"))
FAMILIES = ("simple", "proposed", "conf_only", "prec_only", "enet")
VS_RIDGE = ["simple", "proposed", "conf_only", "prec_only", "prec_no_mean", "enet", "map", "reference_informed", "llm_lasso_type",
            "sklearn_ridge_original", "tabpfn_2_5"] + [f"{f}__shuffled_mean" for f in FAMILIES]
EXTRA = [("proposed", "simple"), ("conf_only", "simple"), ("prec_only", "simple"), ("map", "proposed"), ("map", "simple")] + \
        [(f, f"{f}__shuffled_mean") for f in FAMILIES]


# ---------------------------------------------------------------- weighted AUC for the two-level bootstrap
def weighted_auc_matrix(score: np.ndarray, y: np.ndarray, W: np.ndarray) -> np.ndarray:
    """AUC for each row of the weight matrix W (B x T); ties count one half. Exact Mann-Whitney with frequency weights."""
    order = np.argsort(score, kind="mergesort")
    s, yy, Ws = score[order], y[order], W[:, order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    group = np.cumsum(np.r_[True, s[1:] != s[:-1]]) - 1
    neg = Ws * (yy == 0)
    neg_group = np.add.reduceat(neg, starts, axis=1)                   # B x G
    neg_before = np.cumsum(neg_group, axis=1) - neg_group              # strictly lower scores
    pos = Ws * (yy == 1)
    num = (pos * (neg_before[:, group] + 0.5 * neg_group[:, group])).sum(axis=1)
    return num / (pos.sum(axis=1) * neg.sum(axis=1))


def bootstrap_deltas(scores, methods, y, pairs, B, seed):
    """Two-level bootstrap of the mean paired dAUC for each (a, b) pair; scores is R x M x T. Returns {pair: (B,) means}."""
    rng = np.random.default_rng(seed)
    R, _, T = scores.shape
    W = rng.multinomial(T, np.full(T, 1.0 / T), size=B).astype(np.float32)   # test-patient resampling, shared across draws in a replicate
    D = rng.integers(0, R, size=(B, R))                                       # draw resampling
    idx = {m: i for i, m in enumerate(methods)}
    needed = {m for p in pairs for m in p}
    auc = {}
    for m in needed:
        if m.endswith("__shuffled_mean"):
            fam = m.replace("__shuffled_mean", "")
            ks = [idx[f"{fam}__shuffled_{k}"] for k in range(1, r30.N_SHUFFLES + 1)]
            auc[m] = np.stack([np.mean([weighted_auc_matrix(scores[r, k], y, W) for k in ks], axis=0) for r in range(R)], axis=1)
        else:
            auc[m] = np.stack([weighted_auc_matrix(scores[r, idx[m]], y, W) for r in range(R)], axis=1)   # B x R
    return {p: np.take_along_axis(auc[p[0]] - auc[p[1]], D, axis=1).mean(axis=1) for p in pairs}


def cell_contrasts(folder: Path, ds: str, n: int, B: int):
    df = pd.read_csv(folder / f"{ds}__n{n}.csv")
    z = np.load(folder / f"{ds}__n{n}_scores.npz", allow_pickle=False)
    methods, scores, y = list(z["methods"]), z["scores"].astype(np.float64), z["y_test"].astype(int)
    wide = df.pivot(index="draw", columns="method", values="auc")
    for f in FAMILIES:
        wide[f"{f}__shuffled_mean"] = wide[[f"{f}__shuffled_{k}" for k in range(1, r30.N_SHUFFLES + 1)]].mean(axis=1)
    pairs = [(m, "ridge") for m in VS_RIDGE if m in wide] + [p for p in EXTRA if p[0] in wide and p[1] in wide]
    boot = bootstrap_deltas(scores, methods, y, pairs, B, seed=zlib.crc32(f"{ds}|{n}".encode()))  # deterministic across runs
    rows = []
    for a, b in pairs:
        d = (wide[a] - wide[b]).to_numpy()
        R = len(d)
        se = d.std(ddof=1) / np.sqrt(R)
        tcrit = stats.t.ppf(0.975, R - 1)
        bs = boot[(a, b)]
        rows.append({"dataset": ds, "set": "held-out" if ds in r30.HELD else "development", "n": n, "contrast": f"{a} - {b}", "a": a, "b": b, "R": R,
                     "mean_delta": d.mean(), "median_delta": np.median(d), "share_positive": float(np.mean(d > 0)),
                     "t_low": d.mean() - tcrit * se, "t_high": d.mean() + tcrit * se, "boot_se": bs.std(ddof=1),
                     "boot_low": np.quantile(bs, 0.025), "boot_high": np.quantile(bs, 0.975)})
    return rows


# ---------------------------------------------------------------- pooling
def hk_random_effects(y: np.ndarray, se: np.ndarray):
    k = len(y)
    w = 1 / se**2
    mu_fe = np.sum(w * y) / w.sum()
    Q = np.sum(w * (y - mu_fe) ** 2)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - np.sum(w**2) / w.sum()))
    ws = 1 / (se**2 + tau2)
    mu = np.sum(ws * y) / ws.sum()
    var_hk = np.sum(ws * (y - mu) ** 2) / ((k - 1) * ws.sum())
    t = stats.t.ppf(0.975, k - 1)
    return mu, mu - t * np.sqrt(var_hk), mu + t * np.sqrt(var_hk), tau2


def pooled(contr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (contrast, n), g in contr.groupby(["contrast", "n"]):
        for label, sub in (("development", g[g.set == "development"]), ("held-out", g[g.set == "held-out"]), ("all", g)):
            if len(sub) < 2:
                continue
            mu, lo, hi, tau2 = hk_random_effects(sub.mean_delta.to_numpy(), np.maximum(sub.boot_se.to_numpy(), 1e-6))
            rows.append({"contrast": contrast, "n": n, "outcome_set": label, "k": len(sub), "unweighted_mean": sub.mean_delta.mean(),
                         "re_mean": mu, "re_low": lo, "re_high": hi, "tau2": tau2, "outcomes_positive": int((sub.mean_delta > 0).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- reference coefficients, prior reliability, coefficient stability
def reference_info(ds: str, source: str):
    cols, binary, X, y, Xref, yref, prior = r30.load(ds, source)
    prep = rf.UnifiedPrep().fit(Xref)
    Z = prep.transform(Xref, cap=False)
    multi = np.zeros(len(cols))
    multi[prep.active_] = LogisticRegression(C=1.0, max_iter=5000).fit(Z, yref).coef_[0]
    uni = np.zeros(len(cols))
    for j, k in enumerate(np.flatnonzero(prep.active_)):
        uni[k] = LogisticRegression(C=1.0, max_iter=5000).fit(Z[:, [j]], yref).coef_[0, 0]
    mu, s, conf = rf.prior_on_partition(rf.Prior(prior.log_or, prior.log_or_sd, prior.p_nonnull), binary, prep)
    mu_full, s_full, c_full = (np.full(len(cols), np.nan) for _ in range(3))
    mu_full[prep.active_], s_full[prep.active_], c_full[prep.active_] = mu, s, conf
    return cols, multi, uni, mu_full, s_full, c_full


def prior_reliability(ds, source):
    cols, multi, uni, mu, s, c = reference_info(ds, source)
    ok = ~np.isnan(mu)
    err = np.abs(mu - multi)
    sp = lambda a, b: stats.spearmanr(a[ok], b[ok])[0]
    return {"dataset": ds, "n_predictors": int(ok.sum()),
            "sign_agree_multivariable": float(np.mean(np.sign(mu[ok]) == np.sign(multi[ok]))), "sign_agree_univariable": float(np.mean(np.sign(mu[ok]) == np.sign(uni[ok]))),
            "spearman_prior_multivariable": sp(mu, multi), "spearman_prior_univariable": sp(mu, uni),
            "spearman_confidence_vs_error": sp(c, err), "spearman_precision_vs_error": sp(1 / s**2, err)}, (cols, multi, mu, s, c)


def coefficient_stability(folder: Path, ds: str, n: int, multi: np.ndarray, cols: list[str]):
    c = pd.read_csv(folder / f"{ds}__n{n}_coef.csv.gz")
    ref = dict(zip(cols, multi))
    rows = []
    for m, g in c.groupby("method"):
        w = g.pivot(index="draw", columns="variable", values="coef")[cols]
        r = np.array([ref[v] for v in cols])
        signs = (np.sign(w) == np.sign(r)).where(w.notna())
        rows.append({"dataset": ds, "n": n, "method": m, "mean_coef_sd_across_draws": float(w.std().mean()),
                     "sign_agreement_with_reference": float(np.nanmean(signs.to_numpy(dtype=float))),
                     "mean_abs_error_vs_reference": float(np.nanmean(np.abs(w.to_numpy() - r)))})
    return rows


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="original")
    ap.add_argument("--arm", default="enriched")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    folder = IN / a.source / a.arm
    out = OUT / f"{a.source}_{a.arm}"
    out.mkdir(parents=True, exist_ok=True)
    cells = sorted((p.name.split("__n")[0], int(p.stem.split("__n")[1])) for p in folder.glob("*__n*.csv") if "_coef" not in p.name)
    from joblib import Parallel, delayed
    contr = [r for rows in Parallel(n_jobs=a.jobs)(delayed(cell_contrasts)(folder, ds, n, a.boot) for ds, n in cells) for r in rows]
    calib, hyper, coefs, rel, refs = [], [], [], [], {}
    for ds, n in cells:
        df = pd.read_csv(folder / f"{ds}__n{n}.csv")
        df = df[~df.method.str.contains("shuffled")]
        suffix = "_corrected" if a.arm == "enriched" else ""
        calib.append(df.groupby("method")[[f"brier{suffix}", f"logloss{suffix}", f"cal_intercept{suffix}", f"cal_slope{suffix}", "frac_extreme"]].median()
                     .rename(columns=lambda c: c.replace("_corrected", "")).reset_index().assign(dataset=ds, n=n, statistic="median over draws"))
        for m, g in df[df.method.isin(["ridge", "simple", "proposed", "conf_only", "prec_only", "enet"])].groupby("method"):
            hyper.append({"dataset": ds, "n": n, "method": m, "share_w_max": float((g.w == max(rf.WEIGHTS)).mean()) if m != "ridge" else np.nan,
                          "share_w_zero": float((g.w == 0).mean()), "share_alpha_max": float((g.alpha == max(rf.ALPHAS)).mean()),
                          "share_alpha_min": float((g.alpha == min(rf.ALPHAS)).mean()), "median_w": float(g.w.median())})
        if ds not in refs:
            r, refs[ds] = prior_reliability(ds, a.source)
            rel.append(r)
        cols, multi = refs[ds][0], refs[ds][1]
        coefs += coefficient_stability(folder, ds, n, multi, cols)
    contr = pd.DataFrame(contr)
    contr.to_csv(out / "contrasts.csv", index=False)
    pooled(contr).to_csv(out / "pooled.csv", index=False)
    pd.concat(calib).to_csv(out / "calibration.csv", index=False)
    pd.DataFrame(hyper).to_csv(out / "hyperparameters.csv", index=False)
    pd.DataFrame(coefs).to_csv(out / "coefficients.csv", index=False)
    rel = pd.DataFrame(rel)
    rel.to_csv(out / "prior_reliability.csv", index=False)
    # Q7 / Q11 at n = 80 (plan); the natural arm has no n = 80 cells, so its smallest size is used and recorded
    lit = pd.read_csv(RESULTS / "33_literature_density" / "counts.csv")
    dens = lit.groupby("setting").pubmed_count.median().rename("median_pubmed_count")
    n_setting = 80 if (contr.n == 80).any() else int(contr.n.min())
    g80 = contr[(contr.n == n_setting) & contr.contrast.isin(["simple - ridge", "proposed - ridge"])].pivot(index="dataset", columns="contrast", values="mean_delta")
    setting = rel.set_index("dataset").join(g80).join(dens)
    setting.to_csv(out / "setting_level.csv")
    if len(setting.dropna()) >= 5:
        res = {f"spearman_{x}_vs_{yv}": stats.spearmanr(setting[x], setting[yv], nan_policy="omit")[0]
               for x in ("sign_agree_multivariable", "spearman_prior_multivariable", "median_pubmed_count") for yv in ("simple - ridge", "proposed - ridge")}
        (out / "setting_level_correlations.json").write_text(json.dumps({**res, "k": int(len(setting.dropna())), "n_training": n_setting}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
