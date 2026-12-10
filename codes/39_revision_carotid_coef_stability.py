#!/usr/bin/env python3
"""Post hoc (28 November 2026, plan amendment 5): stability of the fitted coefficients in the carotid cohort across the outer folds.

Reviewer 3, Comment 16 asks for the stability of ridge and anchored coefficients across samples at the predictor level. Script 36 saved
out-of-fold scores but not the coefficients of the outer-fold fits. This script refits ridge, simple anchoring and the proposed model in
exactly the same outer and inner folds as script 36 (same seeds, same priors) and saves only aggregated coefficients:
per predictor and model, the mean and SD over the 100 outer-fold fits and the share of fits whose sign equals that of the full-cohort
coefficient of script 36. As a reproduction check, the mean AUC per model is recomputed from the refitted scores and compared with the
summary of script 36. No patient-level output is written.
Usage (from codes/): ../.venv_ml/bin/python 39_revision_carotid_coef_stability.py [--jobs 8]
"""
from __future__ import annotations

import argparse
import importlib
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

import revision_framework as rf
from common import ARMS, RESULTS, SEED, load_dataset, outer_splits

m36 = importlib.import_module("36_revision_carotid")
OUT = RESULTS / "39_revision_carotid_coef_stability"
FAMILIES = ("ridge", "simple", "proposed")


def one_repeat(arm, repeat, X, y, binary, prior):
    coefs, aucs = [], []
    for fold, (tr, te) in enumerate(outer_splits(y, repeat), start=1):
        folds = rf.inner_folds(y[tr], seed=SEED + 36000 + 1000 * repeat + fold)   # identical to script 36
        for fam in FAMILIES:
            o = rf.tune_and_fit(X[tr], y[tr], X[te], prior, binary, fam, folds)
            coefs.append({"arm": arm, "repeat": repeat, "fold": fold, "method": fam, "coef": o["coef"], "w": o["config"].w,
                          "gamma": o["config"].gamma, "delta": o["config"].delta})
            aucs.append({"arm": arm, "repeat": repeat, "fold": fold, "method": fam, "idx": te, "score": o["score"]})
    return coefs, aucs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    table = m36.panel_prior("all40")
    df = load_dataset()
    y = df["gsm_high_75"].to_numpy(int)
    ref = pd.read_csv(RESULTS / "36_revision_carotid" / "all40" / "predictor_table.csv")
    summ36 = pd.read_csv(RESULTS / "36_revision_carotid" / "all40" / "summary.csv")
    rows, check, configs = [], [], []
    for arm in ("C", "CD"):
        cols = ARMS[arm]
        t = table.reindex(cols)
        binary = t["type"].astype(str).str.startswith("binary").to_numpy()
        prior = rf.Prior(t.log_or_mean.to_numpy(float), t.log_or_sd.to_numpy(float), t.p_nonnull.to_numpy(float))
        X = df[cols].to_numpy(float)
        res = Parallel(n_jobs=a.jobs)(delayed(one_repeat)(arm, r, X, y, binary, prior) for r in m36.REPEATS)
        coefs = [c for r in res for c in r[0]]
        scores = [s for r in res for s in r[1]]
        # reproduction check: mean over repeats of the pooled out-of-fold AUC, as in script 36
        for fam in FAMILIES:
            per_rep = []
            for rep in m36.REPEATS:
                idx = np.concatenate([s["idx"] for s in scores if s["method"] == fam and s["repeat"] == rep])
                sc = np.concatenate([s["score"] for s in scores if s["method"] == fam and s["repeat"] == rep])
                per_rep.append(roc_auc_score(y[idx], sc))
            old = summ36.query("arm == @arm and method == @fam").auc_mean.iloc[0]
            check.append({"arm": arm, "method": fam, "auc_mean_refit": float(np.mean(per_rep)), "auc_mean_script36": float(old),
                          "abs_diff": float(abs(np.mean(per_rep) - old))})
        for c in coefs:
            configs.append({k: c[k] for k in ("arm", "repeat", "fold", "method", "w", "gamma", "delta")})
        full_sign = ref.query("arm == @arm").set_index("variable").coef_cohort.apply(np.sign)
        for fam in FAMILIES:
            B = np.array([c["coef"] for c in coefs if c["method"] == fam])           # 100 x p, NaN where masked in that fold
            for j, v in enumerate(cols):
                b = B[:, j]
                ok = ~np.isnan(b)
                rows.append({"arm": arm, "variable": v, "method": fam, "n_fits": int(ok.sum()), "coef_mean": float(np.nanmean(b)) if ok.any() else np.nan,
                             "coef_sd": float(np.nanstd(b, ddof=1)) if ok.sum() > 1 else np.nan,
                             "share_full_cohort_sign": float(np.mean(np.sign(b[ok]) == full_sign.get(v, np.nan))) if ok.any() and v in full_sign else np.nan})
    pd.DataFrame(rows).to_csv(OUT / "coefficient_stability.csv", index=False)
    pd.DataFrame(configs).to_csv(OUT / "selected_configs.csv", index=False)
    (OUT / "reproduction_check.json").write_text(json.dumps(check, indent=2))
    print(pd.DataFrame(check).to_string())


if __name__ == "__main__":
    main()
