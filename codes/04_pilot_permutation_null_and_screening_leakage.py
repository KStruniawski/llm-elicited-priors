#!/usr/bin/env python3
"""Pilot: negative control with permuted outcomes, and a demonstration of screening leakage.

Part 1 (validity of the pipeline): run the identical nested procedure on outcome labels permuted among patients.
With no real signal the mean AUC must be about 0.5; the spread shows how much AUC noise a 16-patient test fold
and an 80-patient cohort produce by chance. A mean clearly above 0.5 would indicate leakage.

Part 2 (outcome-informed pre-selection): keep k = 3, 5, 9 variables chosen by univariable screening of Set C and
fit ridge regression in cross-validation, either
 - inside: screening repeated within every training fold (correct), or
 - leaky: screening done once on all 80 patients before cross-validation (what an outcome-informed candidate set amounts to).
This is done on permuted labels (where any AUC above 0.5 is pure optimism) and on the real labels.

Outputs (results/04_pilot_permutation_null_and_screening_leakage/): null_auc_by_model_arm.csv, null_summary.csv,
screening_leakage_permuted.csv, screening_leakage_real.csv, article2_style_reference.csv
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import f_classif
from sklearn.model_selection import StratifiedKFold

from common import ARMS, DERIVED, RESULTS, SEED, SET_A, auc, configure_logging, load_dataset, make_model, outer_splits, predict_score, write_manifest

OUT = RESULTS / "04_pilot_permutation_null_and_screening_leakage"


def cv_auc(model_name: str, X: np.ndarray, y: np.ndarray, repeat: int, screen_k: int | None, seed: int) -> float:
    oof = np.zeros(len(y))
    for fold, (tr, te) in enumerate(outer_splits(y, repeat), start=1):
        est = make_model(model_name, seed + fold, screen_k).fit(X[tr], y[tr])
        oof[te] = predict_score(est, X[te])
    return auc(y, oof)


def permuted_labels(y: np.ndarray, index: int) -> np.ndarray:
    return np.random.default_rng(SEED + 7000 + index).permutation(y)


def one_null(model: str, arm: str, index: int, X: np.ndarray, y: np.ndarray) -> dict:
    yp = permuted_labels(y, index)
    return {"model": model, "arm": arm, "permutation": index, "auc": cv_auc(model, X, yp, 0, ArmScreen.get(arm), SEED + index * 17)}


ArmScreen = {"S": 5}


def leaky_vs_inside(X_c: np.ndarray, y: np.ndarray, k: int, index: int | None, repeat: int = 0) -> tuple[float, float]:
    yy = y if index is None else permuted_labels(y, index)
    imputed = np.where(np.isnan(X_c), np.nanmedian(X_c, axis=0), X_c)
    scores, _ = f_classif(imputed, yy)
    top = np.argsort(-np.nan_to_num(scores))[:k]
    leaky = cv_auc("ridge", X_c[:, top], yy, repeat, None, SEED + 31)
    inside = cv_auc("ridge", X_c, yy, repeat, k, SEED + 31)
    return leaky, inside


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--perms-cheap", type=int, default=100)
    parser.add_argument("--perms-slow", type=int, default=30)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    log = configure_logging(OUT, "null_and_leakage")
    df = load_dataset()
    y = df["gsm_high_75"].to_numpy(dtype=int)
    X = {arm: df[cols].to_numpy(dtype=float) for arm, cols in ARMS.items()}
    t0 = time.time()

    # ---- part 1: permuted-outcome null
    jobs = []
    for model in ("ridge", "extratrees"):
        for arm in ("B", "C", "CD", "S"):
            jobs += [(model, arm, i) for i in range(args.perms_cheap)]
    for model in ("catboost", "tabpfn_v2"):
        for arm in ("B", "CD", "S"):
            jobs += [(model, arm, i) for i in range(args.perms_slow)]
    n_jobs = args.jobs
    results = Parallel(n_jobs=n_jobs)(delayed(one_null)(m, a, i, X[a], y) for m, a, i in jobs)
    null = pd.DataFrame(results)
    null.to_csv(OUT / "null_auc_by_model_arm.csv", index=False, encoding="utf-8")
    summary = null.groupby(["model", "arm"])["auc"].agg(n_permutations="count", mean_auc="mean", sd_auc="std", p05=lambda s: s.quantile(0.05), p95=lambda s: s.quantile(0.95), max_auc="max").reset_index()
    summary.to_csv(OUT / "null_summary.csv", index=False, encoding="utf-8")
    log.info("Null AUC summary (permuted outcomes):\n%s", summary.round(3).to_string(index=False))

    # ---- part 2: screening leakage
    rows = []
    for k in (3, 5, 9):
        pairs = Parallel(n_jobs=n_jobs)(delayed(leaky_vs_inside)(X["C"], y, k, i) for i in range(args.perms_cheap))
        for i, (leaky, inside) in enumerate(pairs):
            rows.append({"k": k, "permutation": i, "auc_leaky_screening": leaky, "auc_inside_screening": inside})
    leak = pd.DataFrame(rows)
    leak.to_csv(OUT / "screening_leakage_permuted.csv", index=False, encoding="utf-8")
    log.info("Screening leakage on permuted labels (mean AUC):\n%s", leak.groupby("k")[["auc_leaky_screening", "auc_inside_screening"]].mean().round(3).to_string())

    real_rows = []
    for k in (3, 5, 9):
        for repeat in range(10):
            leaky, inside = leaky_vs_inside(X["C"], y, k, None, repeat)
            real_rows.append({"k": k, "repeat": repeat, "auc_leaky_screening": leaky, "auc_inside_screening": inside})
    real = pd.DataFrame(real_rows)
    real.to_csv(OUT / "screening_leakage_real.csv", index=False, encoding="utf-8")
    log.info("Screening on the real labels (mean over 10 repeats):\n%s", real.groupby("k")[["auc_leaky_screening", "auc_inside_screening"]].mean().round(3).to_string())

    # reference: the outcome-informed Article 2 predictors with ridge, same repeats
    ref = pd.DataFrame({"repeat": range(10), "auc_article2_predictors_ridge": [cv_auc("ridge", df[SET_A].to_numpy(float), y, r, None, SEED + 31) for r in range(10)]})
    ref.to_csv(OUT / "article2_style_reference.csv", index=False, encoding="utf-8")
    log.info("Fixed Article 2 predictors (TIMP-2, WBC, sex) with ridge: mean AUC %.3f over 10 repeats.", ref.iloc[:, 1].mean())
    log.info("Finished in %.0f s.", time.time() - t0)
    write_manifest(OUT, "null_and_leakage", permutations_cheap=args.perms_cheap, permutations_slow=args.perms_slow)


if __name__ == "__main__":
    main()
