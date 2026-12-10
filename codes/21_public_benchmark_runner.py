#!/usr/bin/env python3
"""Public benchmark, step 5: repeated small-sample experiment on the public datasets (see Public_benchmark_plan.md).

For every dataset and training size, 30 independent stratified training draws (n patients) are taken from the 80% pool; every method is fitted
on the draw only and scored by AUC on a held-out test set (all remaining pool patients, at most --test-cap). Same draws for all methods.

Methods (M0 is the primary comparator, M6 the method under test):
  M0 ridge (penalty tuned on inner AUC)            M0b anchored regression with the prior switched off, tuned on AUC
  M1 anchored, prior off, tuned on log-loss         M2 elastic net            M3 TabPFN-2.5           M4 mean of M0 and M3
  M5 univariable screening k = 5 + ridge            M6 anchored ridge, pooled LLM prior (weight w in {0,.5,1,2,4}, penalty tuned on AUC)
  M7 anchored, sign-only LLM prior (0.3 per SD)     M8_k anchored, shuffled LLM prior (k = 1..5; negative control)
  M9 anchored, oracle prior (coefficients from the reference split, 30% noise; ceiling)
  M10 LLM-Lasso-type: L1 logistic regression on variables rescaled by the LLM's probability of a non-null association (rescaling power and penalty tuned on AUC)

Priors are log odds ratios from results/19_public_prior_elicitation/<dataset>/prior_table_pooled.csv; binary variables are put on the standardised
scale with the training draw's SD (covariates only). The prior tables must be frozen before this script is run (script 19 --freeze).

Usage: python 21_public_benchmark_runner.py [--datasets a b] [--sizes 80 40 160] [--draws 30] [--jobs 4] [--test-cap 6000] [--prior-source real|mock] [--no-tabpfn]
Outputs (results/21_public_benchmark/): runs/<dataset>__n<size>.csv (one row per draw and method), prior_accuracy.csv
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from anchor_methods import Prep, anchored_fit_predict
from common import RESULTS, SEED, configure_logging, make_model, predict_score, write_manifest

OUT = Path(os.environ.get("ART3_BENCH_OUT", RESULTS / "21_public_benchmark"))  # set ART3_* variables to run on the confirmation datasets
DATA = Path(os.environ.get("ART3_DATA_ROOT", RESULTS / "18_public_datasets"))
PRIORS = Path(os.environ.get("ART3_PRIORS_ROOT", RESULTS / "19_public_prior_elicitation"))
WEIGHTS = (0.0, 0.5, 1.0, 2.0, 4.0)
SIGN_MAGNITUDE = 0.3
N_SHUFFLES = 5


def dataset_ids() -> list[str]:
    return sorted(p.name for p in DATA.iterdir() if (p / "spec.json").exists())


def load(ds: str, prior_source: str):
    pool = pd.read_csv(DATA / ds / "pool.csv.gz")
    ref = pd.read_csv(DATA / ds / "reference.csv.gz")
    dictionary = pd.read_csv(DATA / ds / "dictionary.csv")
    folder = PRIORS / ("_mock_test" if prior_source == "mock" else "") / ds
    prior = pd.read_csv(folder / "prior_table_pooled.csv").set_index("variable").reindex(dictionary.variable)
    return pool, ref, dictionary, prior


def to_standardised(log_or: np.ndarray, types: np.ndarray, X_train: np.ndarray) -> np.ndarray:
    sd = Prep().fit(X_train)
    sd = sd.impute(X_train).std(axis=0)
    return np.where(types == "binary", log_or * sd, log_or)


def oracle_beta(ref: pd.DataFrame, columns: list[str]) -> np.ndarray:
    X, y = ref[columns].to_numpy(float), ref.outcome.to_numpy(int)
    prep = Prep().fit(X)
    return LogisticRegression(C=1.0, max_iter=2000).fit(prep.transform(X), y).coef_[0]


def llm_lasso_fit_predict(X_train, y_train, X_test, importance: np.ndarray, seed: int) -> np.ndarray:
    imp = np.clip(importance / np.nanmean(importance), 0.05, None)
    grid = [(g, c) for g in (0.0, 1.0, 2.0) for c in (0.03, 0.1, 0.3, 1.0)]
    oof = {k: np.zeros(len(y_train)) for k in grid}
    folds = list(StratifiedKFold(4, shuffle=True, random_state=seed).split(X_train, y_train))

    def fit(Xa, ya, Xb, g, c):
        prep = Prep().fit(Xa)
        scale = imp**g
        m = LogisticRegression(penalty="l1", solver="saga", C=c, max_iter=3000).fit(prep.transform(Xa) * scale, ya)
        return m.predict_proba(prep.transform(Xb) * scale)[:, 1]

    for tr, va in folds:
        for g, c in grid:
            oof[(g, c)][va] = fit(X_train[tr], y_train[tr], X_train[va], g, c)
    best = max(grid, key=lambda k: roc_auc_score(y_train, oof[k]))
    return fit(X_train, y_train, X_test, *best)


def make_draw(y: np.ndarray, n: int, rng: np.random.Generator, test_cap: int) -> tuple[np.ndarray, np.ndarray]:
    prevalence = float(np.clip(y.mean(), 0.3, 0.6))
    n_events = int(round(n * prevalence))
    events, non_events = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    train = np.concatenate([rng.choice(events, n_events, replace=False), rng.choice(non_events, n - n_events, replace=False)])
    rest = np.setdiff1d(np.arange(len(y)), train)
    test = rng.choice(rest, min(test_cap, len(rest)), replace=False)
    return train, test


def one_draw(ds: str, n: int, draw: int, ds_index: int, pool, dictionary, prior, oracle, test_cap: int, use_tabpfn: bool) -> list[dict]:
    for noisy in ("lightning", "lightning.pytorch", "pytorch_lightning"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    columns = list(dictionary.variable)
    X, y = pool[columns].to_numpy(float), pool.outcome.to_numpy(int)
    rng = np.random.default_rng(SEED + 21000 + 1000 * ds_index + 10 * n + draw)
    tr, te = make_draw(y, n, rng, test_cap)
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    seed = SEED + 77 * draw + n
    types = dictionary.type.to_numpy()
    llm = to_standardised(prior.log_or_mean.to_numpy(float), types, Xtr)
    sign = SIGN_MAGNITUDE * np.sign(llm)
    noise = 0.3 * np.std(oracle) * rng.standard_normal(len(oracle))
    rows, scores = [], {}

    def add(method, score, **extra):
        scores[method] = score
        rows.append({"dataset": ds, "n": n, "draw": draw, "method": method, "auc": roc_auc_score(yte, score), "n_events_test": int(yte.sum()), "n_test": len(yte), **extra})

    add("M0_ridge", predict_score(make_model("ridge", seed).fit(Xtr, ytr), Xte))
    r = anchored_fit_predict(Xtr, ytr, Xte, np.zeros(len(columns)), weights=(0.0,), seed=seed, criterion="auc"); add("M0b_anchored_prior_off_auc", r["score"], alpha=r["alpha"])
    r = anchored_fit_predict(Xtr, ytr, Xte, np.zeros(len(columns)), weights=(0.0,), seed=seed, criterion="logloss"); add("M1_prior_off_logloss", r["score"], alpha=r["alpha"])
    add("M2_elasticnet", predict_score(make_model("elasticnet", seed).fit(Xtr, ytr), Xte))
    if use_tabpfn:
        add("M3_tabpfn_2_5", predict_score(make_model("tabpfn_v2_5", seed).fit(Xtr, ytr), Xte))
        add("M4_ridge_tabpfn_mean", (scores["M0_ridge"] + scores["M3_tabpfn_2_5"]) / 2)
    add("M5_screen_k5_ridge", predict_score(make_model("ridge", seed, 5).fit(Xtr, ytr), Xte))
    r = anchored_fit_predict(Xtr, ytr, Xte, llm, weights=WEIGHTS, seed=seed, criterion="auc"); add("M6_anchored_llm", r["score"], prior_weight=r["prior_weight"], alpha=r["alpha"])
    r = anchored_fit_predict(Xtr, ytr, Xte, sign, weights=WEIGHTS, seed=seed, criterion="auc"); add("M7_anchored_sign_only", r["score"], prior_weight=r["prior_weight"], alpha=r["alpha"])
    for k in range(1, N_SHUFFLES + 1):
        r = anchored_fit_predict(Xtr, ytr, Xte, llm[rng.permutation(len(llm))], weights=WEIGHTS, seed=seed, criterion="auc"); add(f"M8_anchored_shuffled_{k}", r["score"], prior_weight=r["prior_weight"], alpha=r["alpha"])
    r = anchored_fit_predict(Xtr, ytr, Xte, oracle + noise, weights=WEIGHTS, seed=seed, criterion="auc"); add("M9_anchored_oracle", r["score"], prior_weight=r["prior_weight"], alpha=r["alpha"])
    add("M10_llm_lasso", llm_lasso_fit_predict(Xtr, ytr, Xte, prior.p_nonnull.to_numpy(float), seed))
    return rows


def prior_accuracy(ds: str, pool, ref, dictionary, prior) -> dict:
    columns = list(dictionary.variable)
    X = pool[columns].to_numpy(float)
    llm = to_standardised(prior.log_or_mean.to_numpy(float), dictionary.type.to_numpy(), X)
    oracle = oracle_beta(ref, columns)
    return {"dataset": ds, "n_variables": len(columns), "sign_agreement": float(np.mean(np.sign(llm) == np.sign(oracle))), "spearman_prior_vs_oracle": float(spearmanr(llm, oracle)[0]),
            "mean_abs_prior": float(np.abs(llm).mean()), "mean_abs_oracle": float(np.abs(oracle).mean())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--sizes", nargs="+", type=int, default=[80])
    parser.add_argument("--draws", type=int, default=30)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--test-cap", type=int, default=6000)
    parser.add_argument("--prior-source", choices=["real", "mock"], default="real")
    parser.add_argument("--no-tabpfn", action="store_true")
    args = parser.parse_args()
    out = OUT if args.prior_source == "real" else OUT / "_mock_test"
    (out / "runs").mkdir(parents=True, exist_ok=True)
    log = configure_logging(out, "benchmark")
    ids = dataset_ids()
    accuracy, t0 = [], time.time()
    for ds in args.datasets or ids:
        pool, ref, dictionary, prior = load(ds, args.prior_source)
        oracle = oracle_beta(ref, list(dictionary.variable))
        accuracy.append(prior_accuracy(ds, pool, ref, dictionary, prior))
        for n in args.sizes:
            target = out / "runs" / f"{ds}__n{n}.csv"
            if target.exists():
                log.info("skip %s n=%d (exists)", ds, n)
                continue
            res = Parallel(n_jobs=args.jobs)(delayed(one_draw)(ds, n, d, ids.index(ds), pool, dictionary, prior, oracle, args.test_cap, not args.no_tabpfn) for d in range(args.draws))
            frame = pd.DataFrame([row for chunk in res for row in chunk])
            frame.to_csv(target, index=False, encoding="utf-8")
            log.info("%s n=%d: %d draws done (%.0f s elapsed); mean AUC ridge %.3f, anchored LLM %.3f", ds, n, args.draws, time.time() - t0,
                     frame[frame.method == "M0_ridge"].auc.mean(), frame[frame.method == "M6_anchored_llm"].auc.mean())
    pd.DataFrame(accuracy).to_csv(out / "prior_accuracy.csv", index=False, encoding="utf-8")
    log.info("prior accuracy:\n%s", pd.DataFrame(accuracy).round(3).to_string(index=False))
    write_manifest(out, "benchmark", sizes=args.sizes, draws=args.draws, test_cap=args.test_cap, prior_source=args.prior_source, weights=WEIGHTS)


if __name__ == "__main__":
    main()
