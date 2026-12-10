#!/usr/bin/env python3
"""Carotid cohort application of the frozen pipeline (Confirmation_protocol.md, section 6).

One run, no tuning beyond the frozen inner cross-validation: V12 (confidence- and precision-weighted anchored ridge, prior source (a)
Groq panel baseline prompt — for the cohort this is the frozen prior bank of results/14_prior_elicitation_llm) against ridge, on the
same outer splits as pilots P1/P5 (repeats 100-119), with a permuted-outcome control (30 permutations, arm C) and an audit of the
agreement between the priors and the cohort's own associations. The expected result is no gain; either way it is reported.

Written after the pipeline freeze; it only *applies* the frozen functions in anchor_methods.py and common.py and changes nothing in them.

Usage: python 28_carotid_application.py [--jobs 8]
Outputs (results/28_carotid_application/): oof/<arm>.csv, null_permuted_outcomes.csv, summary.csv, contrasts_vs_ridge.csv, prior_audit.csv
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from anchor_methods import Prep, anchored_general_fit_predict
from common import ARMS, RESULTS, SEED, auc, configure_logging, load_dataset, make_model, outer_splits, predict_score, write_manifest
from stats_utils import bayesian_correlated_t, boot_indices, calibration_slope

OUT = RESULTS / "28_carotid_application"
PRIOR_TABLE = RESULTS / "14_prior_elicitation_llm" / "prior_table_pooled.csv"
ARMS_APP = ("C", "CD")  # as in pilot P5; arm C is primary
REPEATS = range(100, 120)
N_PERMUTATIONS = 30
N_BOOT = 1000
WEIGHTS = (0.0, 0.5, 1.0, 2.0, 4.0)  # frozen: b21.WEIGHTS
GAMMAS = (0.0, 1.0, 2.0)  # frozen: V12
DELTAS = (0.0, 1.0)  # frozen: V12


def load_cohort_prior() -> pd.DataFrame:
    return pd.read_csv(PRIOR_TABLE).set_index("variable")


def v12_prior_vectors(table: pd.DataFrame, columns: list[str], X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prior mean, confidence and precision on the standardised scale, exactly as in the frozen script 25 (to_standardised)."""
    t = table.reindex(columns)
    types = t["type"].astype(str).str.startswith("binary").to_numpy()
    sd = Prep().fit(X_train).impute(X_train).std(axis=0)
    llm = np.where(types, t["log_or_mean"].to_numpy(float) * sd, t["log_or_mean"].to_numpy(float))
    conf = t["p_nonnull"].to_numpy(float)
    sd_std = np.where(types, np.maximum(t["log_or_sd"].to_numpy(float), 0.05) * sd, np.maximum(t["log_or_sd"].to_numpy(float), 0.05))
    prec = 1.0 / np.maximum(sd_std, 0.02) ** 2
    return llm, conf, prec


def v12_fit(X_train, y_train, X_test, llm, conf, prec, seed):
    return anchored_general_fit_predict(X_train, y_train, X_test, llm, conf=conf, prec=prec, gammas=GAMMAS, deltas=DELTAS, weights=WEIGHTS, seed=seed)


def one_repeat(arm: str, repeat: int, X: np.ndarray, y: np.ndarray, ids: pd.Series, table: pd.DataFrame, columns: list[str]) -> list[dict]:
    rows = []
    for fold, (tr, te) in enumerate(outer_splits(y, repeat), start=1):
        seed = SEED + 1000 * repeat + fold
        score = predict_score(make_model("ridge", seed).fit(X[tr], y[tr]), X[te])  # same seeding as pilot P1: paired comparator
        for idx, s in zip(te, score):
            rows.append({"arm": arm, "variant": "ridge", "repeat": repeat, "fold": fold, "record_id": ids.iloc[idx], "y": int(y[idx]), "score": float(s),
                         "prior_weight": np.nan, "gamma": np.nan, "delta": np.nan})
        llm, conf, prec = v12_prior_vectors(table, columns, X[tr])
        r = v12_fit(X[tr], y[tr], X[te], llm, conf, prec, seed + 9000)
        for idx, s in zip(te, r["score"]):
            rows.append({"arm": arm, "variant": "V12_frozen", "repeat": repeat, "fold": fold, "record_id": ids.iloc[idx], "y": int(y[idx]), "score": float(s),
                         "prior_weight": r["prior_weight"], "gamma": r["gamma"], "delta": r["delta"]})
    return rows


def null_permutation(index: int, X: np.ndarray, y: np.ndarray, table: pd.DataFrame, columns: list[str]) -> dict:
    yp = np.random.default_rng(SEED + 31000 + index).permutation(y)  # same permutation draws as pilot P5
    oof, weights = np.zeros(len(y)), []
    for fold, (tr, te) in enumerate(outer_splits(yp, 0), start=1):
        llm, conf, prec = v12_prior_vectors(table, columns, X[tr])
        r = v12_fit(X[tr], yp[tr], X[te], llm, conf, prec, SEED + index * 13 + fold)
        oof[te] = r["score"]
        weights.append(r["prior_weight"])
    return {"permutation": index, "auc": auc(yp, oof), "mean_prior_weight": float(np.mean(weights))}


def prior_audit(df: pd.DataFrame, table: pd.DataFrame, log) -> None:
    """Agreement of the frozen cohort priors with the cohort's own full-data associations (descriptive; not used for any tuning)."""
    rows = []
    for arm in ARMS_APP:
        columns = ARMS[arm]
        X = df[columns].to_numpy(float)
        y = df["gsm_high_75"].to_numpy(int)
        prep = Prep().fit(X)
        beta = LogisticRegression(C=1.0, max_iter=2000).fit(prep.transform(X), y).coef_[0]
        llm, conf, prec = v12_prior_vectors(table, columns, X)
        sign = float(np.mean(np.sign(llm) == np.sign(beta)))
        rho = float(spearmanr(llm, beta).statistic)
        rows.append({"arm": arm, "n_variables": len(columns), "sign_agreement": sign, "spearman": rho})
        log.info("Prior audit, arm %s: same sign %.0f%%, Spearman %.2f", arm, 100 * sign, rho)
    pd.DataFrame(rows).to_csv(OUT / "prior_audit.csv", index=False, encoding="utf-8")


def analyse(df: pd.DataFrame, log) -> None:
    ids, y = df["record_id"], df["gsm_high_75"].to_numpy(int)
    oof = pd.concat([pd.read_csv(OUT / "oof" / f"{a}.csv") for a in ARMS_APP], ignore_index=True)
    metrics = []
    for (arm, variant, repeat), g in oof.groupby(["arm", "variant", "repeat"]):
        yy, s = g.y.to_numpy(), g.score.to_numpy()
        metrics.append({"arm": arm, "variant": variant, "repeat": repeat, "auc": auc(yy, s), "brier": brier_score_loss(yy, np.clip(s, 0, 1)), "calibration_slope": calibration_slope(yy, s)})
    metrics = pd.DataFrame(metrics)
    summary = metrics.groupby(["arm", "variant"]).agg(auc_mean=("auc", "mean"), auc_sd=("auc", "std"), brier_mean=("brier", "mean"), calibration_slope_mean=("calibration_slope", "mean")).reset_index()
    summary.to_csv(OUT / "summary.csv", index=False, encoding="utf-8")
    boots = boot_indices(y, N_BOOT, np.random.default_rng(SEED))
    rows = []
    for arm in ARMS_APP:
        avg = {v: g.groupby("record_id")["score"].mean().reindex(ids).to_numpy() for v, g in oof[oof.arm == arm].groupby("variant")}
        folds = {v: pd.Series({k: auc(d.y.to_numpy(), d.score.to_numpy()) for k, d in g.groupby(["repeat", "fold"])}) for v, g in oof[oof.arm == arm].groupby("variant")}
        d = (folds["V12_frozen"] - folds["ridge"]).to_numpy()
        boot = np.array([auc(y[b], avg["V12_frozen"][b]) - auc(y[b], avg["ridge"][b]) for b in boots])
        rows.append({"arm": arm, "mean_fold_level_delta_auc": d.mean(), "delta_auc_repeat_averaged": auc(y, avg["V12_frozen"]) - auc(y, avg["ridge"]),
                     "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975), **bayesian_correlated_t(d)})
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(OUT / "contrasts_vs_ridge.csv", index=False, encoding="utf-8")
    log.info("AUC summary:\n%s", summary.round(3).to_string(index=False))
    log.info("Contrasts against ridge:\n%s", contrasts.round(3).to_string(index=False))
    usage = oof[oof.variant == "V12_frozen"].drop_duplicates(["arm", "repeat", "fold"]).groupby(["arm", "prior_weight", "gamma", "delta"]).size().rename("n_outer_folds").reset_index()
    usage.to_csv(OUT / "prior_weight_usage.csv", index=False, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    (OUT / "oof").mkdir(parents=True, exist_ok=True)
    log = configure_logging(OUT, "carotid_application")
    df = load_dataset()
    ids, y = df["record_id"], df["gsm_high_75"].to_numpy(int)
    table = load_cohort_prior()
    log.info("Frozen pipeline: V12, gammas %s, deltas %s, weights %s; prior table %s", GAMMAS, DELTAS, WEIGHTS, PRIOR_TABLE)
    t0 = time.time()
    for arm in ARMS_APP:
        target = OUT / "oof" / f"{arm}.csv"
        columns = ARMS[arm]
        missing = [c for c in columns if c not in table.index]
        if missing:
            raise SystemExit(f"prior table has no rows for: {missing}")
        X = df[columns].to_numpy(float)
        if not target.exists():
            res = Parallel(n_jobs=args.jobs)(delayed(one_repeat)(arm, r, X, y, ids, table, columns) for r in REPEATS)
            pd.DataFrame([row for chunk in res for row in chunk]).to_csv(target, index=False, encoding="utf-8")
        log.info("arm %s finished (%.0f s)", arm, time.time() - t0)
    X_c = df[ARMS["C"]].to_numpy(float)
    null = pd.DataFrame(Parallel(n_jobs=args.jobs)(delayed(null_permutation)(i, X_c, y, table, ARMS["C"]) for i in range(N_PERMUTATIONS)))
    null.to_csv(OUT / "null_permuted_outcomes.csv", index=False, encoding="utf-8")
    log.info("V12 on permuted outcomes (arm C): mean AUC %.3f, max %.3f", null.auc.mean(), null.auc.max())
    prior_audit(df, table, log)
    analyse(df, log)
    write_manifest(OUT, "carotid_application", repeats=[REPEATS.start, REPEATS.stop], permutations=N_PERMUTATIONS, gammas=GAMMAS, deltas=DELTAS, weights=WEIGHTS, prior_table=str(PRIOR_TABLE))


if __name__ == "__main__":
    main()
