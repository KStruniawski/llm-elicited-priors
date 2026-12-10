#!/usr/bin/env python3
"""Pilot 2, stage P1: which foundation-model version is the best teacher, and does any beat ridge?

Arms C (28 non-diet variables) and CD (39 with diet); models: ridge, elastic net, TabPFN 2 / 2.5 / 2.6 / 3 / 3.5, and the
average of ridge and each TabPFN version (ensemble teacher). 20 repeats of 5-fold nested cross-validation on new outer splits
(repeat indices 100-119, i.e. independent of the splits used in pilot 1) and new model seeds (seed shift 5000).

Gate G1 (pre-specified in ANCHOR_pilot_plan.md), evaluated on arm C:
  teacher = the TabPFN version with the best mean AUC, provided it is not below ridge by more than 0.02;
  otherwise the teacher is the average of ridge and the best TabPFN version.
  A gain over ridge is reported as a finding if it is >= 0.03 AUC with posterior probability >= 0.8 of lying above the ROPE.

Usage: python 09_pilot2_teacher_comparison.py [--jobs 3] [--analyse-only]
Outputs (results/09_pilot2_teacher_comparison/): oof/*.csv, summary.csv, contrasts_vs_ridge.csv, g1_decision.json
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import brier_score_loss

from common import RESULTS, TABPFN_VERSIONS, auc, configure_logging, load_dataset, run_repeated_cv, write_manifest
from stats_utils import ROPE, bayesian_correlated_t, boot_indices, calibration_slope

OUT = RESULTS / "09_pilot2_teacher_comparison"
ARMS_P1 = ("C", "CD")
MODELS = ["ridge", "elasticnet", *TABPFN_VERSIONS]
REPEATS = range(100, 120)
SEED_SHIFT = 5000
N_BOOT = 1000


def run_one(arm: str, model: str, df: pd.DataFrame) -> str:
    target = OUT / "oof" / f"{arm}__{model}.csv"
    if target.exists():
        return f"skip {arm}/{model}"
    t0 = time.time()
    for noisy in ("lightning", "lightning.pytorch", "pytorch_lightning"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    oof = run_repeated_cv(model, arm, df, REPEATS, seed_shift=SEED_SHIFT)
    oof.to_csv(target, index=False, encoding="utf-8")
    return f"done {arm}/{model} in {time.time() - t0:.0f} s"


def load_oof() -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in sorted((OUT / "oof").glob("*.csv"))]
    oof = pd.concat(frames, ignore_index=True)
    key = ["arm", "repeat", "fold", "record_id", "y"]
    ridge = oof[oof.model == "ridge"][key + ["score"]].rename(columns={"score": "ridge_score"})
    ensembles = []
    for version in TABPFN_VERSIONS:
        sub = oof[oof.model == version][key + ["score"]].merge(ridge, on=key)
        sub["score"] = (sub["score"] + sub["ridge_score"]) / 2
        sub["model"] = f"ens_ridge_{version}"
        ensembles.append(sub[key + ["model", "score"]])
    return pd.concat([oof[key + ["model", "score"]], *ensembles], ignore_index=True)


def per_repeat_metrics(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (arm, model, repeat), g in oof.groupby(["arm", "model", "repeat"]):
        y, s = g.y.to_numpy(), g.score.to_numpy()
        rows.append({"arm": arm, "model": model, "repeat": repeat, "auc": auc(y, s), "brier": brier_score_loss(y, np.clip(s, 0, 1)), "calibration_slope": calibration_slope(y, s)})
    return pd.DataFrame(rows)


def fold_auc(oof: pd.DataFrame, arm: str, model: str) -> pd.Series:
    g = oof[(oof.arm == arm) & (oof.model == model)]
    return pd.Series({k: auc(d.y.to_numpy(), d.score.to_numpy()) for k, d in g.groupby(["repeat", "fold"])})


def analyse(log) -> None:
    df = load_dataset()
    y_all = df.set_index("record_id")["gsm_high_75"]
    oof = load_oof()
    metrics = per_repeat_metrics(oof)
    summary = metrics.groupby(["arm", "model"]).agg(auc_mean=("auc", "mean"), auc_sd=("auc", "std"), brier_mean=("brier", "mean"), calibration_slope_mean=("calibration_slope", "mean"), calibration_slope_sd=("calibration_slope", "std"), n_repeats=("auc", "size")).reset_index()
    summary.to_csv(OUT / "summary.csv", index=False, encoding="utf-8")

    rng = np.random.default_rng(20261018)
    ids = df["record_id"]
    y = df["gsm_high_75"].to_numpy(int)
    boots = boot_indices(y, N_BOOT, rng)
    rows = []
    for arm in ARMS_P1:
        avg = {m: g.groupby("record_id")["score"].mean().reindex(ids).to_numpy() for m, g in oof[oof.arm == arm].groupby("model")}
        ridge_folds = fold_auc(oof, arm, "ridge")
        for model in avg:
            if model == "ridge":
                continue
            d = (fold_auc(oof, arm, model) - ridge_folds).to_numpy()
            diff_boot = np.array([auc(y[b], avg[model][b]) - auc(y[b], avg["ridge"][b]) for b in boots])
            rows.append(
                {
                    "arm": arm, "model": model, "mean_fold_level_delta_auc_vs_ridge": d.mean(),
                    "delta_auc_repeat_averaged": auc(y, avg[model]) - auc(y, avg["ridge"]),
                    "ci_low_patient_bootstrap": np.quantile(diff_boot, 0.025), "ci_high_patient_bootstrap": np.quantile(diff_boot, 0.975),
                    **bayesian_correlated_t(d),
                }
            )
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(OUT / "contrasts_vs_ridge.csv", index=False, encoding="utf-8")
    log.info("AUC summary:\n%s", summary.round(3).to_string(index=False))
    log.info("Contrasts against ridge:\n%s", contrasts.round(3).to_string(index=False))

    # ---- gate G1 on arm C
    s = summary[summary.arm == "C"].set_index("model")
    ridge_auc = float(s.loc["ridge", "auc_mean"])
    versions = list(TABPFN_VERSIONS)
    best = max(versions, key=lambda v: s.loc[v, "auc_mean"])
    best_auc = float(s.loc[best, "auc_mean"])
    if best_auc >= ridge_auc - 0.02:
        teacher, rule = best, "best TabPFN version is within 0.02 AUC of ridge or better"
    else:
        teacher, rule = f"ens_ridge_{best}", "best TabPFN version is more than 0.02 AUC below ridge: ensemble teacher"
    c = contrasts[contrasts.arm == "C"].set_index("model")
    finding = [m for m in versions + [f"ens_ridge_{v}" for v in versions] if c.loc[m, "delta_auc_repeat_averaged"] >= ROPE and c.loc[m, "p_above_rope"] >= 0.8]
    decision = {
        "arm": "C", "ridge_auc": ridge_auc, "best_tabpfn_version": best, "best_tabpfn_auc": best_auc,
        "teacher": teacher, "rule_applied": rule,
        "ensemble_ridge_plus_best_auc": float(s.loc[f"ens_ridge_{best}", "auc_mean"]),
        "versions_beating_ridge_by_rope_with_probability_0_8": finding,
        "teacher_calibration_slope": float(s.loc[teacher, "calibration_slope_mean"]), "teacher_brier": float(s.loc[teacher, "brier_mean"]),
    }
    (OUT / "g1_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    log.info("G1 decision: %s", json.dumps(decision, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()
    (OUT / "oof").mkdir(parents=True, exist_ok=True)
    log = configure_logging(OUT, "teacher_comparison")
    if not args.analyse_only:
        df = load_dataset()
        t0 = time.time()
        jobs = [(arm, model) for arm in ARMS_P1 for model in MODELS]
        for line in Parallel(n_jobs=args.jobs, return_as="generator")(delayed(run_one)(a, m, df) for a, m in jobs):
            log.info("%s (%.0f s elapsed)", line, time.time() - t0)
    analyse(log)
    write_manifest(OUT, "teacher_comparison", repeats=[REPEATS.start, REPEATS.stop], seed_shift=SEED_SHIFT, models=MODELS, arms=ARMS_P1, rope=ROPE)


if __name__ == "__main__":
    main()
