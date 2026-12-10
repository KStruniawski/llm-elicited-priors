#!/usr/bin/env python3
"""Pilot 2, P5 diagnostic (exploratory; does not replace gate G5, which was evaluated as pre-specified in script 15).

Question: why does anchored regression (tuned on log-loss) end 0.06-0.08 AUC below the P1 ridge (tuned on AUC), even though it often
selects prior weight 0, and why do shuffled priors do about as well as the LLM priors?
Variants on arm C, same splits (repeat indices 100-119), same priors as in script 15:
  ridge_ll          anchored regression with the prior switched off (w = 0), penalty tuned on log-loss
  ridge_auc         the same with the penalty tuned on inner out-of-fold AUC
  pooled_auc        pooled LLM prior, (w, penalty) tuned on AUC
  sign_auc          sign-only prior, tuned on AUC
  shuffled_auc_k    pooled prior values assigned to random variables, tuned on AUC (k = 1..5)
Metrics: pooled out-of-fold AUC per repeat (as elsewhere) and the mean of the five fold-level AUCs (not affected by shifts of the intercept between folds).
Outputs (results/16_pilot2_p5_diagnostic/): oof/C.csv, summary.csv
"""

from __future__ import annotations

import importlib
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from anchor_methods import anchored_fit_predict
from common import ARMS, RESULTS, SEED, auc, configure_logging, load_dataset, outer_splits, write_manifest

p5 = importlib.import_module("15_pilot2_anchored_regression")
OUT = RESULTS / "16_pilot2_p5_diagnostic"
REPEATS = range(100, 120)
N_SHUFFLES = 5


def one_repeat(repeat: int, X: np.ndarray, y: np.ndarray, ids: pd.Series, priors: dict, columns: list[str]) -> list[dict]:
    rows = []
    rng = np.random.default_rng(SEED + 515 + repeat)
    shuffles = [rng.permutation(len(columns)) for _ in range(N_SHUFFLES)]
    for fold, (tr, te) in enumerate(outer_splits(y, repeat), start=1):
        seed = SEED + 1000 * repeat + fold + 9000
        pooled = p5.standardised_prior(priors["pooled"], columns, X[tr])
        specs = {
            "ridge_ll": (pooled, (0.0,), "logloss"), "ridge_auc": (pooled, (0.0,), "auc"), "pooled_auc": (pooled, (0.0, 0.5, 1.0), "auc"),
            "sign_auc": (p5.standardised_prior(priors["pooled"], columns, X[tr], "sign_only"), (0.0, 0.5, 1.0), "auc"),
        }
        for k, perm in enumerate(shuffles, start=1):
            specs[f"shuffled_auc_{k}"] = (pooled[perm], (0.0, 0.5, 1.0), "auc")
        for name, (beta0, weights, criterion) in specs.items():
            r = anchored_fit_predict(X[tr], y[tr], X[te], beta0, weights=weights, seed=seed, criterion=criterion)
            for idx, s in zip(te, r["score"]):
                rows.append({"variant": name, "repeat": repeat, "fold": fold, "record_id": ids.iloc[idx], "y": int(y[idx]), "score": float(s), "prior_weight": r["prior_weight"], "alpha": r["alpha"]})
    return rows


def main() -> None:
    (OUT / "oof").mkdir(parents=True, exist_ok=True)
    log = configure_logging(OUT, "p5_diagnostic")
    df = load_dataset()
    ids, y = df["record_id"], df["gsm_high_75"].to_numpy(int)
    columns = ARMS["C"]
    X = df[columns].to_numpy(float)
    priors = p5.load_priors()
    t0 = time.time()
    res = Parallel(n_jobs=4)(delayed(one_repeat)(r, X, y, ids, priors, columns) for r in REPEATS)
    oof = pd.DataFrame([row for chunk in res for row in chunk])
    oof.to_csv(OUT / "oof" / "C.csv", index=False, encoding="utf-8")
    ridge = pd.read_csv(RESULTS / "09_pilot2_teacher_comparison" / "oof" / "C__ridge.csv").assign(variant="ridge_P1", prior_weight=np.nan, alpha=np.nan)[oof.columns]
    oof = pd.concat([oof, ridge], ignore_index=True)
    rows = []
    for (variant, repeat), g in oof.groupby(["variant", "repeat"]):
        pooled = auc(g.y.to_numpy(), g.score.to_numpy())
        per_fold = np.mean([auc(d.y.to_numpy(), d.score.to_numpy()) for _, d in g.groupby("fold")])
        rows.append({"variant": variant, "repeat": repeat, "auc_pooled": pooled, "auc_fold_mean": per_fold})
    r = pd.DataFrame(rows)
    summary = r.groupby("variant")[["auc_pooled", "auc_fold_mean"]].mean().reset_index()
    weights = oof[oof.variant != "ridge_P1"].drop_duplicates(["variant", "repeat", "fold"]).groupby("variant").prior_weight.apply(lambda s: float((s > 0).mean())).rename("share_folds_prior_used")
    summary = summary.merge(weights, on="variant", how="left")
    shuffled = summary[summary.variant.str.startswith("shuffled_auc")]
    summary = pd.concat([summary[~summary.variant.str.startswith("shuffled_auc")], pd.DataFrame([{"variant": "shuffled_auc (mean of 5)", **shuffled[["auc_pooled", "auc_fold_mean", "share_folds_prior_used"]].mean().to_dict()}])], ignore_index=True)
    summary.to_csv(OUT / "summary.csv", index=False, encoding="utf-8")
    log.info("Diagnostic summary (arm C):\n%s", summary.round(3).to_string(index=False))
    log.info("Finished in %.0f s", time.time() - t0)
    write_manifest(OUT, "p5_diagnostic", repeats=[REPEATS.start, REPEATS.stop], note="exploratory; does not replace gate G5")


if __name__ == "__main__":
    main()
