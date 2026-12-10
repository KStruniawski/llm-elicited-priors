#!/usr/bin/env python3
"""Pilot 2, stage P5: prior-anchored regression on the cohort with the LLM prior table from P8a.

Priors: results/14_prior_elicitation_llm/prior_table_pooled.csv (pooled over models) and prior_table_by_model.csv (one model at a time).
Priors are log odds ratios per +1 SD (continuous/ordinal variables) or yes-versus-no (binary variables); inside each training fold a binary
variable's log odds ratio is multiplied by its SD in the training fold to put it on the standardised scale (covariates only, never the outcome).
The prior weight w in {0, 0.5, 1} and the penalty are chosen by inner cross-validation; w = 0 is plain ridge.

Variants per arm: pooled (primary), each model alone, sign_only (only the direction of the pooled prior, fixed magnitude 0.3 per SD),
shuffled_pooled_01..20 (the pooled prior values assigned to random variables: negative control for prior content).
Evaluation uses the same outer splits (repeat indices 100-119) as P1, so ridge from P1 is the paired comparator.
Negative control for leakage: pooled prior on 30 outcome permutations (one repeat each).

Gate G5 (pre-specified in the study discussion of 19 Oct 2026), primary = pooled prior, arm C:
  (1) AUC gain over ridge >= 0.02 with a patient-bootstrap interval that excludes zero;
  (2) no prior source loses more than 0.01 AUC against ridge;
  (3) the shuffled-prior control gains less than the pooled prior in at least 90% of the 20 shuffles, and the mean AUC on permuted outcomes is <= 0.53.

Usage: python 15_pilot2_anchored_regression.py [--jobs 4]
Outputs (results/15_pilot2_anchored_regression/): oof/*.csv, summary.csv, contrasts_vs_ridge.csv, prior_weight_usage.csv, null_permuted_outcomes.csv, g5_decision.json
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import brier_score_loss

from anchor_methods import Prep, anchored_fit_predict
from common import ARMS, RESULTS, SEED, auc, configure_logging, load_dataset, outer_splits, write_manifest
from stats_utils import ROPE, bayesian_correlated_t, boot_indices, calibration_slope

OUT = RESULTS / "15_pilot2_anchored_regression"
PRIORS = RESULTS / "14_prior_elicitation_llm"
P1_OOF = RESULTS / "09_pilot2_teacher_comparison" / "oof"
ARMS_P5 = ("C", "CD")
REPEATS = range(100, 120)
N_SHUFFLES = 20
N_PERMUTATIONS = 30
SIGN_ONLY_MAGNITUDE = 0.3
N_BOOT = 1000


def load_priors() -> dict[str, pd.DataFrame]:
    pooled = pd.read_csv(PRIORS / "prior_table_pooled.csv").set_index("variable")
    by_model = pd.read_csv(PRIORS / "prior_table_by_model.csv")
    priors = {"pooled": pooled[["log_or_mean", "type"]]}
    for model, g in by_model.groupby("model"):
        priors[model.replace("/", "__")] = g.set_index("variable")[["log_or_mean"]].join(pooled[["type"]])
    return priors


def standardised_prior(table: pd.DataFrame, columns: list[str], X_train: np.ndarray, kind: str = "values") -> np.ndarray:
    """Prior mean per column on the standardised scale (log odds per training-fold SD)."""
    prep = Prep().fit(X_train)
    sd = prep.impute(X_train).std(axis=0)
    beta = np.zeros(len(columns))
    for j, c in enumerate(columns):
        log_or = float(table.loc[c, "log_or_mean"])
        if kind == "sign_only":  # direction only, fixed magnitude per SD on the standardised scale
            beta[j] = SIGN_ONLY_MAGNITUDE * np.sign(log_or)
            continue
        beta[j] = log_or * sd[j] if str(table.loc[c, "type"]).startswith("binary") else log_or
    return beta


def one_repeat(arm: str, repeat: int, X: np.ndarray, y: np.ndarray, ids: pd.Series, priors: dict, columns: list[str]) -> list[dict]:
    rows = []
    shuffle_rng = np.random.default_rng(SEED + 515 + repeat)
    shuffles = [shuffle_rng.permutation(len(columns)) for _ in range(N_SHUFFLES)]
    for fold, (tr, te) in enumerate(outer_splits(y, repeat), start=1):
        seed = SEED + 1000 * repeat + fold + 9000
        variants = {name: standardised_prior(t, columns, X[tr]) for name, t in priors.items()}
        variants["sign_only"] = standardised_prior(priors["pooled"], columns, X[tr], "sign_only")
        for k, perm in enumerate(shuffles, start=1):
            variants[f"shuffled_pooled_{k:02d}"] = variants["pooled"][perm]
        for name, beta0 in variants.items():
            r = anchored_fit_predict(X[tr], y[tr], X[te], beta0, seed=seed)
            for idx, s in zip(te, r["score"]):
                rows.append({"arm": arm, "variant": name, "repeat": repeat, "fold": fold, "record_id": ids.iloc[idx], "y": int(y[idx]), "score": float(s), "prior_weight": r["prior_weight"], "alpha": r["alpha"]})
    return rows


def null_permutation(arm: str, index: int, X: np.ndarray, y: np.ndarray, priors: dict, columns: list[str]) -> dict:
    yp = np.random.default_rng(SEED + 31000 + index).permutation(y)
    oof = np.zeros(len(y))
    weights = []
    for fold, (tr, te) in enumerate(outer_splits(yp, 0), start=1):
        r = anchored_fit_predict(X[tr], yp[tr], X[te], standardised_prior(priors["pooled"], columns, X[tr]), seed=SEED + index * 13 + fold)
        oof[te] = r["score"]
        weights.append(r["prior_weight"])
    return {"arm": arm, "permutation": index, "auc": auc(yp, oof), "mean_prior_weight": float(np.mean(weights))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    (OUT / "oof").mkdir(parents=True, exist_ok=True)
    log = configure_logging(OUT, "anchored_regression")
    df = load_dataset()
    ids, y = df["record_id"], df["gsm_high_75"].to_numpy(int)
    priors = load_priors()
    log.info("Prior sources: %s", list(priors))
    t0 = time.time()
    for arm in ARMS_P5:
        target = OUT / "oof" / f"{arm}.csv"
        columns = ARMS[arm]
        X = df[columns].to_numpy(float)
        if not target.exists():
            res = Parallel(n_jobs=args.jobs)(delayed(one_repeat)(arm, r, X, y, ids, priors, columns) for r in REPEATS)
            pd.DataFrame([row for chunk in res for row in chunk]).to_csv(target, index=False, encoding="utf-8")
        log.info("arm %s finished (%.0f s)", arm, time.time() - t0)
    X_c = df[ARMS["C"]].to_numpy(float)
    null = pd.DataFrame(Parallel(n_jobs=args.jobs)(delayed(null_permutation)("C", i, X_c, y, priors, ARMS["C"]) for i in range(N_PERMUTATIONS)))
    null.to_csv(OUT / "null_permuted_outcomes.csv", index=False, encoding="utf-8")
    log.info("Pooled prior on permuted outcomes (arm C): mean AUC %.3f, max %.3f", null.auc.mean(), null.auc.max())
    analyse(df, log)
    write_manifest(OUT, "anchored_regression", repeats=[REPEATS.start, REPEATS.stop], shuffles=N_SHUFFLES, permutations=N_PERMUTATIONS, prior_sources=list(priors))


def repeat_metrics(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (arm, variant, repeat), g in oof.groupby(["arm", "variant", "repeat"]):
        yy, s = g.y.to_numpy(), g.score.to_numpy()
        rows.append({"arm": arm, "variant": variant, "repeat": repeat, "auc": auc(yy, s), "brier": brier_score_loss(yy, np.clip(s, 0, 1)), "calibration_slope": calibration_slope(yy, s)})
    return pd.DataFrame(rows)


def fold_auc(oof: pd.DataFrame, arm: str, variant: str) -> pd.Series:
    g = oof[(oof.arm == arm) & (oof.variant == variant)]
    return pd.Series({k: auc(d.y.to_numpy(), d.score.to_numpy()) for k, d in g.groupby(["repeat", "fold"])})


def analyse(df: pd.DataFrame, log) -> None:
    ids, y = df["record_id"], df["gsm_high_75"].to_numpy(int)
    anchored = pd.concat([pd.read_csv(OUT / "oof" / f"{a}.csv") for a in ARMS_P5], ignore_index=True)
    ridge = pd.concat([pd.read_csv(P1_OOF / f"{a}__ridge.csv").assign(variant="ridge", prior_weight=np.nan, alpha=np.nan) for a in ARMS_P5], ignore_index=True)[anchored.columns]
    oof = pd.concat([anchored, ridge], ignore_index=True)
    metrics = repeat_metrics(oof)
    summary = metrics.groupby(["arm", "variant"]).agg(auc_mean=("auc", "mean"), auc_sd=("auc", "std"), brier_mean=("brier", "mean"), calibration_slope_mean=("calibration_slope", "mean")).reset_index()
    summary.to_csv(OUT / "summary.csv", index=False, encoding="utf-8")
    usage = anchored.drop_duplicates(["arm", "variant", "repeat", "fold"]).groupby(["arm", "variant", "prior_weight"]).size().rename("n_outer_folds").reset_index()
    usage.to_csv(OUT / "prior_weight_usage.csv", index=False, encoding="utf-8")

    boots = boot_indices(y, N_BOOT, np.random.default_rng(SEED))
    rows = []
    for arm in ARMS_P5:
        avg = {v: g.groupby("record_id")["score"].mean().reindex(ids).to_numpy() for v, g in oof[oof.arm == arm].groupby("variant")}
        ridge_folds = fold_auc(oof, arm, "ridge")
        for variant in avg:
            if variant == "ridge" or variant.startswith("shuffled"):
                continue
            d = (fold_auc(oof, arm, variant) - ridge_folds).to_numpy()
            boot = np.array([auc(y[b], avg[variant][b]) - auc(y[b], avg["ridge"][b]) for b in boots])
            rows.append({"arm": arm, "variant": variant, "mean_fold_level_delta_auc": d.mean(), "delta_auc_repeat_averaged": auc(y, avg[variant]) - auc(y, avg["ridge"]),
                         "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975), **bayesian_correlated_t(d)})
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(OUT / "contrasts_vs_ridge.csv", index=False, encoding="utf-8")
    log.info("AUC summary:\n%s", summary[~summary.variant.str.startswith("shuffled")].round(3).to_string(index=False))
    log.info("Contrasts against ridge:\n%s", contrasts.round(3).to_string(index=False))

    # ---- gate G5 (arm C)
    c = contrasts[contrasts.arm == "C"].set_index("variant")
    pooled_gain = float(c.loc["pooled", "mean_fold_level_delta_auc"])
    s = summary[summary.arm == "C"].set_index("variant")
    shuffled_auc = s[s.index.str.startswith("shuffled")]["auc_mean"]
    null = pd.read_csv(OUT / "null_permuted_outcomes.csv")
    sources = [v for v in c.index if v not in ("sign_only",)]
    gate = {
        "pooled_gain_over_ridge_fold_level": pooled_gain, "pooled_gain_repeat_averaged": float(c.loc["pooled", "delta_auc_repeat_averaged"]),
        "pooled_ci": [float(c.loc["pooled", "ci_low"]), float(c.loc["pooled", "ci_high"])],
        "G5_1_gain_ge_0.02_and_ci_excludes_zero": bool(c.loc["pooled", "delta_auc_repeat_averaged"] >= 0.02 and c.loc["pooled", "ci_low"] > 0),
        "worst_source_gain": {v: float(c.loc[v, "mean_fold_level_delta_auc"]) for v in sources},
        "G5_2_no_source_loses_more_than_0.01": bool(all(c.loc[v, "mean_fold_level_delta_auc"] >= -0.01 for v in sources)),
        "shuffled_prior_mean_auc": float(shuffled_auc.mean()), "pooled_auc": float(s.loc["pooled", "auc_mean"]), "ridge_auc": float(s.loc["ridge", "auc_mean"]),
        "share_of_shuffles_below_pooled": float((shuffled_auc < s.loc["pooled", "auc_mean"]).mean()),
        "permuted_outcome_mean_auc": float(null.auc.mean()),
    }
    gate["G5_3_shuffle_control_and_null"] = bool(gate["share_of_shuffles_below_pooled"] >= 0.9 and gate["permuted_outcome_mean_auc"] <= 0.53)
    gate["G5_pass"] = bool(gate["G5_1_gain_ge_0.02_and_ci_excludes_zero"] and gate["G5_2_no_source_loses_more_than_0.01"] and gate["G5_3_shuffle_control_and_null"])
    (OUT / "g5_decision.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    log.info("G5 decision: %s", json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
