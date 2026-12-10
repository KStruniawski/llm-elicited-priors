#!/usr/bin/env python3
"""Pilot: plasmode simulation with known truth.

The real covariate matrix (Set C, 80 patients) is kept; outcomes are simulated from a known logistic model whose
signal strength is calibrated to a target population AUC. Models are then run through the same 5-fold
cross-validation. This shows, for n = 80:
 - how close each model gets to the AUC that is achievable with the true signal;
 - whether flexible models (extra trees, CatBoost, TabPFN) can recover non-linear structure that ridge cannot;
 - how often a flexible model beats ridge by chance when the truth is linear (and vice versa).

Scenarios: linear_3 (TIMP-2, WBC, sex), linear_diffuse (10 random variables, random signs), nonlinear (an interaction
and a quadratic term). Target AUCs: 0.65 and 0.75. Outcomes are simulated only for the observed 80 covariate rows (no resampling
of rows), so no duplicated patients can leak between training and test folds.

Outputs (results/06_pilot_plasmode_simulation/): plasmode_runs.csv, plasmode_summary.csv, scenario_calibration.csv
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import ARMS, DOMAINS, RESULTS, SEED, auc, configure_logging, load_dataset, make_model, predict_score, write_manifest

OUT = RESULTS / "06_pilot_plasmode_simulation"
PREVALENCE = 47 / 80


def standardized_matrix(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    X = df[columns].to_numpy(dtype=float)
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - X.mean(axis=0)) / sd


def base_signal(kind: str, Z: np.ndarray, columns: list[str]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(columns)}
    if kind == "linear_3":
        s = Z[:, idx["serum_timp2"]] - Z[:, idx["wbc"]] - Z[:, idx["sex_male"]]
    elif kind == "linear_diffuse":
        rng = np.random.default_rng(SEED + 99)
        chosen = rng.choice(len(columns), 10, replace=False)
        s = Z[:, chosen] @ rng.normal(size=10)
    elif kind == "nonlinear":
        s = Z[:, idx["serum_timp2"]] * Z[:, idx["wbc"]] + 0.7 * (Z[:, idx["age"]] ** 2 - 1)
    else:
        raise KeyError(kind)
    return (s - s.mean()) / s.std()


def calibrate(signal: np.ndarray, target_auc: float, rng: np.random.Generator) -> tuple[float, float, float]:
    """Find scale c and intercept a so that the mean population AUC of the signal equals target_auc at the study prevalence."""
    def intercept(c: float) -> float:
        lo, hi = -10.0, 10.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if expit(mid + c * signal).mean() < PREVALENCE else (lo, mid)
        return (lo + hi) / 2

    def pop_auc(c: float) -> float:
        a, p = intercept(c), None
        p = expit(a + c * signal)
        vals = []
        for _ in range(300):
            yy = (rng.random(len(p)) < p).astype(int)
            if 0 < yy.sum() < len(yy):
                vals.append(roc_auc_score(yy, signal))
        return float(np.mean(vals))

    lo, hi = 0.0, 6.0
    for _ in range(18):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if pop_auc(mid) < target_auc else (lo, mid)
    c = (lo + hi) / 2
    return c, intercept(c), pop_auc(c)


def one_simulation(model: str, columns: list[str], X: np.ndarray, p: np.ndarray, sim: int) -> dict:
    rng = np.random.default_rng(SEED + 31 * sim)
    y = (rng.random(len(p)) < p).astype(int)
    oof = np.zeros(len(y))
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + sim).split(X, y), start=1):
        est = make_model(model, SEED + sim * 7 + fold).fit(X[tr], y[tr])
        oof[te] = predict_score(est, X[te])
    return {"sim": sim, "model": model, "auc": auc(y, oof), "events": int(y.sum())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sims", type=int, default=24)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    log = configure_logging(OUT, "plasmode")
    df = load_dataset()
    columns = ARMS["C"]
    X_raw = df[columns].to_numpy(dtype=float)
    Z = standardized_matrix(df, columns)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    calib, rows = [], []
    for kind in ("linear_3", "linear_diffuse", "nonlinear"):
        signal = base_signal(kind, Z, columns)
        for target in (0.65, 0.75):
            c, a, pop = calibrate(signal, target, rng)
            p = expit(a + c * signal)
            calib.append({"scenario": kind, "target_auc": target, "scale": c, "intercept": a, "population_auc_of_true_signal": pop})
            log.info("%s target %.2f: scale %.3f, population AUC %.3f", kind, target, c, pop)
            jobs = [(m, s) for m in ("ridge", "extratrees", "catboost", "tabpfn_v2") for s in range(args.sims)]
            res = Parallel(n_jobs=args.jobs)(delayed(one_simulation)(m, columns, X_raw, p, s) for m, s in jobs)
            # oracle reference: ridge on the three variables that carry the signal (linear_3 only)
            for r in res:
                rows.append({"scenario": kind, "target_auc": target, **r})
            log.info("  finished %s %.2f (%.0f s elapsed)", kind, target, time.time() - t0)
    pd.DataFrame(calib).to_csv(OUT / "scenario_calibration.csv", index=False, encoding="utf-8")
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "plasmode_runs.csv", index=False, encoding="utf-8")
    wide = runs.pivot_table(index=["scenario", "target_auc", "sim"], columns="model", values="auc").reset_index()
    summary = runs.groupby(["scenario", "target_auc", "model"])["auc"].agg(mean_auc="mean", sd_auc="std").reset_index()
    calib_df = pd.DataFrame(calib)[["scenario", "target_auc", "population_auc_of_true_signal"]]
    summary = summary.merge(calib_df, on=["scenario", "target_auc"])
    summary["shortfall_vs_true_signal"] = summary["population_auc_of_true_signal"] - summary["mean_auc"]
    for other in ("extratrees", "catboost", "tabpfn_v2"):
        share = wide.assign(win=wide[other] > wide["ridge"]).groupby(["scenario", "target_auc"])["win"].mean().rename(f"share_{other}_beats_ridge").reset_index()
        summary = summary.merge(share.assign(model=other), on=["scenario", "target_auc", "model"], how="left")
    summary.to_csv(OUT / "plasmode_summary.csv", index=False, encoding="utf-8")
    log.info("Plasmode summary:\n%s", summary.round(3).to_string(index=False))
    log.info("Finished in %.0f s.", time.time() - t0)
    write_manifest(OUT, "plasmode", simulations=args.sims, scenarios=["linear_3", "linear_diffuse", "nonlinear"], target_aucs=[0.65, 0.75], prevalence=PREVALENCE)


if __name__ == "__main__":
    main()
