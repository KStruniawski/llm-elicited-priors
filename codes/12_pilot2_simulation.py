#!/usr/bin/env python3
"""Pilot 2, stage P4: simulation with known truth for the ANCHOR components.

Training data: the 80 real covariate rows of Set C (28 non-diet variables, real missingness) with outcomes simulated
from a known logistic model. Test data: a population of 20,000 covariate vectors from a Gaussian copula fitted to the real
rows (same marginals and rank correlations); the true performance of a fitted model is the expected AUC against the known
outcome probabilities (no sampling noise). The real outcome (GSM) is never used.

Scenarios: linear_3 (3 predictors), linear_diffuse (10 predictors), sparse_4 (4 of 28), nonlinear (interaction + quadratic).
Signal strength is calibrated so that the true signal has a population AUC of 0.65 or 0.75 at the study prevalence (59%).

Methods: ridge; screen5 (univariable screening k = 5 + ridge, screening refitted in the training set only);
tabpfn_v2_5; teacher_ens (average of ridge and TabPFN-2.5); forward_real (catalytic student with tau fixed at 0);
student_ridge (teacher = ridge), student_ens (teacher = ridge + TabPFN-2.5); anchored_correct / anchored_partial / anchored_wrong
(ridge shrunk toward prior means of three qualities, prior weight chosen by inner cross-validation, 0 = plain ridge).

Gate G4 (pre-specified): (1) anchored_correct beats ridge by >= 0.03 AUC in at least half of the cells;
(2) anchored_wrong loses at most 0.02 AUC against ridge in every cell; (3) student recall of the true variables >= 0.7 in sparse_4.

Usage: python 12_pilot2_simulation.py [--sims 60] [--jobs 4] [--quick]
Outputs (results/12_pilot2_simulation/): scenario_calibration.csv, simulation_runs.csv, simulation_summary.csv, selection_stability.csv, g4_decision.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit
from scipy.stats import norm

from anchor_methods import Prep, anchored_fit_predict, make_teacher, student_fit_predict
from common import ARMS, RESULTS, SEED, configure_logging, load_dataset, make_model, predict_score, write_manifest
from stats_utils import expected_auc

OUT = RESULTS / "12_pilot2_simulation"
COLUMNS = ARMS["C"]
PREVALENCE = 47 / 80
N_POP = 20000
SCENARIOS = ["linear_3", "linear_diffuse", "sparse_4", "nonlinear"]
TARGETS = [0.65, 0.75]
METHODS = ["ridge", "screen5", "tabpfn_v2_5", "teacher_ens", "forward_real", "student_ridge", "student_ens", "anchored_correct", "anchored_partial", "anchored_wrong"]


# ---------------------------------------------------------------- population and scenarios
def copula_population(X: np.ndarray, n: int, seed: int) -> np.ndarray:
    rho = pd.DataFrame(X).corr(method="spearman", min_periods=10).to_numpy()
    rho = np.nan_to_num(rho, nan=0.0)
    np.fill_diagonal(rho, 1.0)
    latent = 2 * np.sin(np.pi * rho / 6)
    w, v = np.linalg.eigh((latent + latent.T) / 2)
    latent = (v * np.clip(w, 1e-6, None)) @ v.T
    d = np.sqrt(np.diag(latent))
    latent = latent / np.outer(d, d)
    z = np.random.default_rng(seed).standard_normal((n, X.shape[1])) @ np.linalg.cholesky(latent).T
    u = norm.cdf(z)
    pop = np.empty_like(u)
    for j in range(X.shape[1]):
        values = X[~np.isnan(X[:, j]), j]
        method = "linear" if len(np.unique(values)) > 5 else "inverted_cdf"
        pop[:, j] = np.quantile(values, u[:, j], method=method)
    return pop


def signal_definition(kind: str, Z: np.ndarray):
    idx = {c: i for i, c in enumerate(COLUMNS)}
    rng = np.random.default_rng(SEED + 99)
    if kind == "linear_3":
        w = np.zeros(Z.shape[1]); w[idx["serum_timp2"]], w[idx["wbc"]], w[idx["sex_male"]] = 1, -1, -1
        return Z @ w, set(np.flatnonzero(w))
    if kind == "linear_diffuse":
        chosen = rng.choice(len(COLUMNS), 10, replace=False)
        w = np.zeros(Z.shape[1]); w[chosen] = rng.normal(size=10)
        return Z @ w, set(chosen)
    if kind == "sparse_4":
        chosen = rng.choice(len(COLUMNS), 4, replace=False)
        w = np.zeros(Z.shape[1]); w[chosen] = np.array([1.0, -0.8, 0.6, -0.4]) * rng.choice([-1, 1], 4)
        return Z @ w, set(chosen)
    if kind == "nonlinear":
        return Z[:, idx["serum_timp2"]] * Z[:, idx["wbc"]] + 0.7 * (Z[:, idx["age"]] ** 2 - 1), {idx["serum_timp2"], idx["wbc"], idx["age"]}
    raise KeyError(kind)


def calibrate(signal: np.ndarray, target: float) -> tuple[float, float]:
    """Scale c and intercept a such that expit(a + c*signal) has the study prevalence and the signal has expected AUC = target."""
    def intercept(c):
        lo, hi = -12.0, 12.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if expit(mid + c * signal).mean() < PREVALENCE else (lo, mid)
        return (lo + hi) / 2

    lo, hi = 0.0, 8.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if expected_auc(expit(intercept(mid) + mid * signal), signal) < target else (lo, mid)
    c = (lo + hi) / 2
    return c, intercept(c)


def population_beta(Z: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Best linear (logistic) approximation of the true probabilities on the standardised variables."""
    from sklearn.linear_model import LogisticRegression
    X2 = np.vstack([Z, Z]); y2 = np.r_[np.ones(len(Z)), np.zeros(len(Z))]; w2 = np.r_[p, 1 - p]
    return LogisticRegression(C=1e3, max_iter=2000).fit(X2, y2, sample_weight=w2).coef_[0]


def make_priors(beta_pop: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    sd = max(float(np.std(beta_pop)), 0.05)
    noise = 0.3 * sd * rng.standard_normal(len(beta_pop))
    signal_vars = np.flatnonzero(np.abs(beta_pop) > 0.2 * np.abs(beta_pop).max())
    partly = beta_pop.copy()
    if len(signal_vars):
        flip = rng.choice(signal_vars, max(1, len(signal_vars) // 2), replace=False)
        partly[flip] *= -1
    wrong = beta_pop.copy()
    wrong[signal_vars] *= -1
    return {"anchored_correct": beta_pop + noise, "anchored_partial": partly + noise, "anchored_wrong": wrong + noise}


# ---------------------------------------------------------------- one simulated data set
def one_sim(scenario: str, target: float, sim: int, X_real: np.ndarray, X_pop: np.ndarray, p_pop: np.ndarray, beta_pop: np.ndarray, p_train: np.ndarray, true_support: set, methods: list[str]) -> list[dict]:
    for noisy in ("lightning", "lightning.pytorch", "pytorch_lightning"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    rng = np.random.default_rng(SEED + 7919 * sim + int(target * 100))
    y = (rng.random(len(p_train)) < p_train).astype(int)
    seed = SEED + 31 * sim
    priors = make_priors(beta_pop, rng)
    rows = []

    def record(method, score, selected=None, extra=None):
        names = selected if selected is not None else []
        idx = {COLUMNS.index(n) for n in names}
        rows.append({"scenario": scenario, "target_auc": target, "sim": sim, "method": method, "true_auc": expected_auc(p_pop, score), "n_selected": len(idx) if selected is not None else np.nan,
                     "precision": (len(idx & true_support) / len(idx)) if idx else (np.nan if selected is not None else np.nan), "recall": (len(idx & true_support) / len(true_support)) if selected is not None else np.nan,
                     "selected": ";".join(sorted(names)) if selected is not None else "", **(extra or {})})

    if "ridge" in methods:
        record("ridge", predict_score(make_model("ridge", seed).fit(X_real, y), X_pop))
    if "screen5" in methods:
        m = make_model("ridge", seed, 5).fit(X_real, y)
        selected = [COLUMNS[i] for i in m.best_estimator_.named_steps["screen"].idx_]
        record("screen5", predict_score(m, X_pop), selected)
    teacher_scores = None
    if "tabpfn_v2_5" in methods or "teacher_ens" in methods:
        tab = make_model("tabpfn_v2_5", seed).fit(X_real, y)
        ridge = make_model("ridge", seed).fit(X_real, y)
        s_tab, s_ridge = predict_score(tab, X_pop), predict_score(ridge, X_pop)
        record("tabpfn_v2_5", s_tab)
        record("teacher_ens", (s_tab + s_ridge) / 2)
    if "forward_real" in methods:
        r = student_fit_predict(X_real, y, X_pop, COLUMNS, "ridge", taus=(0.0,), seed=seed)
        record("forward_real", r["score"], r["selected"], {"tau": 0.0})
    if "student_ridge" in methods:
        r = student_fit_predict(X_real, y, X_pop, COLUMNS, "ridge", seed=seed)
        record("student_ridge", r["score"], r["selected"], {"tau": r["tau"]})
    if "student_ens" in methods:
        r = student_fit_predict(X_real, y, X_pop, COLUMNS, "ens_ridge_tabpfn_v2_5", seed=seed)
        record("student_ens", r["score"], r["selected"], {"tau": r["tau"]})
    for name, beta0 in priors.items():
        if name in methods:
            r = anchored_fit_predict(X_real, y, X_pop, beta0, seed=seed)
            record(name, r["score"], None, {"prior_weight": r["prior_weight"]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sims", type=int, default=60)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--quick", action="store_true", help="2 simulations, one scenario, one target (timing and sanity check)")
    args = parser.parse_args()
    log = configure_logging(OUT, "simulation")
    df = load_dataset()
    X_real = df[COLUMNS].to_numpy(dtype=float)
    X_pop = copula_population(X_real, N_POP, SEED)
    prep = Prep().fit(X_real)
    Z_pop, Z_real = prep.transform(X_pop), prep.transform(X_real)
    scenarios = ["sparse_4"] if args.quick else SCENARIOS
    targets = [0.75] if args.quick else TARGETS
    sims = 2 if args.quick else args.sims
    t0 = time.time()
    calib, rows = [], []
    for scenario, target in itertools.product(scenarios, targets):
        raw_pop, support = signal_definition(scenario, Z_pop)
        mu, sd = raw_pop.mean(), raw_pop.std()
        signal_pop = (raw_pop - mu) / sd
        signal_train = (signal_definition(scenario, Z_real)[0] - mu) / sd
        c, a = calibrate(signal_pop, target)
        p_pop, p_train = expit(a + c * signal_pop), expit(a + c * signal_train)
        beta_pop = population_beta(Z_pop, p_pop)
        calib.append({"scenario": scenario, "target_auc": target, "scale": c, "intercept": a, "population_auc_of_true_signal": expected_auc(p_pop, signal_pop),
                      "population_prevalence": float(p_pop.mean()), "true_variables": ";".join(COLUMNS[i] for i in sorted(support))})
        log.info("%s target %.2f: scale %.3f, population AUC %.3f, prevalence %.3f", scenario, target, c, calib[-1]["population_auc_of_true_signal"], p_pop.mean())
        res = Parallel(n_jobs=args.jobs)(delayed(one_sim)(scenario, target, s, X_real, X_pop, p_pop, beta_pop, p_train, support, METHODS) for s in range(sims))
        rows += [r for chunk in res for r in chunk]
        log.info("  cell finished (%.0f s elapsed)", time.time() - t0)
        pd.DataFrame(rows).to_csv(OUT / "simulation_runs.csv", index=False, encoding="utf-8")
    pd.DataFrame(calib).to_csv(OUT / "scenario_calibration.csv", index=False, encoding="utf-8")
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "simulation_runs.csv", index=False, encoding="utf-8")
    summarise(runs, pd.DataFrame(calib), log)
    write_manifest(OUT, "simulation", simulations=sims, scenarios=scenarios, targets=targets, population=N_POP, methods=METHODS)


def jaccard_mean(sets: list[set]) -> float:
    pairs = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2) if a | b]
    return float(np.mean(pairs)) if pairs else np.nan


def summarise(runs: pd.DataFrame, calib: pd.DataFrame, log) -> None:
    summary = runs.groupby(["scenario", "target_auc", "method"]).agg(mean_true_auc=("true_auc", "mean"), sd_true_auc=("true_auc", "std"), mean_n_selected=("n_selected", "mean"), mean_precision=("precision", "mean"), mean_recall=("recall", "mean")).reset_index()
    ridge = summary[summary.method == "ridge"].set_index(["scenario", "target_auc"])["mean_true_auc"]
    summary["delta_vs_ridge"] = summary.apply(lambda r: r.mean_true_auc - ridge[(r.scenario, r.target_auc)], axis=1)
    summary = summary.merge(calib[["scenario", "target_auc", "population_auc_of_true_signal"]], on=["scenario", "target_auc"])
    summary.to_csv(OUT / "simulation_summary.csv", index=False, encoding="utf-8")
    stab = []
    for (scenario, target, method), g in runs[runs.selected != ""].groupby(["scenario", "target_auc", "method"]):
        sets = [set(s.split(";")) for s in g.selected]
        stab.append({"scenario": scenario, "target_auc": target, "method": method, "mean_pairwise_jaccard": jaccard_mean(sets)})
    pd.DataFrame(stab).to_csv(OUT / "selection_stability.csv", index=False, encoding="utf-8")
    log.info("Summary (true AUC on the population):\n%s", summary.round(3).to_string(index=False))
    log.info("Selection stability:\n%s", pd.DataFrame(stab).round(3).to_string(index=False))

    d = summary.pivot_table(index=["scenario", "target_auc"], columns="method", values="delta_vs_ridge")
    gate = {}
    if {"anchored_correct", "anchored_wrong"} <= set(d.columns):
        gate["G4_1_anchored_correct_gain_ge_0.03_in_at_least_half_of_cells"] = bool((d["anchored_correct"] >= 0.03).mean() >= 0.5)
        gate["G4_1_cells_with_gain"] = int((d["anchored_correct"] >= 0.03).sum()); gate["cells"] = int(len(d))
        gate["G4_2_anchored_wrong_loss_le_0.02_in_every_cell"] = bool((d["anchored_wrong"] >= -0.02).all())
        gate["G4_2_worst_loss"] = float(d["anchored_wrong"].min())
    sparse = summary[(summary.scenario == "sparse_4") & summary.method.isin(["student_ridge", "student_ens"])]
    if len(sparse):
        gate["G4_3_student_recall_sparse_4"] = {f"{r.method}@{r.target_auc}": float(r.mean_recall) for r in sparse.itertuples()}
        gate["G4_3_recall_ge_0.7"] = bool((sparse.mean_recall >= 0.7).all())
    (OUT / "g4_decision.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    log.info("G4 decision: %s", json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
