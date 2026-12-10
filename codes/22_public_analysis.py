#!/usr/bin/env python3
"""Public benchmark, step 6: paired differences, random-effects meta-analysis and gate G6 (see Public_benchmark_plan.md, section 3.7).

Pre-specified endpoint: difference in test AUC between M6 (anchored ridge, pooled LLM prior) and M0 (ridge) at n = 80, paired over the 30 draws of each
outcome; dataset-level mean differences are pooled by random-effects meta-analysis (DerSimonian-Laird tau^2, Hartung-Knapp interval). The two stroke
outcomes share patients and enter the meta-analysis as one study (their differences are averaged).

Gate G6 (all must hold for "go"):
  G6.1 pooled M6 - M0 >= +0.02 AUC and the 95% interval excludes zero
  G6.2 M6 beats the shuffled-prior control (mean of M8_1..5) by >= 0.01 AUC in at least 80% of the outcomes (6 of 7)
  G6.3 no outcome in which M6 is more than 0.01 below M0
  G6.4 G6.1 and G6.2 also hold in the least-known outcomes (memorisation classification "no evidence" for every model AND header not recognised by any model, plus the NHANES-derived outcomes)
G6.5 (descriptive): the prior's rank correlation with the oracle coefficients per dataset.

Usage: python 22_public_analysis.py [--source real|mock]
Outputs (results/21_public_benchmark/ or its _mock_test): method_means.csv, paired_differences.csv, meta_analysis.csv, gate_g6.json, gain_vs_prior_accuracy.csv
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from common import RESULTS, configure_logging

BENCH = RESULTS / "21_public_benchmark"
PROBE = RESULTS / "20_public_memorisation_probe" / "classification.csv"
STUDY = {"ist_death_6mo": "ist", "ist_death_14d": "ist"}
PROBE_SOURCE = {"ist_death_6mo": "ist", "ist_death_14d": "ist", "support2_hospital_death": "support2", "brfss_diabetes": "brfss", "readmission_30d": "readmission"}
NEGATIVE_CONTROL = {"nhanes_ckd", "nhanes_hypertension"}
G62_SHARE = 0.8


def load_runs(folder, size: int) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted((folder / "runs").glob(f"*__n{size}.csv"))]
    d = pd.concat(frames, ignore_index=True)
    shuffled = d[d.method.str.startswith("M8_")].groupby(["dataset", "n", "draw"]).auc.mean().reset_index().assign(method="M8_shuffled_mean")
    return pd.concat([d, shuffled], ignore_index=True)


def wide(d: pd.DataFrame) -> pd.DataFrame:
    return d.pivot_table(index=["dataset", "n", "draw"], columns="method", values="auc").reset_index()


COMPARISONS = {
    "M6_vs_M0_ridge": ("M6_anchored_llm", "M0_ridge"), "M6_vs_M0b_prior_off": ("M6_anchored_llm", "M0b_anchored_prior_off_auc"), "M6_vs_M8_shuffled": ("M6_anchored_llm", "M8_shuffled_mean"),
    "M6_vs_M7_sign_only": ("M6_anchored_llm", "M7_anchored_sign_only"), "M9_oracle_vs_M0": ("M9_anchored_oracle", "M0_ridge"), "M6_vs_M3_tabpfn": ("M6_anchored_llm", "M3_tabpfn_2_5"),
    "M6_vs_M4_ridge_tabpfn": ("M6_anchored_llm", "M4_ridge_tabpfn_mean"), "M6_vs_M5_screening": ("M6_anchored_llm", "M5_screen_k5_ridge"), "M6_vs_M10_llm_lasso": ("M6_anchored_llm", "M10_llm_lasso"),
    "M1_logloss_vs_M0b_auc": ("M1_prior_off_logloss", "M0b_anchored_prior_off_auc"), "M3_tabpfn_vs_M0": ("M3_tabpfn_2_5", "M0_ridge"), "M8_shuffled_vs_M0b": ("M8_shuffled_mean", "M0b_anchored_prior_off_auc"),
}


def paired(w: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, n), g in w.groupby(["dataset", "n"]):
        for name, (a, b) in COMPARISONS.items():
            if a not in g or b not in g:
                continue
            diff = (g[a] - g[b]).to_numpy()
            se = diff.std(ddof=1) / math.sqrt(len(diff))
            half = student_t.ppf(0.975, len(diff) - 1) * se
            rows.append({"dataset": ds, "n": n, "comparison": name, "n_draws": len(diff), "mean_diff": diff.mean(), "se": se, "ci_low": diff.mean() - half, "ci_high": diff.mean() + half,
                         "share_draws_positive": float((diff > 0).mean())})
    return pd.DataFrame(rows)


def random_effects(y: np.ndarray, v: np.ndarray) -> dict:
    k = len(y)
    if k == 1:
        return {"k": 1, "pooled": float(y[0]), "ci_low": np.nan, "ci_high": np.nan, "tau2": np.nan, "i2": np.nan}
    w = 1 / v
    fixed = np.sum(w * y) / np.sum(w)
    q = np.sum(w * (y - fixed) ** 2)
    tau2 = max(0.0, (q - (k - 1)) / (np.sum(w) - np.sum(w**2) / np.sum(w)))
    ws = 1 / (v + tau2)
    pooled = np.sum(ws * y) / np.sum(ws)
    hk = np.sum(ws * (y - pooled) ** 2) / ((k - 1) * np.sum(ws))  # Hartung-Knapp variance
    se = math.sqrt(max(hk, 1e-12))
    half = student_t.ppf(0.975, k - 1) * se
    return {"k": k, "pooled": float(pooled), "ci_low": float(pooled - half), "ci_high": float(pooled + half), "tau2": float(tau2), "i2": float(max(0.0, (q - (k - 1)) / q)) if q > 0 else 0.0}


def meta(diffs: pd.DataFrame, comparison: str, datasets: list[str] | None = None) -> dict:
    d = diffs[(diffs.comparison == comparison) & (diffs.n == 80)].copy()
    if datasets is not None:
        d = d[d.dataset.isin(datasets)]
    d["study"] = d.dataset.map(lambda x: STUDY.get(x, x))
    s = d.groupby("study").agg(y=("mean_diff", "mean"), v=("se", lambda x: float(np.mean(x**2)))).reset_index()
    return random_effects(s.y.to_numpy(), s.v.to_numpy())


def recognised_sources() -> set[str]:
    """Sources whose header was recognised (not answered 'unknown') by at least one model in the identification test."""
    path = PROBE.parent / "identification_answers.csv"
    if not path.exists():
        return set()
    d = pd.read_csv(path)
    unknown = d.answer.fillna("").str.strip().str.lower().str.match(r"^\W*(unknown|garbage)")
    return set(d[~unknown].source)


def least_memorised(datasets: list[str]) -> list[str] | None:
    """Outcomes counted as 'least known' for G6.4: no memorisation evidence for any model AND not recognised from the header by any model
    (refinement agreed on 20 Oct 2026 after the probe, before any benchmark result); the NHANES-derived outcomes are negative controls and always count."""
    if not PROBE.exists():
        return None
    c = pd.read_csv(PROBE)
    recognised = recognised_sources()
    out = []
    for ds in datasets:
        if ds in NEGATIVE_CONTROL:
            out.append(ds)
        elif ds in PROBE_SOURCE:
            source = PROBE_SOURCE[ds]
            sub = c[c.source == source]
            if len(sub) and (sub.classification == "no evidence").all() and source not in recognised:
                out.append(ds)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["real", "mock"], default="real")
    args = parser.parse_args()
    folder = BENCH if args.source == "real" else BENCH / "_mock_test"
    log = configure_logging(folder, "analysis")
    sizes = sorted({int(p.stem.split("__n")[1]) for p in (folder / "runs").glob("*.csv")})
    runs = {n: load_runs(folder, n) for n in sizes}
    means = pd.concat([r.groupby(["dataset", "n", "method"]).auc.agg(auc_mean="mean", auc_sd="std", n_draws="count").reset_index() for r in runs.values()], ignore_index=True)
    means.to_csv(folder / "method_means.csv", index=False, encoding="utf-8")
    diffs = pd.concat([paired(wide(r)) for r in runs.values()], ignore_index=True)
    diffs.to_csv(folder / "paired_differences.csv", index=False, encoding="utf-8")
    datasets = sorted(diffs.dataset.unique())
    meta_rows = []
    for n in sizes:
        for comparison in COMPARISONS:
            d = diffs[(diffs.comparison == comparison) & (diffs.n == n)]
            if d.empty:
                continue
            d = d.assign(study=d.dataset.map(lambda x: STUDY.get(x, x)))
            s = d.groupby("study").agg(y=("mean_diff", "mean"), v=("se", lambda x: float(np.mean(x**2)))).reset_index()
            meta_rows.append({"n": n, "comparison": comparison, **random_effects(s.y.to_numpy(), s.v.to_numpy())})
    pd.DataFrame(meta_rows).to_csv(folder / "meta_analysis.csv", index=False, encoding="utf-8")
    log.info("Meta-analysis:\n%s", pd.DataFrame(meta_rows).round(4).to_string(index=False))

    d80 = diffs[diffs.n == 80]
    m6 = d80[d80.comparison == "M6_vs_M0_ridge"].set_index("dataset")
    m6s = d80[d80.comparison == "M6_vs_M8_shuffled"].set_index("dataset")
    ra = meta(diffs, "M6_vs_M0_ridge")
    g61 = bool(ra["pooled"] >= 0.02 and ra["ci_low"] > 0)
    share_beating = float((m6s.mean_diff >= 0.01).mean())
    g62 = bool(share_beating >= G62_SHARE)
    g63 = bool((m6.mean_diff >= -0.01).all())
    lm = least_memorised(datasets)
    g64 = None
    if lm is not None and len(lm) >= 2:
        r1, r2 = meta(diffs, "M6_vs_M0_ridge", lm), meta(diffs, "M6_vs_M8_shuffled", lm)
        g64 = bool(r1["pooled"] >= 0.02 and r1["ci_low"] > 0 and r2["pooled"] >= 0.01)
    gate = {"outcomes": datasets, "G6_1_pooled_gain_m6_over_ridge": ra, "G6_1_pass": g61,
            "G6_2_share_outcomes_m6_beats_shuffled_by_0.01": share_beating, "G6_2_pass": g62,
            "G6_3_worst_outcome_diff": float(m6.mean_diff.min()), "G6_3_worst_outcome": str(m6.mean_diff.idxmin()), "G6_3_pass": g63,
            "G6_4_least_memorised_outcomes": lm, "G6_4_pass": g64,
            "per_outcome_m6_minus_ridge": {k: round(float(v), 4) for k, v in m6.mean_diff.items()}, "per_outcome_m6_minus_shuffled": {k: round(float(v), 4) for k, v in m6s.mean_diff.items()}}
    gate["G6_go"] = bool(g61 and g62 and g63 and bool(g64))
    (folder / "gate_g6.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    log.info("Gate G6: %s", json.dumps(gate, indent=2))

    acc_path = folder / "prior_accuracy.csv"
    if acc_path.exists():
        acc = pd.read_csv(acc_path).merge(m6.mean_diff.rename("gain_m6_minus_ridge"), left_on="dataset", right_index=True).merge(
            d80[d80.comparison == "M9_oracle_vs_M0"].set_index("dataset").mean_diff.rename("headroom_oracle_minus_ridge"), left_on="dataset", right_index=True)
        acc.to_csv(folder / "gain_vs_prior_accuracy.csv", index=False, encoding="utf-8")
        log.info("Gain versus prior accuracy:\n%s", acc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
