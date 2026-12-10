#!/usr/bin/env python3
"""Post hoc (1 December 2026, plan amendment 6): analyses requested in the second round of review.

(1) Pooling with one outcome per source cohort. The two IST outcomes and the two NHANES 2015-2018 outcomes share patients. For every
    combination that keeps one outcome from each of these cohorts (2 x 2 = 4 combinations, k = 8 outcomes), the random-effects pooling of
    script 35 (DerSimonian-Laird, Hartung-Knapp) is repeated on the saved outcome-level estimates and bootstrap standard errors.
(2) Outcome-level support: for each training size, the number of outcomes whose mean difference is positive and whose two-level bootstrap
    95% interval lies above zero, includes zero or lies below zero.
(3) Calibration in the primary (enriched) arm: number of outcomes in which the proposed model had a higher median Brier score or log-loss
    than ridge, at each training size.
Only saved aggregate results of script 35 are read; no model is refitted. Usage (from codes/): ../.venv_ml/bin/python 40_revision_round2.py
"""
from __future__ import annotations

import importlib
import itertools
import json

import numpy as np
import pandas as pd

from common import RESULTS

m35 = importlib.import_module("35_revision_analysis")
A = RESULTS / "35_revision_analysis"
OUT = RESULTS / "40_revision_round2"
IST = ("ist_death_14d", "ist_death_6mo")
NH = ("nhanes_ckd", "nhanes_hypertension")
CONTRASTS = ("proposed - ridge", "simple - ridge", "map - ridge")


def one_per_cohort(contr: pd.DataFrame, arm: str) -> pd.DataFrame:
    rows = []
    for (contrast, n), g in contr[contr.contrast.isin(CONTRASTS)].groupby(["contrast", "n"]):
        full = m35.hk_random_effects(g.mean_delta.to_numpy(), np.maximum(g.boot_se.to_numpy(), 1e-6))
        rows.append({"arm": arm, "contrast": contrast, "n": n, "kept": "all ten outcomes", "k": len(g),
                     "re_mean": full[0], "re_low": full[1], "re_high": full[2]})
        for ist, nh in itertools.product(IST, NH):
            sub = g[~g.dataset.isin([d for d in IST + NH if d not in (ist, nh)])]
            mu, lo, hi, _ = m35.hk_random_effects(sub.mean_delta.to_numpy(), np.maximum(sub.boot_se.to_numpy(), 1e-6))
            rows.append({"arm": arm, "contrast": contrast, "n": n, "kept": f"{ist} + {nh}", "k": len(sub),
                         "re_mean": mu, "re_low": lo, "re_high": hi})
    return pd.DataFrame(rows)


def outcome_support(contr: pd.DataFrame, arm: str) -> pd.DataFrame:
    rows = []
    for (contrast, n), g in contr[contr.contrast.isin(CONTRASTS)].groupby(["contrast", "n"]):
        rows.append({"arm": arm, "contrast": contrast, "n": n, "k": len(g), "mean_positive": int((g.mean_delta > 0).sum()),
                     "interval_above_zero": int((g.boot_low > 0).sum()),
                     "interval_includes_zero": int(((g.boot_low <= 0) & (g.boot_high >= 0)).sum()),
                     "interval_below_zero": int((g.boot_high < 0).sum()),
                     "outcomes_interval_includes_zero": "; ".join(sorted(g[(g.boot_low <= 0) & (g.boot_high >= 0)].dataset))})
    return pd.DataFrame(rows)


def calibration_counts(cal: pd.DataFrame, arm: str) -> pd.DataFrame:
    rows = []
    for n, g in cal.groupby("n"):
        w = g.pivot_table(index="dataset", columns="method", values=["brier", "logloss", "cal_slope"])
        for m in ("simple", "proposed", "map"):
            if m not in w["brier"]:
                continue
            rows.append({"arm": arm, "n": n, "method": m, "k": len(w),
                         "brier_higher_than_ridge": int((w["brier"][m] > w["brier"]["ridge"]).sum()),
                         "logloss_higher_than_ridge": int((w["logloss"][m] > w["logloss"]["ridge"]).sum()),
                         "median_brier_diff": float((w["brier"][m] - w["brier"]["ridge"]).median()),
                         "median_logloss_diff": float((w["logloss"][m] - w["logloss"]["ridge"]).median()),
                         "median_slope": float(w["cal_slope"][m].median()), "median_slope_ridge": float(w["cal_slope"]["ridge"].median()),
                         "outcomes_slope_below_1": int((w["cal_slope"][m] < 1).sum())})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sens, sup, cal = [], [], []
    for arm in ("enriched", "natural"):
        contr = pd.read_csv(A / f"original_{arm}" / "contrasts.csv")
        sens.append(one_per_cohort(contr, arm))
        sup.append(outcome_support(contr, arm))
        cal.append(calibration_counts(pd.read_csv(A / f"original_{arm}" / "calibration.csv"), arm))
    sens, sup, cal = pd.concat(sens), pd.concat(sup), pd.concat(cal)
    # reproduction check: the all-outcome rows must equal the saved pooled estimates of script 35
    check = []
    for arm in ("enriched", "natural"):
        pool = pd.read_csv(A / f"original_{arm}" / "pooled.csv").query("outcome_set == 'all'")
        for _, r in sens.query("arm == @arm and kept == 'all ten outcomes'").iterrows():
            ref = pool.query("contrast == @r.contrast and n == @r.n").re_mean.iloc[0]
            check.append(abs(ref - r.re_mean))
    sens.to_csv(OUT / "pooled_one_outcome_per_cohort.csv", index=False)
    sup.to_csv(OUT / "outcome_level_support.csv", index=False)
    cal.to_csv(OUT / "calibration_vs_ridge.csv", index=False)
    (OUT / "reproduction_check.json").write_text(json.dumps({"max_abs_diff_pooled_vs_script35": float(max(check))}, indent=2))
    print("max abs diff vs script 35 pooled:", max(check))


if __name__ == "__main__":
    main()
