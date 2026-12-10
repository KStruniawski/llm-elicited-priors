#!/usr/bin/env python3
"""Confirmation analysis: applies the criteria of Confirmation_protocol.md, section 5, to runs of script 25 on the confirmation outcomes.

Primary criteria for the frozen pipeline (all four must hold), at n = 80:
  1. mean of the outcome-level gains over ridge >= +0.015 AUC
  2. the 95% bootstrap interval of that mean (draws resampled within outcomes, paired across methods) excludes zero
  3. in at least two of the three outcomes the interval over draws of the gain excludes zero
  4. no outcome more than 0.01 AUC below ridge
Secondary (reported only): mean gain at n = 40 >= +0.02; gain over the shuffled control >= +0.01 in at least two outcomes; share of the oracle gain; random-effects pooling.

Usage: python 27_confirmation_analysis.py --runs DIR --final V12_conf_prec [--min-outcomes 2]   (DIR = a folder written by script 25, containing runs/*.csv)
For a test on the development data: --runs ../results/25_public_dev_variants/groq_baseline --test-mode (the 'three outcomes' rules then apply to all seven outcomes).
Output: <DIR>/confirmation_result.json and confirmation_table.csv
"""

from __future__ import annotations

import argparse
import importlib
import json

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from common import SEED

a22 = importlib.import_module("22_public_analysis")
N_BOOT = 2000


def load(folder, n, final):
    d = pd.concat([pd.read_csv(p) for p in sorted((folder / "runs").glob(f"*__n{n}.csv"))], ignore_index=True)
    sh = d[d.method.str.startswith(f"{final}__shuffled_")].groupby(["dataset", "draw"]).auc.mean().rename("shuffled").reset_index()
    w = d.pivot_table(index=["dataset", "draw"], columns="method", values="auc").reset_index().merge(sh, on=["dataset", "draw"])
    return w


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=lambda s: __import__("pathlib").Path(s), required=True)
    parser.add_argument("--final", required=True)
    parser.add_argument("--min-outcomes", type=int, default=2, help="outcomes whose own gain interval must exclude zero (2 of 3 in the protocol)")
    parser.add_argument("--test-mode", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    result, rows = {}, []
    for n in (80, 40):
        w = load(args.runs, n, args.final)
        outs = sorted(w.dataset.unique())
        gains, per = {}, {}
        for ds in outs:
            g = w[w.dataset == ds]
            diff = (g[args.final] - g["M0_ridge"]).to_numpy()
            se = diff.std(ddof=1) / np.sqrt(len(diff))
            half = student_t.ppf(0.975, len(diff) - 1) * se
            sh = (g[args.final] - g["shuffled"]).to_numpy()
            orc = (g["M9_oracle"] - g["M0_ridge"]).to_numpy()
            per[ds] = {"gain": diff.mean(), "ci_low": diff.mean() - half, "ci_high": diff.mean() + half, "gain_over_shuffled": sh.mean(), "oracle_gain": orc.mean()}
            gains[ds] = diff
            rows.append({"n": n, "dataset": ds, **per[ds]})
        mean_gain = float(np.mean([v["gain"] for v in per.values()]))
        boot = np.array([np.mean([gains[ds][rng.integers(0, len(gains[ds]), len(gains[ds]))].mean() for ds in outs]) for _ in range(N_BOOT)])
        study = [a22.STUDY.get(ds, ds) for ds in outs]
        re = a22.random_effects(np.array([per[ds]["gain"] for ds in outs]), np.array([((per[ds]["ci_high"] - per[ds]["ci_low"]) / (2 * 1.96)) ** 2 for ds in outs]))
        result[f"n{n}"] = {"outcomes": outs, "mean_gain": mean_gain, "bootstrap_ci": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                           "n_outcomes_with_ci_excluding_zero": int(sum(v["ci_low"] > 0 for v in per.values())), "worst_outcome_gain": float(min(v["gain"] for v in per.values())),
                           "n_outcomes_beating_shuffled_by_0.01": int(sum(v["gain_over_shuffled"] >= 0.01 for v in per.values())), "share_of_oracle_gain": float(mean_gain / np.mean([v["oracle_gain"] for v in per.values()])),
                           "random_effects": re, "per_outcome": per}
    p = result["n80"]
    crit = {"1_mean_gain_ge_0.015": bool(p["mean_gain"] >= 0.015), "2_bootstrap_ci_excludes_zero": bool(p["bootstrap_ci"][0] > 0),
            f"3_at_least_{args.min_outcomes}_outcomes_ci_excludes_zero": bool(p["n_outcomes_with_ci_excluding_zero"] >= args.min_outcomes), "4_no_outcome_below_minus_0.01": bool(p["worst_outcome_gain"] >= -0.01)}
    result["primary_criteria"] = crit
    result["primary_met"] = bool(all(crit.values()))
    result["secondary"] = {"mean_gain_n40_ge_0.02": bool(result["n40"]["mean_gain"] >= 0.02), "shuffled_control_ge_0.01_in_at_least_2_outcomes": bool(p["n_outcomes_beating_shuffled_by_0.01"] >= 2)}
    (args.runs / "confirmation_result.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    pd.DataFrame(rows).to_csv(args.runs / "confirmation_table.csv", index=False, encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("n80", "n40")}, indent=1))
    for n in (80, 40):
        print(f"n={n}: mean gain {result[f'n{n}']['mean_gain']:+.4f}, bootstrap interval {np.round(result[f'n{n}']['bootstrap_ci'], 4)}, worst outcome {result[f'n{n}']['worst_outcome_gain']:+.4f}, share of oracle gain {result[f'n{n}']['share_of_oracle_gain']:.2f}")


if __name__ == "__main__":
    main()
