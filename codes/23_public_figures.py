#!/usr/bin/env python3
"""Public benchmark, step 7: figures P9-P11 (written to figures/).

Figure P9   Forest plot at n = 80: M6 - M0 (anchored LLM prior minus ridge) and M6 - M8 (minus shuffled-prior control) per outcome, with the pooled estimate
Figure P10  Mean test AUC of the main methods per outcome (n = 80)
Figure P11  Gain of M6 over ridge against the accuracy of the prior (rank correlation with the oracle) and against the headroom left by a perfect prior
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGURES, RESULTS, configure_logging

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 300})
BENCH = RESULTS / "21_public_benchmark"
SHORT = {"ist_death_6mo": "Stroke death 6 mo", "ist_death_14d": "Stroke death 14 d", "support2_hospital_death": "SUPPORT2 hospital death", "brfss_diabetes": "Survey diabetes",
         "readmission_30d": "30-day readmission", "nhanes_ckd": "NHANES kidney disease", "nhanes_hypertension": "NHANES hypertension"}
METHODS = [("M0_ridge", "Ridge"), ("M2_elasticnet", "Elastic net"), ("M3_tabpfn_2_5", "TabPFN-2.5"), ("M5_screen_k5_ridge", "Screening k=5"), ("M10_llm_lasso", "LLM-Lasso type"),
           ("M6_anchored_llm", "Anchored, LLM prior"), ("M8_shuffled_mean", "Anchored, shuffled prior"), ("M9_anchored_oracle", "Anchored, oracle prior")]


def save(fig, name: str, log) -> None:
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    log.info("saved %s", name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["real", "mock"], default="real")
    args = parser.parse_args()
    folder = BENCH if args.source == "real" else BENCH / "_mock_test"
    suffix = "" if args.source == "real" else "_MOCK"
    log = configure_logging(FIGURES, "public_figures")
    diffs = pd.read_csv(folder / "paired_differences.csv")
    means = pd.read_csv(folder / "method_means.csv")
    meta = pd.read_csv(folder / "meta_analysis.csv")
    d80 = diffs[diffs.n == 80]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, comp, title in zip(axes, ("M6_vs_M0_ridge", "M6_vs_M8_shuffled"), ("Anchored LLM prior minus ridge", "Anchored LLM prior minus shuffled prior")):
        d = d80[d80.comparison == comp].set_index("dataset")
        order = [k for k in SHORT if k in d.index]
        y = np.arange(len(order))[::-1] + 1
        ax.errorbar(d.loc[order].mean_diff, y, xerr=[d.loc[order].mean_diff - d.loc[order].ci_low, d.loc[order].ci_high - d.loc[order].mean_diff], fmt="o", color="#1b6ca8", ms=4, lw=1)
        m = meta[(meta.n == 80) & (meta.comparison == comp)]
        if len(m) and not np.isnan(m.ci_low.iloc[0]):
            ax.errorbar([m.pooled.iloc[0]], [0], xerr=[[m.pooled.iloc[0] - m.ci_low.iloc[0]], [m.ci_high.iloc[0] - m.pooled.iloc[0]]], fmt="D", color="black", ms=5, lw=1.5)
        ax.axvline(0, color="black", lw=0.6)
        ax.axvline(0.02 if comp == "M6_vs_M0_ridge" else 0.01, color="#d1495b", lw=0.8, ls="--")
        ax.set_yticks(list(y) + [0], [SHORT[k] for k in order] + ["Pooled (random effects)"])
        ax.set_xlabel("Difference in test AUC (95% interval over draws)")
        ax.set_title(title, fontsize=9)
    save(fig, f"FigureP9_public_forest{suffix}", log)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    m80 = means[means.n == 80]
    datasets = [k for k in SHORT if k in set(m80.dataset)]
    for j, (method, label) in enumerate(METHODS):
        g = m80[m80.method == method].set_index("dataset").reindex(datasets)
        ax.scatter(np.arange(len(datasets)) + (j - len(METHODS) / 2) * 0.09, g.auc_mean, s=16, label=label)
    ax.set_xticks(range(len(datasets)), [SHORT[k] for k in datasets], rotation=25, ha="right")
    ax.set_ylabel("Mean test AUC over draws (n = 80)")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    save(fig, f"FigureP10_public_method_auc{suffix}", log)

    path = folder / "gain_vs_prior_accuracy.csv"
    if path.exists():
        g = pd.read_csv(path)
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
        for ax, x, label in zip(axes, ("spearman_prior_vs_oracle", "headroom_oracle_minus_ridge"), ("Rank correlation of the prior with the oracle", "Headroom: oracle prior minus ridge (AUC)")):
            ax.scatter(g[x], g.gain_m6_minus_ridge, s=22, color="#1b6ca8")
            for _, r in g.iterrows():
                ax.annotate(SHORT.get(r.dataset, r.dataset).split(" ")[0], (r[x], r.gain_m6_minus_ridge), fontsize=6, xytext=(3, 3), textcoords="offset points")
            ax.axhline(0, color="black", lw=0.6)
            ax.set_xlabel(label)
            ax.set_ylabel("Anchored LLM prior minus ridge (AUC)")
        save(fig, f"FigureP11_public_gain_vs_prior_accuracy{suffix}", log)


if __name__ == "__main__":
    main()
