#!/usr/bin/env python3
"""Pilot figures for Article 3 (written to figures/). Each figure is built only from the CSV files in results/.

Figure P1  AUC by model and feature arm (repeat-averaged out-of-fold scores, patient-bootstrap interval)
Figure P2  Permuted-outcome null versus real-outcome AUC
Figure P3  Learning curves
Figure P4  Plasmode simulation: achieved AUC versus the AUC of the true signal
Figure P5  Stability of grouped permutation importance, real versus permuted outcomes
Figure P6  Screening leakage: pre-selection outside versus inside cross-validation
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGURES, RESULTS, configure_logging

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 300})
MODEL_ORDER = ["prevalence", "ridge", "elasticnet", "extratrees", "svm_rbf", "catboost", "realmlp", "tabpfn_v2", "stack"]
MODEL_LABEL = {"prevalence": "Prevalence", "ridge": "Ridge", "elasticnet": "Elastic net", "extratrees": "Extra trees", "svm_rbf": "SVM (RBF)",
               "catboost": "CatBoost", "realmlp": "RealMLP", "tabpfn_v2": "TabPFN-2", "stack": "Stack"}
ARM_COLOR = {"A": "#7f7f7f", "B": "#1b6ca8", "C": "#d1495b", "D": "#edae49", "CD": "#00798c", "S": "#6a4c93"}
ARM_LABEL = {"A": "A  TIMP-2, WBC, sex (outcome-informed)", "B": "B  19 category-defined", "C": "C  28 non-diet", "D": "D  11 diet/lifestyle",
             "CD": "CD  39 non-diet + diet", "S": "S  Set C, screening k=5 inside folds"}


def save(fig, name: str, log) -> None:
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    log.info("saved %s", name)


def fig_p1(log) -> None:
    s = pd.read_csv(RESULTS / "03_pilot_contrasts_and_resolution" / "model_arm_summary.csv")
    arms = [a for a in ARM_COLOR if a in set(s.arm)]
    models = [m for m in MODEL_ORDER if m in set(s.model) and m != "prevalence"]  # prevalence-only model is a constant; its pooled AUC is an artefact and is reported in the table
    fig, ax = plt.subplots(figsize=(8, 5.4))
    width = 0.8 / len(arms)
    for k, arm in enumerate(arms):
        g = s[s.arm == arm].set_index("model").reindex(models)
        x = np.arange(len(models)) + (k - (len(arms) - 1) / 2) * width
        ax.errorbar(x, g.auc_of_repeat_averaged_scores, yerr=[g.auc_of_repeat_averaged_scores - g.ci_low_patient_bootstrap, g.ci_high_patient_bootstrap - g.auc_of_repeat_averaged_scores],
                    fmt="o", ms=4, lw=1, color=ARM_COLOR[arm], label=ARM_LABEL[arm], capsize=0)
    ax.axhline(0.5, color="black", lw=0.6, ls=":")
    ax.set_xticks(range(len(models)), [MODEL_LABEL[m] for m in models], rotation=30, ha="right")
    ax.set_ylabel("Out-of-fold AUC (95% patient-bootstrap interval)")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    save(fig, "FigureP1_auc_by_model_and_arm", log)


def fig_p2(log) -> None:
    null = pd.read_csv(RESULTS / "04_pilot_permutation_null_and_screening_leakage" / "null_auc_by_model_arm.csv")
    real = pd.read_csv(RESULTS / "03_pilot_contrasts_and_resolution" / "model_arm_summary.csv")
    combos = null[["model", "arm"]].drop_duplicates().itertuples(index=False)
    combos = [(m, a) for m, a in combos]
    fig, ax = plt.subplots(figsize=(10, 4))
    for k, (m, a) in enumerate(combos):
        v = null[(null.model == m) & (null.arm == a)].auc
        ax.scatter(np.full(len(v), k) + np.random.default_rng(k).uniform(-0.18, 0.18, len(v)), v, s=6, color="#bbbbbb")
        ax.plot([k - 0.25, k + 0.25], [v.mean()] * 2, color="black", lw=1)
        r = real[(real.model == m) & (real.arm == a)]
        if len(r):
            ax.scatter([k], r.auc_mean_over_repeats, marker="D", color=ARM_COLOR[a], s=28, zorder=3)
    ax.axhline(0.5, color="black", lw=0.6, ls=":")
    ax.set_xticks(range(len(combos)), [f"{MODEL_LABEL[m].replace(' ', chr(10))}\n{a}" for m, a in combos], fontsize=7)
    ax.set_ylabel("AUC (grey: permuted outcomes; diamond: real outcome)")
    save(fig, "FigureP2_permutation_null", log)


def fig_p3(log) -> None:
    s = pd.read_csv(RESULTS / "05_pilot_learning_curves" / "learning_curve_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, arm in zip(axes, ("B", "C")):
        for m in ("ridge", "extratrees", "catboost", "tabpfn_v2"):
            g = s[(s.arm == arm) & (s.model == m)].sort_values("n")
            ax.errorbar(g.n, g.mean_auc, yerr=g.sd_auc, marker="o", ms=3, lw=1, capsize=2, label=MODEL_LABEL[m])
        ax.axhline(0.5, color="black", lw=0.6, ls=":")
        ax.set_title(f"Arm {arm}")
        ax.set_xlabel("Patients used")
    axes[0].set_ylabel("Cross-validated AUC (mean ± SD of draws)")
    axes[0].legend(frameon=False, fontsize=7)
    save(fig, "FigureP3_learning_curves", log)


def fig_p4(log) -> None:
    s = pd.read_csv(RESULTS / "06_pilot_plasmode_simulation" / "plasmode_summary.csv")
    scen = list(s.scenario.unique())
    fig, axes = plt.subplots(1, len(scen), figsize=(9, 3.2), sharey=True)
    for ax, sc in zip(np.atleast_1d(axes), scen):
        for j, tgt in enumerate(sorted(s.target_auc.unique())):
            g = s[(s.scenario == sc) & (s.target_auc == tgt)]
            for k, m in enumerate(("ridge", "extratrees", "catboost", "tabpfn_v2")):
                r = g[g.model == m]
                ax.errorbar([j + (k - 1.5) * 0.12], r.mean_auc, yerr=r.sd_auc, fmt="o", ms=4, color=f"C{k}", label=MODEL_LABEL[m] if j == 0 else None)
            ax.hlines(g.population_auc_of_true_signal.iloc[0], j - 0.3, j + 0.3, color="black", lw=1)
        ax.set_xticks(range(len(s.target_auc.unique())), [f"target {t:.2f}" for t in sorted(s.target_auc.unique())])
        ax.set_title(sc.replace("_", " "), fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("AUC (black line: true signal)")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=7)
    save(fig, "FigureP4_plasmode_recovery", log)


def fig_p5(log) -> None:
    st = pd.read_csv(RESULTS / "07_pilot_explanation_stability" / "stability_summary.csv")
    nl = pd.read_csv(RESULTS / "07_pilot_explanation_stability" / "null_stability.csv")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for k, m in enumerate(("ridge", "extratrees")):
        v = nl[nl.model == m].mean_pairwise_spearman_3_repeats
        ax.scatter(np.full(len(v), k) + np.random.default_rng(k).uniform(-0.15, 0.15, len(v)), v, s=8, color="#bbbbbb", label="permuted outcome" if k == 0 else None)
        for arm in ("C", "CD"):
            r = st[(st.model == m) & (st.arm == arm)]
            if len(r):
                ax.scatter([k + (0.3 if arm == "CD" else -0.3)], r.mean_pairwise_spearman_triples, marker="D", color=ARM_COLOR[arm], label=f"real, arm {arm}")
    ax.set_xticks([0, 1], ["Ridge", "Extra trees"])
    ax.set_ylabel("Mean pairwise Spearman of group-importance profiles")
    ax.axhline(0, color="black", lw=0.6, ls=":")
    h, l = ax.get_legend_handles_labels()
    ax.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    save(fig, "FigureP5_explanation_stability", log)


def fig_p6(log) -> None:
    p = pd.read_csv(RESULTS / "04_pilot_permutation_null_and_screening_leakage" / "screening_leakage_permuted.csv")
    r = pd.read_csv(RESULTS / "04_pilot_permutation_null_and_screening_leakage" / "screening_leakage_real.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.4), sharey=True)
    for ax, d, title in ((axes[0], p, "Permuted outcomes (true AUC = 0.5)"), (axes[1], r, "Real outcomes")):
        g = d.groupby("k")[["auc_leaky_screening", "auc_inside_screening"]].mean()
        x = np.arange(len(g))
        ax.bar(x - 0.18, g.auc_leaky_screening, 0.34, color="#d1495b", label="screening before CV (leaky)")
        ax.bar(x + 0.18, g.auc_inside_screening, 0.34, color="#1b6ca8", label="screening inside folds")
        ax.axhline(0.5, color="black", lw=0.6, ls=":")
        ax.set_xticks(x, [f"k = {k}" for k in g.index])
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0.4, None)
    axes[0].set_ylabel("Mean cross-validated AUC")
    axes[0].legend(frameon=False, fontsize=7)
    save(fig, "FigureP6_screening_leakage", log)


def main() -> None:
    log = configure_logging(FIGURES, "pilot_figures")
    for fn in (fig_p1, fig_p2, fig_p3, fig_p4, fig_p5, fig_p6):
        try:
            fn(log)
        except FileNotFoundError as e:
            log.warning("skipped %s: %s", fn.__name__, e.filename)


if __name__ == "__main__":
    main()
