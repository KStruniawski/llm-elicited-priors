#!/usr/bin/env python3
"""Pilot-2 figures (written to figures/): P1 teacher comparison and P4 simulation.

Figure P7  AUC of ridge, TabPFN versions and ridge + TabPFN averages (arm C and CD)
Figure P8  Simulation: true AUC of each method minus true AUC of ridge, by scenario and signal strength
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGURES, RESULTS, configure_logging

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 300})
LABEL = {"ridge": "Ridge", "elasticnet": "Elastic net", "tabpfn_v2": "TabPFN-2", "tabpfn_v2_5": "TabPFN-2.5", "tabpfn_v2_6": "TabPFN-2.6", "tabpfn_v3": "TabPFN-3", "tabpfn_v3_5": "TabPFN-3.5"}


def fig_p7(log) -> None:
    s = pd.read_csv(RESULTS / "09_pilot2_teacher_comparison" / "summary.csv")
    order = ["ridge", "elasticnet"] + [m for m in LABEL if m.startswith("tabpfn")] + [f"ens_ridge_{m}" for m in LABEL if m.startswith("tabpfn")]
    names = {**LABEL, **{f"ens_ridge_{m}": f"Ridge + {LABEL[m]}" for m in LABEL if m.startswith("tabpfn")}}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, (arm, color) in enumerate((("C", "#d1495b"), ("CD", "#00798c"))):
        g = s[s.arm == arm].set_index("model").reindex(order)
        x = np.arange(len(order)) + (k - 0.5) * 0.3
        ax.errorbar(x, g.auc_mean, yerr=g.auc_sd, fmt="o", ms=4, lw=1, color=color, label=f"arm {arm} ({'28 non-diet' if arm == 'C' else '39 with diet'})")
    ax.axhline(0.5, color="black", lw=0.6, ls=":")
    ax.set_xticks(range(len(order)), [names[m] for m in order], rotation=40, ha="right")
    ax.set_ylabel("AUC, mean ± SD over 20 repeats")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(FIGURES / "FigureP7_teacher_comparison.png", bbox_inches="tight"); fig.savefig(FIGURES / "FigureP7_teacher_comparison.pdf", bbox_inches="tight"); plt.close(fig)
    log.info("saved P7")


def fig_p8(log) -> None:
    s = pd.read_csv(RESULTS / "12_pilot2_simulation" / "simulation_summary.csv")
    methods = ["screen5", "forward_real", "student_ridge", "student_ens", "tabpfn_v2_5", "teacher_ens", "anchored_wrong", "anchored_partial", "anchored_correct"]
    names = {"screen5": "Screening k=5", "forward_real": "Forward selection", "student_ridge": "Student (ridge teacher)", "student_ens": "Student (ridge+TabPFN)", "tabpfn_v2_5": "TabPFN-2.5", "teacher_ens": "Ridge+TabPFN", "anchored_wrong": "Anchored, wrong priors", "anchored_partial": "Anchored, partly wrong", "anchored_correct": "Anchored, correct priors"}
    scenarios = ["linear_3", "linear_diffuse", "sparse_4", "nonlinear"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 4), sharex=True)
    for ax, sc in zip(axes, scenarios):
        for j, (tgt, marker) in enumerate(((0.65, "o"), (0.75, "s"))):
            g = s[(s.scenario == sc) & (s.target_auc == tgt)].set_index("method").reindex(methods)
            ax.scatter(g.delta_vs_ridge, np.arange(len(methods)) + (j - 0.5) * 0.25, marker=marker, s=18, label=f"true AUC {tgt:.2f}")
        ax.axvline(0, color="black", lw=0.6)
        ax.set_title(sc.replace("_", " "), fontsize=9)
        ax.set_yticks(range(len(methods)), [names[m] for m in methods] if sc == scenarios[0] else [])
        ax.set_xlabel("AUC minus ridge")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.savefig(FIGURES / "FigureP8_simulation_vs_ridge.png", bbox_inches="tight"); fig.savefig(FIGURES / "FigureP8_simulation_vs_ridge.pdf", bbox_inches="tight"); plt.close(fig)
    log.info("saved P8")


def main() -> None:
    log = configure_logging(FIGURES, "pilot2_figures")
    fig_p7(log)
    fig_p8(log)


if __name__ == "__main__":
    main()
