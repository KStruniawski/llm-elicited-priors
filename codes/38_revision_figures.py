#!/usr/bin/env python3
"""Figures for the revised manuscript (major revision, Diagnostics). Reads saved aggregates and test-set scores only.

Figure 2  learning curves: pooled AUC gain over ridge by training size (panel a) and per-outcome gain of the proposed model (panel b)
Figure S1 calibration curves, natural-prevalence arm, n = 320 (deciles of predicted risk, all training samples pooled)
Outputs: publication/MDPI/Figures/Figure_2_learning_curves.{pdf,png}; publication/MDPI/Supplementary/Figure_S1_calibration.{pdf,png}
Usage (from codes/): ../.venv_ml/bin/python 38_revision_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "publication" / "MDPI" / "Figures"
SUP = ROOT / "publication" / "MDPI" / "Supplementary"
NS = [40, 80, 160, 320]
DEV = ["ist_death_14d", "ist_death_6mo", "support2_hospital_death", "brfss_diabetes", "readmission_30d", "nhanes_ckd", "nhanes_hypertension"]
HELD = ["gusto_death_30d", "physionet2012_death", "nhanes_diabetes_2011_14"]
SHORT = {"ist_death_14d": "IST 14 d", "ist_death_6mo": "IST 6 mo", "support2_hospital_death": "SUPPORT2", "brfss_diabetes": "BRFSS",
         "readmission_30d": "Readmission", "nhanes_ckd": "NHANES CKD", "nhanes_hypertension": "NHANES hypertension",
         "gusto_death_30d": "GUSTO-I", "physionet2012_death": "PhysioNet 2012", "nhanes_diabetes_2011_14": "NHANES diabetes"}
# reference categorical palette, fixed order (dataviz skill, references/palette.md)
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600", "magenta": "#ee7fac", "violet": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False})
pool = pd.read_csv(RES / "35_revision_analysis" / "original_enriched" / "pooled.csv")
con = pd.read_csv(RES / "35_revision_analysis" / "original_enriched" / "contrasts.csv")


def style(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(NS, [str(n) for n in NS])
    ax.minorticks_off()
    ax.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Training sample size, n")


# ---------------- Figure 2 ----------------
fig, (a, b) = plt.subplots(1, 2, figsize=(138.6 / 25.4, 80 / 25.4), gridspec_kw=dict(wspace=0.42))
SER = [("reference_informed - ridge", "Reference-informed", C["violet"], 0.92),
       ("map - ridge", "Fixed prior", C["orange"], 0.96),
       ("proposed - ridge", "Proposed model", C["blue"], 1.0),
       ("simple - ridge", "Simple anchoring", C["aqua"], 1.04),
       ("tabpfn_2_5 - ridge", "TabPFN 2.5", C["yellow"], 1.08),
       ("proposed__shuffled_mean - ridge", "Shuffled priors", C["magenta"], 1.12)]
for c_, lab, col, jit in SER:
    d = pool[(pool.contrast == c_) & (pool.outcome_set == "all")].sort_values("n")
    x = d.n.values * jit
    a.errorbar(x, d.re_mean, yerr=[d.re_mean - d.re_low, d.re_high - d.re_mean], color=col, lw=1.6, elinewidth=0.9, capsize=0,
               marker="o", ms=3.6, mec="white", mew=0.6, label=lab, zorder=3)
style(a)
a.set_ylabel("AUC difference from ridge")
a.set_title("a  Pooled over ten outcomes", loc="left", fontsize=7.5, fontweight="bold", color=INK)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=6.3, handlelength=1.6, columnspacing=1.0, labelspacing=0.35)

for ds in DEV:
    d = con[(con.dataset == ds) & (con.contrast == "proposed - ridge")].sort_values("n")
    b.plot(d.n, d.mean_delta, color="#b3b3b3", lw=0.9, marker="o", ms=2.2, zorder=2)
HC = {"gusto_death_30d": "#ec4647", "physionet2012_death": C["violet"], "nhanes_diabetes_2011_14": "#008a17"}
for ds in HELD:
    d = con[(con.dataset == ds) & (con.contrast == "proposed - ridge")].sort_values("n")
    b.plot(d.n, d.mean_delta, color=HC[ds], lw=1.6, marker="o", ms=3.4, mec="white", mew=0.5, zorder=3, label=SHORT[ds])
d = pool[(pool.contrast == "proposed - ridge") & (pool.outcome_set == "all")].sort_values("n")
b.plot(d.n, d.re_mean, color=INK, lw=1.8, ls=(0, (3, 1.5)), zorder=4, label="Pooled")
b.plot([], [], color="#b3b3b3", lw=0.9, label="Development")
style(b)
b.set_ylabel("Proposed model $-$ ridge, AUC")
b.set_title("b  Proposed model by outcome", loc="left", fontsize=7.5, fontweight="bold", color=INK)
b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=6.3, handlelength=1.6, columnspacing=1.0, labelspacing=0.35)
FIG.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"Figure_2_learning_curves.{ext}", bbox_inches="tight", dpi=600)
plt.close(fig)

# ---------------- Figure S1: calibration curves ----------------
MS = [("ridge", "Ridge", C["orange"]), ("simple", "Simple anchoring", C["aqua"]), ("proposed", "Proposed model", C["blue"]),
      ("map", "Fixed Gaussian prior", C["violet"])]
fig, axes = plt.subplots(2, 5, figsize=(10.5, 4.6), sharex=False, sharey=False)
for ax, ds in zip(axes.ravel(), DEV + HELD):
    p = RES / "30_revision_unified" / "original" / "natural" / f"{ds}__n320_scores.npz"
    z = np.load(p, allow_pickle=True)
    methods = [str(m) for m in z["methods"]]
    y = z["y_test"].astype(float)
    hi = 0
    for m, lab, col in MS:
        s = z["scores"][:, methods.index(m), :]          # samples x test patients
        pr = s.ravel(); yy = np.tile(y, s.shape[0])
        q = np.quantile(pr, np.linspace(0, 1, 11)); q[-1] += 1e-12
        idx = np.clip(np.searchsorted(q, pr, side="right") - 1, 0, 9)
        mp = np.array([pr[idx == k].mean() for k in range(10)]); ob = np.array([yy[idx == k].mean() for k in range(10)])
        ax.plot(mp, ob, color=col, lw=1.2, marker="o", ms=2.4, label=lab, zorder=3)
        hi = max(hi, mp.max(), ob.max())
    hi = min(1, hi * 1.05)
    ax.plot([0, hi], [0, hi], color=INK2, lw=0.7, ls=":", zorder=1)
    ax.set_xlim(0, hi); ax.set_ylim(0, hi)
    ax.set_title(SHORT[ds] + (f" (R = {z['scores'].shape[0]})" if z["scores"].shape[0] != 30 else ""), fontsize=7.5, color=INK)
    ax.grid(color=GRID, lw=0.4)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
for ax in axes[1]:
    ax.set_xlabel("Mean predicted risk")
for ax in axes[:, 0]:
    ax.set_ylabel("Observed event rate")
axes[0, 0].legend(loc="upper left", fontsize=6.3)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(SUP / f"Figure_S1_calibration.{ext}", bbox_inches="tight", dpi=300)
plt.close(fig)
print("figures written")
