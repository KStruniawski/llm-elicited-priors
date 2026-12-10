#!/usr/bin/env python3
"""Tables and LaTeX fragments for the revised manuscript and supplement (major revision, Diagnostics).

Reads only saved aggregate results:
  results/30_revision_unified/<source>/<arm>/   cell files (realized R, test n)
  results/35_revision_analysis/<source>_<arm>/  contrasts, pooled, calibration, hyperparameters, coefficients, prior reliability
  results/36_revision_carotid/all40|first20/    carotid summaries
  results/31_revision_priors, 19_public_prior_elicitation, 26_confirmation_elicitation  prior tables (agreement between sources)
  results/32_revision_probe/classification.csv  contamination probe
Writes CSV and .tex fragments to results/37_revision_reporting/. Nothing is refitted.
Usage (from codes/): ../.venv_ml/bin/python 37_revision_reporting.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
A = RES / "35_revision_analysis"
OUT = RES / "37_revision_reporting"
TEX = OUT / "tex"
TEX.mkdir(parents=True, exist_ok=True)

NS = [40, 80, 160, 320]
DEV = ["ist_death_14d", "ist_death_6mo", "support2_hospital_death", "brfss_diabetes", "readmission_30d", "nhanes_ckd", "nhanes_hypertension"]
HELD = ["gusto_death_30d", "physionet2012_death", "nhanes_diabetes_2011_14"]
LAB = {
    "ist_death_14d": "IST, death within 14 days", "ist_death_6mo": "IST, death within 6 months",
    "support2_hospital_death": "SUPPORT2, in-hospital death", "brfss_diabetes": "BRFSS, diabetes or prediabetes",
    "readmission_30d": "Readmission within 30 days", "nhanes_ckd": "NHANES 2015--2018, CKD",
    "nhanes_hypertension": "NHANES 2015--2018, hypertension", "gusto_death_30d": "GUSTO-I, death within 30 days",
    "physionet2012_death": "PhysioNet 2012, in-hospital death", "nhanes_diabetes_2011_14": "NHANES 2011--2014, diabetes",
}
METH = {
    "ridge": "Ridge", "simple": "Simple anchoring", "proposed": "Proposed model", "conf_only": "Confidence only",
    "prec_only": "Precision only", "prec_no_mean": "Precision weights, no prior means", "enet": "Anchored elastic net",
    "map": "Fixed Gaussian prior", "reference_informed": "Reference-informed anchoring", "llm_lasso_type": "LLM-Lasso-type",
    "tabpfn_2_5": "TabPFN 2.5", "sklearn_ridge_original": "scikit-learn ridge (original pipeline)",
}


def f(x, d=3):
    if pd.isna(x):
        return "---"
    s = f"{x:.{d}f}"
    if s.startswith("-"):
        s = "\\ensuremath{-}" + s[1:]   # a negative value rounding to zero keeps its sign (interval reaches below zero)
    return s


def ci(m, lo, hi, d=3):
    return f"{f(m, d)} ({f(lo, d)} to {f(hi, d)})"


def load(src, arm="enriched"):
    d = A / f"{src}_{arm}"
    try:
        pooled = pd.read_csv(d / "pooled.csv")
    except pd.errors.EmptyDataError:   # single-outcome sources (GUSTO-I literature priors) have nothing to pool
        pooled = pd.DataFrame()
    return pd.read_csv(d / "contrasts.csv"), pooled


def tabular(rows, header, spec, size="\\footnotesize"):
    lines = [size, f"\\begin{{tabularx}}{{\\textwidth}}{{{spec}}}", "\\toprule",
             " & ".join(f"\\textbf{{{h}}}" for h in header) + "\\\\", "\\midrule"]
    for r in rows:
        if r != "MID" and not isinstance(r, str):
            r = [re.sub(r"(\d) to (\\ensuremath\{-\}|\d)", r"\1, \2", x) for x in r]   # compact intervals in main tables
        lines.append("\\midrule" if r == "MID" else (r if isinstance(r, str) else " & ".join(r) + "\\\\"))
    lines += ["\\bottomrule", "\\end{tabularx}"]
    return "\n".join(lines)


def longtable(rows, header, widths, size="\\footnotesize"):
    spec = "".join(f">{{\\raggedright\\arraybackslash}}p{{{w}\\linewidth}}" for w in widths)
    h = "\\toprule " + " & ".join(f"\\textbf{{{x}}}" for x in header) + " \\\\ \\midrule"
    body = "\n".join("\\midrule" if r == "MID" else " & ".join(r) + " \\\\" for r in rows)
    return f"{size}\\begin{{longtable}}{{{spec}}}\n{h}\\endfirsthead\n{h}\\endhead\n{body}\n\\bottomrule\\end{{longtable}}\\normalsize"


con, pool = load("original")
con_nat, pool_nat = load("original", "natural")


def pooled_ci(p, contrast, n, oset="all"):
    r = p[(p.contrast == contrast) & (p.n == n) & (p.outcome_set == oset)]
    if r.empty:
        return "---", None
    r = r.iloc[0]
    return ci(r.re_mean, r.re_low, r.re_high), r


# ---------- Table 3: proposed - ridge per outcome and pooled ----------
rows, csv = [], []
for group, dss in (("Development outcomes", DEV), ("Held-out outcomes", HELD)):
    rows.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{group}}}}}\\\\")
    for ds in dss:
        cells = []
        for n in NS:
            r = con[(con.dataset == ds) & (con.n == n) & (con.contrast == "proposed - ridge")]
            if r.empty:
                cells.append("---"); continue
            r = r.iloc[0]
            cells.append(ci(r.mean_delta, r.boot_low, r.boot_high) + ("" if r.R == 30 else f"$^{{{int(r.R)}}}$"))
            csv.append(dict(dataset=ds, n=n, R=r.R, mean=r.mean_delta, boot_low=r.boot_low, boot_high=r.boot_high))
        rows.append([LAB[ds]] + cells)
rows.append("MID")
rows.append("\\multicolumn{5}{l}{\\emph{Pooled (random effects, Hartung--Knapp)}}\\\\")
for oset, lab in (("all", "All ten outcomes"), ("development", "Development (k = 7)"), ("held-out", "Held out (k = 3)")):
    rows.append([lab] + [pooled_ci(pool, "proposed - ridge", n, oset)[0] for n in NS])
TEX.joinpath("table3.tex").write_text(tabular(rows, ["Outcome", "n = 40", "n = 80", "n = 160", "n = 320"],
                                              ">{\\raggedright\\arraybackslash}p{4.3cm}CCCC"))
pd.DataFrame(csv).to_csv(OUT / "table3_proposed_minus_ridge.csv", index=False)

# ---------- Table 4: components and controls, pooled over all ten ----------
T4 = [
    ("Prior means", [("simple - ridge", "Simple anchoring $-$ ridge")]),
    ("Confidence and precision", [("proposed - simple", "Proposed model $-$ simple anchoring"),
                                  ("conf_only - simple", "Confidence only $-$ simple anchoring"),
                                  ("prec_only - simple", "Precision only $-$ simple anchoring"),
                                  ("prec_no_mean - ridge", "Precision weights only $-$ ridge")]),
    ("Assignment to predictors", [("simple - simple__shuffled_mean", "Simple anchoring $-$ shuffled"),
                                  ("proposed - proposed__shuffled_mean", "Proposed model $-$ shuffled"),
                                  ("proposed__shuffled_mean - ridge", "Proposed model, shuffled $-$ ridge"),
                                  ("enet - enet__shuffled_mean", "Anchored elastic net $-$ shuffled")]),
    ("Strength of the prior", [("proposed - ridge", "Proposed model $-$ ridge"),
                               ("map - ridge", "Fixed Gaussian prior $-$ ridge")]),
    ("Other comparators", [("enet - ridge", "Anchored elastic net $-$ ridge"),
                           ("reference_informed - ridge", "Reference-informed $-$ ridge"),
                           ("llm_lasso_type - ridge", "LLM-Lasso-type $-$ ridge"),
                           ("tabpfn_2_5 - ridge", "TabPFN 2.5 $-$ ridge"),
                           ("sklearn_ridge_original - ridge", "Original ridge pipeline $-$ ridge")]),
]
rows, csv = [], []
for group, items in T4:
    rows.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{group}}}}}\\\\")
    for c, lab in items:
        cells = []
        for n in NS:
            s, r = pooled_ci(pool, c, n)
            cells.append(s)
            if r is not None:
                csv.append(dict(contrast=c, n=n, re_mean=r.re_mean, re_low=r.re_low, re_high=r.re_high, positive=r.outcomes_positive, k=r.k))
        rows.append([lab] + cells)
TEX.joinpath("table4.tex").write_text(tabular(rows, ["Contrast", "n = 40", "n = 80", "n = 160", "n = 320"],
                                              ">{\\raggedright\\arraybackslash}p{4.1cm}CCCC"))
pd.DataFrame(csv).to_csv(OUT / "table4_components_controls.csv", index=False)

# ---------- Table 5: carotid ----------
car = {}
for cfg in ("all40", "first20"):
    s = pd.read_csv(RES / "36_revision_carotid" / cfg / "summary.csv")
    c = pd.read_csv(RES / "36_revision_carotid" / cfg / "contrasts_vs_ridge.csv")
    car[cfg] = (s, c)
s, c = car["all40"]
rows = []
order = [("ridge", "Ridge"), ("simple", "Simple anchoring"), ("proposed", "Proposed model"),
         ("simple_ext", "Simple anchoring, w up to 16"), ("proposed_ext", "Proposed model, w up to 16"),
         ("map", "Fixed Gaussian prior"), ("simple__shuffled", "Simple anchoring, shuffled"),
         ("proposed__shuffled", "Proposed model, shuffled")]
csv = []
for m, lab in order:
    cells = [lab]
    for arm in ("C", "CD"):
        if m.endswith("__shuffled"):
            ss = s[(s.arm == arm) & s.method.str.startswith(m + "_")]
            cc = c[(c.arm == arm) & c.method.str.startswith(m + "_")]
            auc = f"{f(ss.auc_mean.mean())} ({f(ss.auc_mean.min())}--{f(ss.auc_mean.max())})"
            dl = f(cc.score_averaged_delta_vs_ridge.mean())
            csv.append(dict(arm=arm, method=m, auc=ss.auc_mean.mean(), delta=cc.score_averaged_delta_vs_ridge.mean()))
        else:
            r = s[(s.arm == arm) & (s.method == m)].iloc[0]
            auc = f"{f(r.auc_mean)} ({f(r.auc_sd)})"
            if m == "ridge":
                dl = "---"
            else:
                q = c[(c.arm == arm) & (c.method == m)].iloc[0]
                dl = ci(q.score_averaged_delta_vs_ridge, q.boot_low, q.boot_high)
            csv.append(dict(arm=arm, method=m, auc=r.auc_mean, auc_sd=r.auc_sd))
        cells += [auc, dl]
    rows.append(cells)
TEX.joinpath("table5a.tex").write_text(tabular(rows, ["Model", "AUC, 28 predictors", "Difference from ridge", "AUC, 39 predictors", "Difference from ridge"],
                                               ">{\\raggedright\\arraybackslash}p{4.0cm}CCCC"))
pd.DataFrame(csv).to_csv(OUT / "table5_carotid.csv", index=False)
tier = pd.read_csv(RES / "36_revision_carotid" / "all40" / "tier_summary.csv")
TL = {"A": "A, direct evidence", "B": "B, general cardiovascular risk factors", "C": "C, novel biomarkers and exposures"}
rows = []
for _, r in tier[tier.arm == "C"].iterrows():
    stable_agree = int(round(r.sign_agreement_stable * r.n_stable))
    rows.append([TL[r.tier], str(int(r.n_predictors)), f(r.mean_confidence, 2), f"{r.median_pubmed_count:g}",
                 f"{int(round(r.sign_agreement_all * r.n_predictors))}/{int(r.n_predictors)}", f"{stable_agree}/{int(r.n_stable)}"])
TEX.joinpath("table5b.tex").write_text(tabular(rows, ["Tier", "Predictors", "Mean confidence", "Median PubMed records", "Sign agreement, all", "Sign agreement, stable"],
                                               ">{\\raggedright\\arraybackslash}p{4.2cm}CCCCC"))

# ---------- numbers used in the text ----------
facts = {}
for c_, n_ in [("proposed - ridge", 40), ("proposed - ridge", 80), ("proposed - ridge", 160), ("proposed - ridge", 320),
               ("simple - ridge", 40), ("simple - ridge", 80), ("simple - ridge", 160), ("simple - ridge", 320),
               ("proposed - simple", 40), ("proposed - simple", 80), ("proposed - simple", 320), ("map - ridge", 40), ("map - ridge", 80),
               ("map - ridge", 320), ("map - proposed", 40), ("map - proposed", 80), ("map - proposed", 320),
               ("tabpfn_2_5 - ridge", 80), ("tabpfn_2_5 - ridge", 320)]:
    facts[f"{c_} n{n_}"] = pooled_ci(pool, c_, n_)[0]
for oset in ("development", "held-out"):
    for n_ in NS:
        facts[f"proposed - ridge {oset} n{n_}"] = pooled_ci(pool, "proposed - ridge", n_, oset)[0]
for c_ in ("proposed - ridge", "simple - ridge", "map - ridge", "proposed - proposed__shuffled_mean", "tabpfn_2_5 - ridge", "proposed - simple"):
    for n_ in (160, 320):
        facts[f"natural {c_} n{n_}"] = pooled_ci(pool_nat, c_, n_)[0]
# ratio of successive gains
g = [pool[(pool.contrast == "proposed - ridge") & (pool.n == n) & (pool.outcome_set == "all")].re_mean.iloc[0] for n in NS]
facts["ratios proposed"] = [round(g[i + 1] / g[i], 2) for i in range(3)]
# per-outcome minimum and maximum at n = 40 and 320
for n_ in NS:
    r = con[(con.n == n_) & (con.contrast == "proposed - ridge")]
    facts[f"range n{n_}"] = (f(r.mean_delta.min()), r.loc[r.mean_delta.idxmin(), "dataset"], f(r.mean_delta.max()), r.loc[r.mean_delta.idxmax(), "dataset"])
# positives
facts["positives"] = {f"{c_} n{n_}": int(pool[(pool.contrast == c_) & (pool.n == n_) & (pool.outcome_set == "all")].outcomes_positive.iloc[0])
                      for c_ in ("simple - ridge", "proposed - ridge", "proposed - simple", "proposed__shuffled_mean - ridge", "map - ridge", "map - proposed", "tabpfn_2_5 - ridge")
                      for n_ in NS if not pool[(pool.contrast == c_) & (pool.n == n_) & (pool.outcome_set == "all")].empty}
(OUT / "facts.json").write_text(json.dumps(facts, indent=1, default=str))

# ================= SUPPLEMENT =================
sup = {}

# S2: realized R per cell and test size
rows, csv = [], []
for ds in DEV + HELD:
    cells = [LAB[ds]]
    tn = None
    for arm, ns in (("enriched", NS), ("natural", [160, 320])):
        for n in ns:
            p = RES / "30_revision_unified" / "original" / arm / f"{ds}__n{n}_cell.json"
            if p.exists():
                j = json.loads(p.read_text()); cells.append(str(j["R"])); tn = j["test_n"]
                csv.append(dict(dataset=ds, arm=arm, n=n, R=j["R"], test_n=j["test_n"], pool_n=j["pool_n"], pool_prev=j["pool_prevalence"]))
            else:
                cells.append("---")
    rows.append(cells + [str(tn)])
pd.DataFrame(csv).to_csv(OUT / "tableS2_realized_R.csv", index=False)
sup["S2"] = longtable(rows, ["Outcome", "Enriched, n = 40", "n = 80", "n = 160", "n = 320", "Natural, n = 160", "n = 320", "Test set"],
                      [0.25] + [0.09] * 7)

# S3: per-outcome paired differences for key contrasts
KEY = [("simple - ridge", "Simple $-$ ridge"), ("proposed - simple", "Proposed $-$ simple"),
       ("proposed - proposed__shuffled_mean", "Proposed $-$ shuffled"), ("map - ridge", "Fixed prior $-$ ridge"),
       ("reference_informed - ridge", "Reference-informed $-$ ridge"), ("tabpfn_2_5 - ridge", "TabPFN 2.5 $-$ ridge")]
rows = []
for ds in DEV + HELD:
    for c_, lab in KEY:
        cells = [LAB[ds], lab]
        for n in NS:
            r = con[(con.dataset == ds) & (con.n == n) & (con.contrast == c_)]
            cells.append("---" if r.empty else ci(r.iloc[0].mean_delta, r.iloc[0].boot_low, r.iloc[0].boot_high))
        rows.append(cells)
    rows.append("MID")
sup["S3"] = longtable(rows[:-1], ["Outcome", "Contrast", "n = 40", "n = 80", "n = 160", "n = 320"], [0.2, 0.15, 0.14, 0.14, 0.14, 0.14])
con.to_csv(OUT / "tableS3_all_contrasts_enriched.csv", index=False)

# S4: mean test AUC by model, outcome and n (enriched)
aucs = []
for ds in DEV + HELD:
    for n in NS:
        p = RES / "30_revision_unified" / "original" / "enriched" / f"{ds}__n{n}.csv"
        d = pd.read_csv(p)
        aucs.append(d.groupby("method").auc.mean().rename((ds, n)))
aucs = pd.DataFrame(aucs)
aucs.index = pd.MultiIndex.from_tuples(aucs.index, names=["dataset", "n"])
aucs.to_csv(OUT / "tableS4_mean_auc.csv")
mcols = ["ridge", "simple", "proposed", "map", "reference_informed", "tabpfn_2_5"]
rows = []
for ds in DEV + HELD:
    for n in NS:
        r = aucs.loc[(ds, n)]
        rows.append([LAB[ds] if n == 40 else "", str(n)] + [f(r.get(m, np.nan)) for m in mcols])
sup["S4"] = longtable(rows, ["Outcome", "n", "Ridge", "Simple anchoring", "Proposed model", "Fixed Gaussian prior", "Reference-informed", "TabPFN 2.5"],
                      [0.24, 0.05] + [0.11] * 6)

# S5: natural-prevalence arm, pooled
rows = []
for c_, lab in [("simple - ridge", "Simple anchoring $-$ ridge"), ("proposed - ridge", "Proposed model $-$ ridge"),
                ("proposed - simple", "Proposed model $-$ simple anchoring"), ("proposed - proposed__shuffled_mean", "Proposed model $-$ shuffled"),
                ("proposed__shuffled_mean - ridge", "Proposed model, shuffled $-$ ridge"), ("map - ridge", "Fixed Gaussian prior $-$ ridge"),
                ("reference_informed - ridge", "Reference-informed $-$ ridge"), ("tabpfn_2_5 - ridge", "TabPFN 2.5 $-$ ridge")]:
    cells = [lab]
    for n in (160, 320):
        s_, r = pooled_ci(pool_nat, c_, n)
        cells += [s_, "---" if r is None else f"{int(r.outcomes_positive)}/{int(r.k)}"]
    rows.append(cells)
sup["S5"] = longtable(rows, ["Contrast", "n = 160", "Outcomes > 0", "n = 320", "Outcomes > 0"], [0.3, 0.17, 0.1, 0.17, 0.1])

# S6: calibration (median over outcomes of per-outcome median over samples)
cal_e = pd.read_csv(A / "original_enriched" / "calibration.csv")
cal_n = pd.read_csv(A / "original_natural" / "calibration.csv")
raw_e = pd.concat([pd.read_csv(RES / "30_revision_unified" / "original" / "enriched" / f"{ds}__n{n}.csv") for ds in DEV + HELD for n in NS])
raw_n = pd.concat([pd.read_csv(RES / "30_revision_unified" / "original" / "natural" / f"{ds}__n{n}.csv") for ds in DEV + HELD for n in (160, 320)
                   if (RES / "30_revision_unified" / "original" / "natural" / f"{ds}__n{n}.csv").exists()])
CM = ["ridge", "simple", "proposed", "map", "tabpfn_2_5"]
rows, csv = [], []
for arm, raw, ns, suff in (("Enriched, corrected", raw_e, NS, "_corrected"), ("Natural", raw_n, [160, 320], "")):
    for n in ns:
        for m in CM:
            d = raw[(raw.n == n) & (raw.method == m)]
            if d.empty:
                continue
            per = d.groupby("dataset")[[f"brier{suff}", f"logloss{suff}", f"cal_intercept{suff}", f"cal_slope{suff}", f"frac_extreme{suff}"]].median()
            med = per.median()
            csv.append(dict(arm=arm, n=n, method=m, **{k.replace(suff, "") if suff else k: v for k, v in med.items()},
                            slope_min=per[f"cal_slope{suff}"].min(), slope_max=per[f"cal_slope{suff}"].max()))
            rows.append([arm if (n == ns[0] and m == CM[0]) else "", str(n) if m == CM[0] else "", METH[m],
                         f(med[f"brier{suff}"]), f(med[f"logloss{suff}"]), f(med[f"cal_intercept{suff}"], 2),
                         f"{f(med[f'cal_slope{suff}'], 2)} ({f(per[f'cal_slope{suff}'].min(), 2)}--{f(per[f'cal_slope{suff}'].max(), 2)})"])
pd.DataFrame(csv).to_csv(OUT / "tableS6_calibration.csv", index=False)
sup["S6"] = longtable(rows, ["Arm", "n", "Model", "Brier score", "Log-loss", "Calibration intercept", "Calibration slope (range over outcomes)"],
                      [0.15, 0.05, 0.2, 0.1, 0.1, 0.12, 0.2])
facts_cal = pd.DataFrame(csv)

# S7: prompt variants (pooled gains and prior agreement)
SRC = [("original", "Original (primary)"), ("L1_corrected", "L1, corrected"), ("L2_adjusted", "L2, adjusted effects"), ("L3_blinded", "L3, blinded")]
rows = []
for src, lab in SRC:
    _, p = load(src)
    for c_, cl in (("simple - ridge", "Simple $-$ ridge"), ("proposed - ridge", "Proposed $-$ ridge"), ("proposed - simple", "Proposed $-$ simple"),
                   ("proposed - proposed__shuffled_mean", "Proposed $-$ shuffled")):
        rows.append([lab if c_ == "simple - ridge" else "", cl] + [pooled_ci(p, c_, n)[0] for n in NS])
    rows.append([("" ), "Proposed $-$ ridge, held out"] + [pooled_ci(p, "proposed - ridge", n, "held-out")[0] for n in NS])
    rows.append("MID")
sup["S7a"] = longtable(rows[:-1], ["Prior source", "Contrast", "n = 40", "n = 80", "n = 160", "n = 320"], [0.15, 0.17, 0.15, 0.15, 0.15, 0.15])


def prior_dir(ds, s):
    if s == "original":
        p = RES / "19_public_prior_elicitation" / ds
        return p if p.exists() else RES / "26_confirmation_elicitation" / ds
    return RES / "31_revision_priors" / s / ds


rows, csv = [], []
for ds in DEV + HELD:
    T = {s: pd.read_csv(prior_dir(ds, s) / "prior_table_pooled.csv").set_index("variable") for s, _ in SRC}
    cells = [LAB[ds]]
    for a, b in (("original", "L1_corrected"), ("L1_corrected", "L2_adjusted"), ("L1_corrected", "L3_blinded")):
        v = T[a].index.intersection(T[b].index)
        rho = spearmanr(T[a].loc[v, "log_or_mean"], T[b].loc[v, "log_or_mean"])[0]
        sg = np.mean(np.sign(T[a].loc[v, "log_or_mean"]) == np.sign(T[b].loc[v, "log_or_mean"]))
        cells += [f(rho, 2), f(sg, 2)]
        csv.append(dict(dataset=ds, a=a, b=b, spearman=rho, sign_agreement=sg, k=len(v)))
    rel = {s: pd.read_csv(A / f"{s}_enriched" / "prior_reliability.csv").set_index("dataset").loc[ds] for s, _ in SRC}
    cells += [f(rel[s].sign_agree_multivariable, 2) for s, _ in SRC]
    rows.append(cells)
pd.DataFrame(csv).to_csv(OUT / "tableS7_prior_agreement_between_sources.csv", index=False)
sup["S7b"] = longtable(rows, ["Outcome", "Original vs L1: $\\rho$", "sign", "L1 vs L2: $\\rho$", "sign", "L1 vs L3: $\\rho$", "sign",
                              "Sign agreement with multivariable reference: original", "L1", "L2", "L3"],
                       [0.2] + [0.065] * 6 + [0.1, 0.05, 0.05, 0.05])

# S8: contamination probe
pr = pd.read_csv(RES / "32_revision_probe" / "classification.csv")
ident = pd.read_csv(RES / "32_revision_probe" / "identification_answers.csv")
pr.to_csv(OUT / "tableS8_probe.csv", index=False)
ident.to_csv(OUT / "tableS8_probe_identification.csv", index=False)
rows = []
for _, r in pr.iterrows():
    rows.append([r.source.replace("_", "\\_"), r.model.split("/")[-1], str(int(r.row_trials)), f(r.mean_field_match_llm), f(r.mean_field_match_best_guesser),
                 f(r.gap), str(int(r.exact_row_matches)), r.classification])
sup["S8"] = longtable(rows, ["Source table", "Model", "Row trials", "Field match, LLM", "Field match, best guesser", "Difference", "Exact rows", "Classification"],
                      [0.21, 0.11, 0.06, 0.1, 0.12, 0.08, 0.06, 0.1])

# S9: GUSTO-I literature priors
gl = {}
for src, lab in (("original", "LLM, all 16 predictors"), ("literature_grace", "GRACE literature, 4 predictors"), ("llm_restricted_grace", "LLM restricted to the 4 GRACE predictors")):
    c_, _ = load(src)
    gl[src] = (lab, c_[c_.dataset == "gusto_death_30d"])
rows = []
for src, (lab, c_) in gl.items():
    for m, ml in (("simple - ridge", "Simple anchoring $-$ ridge"), ("proposed - ridge", "Proposed model $-$ ridge")):
        cells = [lab if m == "simple - ridge" else "", ml]
        for n in NS:
            r = c_[(c_.n == n) & (c_.contrast == m)]
            cells.append("---" if r.empty else ci(r.iloc[0].mean_delta, r.iloc[0].boot_low, r.iloc[0].boot_high))
        rows.append(cells)
sup["S9"] = longtable(rows, ["Prior source", "Contrast", "n = 40", "n = 80", "n = 160", "n = 320"], [0.22, 0.18, 0.13, 0.13, 0.13, 0.13])

# S10: prior quality and literature density per outcome
st = pd.read_csv(A / "original_enriched" / "setting_level.csv").set_index("dataset")
corr = json.loads((A / "original_enriched" / "setting_level_correlations.json").read_text())
rows = []
for ds in DEV + HELD:
    r = st.loc[ds]
    rows.append([LAB[ds], str(int(r.n_predictors)), f(r.sign_agree_univariable, 2), f(r.sign_agree_multivariable, 2), f(r.spearman_prior_univariable, 2),
                 f(r.spearman_prior_multivariable, 2), f(r.spearman_confidence_vs_error, 2), f(r.spearman_precision_vs_error, 2),
                 f"{r.median_pubmed_count:g}", f(r["simple - ridge"]), f(r["proposed - ridge"])])
st.to_csv(OUT / "tableS10_prior_quality.csv")
sup["S10"] = longtable(rows, ["Outcome", "Predictors", "Sign, univariable", "Sign, multivariable", "$\\rho$, univariable", "$\\rho$, multivariable",
                              "$\\rho$, confidence vs error", "$\\rho$, precision vs error", "Median PubMed records", "Simple $-$ ridge, n = 80", "Proposed $-$ ridge, n = 80"],
                       [0.18] + [0.065] * 10)
(OUT / "tableS10_correlations.json").write_text(json.dumps(corr, indent=1))

# S11: coefficient stability and agreement with the reference
co = pd.read_csv(A / "original_enriched" / "coefficients.csv")
CO = ["ridge", "simple", "proposed", "map", "enet"]
rows = []
for n in NS:
    for m in CO:
        d = co[(co.n == n) & (co.method == m)]
        rows.append([str(n) if m == CO[0] else "", METH[m], f(d.mean_coef_sd_across_draws.median()), f(d.sign_agreement_with_reference.median(), 2),
                     f(d.mean_abs_error_vs_reference.median())])
sup["S11"] = longtable(rows, ["n", "Model", "SD of coefficients across samples", "Sign agreement with reference", "Mean absolute error vs reference"],
                       [0.06, 0.25, 0.18, 0.18, 0.18])

# S12: selected hyperparameters
hp = pd.read_csv(A / "original_enriched" / "hyperparameters.csv")
HM = ["ridge", "simple", "proposed", "conf_only", "prec_only", "enet"]
rows = []
for n in NS:
    for m in HM:
        d = hp[(hp.n == n) & (hp.method == m)]
        if d.empty:
            continue
        rows.append([str(n) if m == HM[0] else "", METH[m], "---" if m == "ridge" else f(d.share_w_max.mean(), 2),
                     "---" if m == "ridge" else f(d.share_w_zero.mean(), 2), "---" if m == "ridge" else f(d.median_w.median(), 1),
                     f(d.share_alpha_max.mean(), 2), f(d.share_alpha_min.mean(), 2)])
sup["S12"] = longtable(rows, ["n", "Model", "Share with w = 4", "Share with w = 0", "Median w", "Share with largest $\\alpha$", "Share with smallest $\\alpha$"],
                       [0.06, 0.22, 0.12, 0.12, 0.1, 0.13, 0.13])

# S13: carotid per-predictor table (arm C) and first-20 sensitivity
pt = pd.read_csv(RES / "36_revision_carotid" / "all40" / "predictor_table.csv")
# post hoc (script 39, amendment 5): coefficients of the 100 outer-fold fits replace the full-cohort fits of script 36
cs = pd.read_csv(RES / "39_revision_carotid_coef_stability" / "coefficient_stability.csv")
for m in ("ridge", "simple", "proposed"):
    s = cs[cs.method == m].set_index(["arm", "variable"])
    key = list(zip(pt.arm, pt.variable))
    pt[f"coef_{m}_fold_mean"] = s.coef_mean.reindex(key).to_numpy()
    pt[f"coef_{m}_fold_sd"] = s.coef_sd.reindex(key).to_numpy()
    pt[f"coef_{m}_share_cohort_sign"] = s.share_full_cohort_sign.reindex(key).to_numpy()
pt = pt.rename(columns={"coef_ridge": "coef_ridge_full_cohort_fit", "coef_simple": "coef_simple_full_cohort_fit", "coef_proposed": "coef_proposed_full_cohort_fit"})
pt.to_csv(OUT / "tableS13_carotid_predictors.csv", index=False)
cell = lambda r, m: f"{r[f'coef_{m}_fold_mean']:.2f} ({r[f'coef_{m}_share_cohort_sign']:.2f})".replace("-", "\\ensuremath{-}")
rows = []
for _, r in pt[pt.arm == "C"].sort_values(["tier", "variable"]).iterrows():
    rows.append([r.variable.replace("_", "\\_"), r.tier, f"{r.pubmed_count:g}", f(r.prior_mean_std), f(r.prior_confidence, 2), cell(r, "ridge"),
                 cell(r, "simple"), cell(r, "proposed"), f(r.coef_cohort), f(r.sign_stability, 2), "yes" if r.stable else "no",
                 "yes" if r.sign_agrees else "no"])
sup["S13"] = longtable(rows, ["Predictor", "Tier", "PubMed records", "Prior mean (SD scale)", "Confidence", "Ridge", "Simple anchoring", "Proposed model",
                              "Full cohort", "Sign stability", "Stable", "Sign agrees"],
                       [0.15, 0.035, 0.065, 0.07, 0.07, 0.085, 0.085, 0.085, 0.065, 0.065, 0.05, 0.055])
cs_c = cs[cs.arm == "C"]
facts["carotid_coef_stability"] = {m: {"median_sd": float(cs_c[cs_c.method == m].coef_sd.median()),
                                       "n_sign_share_ge_080": int((cs_c[cs_c.method == m].share_full_cohort_sign >= 0.8).sum())}
                                   for m in ("ridge", "simple", "proposed")}
s20, c20 = car["first20"]
rows = []
for m in ("ridge", "simple", "proposed", "map"):
    cells = [METH[m]]
    for cfg in ("all40", "first20"):
        ss = car[cfg][0]
        for arm in ("C", "CD"):
            cells.append(f(ss[(ss.arm == arm) & (ss.method == m)].auc_mean.iloc[0]))
    rows.append(cells)
sup["S13b"] = longtable(rows, ["Model", "40 prompts, 28 predictors", "40 prompts, 39 predictors", "20 prompts, 28 predictors", "20 prompts, 39 predictors"],
                        [0.25, 0.15, 0.15, 0.15, 0.15])

for k, v in sup.items():
    (TEX / f"sup_{k}.tex").write_text(v)
(OUT / "facts.json").write_text(json.dumps(facts, indent=1, default=str))   # again, with the facts added after line 225
print("facts:")
print(json.dumps(facts, indent=1, default=str))
print(facts_cal.round(3).to_string())
print("wrote", OUT)
