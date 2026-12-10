#!/usr/bin/env python3
"""Revised supplement (major revision, Diagnostics): Sections S1-S3 added in the first revision, followed by the original supplement as Section S4
with its tables renumbered S16-S29 (content otherwise unchanged).

Inputs: results/37_revision_reporting/tex/sup_*.tex (from codes/37_revision_reporting.py), Figure_S1_calibration.pdf (codes/38_revision_figures.py),
saved prompts (results/31_revision_priors, results/26_confirmation_elicitation) and the original supplement
(publication/revision/Supplementary_before_revision_2026-11-28.tex). Output: publication/MDPI/Supplementary/Supplementary_Article3.tex
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
SUP = ROOT / "publication" / "MDPI" / "Supplementary"
ORIG = ROOT / "publication" / "revision" / "Supplementary_before_revision_2026-11-28.tex"
FR = RES / "37_revision_reporting" / "tex"
OFFSET = 15


def frag(k):
    return (FR / f"sup_{k}.tex").read_text()


def table(num, title, note, body):
    return (f"\\Needspace{{10\\baselineskip}}\\subsection*{{Table S{num}: {title}}}\\label{{tab:S{num}}}\n{note}\n\n{body}\n")


PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[landscape,margin=16mm]{geometry}
\usepackage{longtable,booktabs,array,hyperref,xurl,amsmath,needspace,graphicx,xcolor,listings}
\usepackage{lmodern}
\setlength{\tabcolsep}{2pt}
\setlength{\parskip}{4pt}
\setlength{\parindent}{0pt}
\renewcommand{\arraystretch}{1.05}
\lstset{basicstyle=\ttfamily\scriptsize,breaklines=true,columns=fullflexible,frame=single}
\begin{document}
"""

S1_ROWS = [
    ("18--20 Oct 2026", "Pilot plan; carotid pilot with a three-model prior bank (priors frozen 20 Oct)", "Prespecified pilot gates", "Prespecified", "None of the public-data results"),
    ("20 Oct 2026", "Public benchmark plan: simple anchoring, seven development outcomes, n = 80 (priors frozen 22 Oct, 14:15)",
     "Pooled gain over ridge \\ensuremath{\\geq} 0.020 with interval excluding zero; same in the least-known outcomes. Threshold chosen by the analyst before the runs as a minimally relevant gain, without formal derivation", "Prespecified",
     "Carotid pilot. Result: +0.018 (0.009 to 0.027), not met"),
    ("22 Oct 2026 (written); 25 Oct 2026 (frozen with checksums)", "Local development and confirmation protocol: method and prior-source selection on the development outcomes; one confirmation run on three held-out outcomes",
     "Mean gain over ridge at n = 80 \\ensuremath{\\geq} 0.015, bootstrap interval excluding zero, interval excluding zero in two of three outcomes, no outcome more than 0.01 below ridge. Threshold set for a different method and scope than the benchmark",
     "Written after the benchmark result was known", "Benchmark and development results. Deviation: the shuffled control of the elastic-net variant was not computed during method selection"),
    ("25 Oct 2026", "Amendment to the frozen code during the confirmation run: a predictor unobserved in a whole training sample was neutralized (one line)", "---", "Post-freeze amendment", "First, failed PhysioNet run"),
    ("25 Oct 2026", "Carotid application of the frozen pipeline (script added after the freeze; no method code changed)", "No gain expected", "Prespecified application", "Confirmation results"),
    ("30--31 Oct 2026", "Preprocessing sensitivities, GUSTO-I predictor deletion, bounded and nested refits, matched comparators, ablations", "---", "Post hoc", "All results of the original analysis"),
    ("26 Nov 2026", "Revision analysis plan (unified framework, four training sizes, non-overlapping samples, bootstrap and random-effects pooling, controls, new elicitation, literature priors, carotid tiers), frozen with a checksum before any of its models was fitted",
     "No pass/fail criteria; estimates with intervals for prespecified questions", "Prespecified (primary analysis of the revised paper)", "Original analysis and the reviews"),
    ("26 Nov 2026", "Amendment 1: GUSTO-I literature priors from GRACE only (TIMI and FINDRISC full texts not available); LLM priors restricted to the GRACE predictors added; representation of literature priors fixed",
     "---", "Amendment", "Two-draw timing pilot of GUSTO-I at n = 80; per-outcome PubMed counts. No literature-prior result"),
    ("27 Nov 2026", "Amendments 2--4: technical settings of the API access for the new elicitation; answers obtained under superseded settings excluded from all priors and analyses",
     "---", "Amendments", "Unified-run results with the original priors and the carotid results. No model result with the new priors"),
    ("27 Nov 2026, 18:37", "Prior tables of the three new prompt sets aggregated and frozen with checksums (60 tables)", "---", "Prespecified", "As above"),
    ("28 Nov 2026", "Amendment 5: refit of ridge, simple anchoring and the proposed model in the same outer and inner folds of the carotid cohort, saving the coefficients for the predictor-level stability analysis (Table S14); correction of the statement in Amendment 1 that the proposed model reduces to simple anchoring for literature priors",
     "---", "Post hoc", "All results of the revision"),
    (
        "1 Dec 2026", "Amendment 6 (second round of review): random-effects pooling repeated with one outcome from each of the IST and NHANES 2015--2018 cohorts (four combinations, k = 8); counts of outcomes whose interval excludes zero; outcome-level comparison of the Brier score, log-loss and calibration slope with ridge. Computed from saved outcome-level results, without refitting",
        "---", "Post hoc", "All results of the revision and the second-round reviews"),
]


def s1():
    rows = [[d, w, t, s, r] for d, w, t, s, r in S1_ROWS]
    body = ("\\footnotesize\\begin{longtable}{>{\\raggedright\\arraybackslash}p{0.11\\linewidth}>{\\raggedright\\arraybackslash}p{0.27\\linewidth}"
            ">{\\raggedright\\arraybackslash}p{0.25\\linewidth}>{\\raggedright\\arraybackslash}p{0.12\\linewidth}>{\\raggedright\\arraybackslash}p{0.2\\linewidth}}\n"
            "\\toprule \\textbf{Date} & \\textbf{Document or change} & \\textbf{Thresholds and rationale} & \\textbf{Status} & \\textbf{Results known at the time} \\\\ \\midrule\\endfirsthead\n"
            "\\toprule \\textbf{Date} & \\textbf{Document or change} & \\textbf{Thresholds and rationale} & \\textbf{Status} & \\textbf{Results known at the time} \\\\ \\midrule\\endhead\n"
            + "\n".join(" & ".join(r) + " \\\\" for r in rows) + "\n\\bottomrule\\end{longtable}\\normalsize")
    text = r"""\section*{Section S1. Protocol history and amendments}

The study passed through a pilot, a public benchmark, a local development and confirmation protocol, post hoc analyses and, for this revision, a new analysis plan with dated amendments (Table S1). The original analysis (Section S4) is reported unchanged. Its confirmation protocol was written after the benchmark result was known, its threshold (0.015) was lower than that of the benchmark (0.020), and its preprocessing was amended after the freeze. It is therefore not used for any claim of confirmation. The primary analysis of the revised paper follows the revision plan, which was frozen with a SHA-256 checksum on 26 November 2026 before any of its models was fitted. Each amendment records its date, the change, the reason and the results that had been seen when it was made. The original protocol and the revision plan with its amendments are provided in the supplementary archive (Code\_and\_data\_archive.zip) and in the public repository at \url{https://github.com/KStruniawski/llm-elicited-priors}.

Deviations from the revision plan: (i) literature priors from TIMI and FINDRISC were planned but not used, because the full texts with the required estimates could not be obtained (Amendment 1); (ii) the plan allowed up to 30 non-overlapping training samples per outcome and size, and fewer were available in 14 of the 40 cells (Table S2); (iii) TabPFN 2.5 was run at n = 80 and 320 only, as planned, and was not run with the new prompt sets; (iv) the shift of the anchored coefficients toward the prior and the prior--data conflict index (question Q8) were not computed, because the shift ratio is undefined or unstable when the prior mean is close to the ridge coefficient and the conflict index requires standard errors that the penalized fits do not provide; the coefficient standard deviation, sign agreement and mean absolute error against the reference coefficients are reported instead (Table S12). All analyses of the revision are prespecified unless labelled post hoc. The post hoc steps are the reformatting of the reporting tables and the refit of the carotid outer-fold coefficients (Amendment 5, Table S14), which reproduced the out-of-fold AUCs of the prespecified carotid analysis exactly. The analyses added in the second round of review (Amendment 6) are also post hoc.

"""
    return text + table(1, "protocol history", "Dates are in 2026. Status distinguishes prespecified analyses from amendments and post hoc analyses.", body)


def s2():
    T = [
        (2, "training samples and test sets", "Number of non-overlapping training samples (R) per outcome, arm and training size, and the size of the fixed natural-prevalence test set. R was limited by the number of available events.", frag("S2")),
        (3, "outcome-level paired differences", "Mean paired difference in test AUC over training samples, with two-level bootstrap 95\\% intervals (enriched arm). Shuffled is the mean of five permutations of the elicited quantities across predictors. All contrasts are in the accompanying CSV file.", frag("S3")),
        (4, "mean test AUC by model", "Mean test AUC over training samples (enriched arm). TabPFN 2.5 was run at n = 80 and 320.", frag("S4")),
        (5, "natural-prevalence arm", "Pooled differences in test AUC over the ten outcomes (random effects, Hartung--Knapp 95\\% intervals), with the number of outcomes with a positive mean difference.", frag("S5")),
        (6, "calibration", "Median over outcomes of the per-outcome median over training samples. In the enriched arm, probabilities were corrected with the offset logit(prevalence of the training pool) \\ensuremath{-} logit(training prevalence) before evaluation. Calibration intercept and slope were estimated by logistic recalibration on the test set.", frag("S6")),
    ]
    out = "\\section*{Section S2. Additional results}\n\nAll tables report saved aggregate results of the analyses described in the main text. Full-precision values are in the accompanying CSV files.\n\n"
    for t in T:
        out += table(*t)
    out += ("\\Needspace{20\\baselineskip}\\subsection*{Figure S1: calibration curves}\\label{fig:S1}\n"
            "Natural-prevalence arm, n = 320. Test-set predictions of all training samples were pooled and grouped into deciles of predicted risk; the dotted line is perfect calibration. "
            "R is the number of training samples when below 30.\n\n\\begin{center}\\includegraphics[width=0.98\\linewidth]{Figure_S1_calibration.pdf}\\end{center}\n\n")
    T2 = [
        (7, "prompt variants: gains", "Pooled differences in test AUC over the ten outcomes (enriched arm; random effects, Hartung--Knapp 95\\% intervals) for the original priors and the three new prompt sets. The held-out row pools the three held-out outcomes.", frag("S7a")),
        (8, "prompt variants: agreement of the priors", "Spearman correlation ($\\rho$) of the pooled prior means between prompt sets and the share of predictors with the same sign; and sign agreement of each set with the multivariable reference coefficients.", frag("S7b")),
        (9, "contamination probes", "Record-completion probes on the held-out source tables (12 trials per model). Field match is the share of masked fields reproduced; the best guesser uses no memorized data (column modes or medians). Identification from column headers: GUSTO-I was not identified by either model; PhysioNet 2012 was named as MIMIC-III by gpt-oss-120b and not identified by Qwen3.8-27b; the NHANES demographic table was identified as NHANES by both models, and the derived NHANES diabetes table by gpt-oss-120b only.", frag("S8")),
        (10, "literature priors for GUSTO-I", "Mean paired difference from ridge with two-level bootstrap 95\\% intervals. GRACE odds ratios: age 1.7 per 10 years, Killip class 2.0 per class, systolic blood pressure 1.4 per 20 mmHg lower, heart rate 1.3 per 30 beats/min higher.", frag("S9")),
        (11, "prior quality and literature density", "Per outcome: sign agreement and Spearman correlation ($\\rho$) of the prior means with univariable and multivariable reference coefficients from the 20\\% reference partition; Spearman correlation of elicited confidence and precision with the absolute prior error; median PubMed records per predictor; gains at n = 80.", frag("S10")),
        (12, "coefficient stability", "Median over outcomes of the per-outcome mean standard deviation of standardized coefficients across training samples, sign agreement with the multivariable reference coefficients, and mean absolute error against them.", frag("S11")),
        (13, "selected hyperparameters", "Share of fits selecting the largest (w = 4) or zero prior weight, the median selected weight, and the share selecting the largest or smallest penalty $\\alpha$ (mean over outcomes).", frag("S12")),
        (14, "carotid cohort: predictor-level results", "Feature set with 28 non-diet predictors. Prior mean on the standardized scale. For ridge, simple anchoring and the proposed model: mean standardized coefficient over the 100 outer-fold fits (20 repetitions of five-fold cross-validation), with the share of fits whose sign equals that of the full-cohort coefficient in parentheses (post hoc refit in the same folds, Amendment 5). Full cohort: logistic regression with a fixed L2 penalty (C = 1) on all 80 patients; sign stability is the share of 1000 bootstrap samples with the full-cohort sign, and stable means at least 0.80. The median standard deviation of the coefficients across the 100 fits was 0.26 for ridge, 0.28 for simple anchoring and 0.27 for the proposed model, and 20 of the 28 predictors kept the full-cohort sign in at least 80\\% of the fits for each of the three models. Tiers as defined in the frozen plan.", frag("S13")),
        (15, "carotid cohort: number of prompts", "Mean AUC with priors from all 40 prompts per model and from the first 20.", frag("S13b")),
    ]
    for t in T2:
        out += table(*t)
    return out


def lst(s):
    return "\\begin{lstlisting}\n" + s.strip() + "\n\\end{lstlisting}\n"


def s3():
    sys_old = "You are an expert in vascular medicine, atherosclerosis biology and epidemiology. You give careful, literature-based numeric estimates and answer only with the requested JSON."
    l1 = json.loads((RES / "31_revision_priors" / "L1_corrected" / "nhanes_diabetes_2011_14" / "prompts.jsonl").read_text().splitlines()[0])
    l3 = json.loads((RES / "31_revision_priors" / "L3_blinded" / "nhanes_diabetes_2011_14" / "prompts.jsonl").read_text().splitlines()[0])
    l2 = json.loads((RES / "31_revision_priors" / "L2_adjusted" / "nhanes_diabetes_2011_14" / "prompts.jsonl").read_text().splitlines()[0])
    scale2 = re.search(r"Scale of the odds ratio:.*?(?=\n\n)", l2["text"], re.S).group(0)
    return ("\\section*{Section S3. Prompt texts}\n\nAll prompts and raw answers are in the supplementary archive (Code\\_and\\_data\\_archive.zip). "
            "Examples are shown for NHANES 2011--2014 diabetes, prompt 1 of 20; the other prompts vary the framing and the order of the variables.\n\n"
            "\\textbf{System prompt of the original elicitation} (all outcomes):\n" + lst(sys_old) +
            "\\textbf{System prompt of the three new prompt sets}:\n" + lst(l1["system"]) +
            "\\textbf{User prompt, corrected prompts (L1).} The original prompts had the same structure; the corrections concerned the system prompt, the readmission outcome and the GUSTO-I recording time (main text, Section 2.3).\n" + lst(l1["text"]) +
            "\\textbf{Adjusted-effect prompts (L2)}: identical to L1 except for the scale paragraph:\n" + lst(scale2) +
            "\\textbf{Blinded prompts (L3)}: minimal population description, neutral identifiers, reworded labels and a randomized order:\n" + lst(l3["text"]))


def s4():
    t = ORIG.read_text()
    body = t[t.index("\\section*{Supplementary Methods and Tables}"):t.index("\\end{document}")]

    def ren(m):
        return f"S{int(m.group(1)) + OFFSET}"
    body = re.sub(r"(?<![A-Za-z0-9.])S(\d{1,2})(?=[AB]?\b|[AB]?/|--|[AB]:)", ren, body)
    body = body.replace("\\section*{Supplementary Methods and Tables}",
                        "\\section*{Section S4. Original analysis, reported unchanged}\n"
                        "This section reproduces the original supplement as submitted. Only its table numbers were changed (Tables S1--S14 became S16--S29) and its sections renamed (A1--A10 became S4.1--S4.10). "
                        "Statements about prompt release, re-elicitation and data sharing describe the original submission and are superseded by the main text, Sections S1--S3 and the Data Availability Statement.\n")
    body = re.sub(r"Section A(\d+)\.", r"Section S4.\1.", body)
    body = body.replace("\\section*{Supplementary Tables}", "\\subsection*{Tables of the original analysis}")
    return body


def main():
    out = PREAMBLE
    out += ("\\section*{Supplementary Materials}\n"
            "Supplement to ``When Do Large Language Model--Elicited Priors Help Small-Sample Clinical Prediction? A Controlled Evaluation in Ten Public Outcomes and a Carotid Plaque Cohort''. "
            "Sections S1--S3 were added in the first revision. Section S4 is the original supplement. AUC is the area under the receiver operating characteristic curve; n is the training sample size. "
            "No patient-level data are included.\n\n")
    out += s1() + s2() + s3() + "\\clearpage\n" + s4() + "\\end{document}\n"
    (SUP / "Supplementary_Article3.tex").write_text(out)
    print("written", SUP / "Supplementary_Article3.tex")


if __name__ == "__main__":
    main()
