# Revision analysis plan (Diagnostics major revision)

**Status: FROZEN, 26 November 2026, before any analysis below was run. The SHA-256 is in `Revision_analysis_plan_2026-11-26.sha256`.** Later changes are logged as dated amendments with reasons.

Related documents:
- the reviews: `reviews/report.md`;
- the audit: `reviews/Revision_audit_2026-11-26.md`;
- the response letter: `reviews/Response_to_reviewers.md`;
- the as-submitted baseline: `publication/revision/baseline_submitted_2026-11-19/`.

## 0. Principles

1. The original prespecified analysis (development, the confirmation protocol, the carotid application and the post hoc analyses) is **not changed**. It moves to the supplement as "original analysis", with a protocol-history table.
2. The **primary results of the revised paper** come from the unified re-analysis in Section 2, which is specified here before it is run.
3. **No pass/fail gates.** Results are reported as estimates with uncertainty intervals. Section 6 lists the prespecified descriptive questions.
4. **No method reselection.** The proposed model (confidence- and precision-weighted anchoring) stays the primary method. All other variants are reported as comparators and ablations (Reviewer 3, Comment 2).
5. The frozen LLM prior tables are the primary prior source. Priors from the new elicitation (Section 4) and from the literature (Section 5) are secondary sources run through the same framework.

## 1. Data

- **Ten public outcomes:**
  - seven development outcomes: IST 14-day and 6-month death, SUPPORT2 in-hospital death, BRFSS diabetes, 30-day readmission, NHANES CKD, NHANES hypertension;
  - three held-out outcomes: GUSTO-I 30-day death, PhysioNet 2012 in-hospital death, NHANES 2011–2014 diabetes.

  Use the existing prepared files and checksums in `results/18_public_datasets` and `results/26_confirmation_datasets`. The existing 80% pool / 20% reference split is kept.
- **Fixed test set.** From each pool, one test set of T = min(6000, ⌊0.25 × pool⌋) patients is drawn once, stratified at the natural prevalence (seed recorded). It is never used for training. The rest of the pool is the training pool.
- **Training sizes:** n = 40, 80, 160 and 320.
- **Event fraction:**
  - Primary: as in the original design, the training event fraction is clip(prevalence, 0.30, 0.60), so learning curves stay comparable across n.
  - Secondary, for calibration: natural prevalence at n = 160 and 320.
- **Disjoint draws.** For each outcome and n, draw up to R = 30 training samples that do not overlap each other or the test set. R is capped by the available events and non-events: R = min(30, ⌊E_train/e⌋, ⌊N_train/(n − e)⌋), where e is the number of events per draw. Expected R:

  | Outcome | n = 40 | n = 80 | n = 160 | n = 320 |
  |---|---|---|---|---|
  | All except below | 30 | 30 | 30 | 30 |
  | PhysioNet | 30 | about 28 | about 14 | about 7 |
  | NHANES CKD | 30 | 30 | about 22 | about 11 |
  | NHANES diabetes | 30 | 30 | about 22 | about 11 |
  | SUPPORT2 | 30 | 30 | about 28 | about 14 |

  Cells with R < 10 are reported but marked as secondary. The realized R is logged for every cell.

## 2. Unified modelling framework

**One implementation for every penalized model:**
- the same preprocessing;
- the same optimizer: L-BFGS-B, plus FISTA for the elastic-net variant;
- the same inner 4-fold stratified splits per draw;
- the same selection criterion: pooled inner out-of-fold AUC;
- the same α grid: {0.01, 0.03, 0.1, 0.3, 1, 3, 10}.

**Preprocessing**, fitted on each fitting partition (inner-training fold, or full outer-training sample for the final fit):
1. Median imputation from that partition.
2. Predictors with fewer than 10 observed values, or a standardized SD below 1e-8, are neutralized: the column is set to 0, its coefficient fixed at 0 and its prior removed. Predictor masks are determined inside each fitting partition.
3. Standardization by that partition's mean and SD.
4. Standardized values in validation and test transforms are winsorized at ±10.
5. Binary-predictor priors are converted to the standardized scale with the SD of the **fitting partition**, so inner-validation data are not used (Reviewer 3, Comment 7).

**Models:**

| # | Model | Prior weight w | Confidence exponent γ | Precision exponent δ | Notes |
|---|---|---|---|---|---|
| 1 | Ridge | 0 | 0 | 0 | exact no-prior control |
| 2 | Simple anchoring | {0, 0.5, 1, 2, 4} | 0 | 0 | |
| 3 | **Proposed model** | {0, 0.5, 1, 2, 4} | {0, 1, 2} | {0, 1} | primary |
| 4 | Confidence only | {0, 0.5, 1, 2, 4} | {0, 1, 2} | 0 | ablation |
| 5 | Precision only | {0, 0.5, 1, 2, 4} | 0 | {0, 1} | ablation |
| 6 | Precision weights, no prior mean | 0 | 0 | {0, 1} | ablation: LLM precision used only for differential shrinkage |
| 7 | Fixed Gaussian-prior MAP | — | — | — | penalty (1/2n) Σ (β_j − μ_j)²/s_j², no tuning; the AutoElicit / Gouk-and-Gao style Bayesian prior (Reviewer 3, Comment 1) |
| 8 | Anchored elastic net | {0, 0.5, 1, 2, 4} | 0 | 0 | ρ ∈ {0.5, 1}; development variant, now with shuffled control (Reviewer 3, Comment 12) |
| 9 | Shuffled priors, 5 permutations | as model | as model | as model | for models 2, 3, 4, 5 and 8; μ, c and s permuted together across predictors |
| 10 | Reference-informed anchoring | {0, 0.5, 1, 2, 4} | 0 | 0 | coefficients from the reference partition plus 30% noise, as before |
| 11 | LLM-Lasso-type | — | — | — | existing implementation, unified preprocessing |
| 12 | TabPFN 2.5 | — | — | — | n = 80 and 320; native missing-value handling; package version and **resolved checkpoint path** logged |
| 13 | scikit-learn ridge, original pipeline | — | — | — | bridge to the original results only |

Model 1 equals models 2–5 with w = 0 and γ = δ = 0, so the "no-prior" comparison is exact (Reviewer 2, Comment 5; Reviewer 3, Comments 3–4).

**Outputs per fit:**
- AUC, Brier score, log-loss, calibration intercept and slope;
- the standardized coefficient vector and the selected hyperparameters;
- optimizer convergence;
- the number of masked predictors, the maximum |z| and the share of predictions beyond 1e-6 or 1 − 1e-6.

**Probabilities from enriched training samples** are corrected with the prior-correction offset logit(π_pool) − logit(π_train). π_pool is taken from the training pool, never from test outcomes (Reviewer 3, Comment 15).

## 3. Statistical analysis

- **Main contrast:** ΔAUC = AUC(proposed) − AUC(ridge), paired on the same draw and the same fixed test set, per outcome and n. The same applies to every other model versus ridge and versus the proposed model.
- **Intervals** (Reviewer 1; Reviewer 2, Comment 4; Reviewer 3, Comment 11):
  - (a) draw-level t interval: training-sample (Monte Carlo) variability;
  - (b) two-level bootstrap, B = 2000: resample draws and test patients jointly. This gives patient-sampling uncertainty within the source population.

  Both are reported and labelled. Neither is a statement about new sites.
- **Pooling across outcomes:** a random-effects model with per-outcome standard errors from (b), DerSimonian–Laird τ², and a Hartung–Knapp t interval with k − 1 degrees of freedom. Reported separately for the development set (k = 7), the held-out set (k = 3) and all outcomes (k = 10). The width ÷ (2 × 1.96) conversion is no longer used.
- **Calibration** (natural-prevalence arm at n = 160 and 320, and corrected enriched arm): Brier score, log-loss, calibration intercept and slope, and calibration curves (loess, test set) for ridge, simple anchoring and the proposed model.

## 4. New elicitation round (Groq)

- **Panel:** `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`, with the same client, temperature and seeds scheme as scripts 14 and 19, and 20 prompts per model and outcome. If a model is no longer served, record this and stop; do not substitute without an amendment.
- **Prompt sets, for all 10 outcomes:**
  - **L1, corrected:**
    - a generic system prompt ("expert in clinical epidemiology and the medical literature"), with no vascular framing;
    - outcome wording aligned with the data: readmission is "any readmission within 30 days";
    - GUSTO-I with no claim about recording time;
    - otherwise identical to the original prompts (Reviewer 3, Comments 9–10).
  - **L2, adjusted effects:** L1 asking for mutually adjusted odds ratios (Reviewer 1, Comment 2; Reviewer 3, Comment 5).
  - **L3, paraphrased and blinded:** L1 with reworded variable labels, a randomized order and a minimal population description, without country or survey hints (Reviewer 3, Comment 13).
- **Contamination probes for the three held-out datasets:** dataset recognition from column headers, and row completion, using the method of script 20 (Reviewer 3, Comment 13).
- **Aggregation:** exactly as in the original method (two-stage mixture). The tables are frozen with checksums before any modelling.
- **Use:** run L1, L2 and L3 through models 2 and 3 at all n (secondary prior sources). Compare L1 with the original priors (agreement) and with gains; compare L2 with L1.
- **Security:** the API key is entered at run time and never written to disk or logs.

## 5. Literature priors (Reviewer 1, Comment 2; Reviewer 3, Comment 18)

- **GUSTO-I, literature priors:** adjusted odds ratios from risk models derived **outside** GUSTO-I, namely TIMI risk score for STEMI (InTIME II) and GRACE. Lee et al. 1995 is excluded because it was derived from GUSTO-I itself.
  - Mapping: each published OR → a log-OR per SD on our scale. Categorical thresholds are converted using the reference-partition distribution. When several sources disagree, they are pooled as a mixture.
  - Extraction is done by one author and checked independently by a second author.
  - Predictors with no published estimate receive no prior (target 0, w applies to the others).
- **NHANES diabetes, literature priors:** FINDRISC (Finnish cohort), not risk scores derived from NHANES. Same mapping rules.
- **Clinician-elicited priors are not available for this revision.** The clinical authors could not provide elicitation input. This is reported as a limitation in the response to Reviewer 3, Comment 18, and in the Discussion.
- **Use:** same framework (models 2 and 3), compared with LLM priors on the same draws and folds.

## 6. Prespecified descriptive questions

| ID | Question | Analysis |
|---|---|---|
| Q1 | How large is the gain of the proposed model and of simple anchoring over ridge, and how does it change with n (40 → 320)? | ΔAUC by n; per outcome and pooled |
| Q2 | Do the confidence and precision components add anything beyond simple anchoring? | models 3, 4, 5 versus 2 (paired); equivalence-style reporting with interval width |
| Q3 | Does the gain depend on correct predictor assignment? | models 2 and 3 versus their shuffled versions and versus ridge |
| Q4 | Do fixed (untuned) Bayesian priors help or harm? | model 7 versus ridge and versus model 3 |
| Q5 | Are elicited priors closer to marginal or to adjusted effects, and does prompting for adjusted effects change gains? | prior μ versus univariable and multivariable reference coefficients (reference partition); L2 versus L1 |
| Q6 | Do elicited confidence and precision track actual prior error? | Spearman(c_j, \|μ_j − β_ref,j\|) and Spearman(1/s_j, \|error\|), per outcome and pooled (Reviewer 3, Comment 6) |
| Q7 | Does prior quality relate to gain across outcomes? | Spearman over 10 outcomes (sign agreement, rank correlation with reference) |
| Q8 | Do anchored models give more stable and interpretable coefficients? | across draws: coefficient SD, sign-flip rate versus reference, mean \|β − β_ref\|, shift toward the prior λ_j = (β_anch − β_ridge)/(μ_j − β_ridge), prior–data conflict index \|β̂_ridge − μ_j\|/SE (Reviewer 3, Comment 17) |
| Q9 | Do literature-derived priors perform differently from LLM priors? | Section 5 sources versus LLM on the same draws (GUSTO-I, NHANES diabetes) |
| Q10 | Does the knowledge-boundary pattern hold in the carotid cohort? | Section 7 |
| Q11 | Is the published evidence on each predictor–outcome pair (literature density) related to elicited confidence, prior accuracy and gain? | Section 7a; across all 11 settings and within the carotid cohort |

## 7. Carotid cohort

- **Priors from the confirmation panel only:** pool gpt-oss-120b and Qwen3.8-27b from `results/14_prior_elicitation_llm` (no new calls).
  - Primary: all 40 prompts per model.
  - Sensitivity: the first 20 prompts per model, matching the public data.
- **Models:**
  - ridge, simple anchoring and the proposed model;
  - fixed Gaussian MAP;
  - 20 shuffled priors.

  All use the unified pipeline, the same 20 × 5-fold outer splits as before, and the 28-variable (primary) and 39-variable (secondary) sets.
- **Prior-weight sensitivity:** the grid is extended to {0, 0.5, 1, 2, 4, 8, 16}. Report the distribution of the selected weight.
- **Per-predictor table:** prior mean and confidence; ridge, anchored and cohort coefficients; bootstrap sign stability (B = 1000, the share of bootstraps with the same sign as the full-data estimate; "stable" if ≥ 80%).
- **Knowledge-boundary test:** the classification below is **fixed in this frozen plan, before per-predictor agreement between priors and cohort coefficients has been examined.** It was set by the authors without clinical review, relative to evidence on plaque echogenicity or composition, and this is disclosed. The literature-density measure in Section 7a provides an objective counterpart.
  - **A, direct evidence:** symptomatic, stroke, TIA, statin.
  - **B, general cardiovascular risk factors (indirect):** age, male sex, BMI, hypertension, diabetes, coronary disease, current smoker, pack-years, smoking years, eGFR, antiplatelet therapy, anticoagulant therapy, RAAS blocker, WBC.
  - **C, novel biomarkers and exposures:** blood cadmium, urine cadmium, serum calcium, urine calcium, MMP-2, MMP-9, TIMP-1, TIMP-2, IL-6, TNF; plus all 11 diet and lifestyle items in the 39-variable set.

  Compare across A/B/C: elicited confidence c_j, |μ_j|, interval width, and sign agreement with **stable** cohort signs. Also compare an agreement baseline: the sign agreement expected from bootstrap sign stability alone.

## 7a. Literature density (objective knowledge measure)

- **Source:** PubMed via NCBI E-utilities (esearch count only; only the query terms are sent). Publication dates up to 31 December 2024, approximately the training-data horizon of the elicitation models. The query date and counts are logged.
- **Carotid cohort:** for each of the 39 predictors, the query is `(<predictor terms>) AND carotid[tiab] AND plaque[tiab] AND (echogenicity[tiab] OR "gray-scale median"[tiab] OR "grey-scale median"[tiab] OR echolucent[tiab] OR echolucency[tiab] OR "plaque composition"[tiab] OR vulnerable[tiab] OR vulnerability[tiab])`.
- **Public outcomes:** for each predictor, the query is `(<predictor terms>) AND (<outcome terms>)` restricted to [tiab].
- **Term rule (mechanical):**
  - predictor terms are the variable's dictionary label plus listed synonyms, written into `literature_terms.csv`;
  - outcome terms are fixed per outcome, e.g., GUSTO-I: "myocardial infarction" AND (mortality OR death);
  - the file is frozen with a checksum **before** the counts are linked to any prior or result.
- **Analysis:**
  - Spearman correlations of log(1 + count) with elicited confidence c_j, prior–reference error, and sign agreement with stable reference or cohort signs, per setting and pooled;
  - the median literature density per setting (11 settings) compared with the setting-level gain and prior accuracy.
- **Interpretation:** descriptive. Literature density is a proxy for available knowledge, not a measure of what the LLMs were trained on.

## 8. Reproducibility (Reviewer 3, Comment 19)

- **Public repository** (GitHub, archived on Zenodo with a DOI) containing:
  - code;
  - this plan and its amendments;
  - prompts and raw LLM answers, and frozen prior tables;
  - the seeds file and an environment lock file (`pip freeze`);
  - dataset builders that download from the original sources;
  - aggregate results tables.
- **No patient-level data.** The carotid data stay available on request, subject to ethics approval.
- **Manifests** record the package versions for every run, including the post hoc runs, and the TabPFN checkpoint path. The TabPFN licence terms are stated in the paper.

## 9. Order and compute

1. Freeze this plan.
2. Implement the unified runner, with unit tests:
   - ridge equals the w = 0 special case;
   - masks and scaling are confined to the fitting partition;
   - draws are disjoint;
   - the test set is never used for fitting or for probability correction.
3. Run a timing pilot on one outcome and n.
4. Full run: development and held-out outcomes, all n.
5. Run the new elicitation round (Section 4), then the secondary prior-source runs.
6. Extract the literature priors (Section 5) and freeze the literature-density terms (Section 7a), then run them.
7. Run the carotid analyses (Section 7) and the literature-density analyses (Section 7a).
8. Produce the figures and tables, rewrite the manuscript in red, and write the response letter.

## Freeze record

Frozen on 26 November 2026 after approval by the corresponding author (K.S.). No analysis in this plan had been run, and per-predictor carotid agreement had not been examined. The SHA-256 of this file is stored in `Revision_analysis_plan_2026-11-26.sha256` and in `publication/.context/STATE.md`. The file is set read-only; changes are made only through dated amendments recorded in a separate file, `Revision_analysis_plan_amendments.md`.

## Amendments

See `Revision_analysis_plan_amendments.md` (none at freeze).
