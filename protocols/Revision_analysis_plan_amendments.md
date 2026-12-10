# Amendments to the revision analysis plan (frozen 26 November 2026)

Each amendment records the date, what changed, why, and whether any result related to the change had been seen.

## Amendment 1 — 26 November 2026 (literature priors, Section 5)

- **What:**
  - (a) The full texts of TIMI-STEMI (Morrow et al., Circulation 2000) and FINDRISC (Lindström & Tuomilehto, Diabetes Care 2003) could not be retrieved automatically: the publisher sites returned HTTP 403, and neither paper is in PMC or Europe PMC. Their table values will be extracted only from PDFs supplied by the authors through institutional access. Until then, GUSTO-I literature priors use **GRACE only** (Granger et al., Arch Intern Med 2003; PMID 14581255; derived independently of GUSTO-I). The odds ratios are verified in the PubMed abstract: age 1.7 per 10 years; Killip class 2.0 per class; systolic blood pressure 1.4 per 20 mmHg decrease; heart rate 1.3 per 30 beats/min increase.
  - (b) An additional prior source, **LLM priors restricted to the variables that have a literature estimate** (other variables: mean 0). It separates the quality of the source from the number of variables covered.
  - (c) Representation used for all literature sources:
    - published per-unit odds ratios are converted to per-SD values using the reference-partition SD;
    - Killip class II/III/IV versus I is taken as 2.0^1, 2.0^2, 2.0^3 (the published per-class OR);
    - every variable gets log_or_sd = 0.3 (equal precision), and p_nonnull = 1 for variables with an estimate and 0.01 for those without (mean 0).

    With equal confidence and precision, the proposed model reduces to simple anchoring for these sources, so model 2 is their main comparison.
- **Why:** the plan's sources could not be read without institutional access. The restricted LLM source is needed for a fair comparison.
- **Results seen:**
  - The two-draw timing pilot of plan step 3 (GUSTO-I, n = 80, scratch output) had been viewed, including per-draw AUCs of the LLM-prior models.
  - No literature-prior results existed.
  - No other unified-run or elicitation results had been examined; only the count of completed cells was checked.
  - The per-setting median PubMed counts (Section 7a) had been viewed; they are not linked to any prior or result.

## Amendment 2 — 27 November 2026 (access route for the new elicitation, Section 4)

- **What:**
  - (a) The new elicitation (L1_corrected, L2_adjusted, L3_blinded) continues through **OpenRouter** (OpenAI-compatible API), with each model **pinned to a single provider with fallbacks disabled** (`provider.order = [slug]`, `allow_fallbacks = false`, `require_parameters = true`):
    - `openai/gpt-oss-120b` → **Groq**, the same provider as before. The 66 answers already obtained directly from Groq are kept.
    - `qwen/qwen3.8-27b` → **Alibaba**, the model's developer. Groq is not among OpenRouter's providers for this model. All 600 Qwen prompts are asked again on Alibaba, so that every Qwen prior comes from one provider. The 53 answers obtained earlier from Groq are kept apart in `raw_answers_groq_superseded/` and are used only for a provider-sensitivity comparison on the same prompts. They do not enter any prior.
  - (b) Unchanged:
    - the models, prompts, system prompt, temperature 0.8, maximum 4096 output tokens and seeds;
    - JSON mode;
    - low reasoning effort for gpt-oss;
    - default reasoning for Qwen;
    - parsing and aggregation.
  - (c) Each saved answer records the backend and the provider that actually answered. An answer from any other provider is flagged in the log.
  - (d) The script's own tokens-per-minute pacing is raised from 5,500 to 60,000. This affects request timing only.
  - (e) The quantization used by the Groq and Alibaba endpoints is not published by OpenRouter (listed as "unknown"). This is stated as a limitation.
- **Why:**
  - The Groq free tier stopped both models at its daily limit of about 200,000 tokens after 66 (gpt-oss) and 53 (Qwen) of 600 answers each.
  - Groq Developer-tier upgrades were "temporarily unavailable due to high demand" (27 November 2026).
  - At the free-tier rate the elicitation would have taken about 12 more days.
- **Results seen:**
  - All unified-run results with the **original** priors had been examined by this date (`revision/Revision_results_summary_2026-11-27.md`), as had the carotid results.
  - The partial new-elicitation answers had been inspected only for token usage, finish reasons and parse success. No prior table from L1–L3 had been aggregated or viewed.
  - Nothing has been run with the L1–L3 priors.

## Amendment 3 — 27 November 2026 (Qwen reasoning mode on Alibaba)

- **What:** `qwen/qwen3.8-27b` on Alibaba (through OpenRouter) is called with reasoning disabled (`reasoning.enabled = false`). Nothing else changes.
  - The 28 answers obtained on Alibaba with its default thinking mode (27 November, 03:57–06:15) are kept in `raw_answers_alibaba_thinking_superseded/`. They do not enter any prior.
  - Every answer now logs its reasoning-token count. A warning is raised if a Qwen answer uses more than 300 reasoning tokens.
- **Why:**
  - **On Groq:** Qwen produced no hidden reasoning. The median was 2,309 completion tokens, all of them the visible JSON answer (median 6,613 characters), and there were no `<think>` blocks. This holds for the original elicitation (scripts 14 and 19) and for the 53 superseded L1 answers.
  - **On Alibaba:** the default is a thinking mode. The median was 20,067 reasoning tokens per answer (22,105 completion tokens in total), about 5.5 minutes and US$0.059 per answer, so about 57 h and US$35 for the 600 prompts.
  - **Conclusion:** disabling reasoning reproduces the condition under which every earlier Qwen prior was obtained. Keeping the thinking mode would have changed the model's behaviour between the original and the new elicitation.
- **Results seen:** the 28 superseded answers were inspected only for provider, finish reason, token counts, cost and parse success. No prior table was built from them or viewed. Otherwise as in Amendment 2.

## Amendment 4 — 27 November 2026 (provider comparison not pursued)

- **What:** the provider-sensitivity comparison mentioned in Amendment 2(a) is not part of the analysis and is not reported. A correlation of Qwen L1 prior means between the superseded answers and the new answers was computed once on 27 November (Spearman 0.94–0.98) and then discarded with its output file. The superseded answers do not enter any prior or analysis.
- **Why:** decision of the corresponding author; the comparison does not address any reviewer comment or prespecified question.
- **Results seen:** the correlation above. No L1–L3 modelling result had been seen.

## Amendment 5 — 28 November 2026 (carotid coefficient stability; correction to Amendment 1)

- **What:**
  - (a) Post hoc script `39_revision_carotid_coef_stability.py` refits ridge, simple anchoring and the proposed model in exactly the same outer and inner folds of the carotid cohort as script 36 (same seeds and priors, all 40 prompts) and saves the coefficients of the 100 outer-fold fits, aggregated per predictor: mean, SD and share of fits with the sign of the full-cohort coefficient. Table S14 now reports these fold-level coefficients instead of single fits on the full cohort. As a check, the out-of-fold AUCs were recomputed and matched script 36 exactly.
  - (b) Correction to Amendment 1(c): for the literature sources the proposed model does not reduce exactly to simple anchoring, because the precision weights still differ between predictors: the common log_or_sd of 0.3 is converted to the standardized scale with the partition SD for binary predictors, so the precision exponent δ changes the penalty weights. The confidence exponent γ has no effect, since the confidence is 1 for every predictor with a literature estimate and the prior mean is 0 for the others. Simple anchoring remains the main comparison for these sources, as stated in Amendment 1.
  - (c) The shift ratio λ_j and the prior–data conflict index of Q8 are not computed; the reasons are given in Supplementary Section S1.
- **Why:** an independent audit of the revision found that the caption of the carotid predictor table described fold means while the table showed full-cohort fits, and that Reviewer 3, Comment 16 asks for the stability of the ridge and anchored coefficients across samples.
- **Results seen:** all results of the revision, including the carotid results of script 36.

## Amendment 6 — 1 December 2026 (second round of review: dependent outcomes, outcome-level support, calibration)

- **Change:** post hoc script `40_revision_round2.py` reads the saved outcome-level results of script 35 (no refitting) and computes:
  - (a) the random-effects pooling of script 35 (DerSimonian–Laird, Hartung–Knapp) for each of the four combinations that keep one outcome from each of the IST and NHANES 2015–2018 cohorts (k = 8), for proposed − ridge, simple − ridge and fixed Gaussian prior − ridge, in both arms;
  - (b) for each training size, the number of outcomes whose two-level bootstrap 95% interval lies above zero, includes zero or lies below zero;
  - (c) in each arm and training size, the number of outcomes in which simple anchoring, the proposed model or the fixed Gaussian prior had a higher median Brier score or log-loss than ridge, and the median calibration slope.
  As a check, the all-outcome pooling reproduces the saved estimates of script 35 (maximum difference 2 × 10⁻¹⁰).
- **Why:** the second-round review asked for a sensitivity analysis with one outcome per source cohort, for outcome-level intervals to be distinguished from point estimates, and for calibration in the primary small-sample setting to be summarised.
- **Results seen:** all results of the revision and the second-round reviews.
