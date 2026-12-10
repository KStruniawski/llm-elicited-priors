# Public clinical benchmark for LLM-elicited priors at n = 80: datasets, pipeline and experimental set-up

Written 20 October 2026. Written for: the study team, to decide whether to run the experiment that decides whether Article 3 becomes a methods paper.
Status: plan only; the dataset profiling (script 17) is done, everything else is proposed.

## Status (20 October 2026)

Approved by the study lead on 20 October 2026, with two additions: a memorisation experiment before the benchmark (script 20), and the two NHANES-derived outcomes (included).
All scripts 17-23 are written and tested offline on invented answers; no LLM call and no benchmark on real priors has been run yet.

| Step | Script | State |
|---|---|---|
| Candidate profiling | 17 | done |
| Dataset build (7 outcomes, dictionaries, reference/pool split, checksums) | 18 | done: `results/18_public_datasets/` |
| Memorisation probe on the Groq models | 20 | **done (20 Oct 2026)**: no verbatim memorisation for any dataset or model (0 exact row matches, LLM field match at or below the simple guessers, negative controls clean); BRFSS and the readmission data are recognised by name from the header, IST and SUPPORT2 are not. Least-known set for G6.4: IST (both outcomes), SUPPORT2, NHANES CKD, NHANES hypertension |
| Prior elicitation for the 7 outcomes | 19 | written, tested; **needs the user to run it** |
| Prior elicitation | 19 | **done**: 280 answers, tables frozen 22 Oct 14:15 |
| Benchmark (draws x methods) | 21 | **done** (22 Oct): 7 outcomes x 3 sizes x 30 draws |
| Analysis and gate G6 | 22 | **done: G6 not met, narrowly** (pooled +0.018 AUC against +0.02; beats shuffled priors in 7/7; see `Public_benchmark_report.md`) |
| Figures | 23 | done (P9-P11) |

Changes made while implementing, to be confirmed by the team:
- G6.2 was written for 5 outcomes ("4 of 5"); with 7 outcomes it is implemented as the same proportion: at least 80% of outcomes (6 of 7).
- The prior panel for the public datasets is two models (gpt-oss-120b and qwen3.8-27b), not three.
- Prompts describe the population generically and never name the study, to avoid cueing the LLM to recall published results.
- The memorisation probe classifies each dataset as "likely memorised", "possible" or "no evidence" by pre-specified rules (see the script header); the NHANES-derived tables, which cannot have been memorised, serve as the probe's own negative control.

## 1. The question and what the experiment can decide

**Question.** When a model is trained on only 80 patients, do priors elicited from LLMs (from variable names alone) improve out-of-sample AUC over ridge regression, and is the gain due to the *content* of the priors (not their mere presence)?

**Why this experiment.** On our carotid cohort the answer was no (Pilot2_P5_report.md). That cohort has a weak signal and weakly studied biomarkers, and 80 patients cannot show small differences. On public datasets with thousands of patients, each draw of 80 patients can be scored on a large held-out set, so a difference of 0.01–0.02 AUC can be measured. The experiment therefore shows whether the idea works anywhere, and where it stops working.

**Outcome of the experiment.**

| Result | Decision |
|---|---|
| Priors help clearly, beat their shuffled controls, and the gain survives in the least-memorised datasets | A methods paper is worthwhile: "when do LLM priors help small clinical models", with the carotid cohort as a contrasting case |
| Gain only on well-known, possibly memorised datasets, or no better than shuffled priors | Shelve Article 3; put the leakage lesson into Article 2 |
| Priors never help | Shelve; write up nothing beyond a note |

My expectation, stated before any run: small gains (0.01–0.03 AUC) on the strong-signal datasets, near zero on weak-signal ones. Whether that is a paper depends on the controls, not on the size of the gain.

## 2. Candidate datasets

### 2.1 Selection rules (written before looking at any prior result)

1. Binary clinical outcome; at least 1,000 patients with at least 200 events (so that a draw of 80 leaves a large, precise test set).
2. Open download without registration or data-use agreement; licence that allows research use (to be confirmed for each on its page before publication).
3. Predictors are baseline patient variables with names that carry clinical meaning (so that an LLM can have a view); at most 40 predictor columns after encoding.
4. No pre-computed risk scores, treatment allocations, post-baseline variables or identifiers among the predictors.
5. A spread of signal strength and of "how well known" the dataset is, because memorisation is the main threat to validity.

### 2.2 Datasets verified so far (downloaded and profiled on 20 October 2026; `results/17_public_candidates/profile.csv`)

| Dataset (source) | n | Events | Predictor columns | AUC, ridge, full data | AUC, ridge, n = 80 (20 draws) | Regime | Memorisation risk |
|---|---|---|---|---|---|---|---|
| **International Stroke Trial**: death within 6 months (Edinburgh DataShare) | 19,279 | 4,369 (23%) | 32 | 0.80 | 0.73 | Moderate; vascular domain, close to ours | Low (little used in ML) |
| **International Stroke Trial**: death within 14 days | 19,410 | 2,034 (10%) | 32 | 0.81 | 0.69 | Moderate | Low |
| **SUPPORT2**: hospital death (UCI 880) | 9,105 | 2,360 (26%) | 37 | 0.80 | 0.70 | Moderate; rich physiology and diagnosis group | Medium (well known in biostatistics) |
| **BRFSS diabetes indicators** (UCI 891) | 253,680 | 35,346 (14%) | 21 | 0.82 | 0.76 | Strong; lifestyle and history | High (very popular on Kaggle) |
| **Hospital readmission within 30 days** (UCI 296) | 101,766 | 11,357 (11%) | 78 (to be reduced) | 0.66 | 0.54 | Weak; the closest to our weak-signal regime | Medium to high |

Notes:
- The five outcomes span the range from "n = 80 is hopeless" (readmission: 0.54) to "n = 80 is nearly enough" (BRFSS: 0.76). Our cohort sits in the middle (honest AUC about 0.62–0.68 at n = 80).
- IST is the best fit for the story: a vascular outcome, a large trial with open data and baseline variables whose effect directions are well established (age, consciousness level, neurological deficits). It is also the least likely to be memorised.
- IST contains randomised treatments (aspirin, heparin); these are excluded from the predictors. Its two outcomes come from the same patients, so they count as one dataset in the meta-analysis (the two are reported separately).
- UCI metadata lists no licence; UCI datasets are normally CC BY 4.0, but the licence has to be read on each dataset page before publication.

### 2.3 Reserve candidates (checked reachable, not yet profiled)

| Dataset | Why reserved |
|---|---|
| **NHANES (CDC) with engineered outcomes**, for example chronic kidney disease (eGFR < 60 or albuminuria), hypertension, diabetes | Very large, public domain, no memorisation possible because the outcomes are ours; costs work: merging several files, and predictors must not contain the variables that define the outcome. The download works without registration |
| **GUSTO-I** (hbiostat.org, 30-day mortality after myocardial infarction) | Classic prediction-modelling dataset in cardiology; file is an R data file, so needs a small reader |
| **Myocardial infarction complications** (UCI 579; 1,700 patients, 111 variables) | Cryptic Russian-derived variable names; priors would need a hand-made dictionary |
| **PhysioNet 2012 ICU mortality** | Open, but time series must be summarised first |
| Small classics (heart disease, chronic kidney disease, liver patients, heart failure, 300–600 patients) | Too small for a large test set; usable only as extra descriptive cases |

### 2.4 Proposed set

**Primary (four datasets, five outcomes):** IST (two outcomes), SUPPORT2, BRFSS diabetes, hospital readmission.
**Added if time allows:** NHANES-derived CKD and hypertension, which give two genuinely unseen datasets and are the strongest control against memorisation.

## 3. Experimental design

### 3.1 Data handling (one script, `18_public_datasets_build.py`)

- For each dataset: a fixed predictor list of at most 40 encoded columns, each with a human-readable label, unit and type (binary, ordinal or continuous). Categorical variables with many levels are collapsed or dropped; this is recorded in a dictionary file and fixed before any model is run.
- A random 20% "reference split" is set aside. It is used only to compute *oracle priors* (the coefficients a perfect expert would know). The remaining 80% is the pool from which training draws and test sets come, so the oracle never sees the test patients.

### 3.2 Training draws

- Training sizes n = 80 (primary), 40 and 160 (secondary). 30 independent stratified draws per dataset and size.
- Training prevalence: the dataset's own, clipped to the range 30–60%, so that every training set has at least 24 events; the test set uses the natural prevalence. AUC is not affected by the prevalence of the test set; calibration is secondary.
- Test set: all remaining patients of the pool, at most 20,000 (standard error of the AUC below 0.005).
- Same draws and the same inner folds for every method (paired comparison).

### 3.3 Methods (all inside one cross-validation framework, hyper-parameters tuned on the training draw only)

| Code | Method | Role |
|---|---|---|
| M0 | Ridge, penalty tuned on inner AUC | **Primary comparator** |
| M1 | Ridge, penalty tuned on log-loss | Shows the tuning-criterion effect found in P5 |
| M2 | Elastic net, tuned on AUC | Sparse comparator |
| M3 | TabPFN-2.5 (default) | Foundation-model comparator |
| M4 | Average of M0 and M3 | Ensemble comparator |
| M5 | Univariable screening k = 5 inside the training draw, then ridge | Honest version of outcome-informed selection |
| **M6** | **Anchored ridge with the pooled LLM prior**; prior weight w in {0, 0.5, 1, 2, 4} and penalty tuned on inner AUC | **Method under test** (w up to 4 because LLM priors are small, as seen in P5) |
| M7 | Anchored ridge with sign-only LLM prior (fixed magnitude) | Robustness to the size of the prior |
| M8 | Anchored ridge with shuffled LLM prior (5 random assignments of the prior values to variables per draw) | **Key negative control: content versus mere presence** |
| M9 | Anchored ridge with the oracle prior (coefficients from the reference split, with noise) | Ceiling: what a perfect expert would give |
| M10 | LLM-Lasso-type weights: adaptive lasso with penalty factors from the LLM's "probability that an association exists" | Published competitor idea (Zhang, Tibshirani et al. 2025) |

M6–M8 are implemented already (`anchor_methods.py`; the weight grid needs extending to w = 2 and 4).

### 3.4 Elicitation of priors for each public dataset

- Same procedure as for the cohort (script 14, generalised so that the variable list, the population description and the outcome definition come from the dataset dictionary): 3 Groq models (gpt-oss-120b, gpt-oss-20b, qwen3.8-27b), 20 paraphrased prompts each, all variables in one request, odds ratio with 80% interval, pooled as a mixture.
- Prompts contain only variable labels, units, a one-sentence description of the population and the outcome. **No data, no dataset name.**
- **Freeze rule:** the prior tables are written and checksummed before any benchmark run touches an outcome.
- Load: 5 outcomes × 3 models × 20 prompts = 300 requests, about 5 hours of Groq time (each request is about 5,000 tokens and the free tier allows about one per minute per model); the runner resumes automatically if a daily limit stops it.

### 3.5 Controls against the main threats

| Threat | Control |
|---|---|
| **Memorisation of the datasets by the LLMs** | (a) A memorisation test on each dataset (feature-name completion and row completion on the first rows, after Bordt et al., COLM 2024; simple version implemented with the Groq models); (b) datasets of different familiarity; (c) the result must hold in IST and NHANES-derived outcomes, which are the least likely to be memorised |
| **Priors that help only because any prior regularises** | M8: shuffled priors with the same values |
| **Unfair comparison** | Every model tuned on the same criterion (AUC) on the same inner folds; M1 shows what log-loss tuning costs |
| **Winning by luck** | 30 draws per cell, a random-effects meta-analysis across datasets, results reported per dataset |
| **Prior that is just wrong** | Accuracy of the pooled prior against the oracle coefficients (sign agreement and rank correlation) per dataset, compared with the carotid cohort (sign agreement 54%, Spearman 0.27) |

### 3.6 Endpoints and statistics

- **Primary:** within each dataset the paired difference in AUC between M6 and M0 (mean over 30 draws, bootstrap interval over draws), then a random-effects meta-analysis across datasets (DerSimonian–Laird).
- **Secondary:** M6 − M8 (content of the prior); M6 − M9 (share of the achievable gain); M6 − M3/M4/M5/M10; calibration slope and Brier score after a common recalibration; results at n = 40 and 160; the relation of the gain to dataset signal strength and to LLM-prior accuracy.
- **Exploratory only:** differences between the three LLMs; prompt variants; the effect of the number of paraphrases.

### 3.7 Gate G6 (fixed before running)

| Condition | Threshold |
|---|---|
| G6.1 Primary | Meta-analytic mean AUC gain of M6 over M0 at n = 80 of at least +0.02, with the 95% interval excluding zero |
| G6.2 Content of the prior | M6 beats M8 by at least 0.01 AUC in at least 4 of the 5 outcomes |
| G6.3 Safety | No outcome where M6 is more than 0.01 below M0 |
| G6.4 Memorisation | G6.1 and G6.2 also hold when only the least-known outcomes are analysed. *Refined on 20 October 2026 after the probe and before any benchmark result:* an outcome counts as least known only if (a) the probe shows no verbatim memorisation for any model and (b) no model recognised the dataset from its header; the NHANES-derived outcomes (our own definitions) always count. On the interim probe results this is IST and SUPPORT2 plus the two NHANES outcomes; BRFSS and readmission were recognised by name |
| G6.5 (descriptive) | The prior's rank correlation with the oracle coefficients, reported per dataset; no threshold |

All four must hold for "go". If G6.1–G6.3 hold but G6.4 fails, the gain is probably memorisation and the answer is "shelve".

## 4. Pipeline and scripts

| Script | Content | Compute |
|---|---|---|
| `17_profile_public_candidates.py` | **Done.** Downloads and profiles the candidates | 3 min |
| `18_public_datasets_build.py` | Predictor lists and dictionaries, reference/pool split, frozen cleaned files with checksums | minutes |
| `19_public_prior_elicitation.py` | Generalised version of script 14: per-dataset prompts and Groq runs, resumable | about 5 h of Groq time |
| `20_public_memorisation_probe.py` | Feature- and row-completion tests on each dataset | about 30 min of Groq time |
| `21_public_benchmark_runner.py` | Draws × methods M0–M10, test-set AUC; checkpoints per dataset and size | 2–4 h on this Mac (TabPFN fits are the slowest part) |
| `22_public_analysis.py` | Paired differences, meta-analysis, gate G6, tables | minutes |
| `23_public_figures.py` | Per-dataset forest plot, gain versus signal strength, prior accuracy | seconds |

Practical rules from the earlier pilots: run the heavy jobs one after the other (running two at once slowed one of them from 1 hour to 4 hours); keep the API key in the environment only; write results into descriptive folders; do not edit frozen prior files.

## 5. Timeline (about 3 weeks, part-time)

| Week | Work |
|---|---|
| 1 | Dictionaries and builds (script 18); extend the weight grid; generalise the elicitation script; start the Groq runs; memorisation probe |
| 2 | Freeze priors; benchmark runs (script 21) at n = 80, then 40 and 160; NHANES-derived outcomes if wanted |
| 3 | Analysis, gate G6, figures, short report; decision meeting |

## 6. Risks

| Risk | Mitigation |
|---|---|
| Groq limits or model changes interrupt the elicitation | Resumable runner; record the model identifier and date for every answer; the three models are all open-weight, so the run could be repeated locally |
| LLMs have memorised BRFSS or SUPPORT2 | Memorisation probe; require the effect in IST and NHANES-derived data |
| High-cardinality categorical predictors make prompts unwieldy | Collapse or drop levels in the dictionary (fixed in advance) |
| No gain anywhere | The result is informative: the idea does not work, and the project stops with a clear answer |
| Gain on public data, none on our cohort | This is not a contradiction: it would indicate that priors help where the domain knowledge is established; the cohort's weakly studied biomarkers are a hard case. That contrast is what a paper would be about |
| Time | Everything except the Groq runs fits on this Mac; the benchmark is the only long computation |

## 7. Decisions needed

1. Approve the dataset set (IST, SUPPORT2, BRFSS, readmission; NHANES-derived optional) and the gate G6.
2. Whether to add the two NHANES-derived outcomes (more work, much stronger against the memorisation criticism).
3. Whether to proceed with scripts 18–23 now.
