# Pipeline paper: development and confirmation protocol

Written 22 October 2026, **before any model has been fitted to a confirmation dataset**. The file is checksummed and frozen (see the end) before the confirmation runs.
Written for: the study team and, later, as the pre-specification cited in the paper.

## 1. Aim

Show whether prior-anchored regression with LLM-elicited priors improves on ridge regression for clinical prediction with 40–80 training patients, how large the gain is,
and under which conditions; with the carotid cohort as a worked example in which the method is expected not to help.

## 2. Two phases, kept apart

| Phase | Data | Purpose | May be re-used? |
|---|---|---|---|
| **Development** | 7 public outcomes (`results/18_public_datasets/`): stroke death at 14 days and at 6 months (IST), SUPPORT2 hospital death, BRFSS diabetes, 30-day readmission, NHANES 2015–2018 kidney disease and hypertension | Choose the method and the prior source, by pre-declared rules | Yes, until the pipeline is frozen |
| **Confirmation** | 3 fresh public outcomes (`results/26_confirmation_datasets/`): GUSTO-I 30-day death after myocardial infarction; PhysioNet 2012 in-hospital ICU death; NHANES 2011–2014 diabetes | Test the frozen pipeline once | **No.** Used once; the result is reported whatever it is |
| **Application** | Carotid cohort (n = 80) | One run of the frozen pipeline | Once |

The confirmation datasets have been *built* (counts and prevalence are known) but no model, prior or elicitation has been run on them.

## 3. What was decided on the development set (already done)

Variants declared before the run (script 25): M6 baseline anchored ridge; V1 confidence-weighted; V2 precision-weighted; V12 both; V5 anchored elastic net.
Selection rule declared before the run: highest pooled gain over ridge at n = 80 among variants with no outcome more than 0.01 below ridge and a gain over their own shuffled-prior control of at least 0.01.

Result (Groq panel priors; `results/25_public_dev_variants/groq_baseline/selection.json`), pooled gain over ridge at n = 80 (95% interval) and at n = 40:

| Variant | n = 80 | n = 40 | Worst outcome at n = 80 |
|---|---|---|---|
| M6 baseline | +0.0179 (0.0089, 0.0269) | +0.0330 | +0.0056 |
| V1 confidence-weighted | +0.0225 (0.0135, 0.0316) | +0.0375 | +0.0095 |
| V2 precision-weighted | +0.0205 (0.0114, 0.0296) | +0.0332 | +0.0078 |
| **V12 confidence- and precision-weighted** | **+0.0239 (0.0153, 0.0326)** | **+0.0367** | **+0.0114** |
| V5 anchored elastic net | +0.0140 (0.0031, 0.0249) | +0.0262 | −0.0020 |

**Method chosen by the rule: V12.** Its advantage over the baseline is small (+0.006 at n = 80), and it was chosen among five, so its true advantage is probably smaller than measured (selection optimism). This is the reason for the confirmation phase.

## 4. The prior source (decided 25 October 2026)

Candidate prior tables, each used with method V12: (a) Groq panel baseline prompt; (b) local panel baseline prompt; (c) local panel "adjusted effects" prompt; (d) Groq and local baseline answers pooled.
Rule, same as above: highest pooled gain over ridge at n = 80 among sources with no outcome more than 0.01 below ridge and a gain over the shuffled control of at least 0.01; ties (difference below 0.003) go to the source with the fewer models and the simpler prompt.

The local panel (gemma3:27b, gpt-oss:20b, mistral-small:24b, qwen3:32b; 12 prompts per model and prompt set; 672 valid answers elicited 24–25 October 2026 on the RTX 4090 machine) was ingested into `results/24_local_panel/` and the three new sources were compared on the seven development outcomes with identical draws (`results/25_public_dev_variants/<source>/selection.json`), V12 pooled gain over ridge at n = 80 (95% interval), worst outcome, gain over the shuffled control:

| Prior source | n = 80 | Worst outcome | Over shuffled |
|---|---|---|---|
| **(a) Groq panel baseline** | **+0.0239 (0.0153, 0.0326)** | **+0.0114** | **+0.0325** |
| (d) Groq and local pooled | +0.0187 (0.0087, 0.0286) | +0.0040 | +0.0276 |
| (b) local panel baseline | +0.0149 (0.0039, 0.0259) | −0.0001 | +0.0245 |
| (c) local panel adjusted | +0.0133 (0.0046, 0.0221) | +0.0014 | +0.0225 |

All four sources pass the gates; the Groq panel leads the runner-up by 0.0052, above the 0.003 tie margin.
**Prior source chosen by the rule: (a) the Groq panel baseline prompt.** The local panel is kept as a reported sensitivity comparison on the development set, not used in confirmation.

## 5. Confirmation: what will be run and what counts

After the freeze: elicit priors for the 3 confirmation outcomes with the chosen panel and prompt (no variants, no re-runs), run script 21-type draws (30 per outcome at n = 40 and n = 80, test sets of up to 6,000 patients) for ridge, the chosen pipeline, its shuffled-prior control (5 shuffles), TabPFN-2.5, screening, and the oracle prior (ceiling).

**Primary success criterion (all four must hold):**
1. The mean of the three outcome-level gains over ridge at n = 80 is at least **+0.015 AUC**.
2. The 95% bootstrap interval (resampling draws within outcomes) of that mean excludes zero.
3. In at least two of the three outcomes the interval over draws of the gain excludes zero.
4. No outcome is more than 0.01 AUC below ridge.

**Secondary criteria (reported, not used to decide):** mean gain at n = 40 at least +0.02; gain over the shuffled control at least +0.01 in at least two outcomes; share of the oracle gain reached; comparison with TabPFN-2.5 and screening; a random-effects pooling over the three outcomes (reported with its wide interval).
With only three outcomes a random-effects interval cannot serve as the criterion; the criteria above deliberately rely on the point estimate and the draw-level uncertainty, and the paper says so.

**What happens afterwards:** criteria met → "confirmed gain of a small size". Not met → the paper reports the confirmation as not met, states the development-set gain as exploratory, and does not change anything. No threshold, outcome, variant or prior source is altered after the confirmation results are seen.

## 6. Carotid cohort application

One run, after the freeze: the frozen pipeline against ridge, with the same nested repeated validation as the earlier pilots, a permuted-outcome control, the LLM prior audit (agreement of priors with the cohort's own associations), and no further tuning. The expected result is no gain; either way it is reported.

## 7. Reporting commitments

Report every variant tried on the development set (not only the winner), the seven development outcomes individually, the failed gate G6.1 of the earlier benchmark, the shuffled-prior and oracle controls, the dependence on training size, the memorisation and recognition results, the LLM panel (models, prompts, dates), and all deviations from this protocol. TRIPOD+AI and PROBAST+AI checklists are completed at the end.

## 8. Timeline (target submission to the *Diagnostics* special issue by 31 January 2027)

| Dates | Step |
|---|---|
| to 10 Nov | Local panel on the GPU machine (if available); development prior-source selection |
| by 12 Nov | Freeze the pipeline: code, prior source, protocol checksums |
| 12–20 Nov | Confirmation elicitation (Groq limits: about 1–2 days per panel) and confirmation runs |
| 20–27 Nov | Carotid cohort application |
| Dec | Writing, figures, checklists |
| by mid-Jan | Internal review, submission |

## 9. Freeze record

Frozen 25 October 2026, before confirmation elicitation and runs. SHA-256 of this file refers to the version *before this section was completed* (a file cannot contain its own hash); the prior-table checksums were appended after elicitation and before any confirmation run, which changed the file hash again — the elicitation freeze file `results/26_confirmation_elicitation/prior_tables_FROZEN_checksums.txt` is the authoritative record for the prior tables.

```
f1c14dbb8569fd85b8325838ddbe6361219e814f054406482be7cb9e63c1fd05  docs/Confirmation_protocol.md (version before this section was completed)

CODE
6498ddbe8f9624e8e3591f6de5682d466647afc8be33aa8c18e713187ca9560e  codes/21_public_benchmark_runner.py
49b875c3ccb68606aaaab539deba30196e9d1505514d8e899b2c4c11de6f231c  codes/25_public_dev_variants.py
bb2241e31f750d8f562cc4f187c914c1ef21f6132ec469a2ae86fb1a23831d4c  codes/anchor_methods.py
100da5443c1a2a73be2daf3fd998b8f16328e52f5720c16788bfa4bee37038b4  codes/common.py
3abdbc2bcbb97d8d54a02c6fa8c85d57bdcc42e7e6a35a8e64fc96e6ec25f16a  codes/19_public_prior_elicitation.py
8e71ae9ded58532b8f6f76ca09a34dcaee899f95ae85d29e8cc9289da4f269c6  codes/26_confirmation_datasets_build.py
77edc9b965ff23fb08343c48fc10d367c3446555d58f3dc02be5c749aab52275  codes/27_confirmation_analysis.py

CONFIRMATION DATASETS (copy of results/26_confirmation_datasets/checksums.txt)
8a8b902f20e437412a19bdb5f22fa4315c4ae8c15d6399cb27be0e3cf662c4ce  gusto_death_30d/pool.csv.gz
57f868d53fba7c8ad5ed3cbcd7173a031c2774e943722de5ad2aefad1efbda44  gusto_death_30d/reference.csv.gz
bee611e2085adec86f4bf7c814640b075e90f48017a534c88b10bd6a631f7528  gusto_death_30d/dictionary.csv
0baadd2c444fb9477b4942b677d9191dcb3bcaf2d4e425c96b60777ddd48a005  gusto_death_30d/spec.json
fabf1b6066862ac2065fda3d93ea3c81f98a430591d8689d3da952d0a44f2669  physionet2012_death/pool.csv.gz
f41c5c2d24c70ed817c1a50634a4e5b3b60537821667b05b60e9543962be0054  physionet2012_death/reference.csv.gz
d6dc840e9c0e375d8fbc4f28c15e4b01f0d9c7c582342a7f681e0aba9f80e94e  physionet2012_death/dictionary.csv
4f8f94c5e3448d58df8390efdc9ae258da9c9026cf7d1697003b1ed835b5802b  physionet2012_death/spec.json
a801c2d0f6f7a50f590c30178cd4ff0b2e42a7cc36be8443a7809c708828dc71  nhanes_diabetes_2011_14/pool.csv.gz
75ef0bd837df95defb421199511ac80901c1a954d2925d18761749c9df681092  nhanes_diabetes_2011_14/reference.csv.gz
db24185333cb70c8ea11ed1e0cf8019bde36b923ff46a332669784fc3209380a  nhanes_diabetes_2011_14/dictionary.csv
2877edb727bd24422d50d75d150968a113e96f17c4f1226d9242987f36f5319b  nhanes_diabetes_2011_14/spec.json
```

PRIOR TABLES (confirmation outcomes, chosen source (a) Groq panel baseline): elicited 25 October 2026 (120/120 answers, models openai/gpt-oss-120b and qwen/qwen3.8-27b), aggregated and frozen at 17:27 before any confirmation run. SHA-256 (authoritative record: `results/26_confirmation_elicitation/prior_tables_FROZEN_checksums.txt`):
```
6e72aa952d36c50ac79c9e84e467057cc4b11dd45785443ab870be9440d5447c  gusto_death_30d/prior_table_pooled.csv
0c1659787167d01f4cd7a2c8726270099fb7fd9b13151dc64c89f58c3f6888fb  gusto_death_30d/prior_table_by_model.csv
d46c6048b56e28181e6a8a9f3da095ea4bee8ffd30018cbe816b618dfa4744c4  nhanes_diabetes_2011_14/prior_table_pooled.csv
a4ca7f6f1ed7d01101c91d712402fdc974b4dfe3dc7f927f8aac7ffa5a1e80da  nhanes_diabetes_2011_14/prior_table_by_model.csv
6871b1b693bad4c800443240a0e601e2a239d7670bbaa0498018be132162288e  physionet2012_death/prior_table_pooled.csv
6e27c0b95e6974a41ab9a5f9d5fe36b56778c5771fe0358a6675f793f57f7d88  physionet2012_death/prior_table_by_model.csv
```

ADDITION AFTER THE FREEZE (reported per section 7): `codes/28_carotid_application.py` was written on 25 October 2026 to run the section 6 application. It adds no method code — it only applies the frozen functions of `anchor_methods.py` / `common.py` (whose checksums above are unchanged) — and touches no confirmation data. SHA-256:
be3e408b5a257b92a8efeae2fb2e73a57e2e9c3f1c5a699be715ac9c69b5adc8  codes/28_carotid_application.py
The application ran on 25 October 2026 (`results/28_carotid_application/`): no gain over ridge (arm C −0.006 repeat-averaged AUC, bootstrap interval −0.054 to 0.041; arm CD −0.039, −0.090 to 0.003), permuted-outcome control mean AUC 0.493, prior audit sign agreement 54% (arm C) / 44% (arm CD). As expected, the method does not help on this cohort.

AMENDMENT TO THE FROZEN CODE (25 October 2026, during the confirmation run, reported per section 7): the first attempt at the physionet2012_death draws failed because several PhysioNet variables are >90% missing, so a 40/80-patient draw can contain no observation at all of a variable; `Prep` in `anchor_methods.py` then imputed NaN. One line was changed: a variable unobserved in the whole training part now imputes to 0 (the standardised mean) instead of NaN. The change is a verified no-op wherever every variable is observed at least once per draw: re-running a completed GUSTO-I draw with the amended code reproduces the stored AUCs exactly (max difference 0.0), and all development-set runs completed under the old code without encountering this path. The carotid application was also unaffected (its cohort has no such variable). New SHA-256:
dd597078c772a348d214b297410e5d72efc5937227dcd2f005fcd0a45a6fddb5  codes/anchor_methods.py
