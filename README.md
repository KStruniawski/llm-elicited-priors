# When do large language model–elicited priors help small-sample clinical prediction?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25045140.svg)](https://doi.org/10.5281/zenodo.25045140)

Code, protocols, prompts, LLM answers, frozen prior tables and aggregate results for the article

> Płoński A., Struniawski K., Konopka A., Płoński A.F., Jurczuk A., Gałażyn-Sidorczuk M., Zięba A., Matus Ł., Jurczuk M., Gabriel M.
> *When Do Large Language Model–Elicited Priors Help Small-Sample Clinical Prediction? A Controlled Evaluation in Ten Public Outcomes and a Carotid Plaque Cohort.* Diagnostics, accepted for publication, 2026.

No patient-level data are included. The public datasets are downloaded from their original sources by the dataset builders. The carotid cohort data are available from the corresponding author on reasonable request, subject to ethics approval.

## Contents

| Folder | Content |
|---|---|
| `protocols/` | The original development and confirmation protocol, the public benchmark plan, and the revision analysis plan (frozen 26 November 2026, SHA-256 in `.sha256`) with its dated amendments; the frozen PubMed search terms |
| `codes/` | All analysis scripts. Script `NN_name.py` writes to `results/NN_name/` |
| `results/` | Prompts (`prompts.jsonl`), raw LLM answers (`raw_answers/`), frozen prior tables with checksums, run manifests and logs, per-sample metrics, coefficients and all aggregate analyses |
| `figure_scripts/` | Figure 1 and the supplement builder |
| `requirements.txt`, `requirements-lock.txt` | Package versions (Python 3.14.2); the lock file is the full environment |

Main folders of the revised analysis:

- `results/30_revision_unified/` holds the unified re-analysis. It has one folder per prior source (`original`, `L1_corrected`, `L2_adjusted`, `L3_blinded`, `literature_grace`, `llm_restricted_grace`) and arm (`enriched`, `natural`). Each cell has a per-sample CSV (`<dataset>__n<size>.csv`), a cell manifest with the checksums of the test and training indices, and coefficients.
- `results/31_revision_priors/` holds the new elicitation (corrected, adjusted-effect and blinded prompts): prompts, raw answers and frozen prior tables.
- `results/32_revision_probe/` holds the contamination probes on the held-out datasets.
- `results/33_literature_density/` holds the PubMed record counts.
- `results/35_revision_analysis/` holds the paired contrasts, two-level bootstrap intervals, random-effects pooling, calibration, hyperparameters, coefficients and prior reliability.
- `results/36_revision_carotid/` holds the carotid cohort summaries and the predictor-level table. Out-of-fold predictions are not included.
- `results/37_revision_reporting/` holds the tables of the article and the supplement. The supplementary fragments keep their working names. `sup_S2`–`sup_S6` are Tables S2–S6, `sup_S7a` and `sup_S7b` are Tables S7 and S8, and `sup_S8`–`sup_S13` are Tables S9–S14; `sup_S13b` is Table S15. The CSV files follow the same working numbers (for example, `tableS13_carotid_predictors.csv` is Table S14).
- `results/39_revision_carotid_coef_stability/` holds the post hoc refit of the carotid outer-fold coefficients (plan Amendment 5): the per-predictor mean, SD and sign share of the coefficients, the selected hyperparameters per fold, and a check that the out-of-fold AUCs of script 36 were reproduced.
- `results/40_revision_round2/` holds the post hoc analyses for the second round of review (plan Amendment 6): random-effects pooling with one outcome from each of the IST and NHANES 2015–2018 cohorts, the number of outcomes whose interval excludes zero, and an outcome-level comparison of calibration with ridge. It is computed from the saved results of script 35, without refitting.
- Results of the original analysis are in folders `14`–`28` and `29_posthoc`. Score arrays and out-of-fold predictions are not included.

## Reproducing the revised analysis

Run from `codes/` with `TABPFN_NO_BROWSER=1`. The versions are those in `requirements-lock.txt`.

1. Build the public datasets with `18_public_datasets_build.py` and `26_confirmation_datasets_build.py`. They download the data, apply the definitions and verify the checksums in `results/18_public_datasets` and `results/26_confirmation_datasets`. The GUSTO-I extract is obtained from https://hbiostat.org/data. PhysioNet 2012 data require acceptance of the PhysioNet terms.
2. Optionally, re-elicit the priors with `31_revision_elicitation.py`. This needs API keys, which are read from the environment and never stored. Otherwise the frozen prior tables in `results/` are used.
3. Run the unified analysis with `30_revision_unified.py --prior-source <source> [--arm natural]`. Completed cells are skipped, so a run can be resumed.
4. Run the remaining steps in order:
   - `32_revision_probe.py` (probes, needs API keys);
   - `33_literature_density.py`;
   - `34_literature_priors.py`;
   - `35_revision_analysis.py --source <source> --arm <arm>`;
   - `37_revision_reporting.py`;
   - `40_revision_round2.py`;
   - `38_revision_figures.py`.
5. Run the unit tests with `test_revision_framework.py` and `test_revision_analysis.py`.

`36_revision_carotid.py` needs the carotid analysis dataset, which is not public.

Random seeds are fixed in the scripts and recorded in the manifests. The hyperparameter grids are defined in `codes/revision_framework.py` and in the revision plan.

## Licences

- **Code** (`codes/`, `figure_scripts/`): MIT licence (`LICENSE`).
- **Protocols, prompts, LLM answers, prior tables and aggregate results** (`protocols/`, `results/`): CC BY 4.0 (`LICENSE-DATA.md`).
- **TabPFN:** the TabPFN package is distributed under Apache 2.0. The TabPFN-2.5 weights are under a non-commercial licence, which permits academic research use. They are not included here.
- **Public datasets:** each remains under the terms of its own repository.

## Citation

Please cite the article and this repository (see `CITATION.cff`). The repository is archived on Zenodo: https://doi.org/10.5281/zenodo.25045140.
