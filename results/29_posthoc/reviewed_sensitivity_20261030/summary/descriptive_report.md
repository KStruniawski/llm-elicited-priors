# Post hoc sensitivity: descriptive results

These analyses were designed after the confirmation results. Original confirmation criteria and findings are unchanged. The original-mode replay passed its AUC and available-parameter gate; alpha, ridge C and archived predictions are unavailable. Draws reuse patients and three datasets cannot establish across-dataset generalizability.

The outer-training mask uses inner-validation covariates, and fold-level zero-variance exceptions can alter tuning. Thresholds were selected post hoc; at n=40 the 25% rule aliases threshold 10 and at n=80 it aliases threshold 20. Masking alone and masking plus active-only precision renormalization are different interventions. GUSTO predictor timing remains unresolved.

## Paired V12 AUC differences vs original

| Dataset | n | Mode | Draws | Mean difference | Positive fraction |
|---|---:|---|---:|---:|---:|
| gusto_death_30d | 40 | all_missing | 30 | +0.0000 | 0.000 |
| gusto_death_30d | 40 | sparse | 30 | -0.0033 | 0.200 |
| gusto_death_30d | 40 | sparse20 | 30 | -0.0033 | 0.200 |
| gusto_death_30d | 40 | sparse20_mask_only | 30 | -0.0005 | 0.033 |
| gusto_death_30d | 40 | sparse5 | 30 | -0.0033 | 0.200 |
| gusto_death_30d | 40 | sparse5_mask_only | 30 | -0.0005 | 0.033 |
| gusto_death_30d | 40 | sparse_mask_only | 30 | -0.0005 | 0.033 |
| gusto_death_30d | 80 | all_missing | 30 | +0.0000 | 0.000 |
| gusto_death_30d | 80 | sparse | 30 | -0.0009 | 0.367 |
| gusto_death_30d | 80 | sparse20 | 30 | -0.0009 | 0.367 |
| gusto_death_30d | 80 | sparse20_mask_only | 30 | -0.0002 | 0.167 |
| gusto_death_30d | 80 | sparse5 | 30 | -0.0009 | 0.367 |
| gusto_death_30d | 80 | sparse5_mask_only | 30 | -0.0002 | 0.167 |
| gusto_death_30d | 80 | sparse_mask_only | 30 | -0.0002 | 0.167 |
| nhanes_diabetes_2011_14 | 40 | all_missing | 30 | +0.0000 | 0.000 |
| nhanes_diabetes_2011_14 | 40 | sparse | 30 | -0.0032 | 0.167 |
| nhanes_diabetes_2011_14 | 40 | sparse20 | 30 | -0.0017 | 0.367 |
| nhanes_diabetes_2011_14 | 40 | sparse20_mask_only | 30 | -0.0020 | 0.267 |
| nhanes_diabetes_2011_14 | 40 | sparse5 | 30 | -0.0032 | 0.167 |
| nhanes_diabetes_2011_14 | 40 | sparse5_mask_only | 30 | -0.0000 | 0.000 |
| nhanes_diabetes_2011_14 | 40 | sparse_mask_only | 30 | -0.0000 | 0.000 |
| nhanes_diabetes_2011_14 | 80 | all_missing | 30 | +0.0000 | 0.000 |
| nhanes_diabetes_2011_14 | 80 | sparse | 30 | -0.0003 | 0.133 |
| nhanes_diabetes_2011_14 | 80 | sparse20 | 30 | -0.0003 | 0.133 |
| nhanes_diabetes_2011_14 | 80 | sparse20_mask_only | 30 | -0.0000 | 0.000 |
| nhanes_diabetes_2011_14 | 80 | sparse5 | 30 | -0.0003 | 0.133 |
| nhanes_diabetes_2011_14 | 80 | sparse5_mask_only | 30 | -0.0000 | 0.000 |
| nhanes_diabetes_2011_14 | 80 | sparse_mask_only | 30 | -0.0000 | 0.000 |
| physionet2012_death | 40 | all_missing | 30 | +0.0047 | 0.200 |
| physionet2012_death | 40 | sparse | 30 | +0.0255 | 0.900 |
| physionet2012_death | 40 | sparse20 | 30 | +0.0165 | 0.767 |
| physionet2012_death | 40 | sparse20_mask_only | 30 | +0.0165 | 0.767 |
| physionet2012_death | 40 | sparse5 | 30 | +0.0156 | 0.833 |
| physionet2012_death | 40 | sparse5_mask_only | 30 | +0.0155 | 0.800 |
| physionet2012_death | 40 | sparse_mask_only | 30 | +0.0252 | 0.900 |
| physionet2012_death | 80 | all_missing | 30 | -0.0003 | 0.033 |
| physionet2012_death | 80 | sparse | 30 | +0.0124 | 0.800 |
| physionet2012_death | 80 | sparse20 | 30 | +0.0150 | 0.800 |
| physionet2012_death | 80 | sparse20_mask_only | 30 | +0.0152 | 0.833 |
| physionet2012_death | 80 | sparse5 | 30 | +0.0108 | 0.600 |
| physionet2012_death | 80 | sparse5_mask_only | 30 | +0.0108 | 0.633 |
| physionet2012_death | 80 | sparse_mask_only | 30 | +0.0118 | 0.767 |

## Mask differences and inner-fold exceptions

| Dataset | n | Mode | Draws | Different from threshold 10 | Draws with exceptions | Mean masked |
|---|---:|---|---:|---:|---:|---:|
| gusto_death_30d | 40 | sparse | 30 | 0 | 26 | 2.10 |
| gusto_death_30d | 40 | sparse20 | 30 | 0 | 26 | 2.10 |
| gusto_death_30d | 40 | sparse20_mask_only | 30 | 0 | 26 | 2.10 |
| gusto_death_30d | 40 | sparse5 | 30 | 0 | 26 | 2.10 |
| gusto_death_30d | 40 | sparse5_mask_only | 30 | 0 | 26 | 2.10 |
| gusto_death_30d | 40 | sparse_mask_only | 30 | 0 | 26 | 2.10 |
| gusto_death_30d | 40 | sparse_relative | 30 | 0 | 26 | 2.10 |
| gusto_death_30d | 40 | sparse_relative_mask_only | 30 | 0 | 26 | 2.10 |
| gusto_death_30d | 80 | sparse | 30 | 0 | 21 | 1.57 |
| gusto_death_30d | 80 | sparse20 | 30 | 0 | 21 | 1.57 |
| gusto_death_30d | 80 | sparse20_mask_only | 30 | 0 | 21 | 1.57 |
| gusto_death_30d | 80 | sparse5 | 30 | 0 | 21 | 1.57 |
| gusto_death_30d | 80 | sparse5_mask_only | 30 | 0 | 21 | 1.57 |
| gusto_death_30d | 80 | sparse_mask_only | 30 | 0 | 21 | 1.57 |
| gusto_death_30d | 80 | sparse_relative | 30 | 0 | 21 | 1.57 |
| gusto_death_30d | 80 | sparse_relative_mask_only | 30 | 0 | 21 | 1.57 |
| nhanes_diabetes_2011_14 | 40 | sparse | 30 | 0 | 25 | 0.90 |
| nhanes_diabetes_2011_14 | 40 | sparse20 | 30 | 18 | 24 | 1.50 |
| nhanes_diabetes_2011_14 | 40 | sparse20_mask_only | 30 | 18 | 24 | 1.50 |
| nhanes_diabetes_2011_14 | 40 | sparse5 | 30 | 0 | 25 | 0.90 |
| nhanes_diabetes_2011_14 | 40 | sparse5_mask_only | 30 | 0 | 25 | 0.90 |
| nhanes_diabetes_2011_14 | 40 | sparse_mask_only | 30 | 0 | 25 | 0.90 |
| nhanes_diabetes_2011_14 | 40 | sparse_relative | 30 | 0 | 25 | 0.90 |
| nhanes_diabetes_2011_14 | 40 | sparse_relative_mask_only | 30 | 0 | 25 | 0.90 |
| nhanes_diabetes_2011_14 | 80 | sparse | 30 | 0 | 11 | 0.17 |
| nhanes_diabetes_2011_14 | 80 | sparse20 | 30 | 0 | 11 | 0.17 |
| nhanes_diabetes_2011_14 | 80 | sparse20_mask_only | 30 | 0 | 11 | 0.17 |
| nhanes_diabetes_2011_14 | 80 | sparse5 | 30 | 0 | 11 | 0.17 |
| nhanes_diabetes_2011_14 | 80 | sparse5_mask_only | 30 | 0 | 11 | 0.17 |
| nhanes_diabetes_2011_14 | 80 | sparse_mask_only | 30 | 0 | 11 | 0.17 |
| nhanes_diabetes_2011_14 | 80 | sparse_relative | 30 | 0 | 11 | 0.17 |
| nhanes_diabetes_2011_14 | 80 | sparse_relative_mask_only | 30 | 0 | 11 | 0.17 |
| physionet2012_death | 40 | sparse | 30 | 0 | 1 | 2.73 |
| physionet2012_death | 40 | sparse20 | 30 | 30 | 1 | 8.40 |
| physionet2012_death | 40 | sparse20_mask_only | 30 | 30 | 1 | 8.40 |
| physionet2012_death | 40 | sparse5 | 30 | 24 | 2 | 1.77 |
| physionet2012_death | 40 | sparse5_mask_only | 30 | 24 | 2 | 1.77 |
| physionet2012_death | 40 | sparse_mask_only | 30 | 0 | 1 | 2.73 |
| physionet2012_death | 40 | sparse_relative | 30 | 0 | 1 | 2.73 |
| physionet2012_death | 40 | sparse_relative_mask_only | 30 | 0 | 1 | 2.73 |
| physionet2012_death | 80 | sparse | 30 | 0 | 0 | 1.87 |
| physionet2012_death | 80 | sparse20 | 30 | 25 | 0 | 2.87 |
| physionet2012_death | 80 | sparse20_mask_only | 30 | 25 | 0 | 2.87 |
| physionet2012_death | 80 | sparse5 | 30 | 25 | 1 | 0.87 |
| physionet2012_death | 80 | sparse5_mask_only | 30 | 25 | 1 | 0.87 |
| physionet2012_death | 80 | sparse_mask_only | 30 | 0 | 0 | 1.87 |
| physionet2012_death | 80 | sparse_relative | 30 | 25 | 0 | 2.87 |
| physionet2012_death | 80 | sparse_relative_mask_only | 30 | 25 | 0 | 2.87 |

## Exploratory V12 calibration

Calibration uses held-out participants and stored linear predictors. The prevalence offset assumes prior-probability shift and does not ensure calibration. Saturation can cause raw and adjusted AUC to differ. Numbers are descriptive over overlapping draws; calibration fit success does not rule out separation.

| Dataset | n | Mode | Scale | Draws | Failed | Mean saturated fraction | Median slope |
|---|---:|---|---|---:|---:|---:|---:|
| gusto_death_30d | 40 | all_missing | prevalence_adjusted | 30 | 0 | 0.0000 | 0.616 |
| gusto_death_30d | 40 | all_missing | raw | 30 | 0 | 0.0000 | 0.616 |
| gusto_death_30d | 40 | original | prevalence_adjusted | 30 | 0 | 0.0000 | 0.616 |
| gusto_death_30d | 40 | original | raw | 30 | 0 | 0.0000 | 0.616 |
| gusto_death_30d | 40 | sparse | prevalence_adjusted | 30 | 0 | 0.0000 | 0.594 |
| gusto_death_30d | 40 | sparse | raw | 30 | 0 | 0.0000 | 0.594 |
| gusto_death_30d | 40 | sparse_mask_only | prevalence_adjusted | 30 | 0 | 0.0000 | 0.635 |
| gusto_death_30d | 40 | sparse_mask_only | raw | 30 | 0 | 0.0000 | 0.635 |
| gusto_death_30d | 80 | all_missing | prevalence_adjusted | 30 | 0 | 0.0000 | 0.837 |
| gusto_death_30d | 80 | all_missing | raw | 30 | 0 | 0.0000 | 0.837 |
| gusto_death_30d | 80 | original | prevalence_adjusted | 30 | 0 | 0.0000 | 0.837 |
| gusto_death_30d | 80 | original | raw | 30 | 0 | 0.0000 | 0.837 |
| gusto_death_30d | 80 | sparse | prevalence_adjusted | 30 | 0 | 0.0000 | 1.520 |
| gusto_death_30d | 80 | sparse | raw | 30 | 0 | 0.0000 | 1.520 |
| gusto_death_30d | 80 | sparse_mask_only | prevalence_adjusted | 30 | 0 | 0.0000 | 1.217 |
| gusto_death_30d | 80 | sparse_mask_only | raw | 30 | 0 | 0.0000 | 1.217 |
| nhanes_diabetes_2011_14 | 40 | all_missing | prevalence_adjusted | 30 | 0 | 0.0002 | 0.669 |
| nhanes_diabetes_2011_14 | 40 | all_missing | raw | 30 | 0 | 0.0001 | 0.669 |
| nhanes_diabetes_2011_14 | 40 | original | prevalence_adjusted | 30 | 0 | 0.0002 | 0.669 |
| nhanes_diabetes_2011_14 | 40 | original | raw | 30 | 0 | 0.0001 | 0.669 |
| nhanes_diabetes_2011_14 | 40 | sparse | prevalence_adjusted | 30 | 0 | 0.0002 | 0.565 |
| nhanes_diabetes_2011_14 | 40 | sparse | raw | 30 | 0 | 0.0001 | 0.565 |
| nhanes_diabetes_2011_14 | 40 | sparse_mask_only | prevalence_adjusted | 30 | 0 | 0.0002 | 0.587 |
| nhanes_diabetes_2011_14 | 40 | sparse_mask_only | raw | 30 | 0 | 0.0001 | 0.587 |
| nhanes_diabetes_2011_14 | 80 | all_missing | prevalence_adjusted | 30 | 0 | 0.0001 | 0.613 |
| nhanes_diabetes_2011_14 | 80 | all_missing | raw | 30 | 0 | 0.0001 | 0.613 |
| nhanes_diabetes_2011_14 | 80 | original | prevalence_adjusted | 30 | 0 | 0.0001 | 0.613 |
| nhanes_diabetes_2011_14 | 80 | original | raw | 30 | 0 | 0.0001 | 0.613 |
| nhanes_diabetes_2011_14 | 80 | sparse | prevalence_adjusted | 30 | 0 | 0.0001 | 0.622 |
| nhanes_diabetes_2011_14 | 80 | sparse | raw | 30 | 0 | 0.0001 | 0.622 |
| nhanes_diabetes_2011_14 | 80 | sparse_mask_only | prevalence_adjusted | 30 | 0 | 0.0001 | 0.613 |
| nhanes_diabetes_2011_14 | 80 | sparse_mask_only | raw | 30 | 0 | 0.0001 | 0.613 |
| physionet2012_death | 40 | all_missing | prevalence_adjusted | 30 | 4 | 0.0199 | 0.062 |
| physionet2012_death | 40 | all_missing | raw | 30 | 4 | 0.0206 | 0.062 |
| physionet2012_death | 40 | original | prevalence_adjusted | 30 | 4 | 0.0207 | 0.052 |
| physionet2012_death | 40 | original | raw | 30 | 4 | 0.0213 | 0.052 |
| physionet2012_death | 40 | sparse | prevalence_adjusted | 30 | 0 | 0.0087 | 0.131 |
| physionet2012_death | 40 | sparse | raw | 30 | 0 | 0.0091 | 0.131 |
| physionet2012_death | 40 | sparse_mask_only | prevalence_adjusted | 30 | 0 | 0.0087 | 0.131 |
| physionet2012_death | 40 | sparse_mask_only | raw | 30 | 0 | 0.0091 | 0.131 |
| physionet2012_death | 80 | all_missing | prevalence_adjusted | 30 | 2 | 0.0118 | 0.119 |
| physionet2012_death | 80 | all_missing | raw | 30 | 2 | 0.0122 | 0.119 |
| physionet2012_death | 80 | original | prevalence_adjusted | 30 | 2 | 0.0118 | 0.117 |
| physionet2012_death | 80 | original | raw | 30 | 2 | 0.0121 | 0.117 |
| physionet2012_death | 80 | sparse | prevalence_adjusted | 30 | 0 | 0.0041 | 0.186 |
| physionet2012_death | 80 | sparse | raw | 30 | 0 | 0.0044 | 0.186 |
| physionet2012_death | 80 | sparse_mask_only | prevalence_adjusted | 30 | 0 | 0.0045 | 0.172 |
| physionet2012_death | 80 | sparse_mask_only | raw | 30 | 0 | 0.0049 | 0.172 |

See `paired_sensitivity_differences.csv`, `mask_by_draw.csv`, `metrics_by_draw.csv` and replay checks for all results, tuning parameters, exceptions and failures. No population confidence interval is asserted. Inspect logs for fit warnings.
