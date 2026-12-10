#!/usr/bin/env python3
"""Pilot: summaries, paired contrasts, and statistical resolution from the repeated nested cross-validation.

Inputs: results/02_pilot_repeated_nested_cv/oof/*.csv (out-of-fold scores).
Outputs (results/03_pilot_contrasts_and_resolution/):
- model_arm_summary.csv: AUC per repeat (mean, SD), AUC of repeat-averaged predictions with a patient-level bootstrap interval, run time
- contrasts_vs_ridge_same_arm.csv: model minus ridge within each arm
- contrasts_between_arms_same_model.csv: arm minus reference arm within each model
- resolution_summary.csv: how small a difference the design can resolve

Statistics:
1. Patient-level paired bootstrap of the AUC difference on repeat-averaged out-of-fold scores (captures which patients were sampled).
2. Bayesian correlated t-test (Benavoli et al. 2017; Nadeau-Bengio correlation rho = 1/K = 0.2) on the 50 fold-level AUC differences,
   with probabilities for the difference being below, inside, or above a region of practical equivalence (ROPE = +-0.03).
"""

from __future__ import annotations

import glob

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from common import RESULTS, SEED, auc, configure_logging, load_dataset, write_manifest

OUT = RESULTS / "03_pilot_contrasts_and_resolution"
ROPE = 0.03
N_BOOT = 2000
RHO = 0.2


def load_oof() -> pd.DataFrame:
    files = sorted(glob.glob(str(RESULTS / "02_pilot_repeated_nested_cv" / "oof" / "*.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def averaged_scores(oof: pd.DataFrame, arm: str, model: str, ids: pd.Series) -> np.ndarray:
    g = oof[(oof.arm == arm) & (oof.model == model)]
    return g.groupby("record_id")["score"].mean().reindex(ids).to_numpy()


def boot_indices(y: np.ndarray, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    zero, one = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    return [np.concatenate([rng.choice(zero, len(zero)), rng.choice(one, len(one))]) for _ in range(n)]


def fold_auc(oof: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"arm": a, "model": m, "repeat": r, "fold": f, "auc": auc(g.y.to_numpy(), g.score.to_numpy())}
        for (a, m, r, f), g in oof.groupby(["arm", "model", "repeat", "fold"])
    ]
    return pd.DataFrame(rows)


def bayesian_correlated_t(differences: np.ndarray) -> dict:
    n = len(differences)
    mean, var = differences.mean(), differences.var(ddof=1)
    scale = np.sqrt((1 / n + RHO / (1 - RHO)) * var) if var > 0 else 1e-9
    dist = student_t(df=n - 1, loc=mean, scale=scale)
    return {
        "p_below_rope": float(dist.cdf(-ROPE)),
        "p_in_rope": float(dist.cdf(ROPE) - dist.cdf(-ROPE)),
        "p_above_rope": float(1 - dist.cdf(ROPE)),
        "bayes_interval_low": float(dist.ppf(0.025)),
        "bayes_interval_high": float(dist.ppf(0.975)),
    }


def main() -> None:
    log = configure_logging(OUT, "contrasts")
    df = load_dataset()
    y = df["gsm_high_75"].to_numpy(dtype=int)
    ids = df["record_id"]
    oof = load_oof()
    log.info("Loaded %d out-of-fold rows; %d arm-model combinations.", len(oof), oof.groupby(["arm", "model"]).ngroups)
    rng = np.random.default_rng(SEED)
    boots = boot_indices(y, N_BOOT, rng)

    folds = fold_auc(oof)
    repeat_auc = (
        oof.groupby(["arm", "model", "repeat"]).apply(lambda g: auc(g.y.to_numpy(), g.score.to_numpy()), include_groups=False).rename("auc").reset_index()
    )
    averaged = {(a, m): averaged_scores(oof, a, m, ids) for a, m in oof[["arm", "model"]].drop_duplicates().itertuples(index=False)}
    seconds = oof.groupby(["arm", "model", "repeat", "fold"])["fit_seconds_for_fold"].first().groupby(["arm", "model"]).mean()

    rows = []
    for (arm, model), s in averaged.items():
        r = repeat_auc[(repeat_auc.arm == arm) & (repeat_auc.model == model)]["auc"].to_numpy()
        point = auc(y, s)
        bs = np.array([auc(y[b], s[b]) for b in boots])
        rows.append(
            {
                "arm": arm, "model": model, "n_repeats": len(r),
                "auc_mean_over_repeats": r.mean(), "auc_sd_over_repeats": r.std(ddof=1),
                "auc_of_repeat_averaged_scores": point, "ci_low_patient_bootstrap": np.quantile(bs, 0.025), "ci_high_patient_bootstrap": np.quantile(bs, 0.975),
                "mean_seconds_per_outer_fold": seconds[(arm, model)],
            }
        )
    summary = pd.DataFrame(rows).sort_values(["arm", "auc_mean_over_repeats"], ascending=[True, False])
    summary.to_csv(OUT / "model_arm_summary.csv", index=False, encoding="utf-8")

    def contrast(a_key, b_key) -> dict:
        (arm_a, model_a), (arm_b, model_b) = a_key, b_key
        diff_boot = np.array([auc(y[b], averaged[a_key][b]) - auc(y[b], averaged[b_key][b]) for b in boots])
        point = auc(y, averaged[a_key]) - auc(y, averaged[b_key])
        fa = folds[(folds.arm == arm_a) & (folds.model == model_a)].set_index(["repeat", "fold"])["auc"]
        fb = folds[(folds.arm == arm_b) & (folds.model == model_b)].set_index(["repeat", "fold"])["auc"]
        d = (fa - fb).to_numpy()
        return {
            "delta_auc_repeat_averaged": point,
            "ci_low_patient_bootstrap": np.quantile(diff_boot, 0.025), "ci_high_patient_bootstrap": np.quantile(diff_boot, 0.975),
            "bootstrap_ci_excludes_zero": bool(np.quantile(diff_boot, 0.025) > 0 or np.quantile(diff_boot, 0.975) < 0),
            "ci_half_width": (np.quantile(diff_boot, 0.975) - np.quantile(diff_boot, 0.025)) / 2,
            "fold_level_mean_delta": d.mean(),
            **bayesian_correlated_t(d),
        }

    rows = []
    for (arm, model) in averaged:
        if model == "ridge":
            continue
        rows.append({"arm": arm, "model": model, "reference": "ridge", **contrast((arm, model), (arm, "ridge"))})
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(OUT / "contrasts_vs_ridge_same_arm.csv", index=False, encoding="utf-8")

    rows = []
    for (arm, model) in averaged:
        for ref in ("B", "C"):
            if arm != ref and (ref, model) in averaged and not (ref == "C" and arm == "B"):
                rows.append({"model": model, "arm": arm, "reference_arm": ref, **contrast((arm, model), (ref, model))})
    pd.DataFrame(rows).to_csv(OUT / "contrasts_between_arms_same_model.csv", index=False, encoding="utf-8")

    half = contrasts["ci_half_width"]
    sd_over_repeats = summary["auc_sd_over_repeats"]
    resolution = pd.DataFrame(
        [
            {"quantity": "median half-width of the 95% patient-bootstrap interval of a model-vs-ridge AUC difference", "value": float(half.median())},
            {"quantity": "smallest such half-width", "value": float(half.min())},
            {"quantity": "largest such half-width", "value": float(half.max())},
            {"quantity": "median half-width of the 95% patient-bootstrap interval of a single AUC", "value": float(((summary.ci_high_patient_bootstrap - summary.ci_low_patient_bootstrap) / 2).median())},
            {"quantity": "median SD of the repeat-level AUC (training-split variability)", "value": float(sd_over_repeats.median())},
            {"quantity": "ROPE half-width used", "value": ROPE},
            {"quantity": "share of model-vs-ridge contrasts whose bootstrap interval excludes zero", "value": float(contrasts.bootstrap_ci_excludes_zero.mean())},
            {"quantity": "share of contrasts with posterior probability >= 0.95 of lying inside the ROPE", "value": float((contrasts.p_in_rope >= 0.95).mean())},
        ]
    )
    resolution.to_csv(OUT / "resolution_summary.csv", index=False, encoding="utf-8")
    log.info("\n%s", resolution.to_string(index=False))
    write_manifest(OUT, "contrasts", rope=ROPE, bootstrap_resamples=N_BOOT, nadeau_bengio_rho=RHO)


if __name__ == "__main__":
    main()
