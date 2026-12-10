#!/usr/bin/env python3
"""Carotid cohort analyses for the major revision (frozen plan Section 7, Q10, and Q11 within the cohort).

Priors: the confirmation panel only (openai/gpt-oss-120b and qwen/qwen3.8-27b) from the saved carotid elicitation (no new calls);
primary = all 40 prompts per model, sensitivity = first 20 prompts per model. Models (unified framework, revision_framework.py):
ridge, simple anchoring, proposed model, fixed Gaussian MAP, 20 shuffled priors for simple anchoring and the proposed model, and the
extended prior-weight grid {0, 0.5, 1, 2, 4, 8, 16}. Same outer splits as before (repeats 100-119, 5 folds); arm C (28 variables) primary, CD (39) secondary.
Per-predictor table: prior mean/confidence/SD, full-data ridge/anchored/cohort coefficients, bootstrap sign stability (B = 1000) of the cohort coefficient,
the frozen A/B/C knowledge tier and the PubMed count; tier summary and literature-density correlations.
Usage (from codes/): ../.venv_ml/bin/python 36_revision_carotid.py [--jobs 8] [--prior all40|first20]
"""
from __future__ import annotations

import argparse
import importlib
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import revision_framework as rf
from common import ARMS, RESULTS, SEED, load_dataset, outer_splits

m14 = importlib.import_module("14_prior_elicitation_llm")
OUT = RESULTS / "36_revision_carotid"
PANEL = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
REPEATS = range(100, 120)
N_SHUFFLES, N_BOOT = 20, 1000
EXT_WEIGHTS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def register_ext():
    """Add the extended-weight families; called in the main process and again in every joblib worker (workers re-import revision_framework)."""
    rf.FAMILIES.setdefault("simple_ext", dict(rf.FAMILIES["simple"], weights=EXT_WEIGHTS))
    rf.FAMILIES.setdefault("proposed_ext", dict(rf.FAMILIES["proposed"], weights=EXT_WEIGHTS))


register_ext()
TIER = {**{v: "A" for v in ("symptomatic", "stroke", "tia", "statin")},   # frozen plan, Section 7
        **{v: "B" for v in ("age", "sex_male", "bmi", "hypertension", "diabetes", "coronary_disease", "current_smoker", "pack_years", "smoking_years",
                            "egfr", "antiplatelet_therapy", "anticoagulant_therapy", "raas_blocker", "wbc")},
        **{v: "C" for v in ("cadmium_blood", "cadmium_urine", "calcium_serum", "calcium_urine", "serum_mmp2", "serum_mmp9", "serum_timp1", "serum_timp2",
                            "serum_il6", "serum_tnf", "diet_meat", "diet_fish", "diet_dairy", "diet_fruit", "diet_vegetables", "diet_bread_cereal",
                            "diet_sweets", "alcohol_any", "alcohol_per_month", "coffee_any", "coffee_cups_per_day")}}


def panel_prior(mode: str) -> pd.DataFrame:
    """Two-stage mixture (within model, then equal model weight) for the two-model panel, as in the original aggregation."""
    variables = m14.load_variables()
    expected = set(variables.variable)
    frames = []
    for model in PANEL:
        f = m14.answer_frame(RESULTS / "14_prior_elicitation_llm" / "raw_answers" / (model.replace("/", "__") + ".jsonl"), model, expected)
        if mode == "first20":
            f = f[f.prompt_id < 20]
        frames.append(f)
    a = pd.concat(frames, ignore_index=True)
    a["log_or_mean"] = np.log(a.or_median)
    a["log_or_sd"] = np.maximum((np.log(a.or_high) - np.log(a.or_low)) / (2 * m14.Z80), 0.05)
    by_model = []
    for (model, var), g in a.groupby(["model", "variable"]):
        mean, sd = m14.mixture(g.log_or_mean.to_numpy(), g.log_or_sd.to_numpy())
        by_model.append({"model": model, "variable": var, "n_answers": len(g), "log_or_mean": mean, "log_or_sd": sd, "p_nonnull": g.p_nonnull.mean()})
    by_model = pd.DataFrame(by_model)
    rows = []
    for var, g in by_model.groupby("variable"):
        mean, sd = m14.mixture(g.log_or_mean.to_numpy(), g.log_or_sd.to_numpy())
        rows.append({"variable": var, "n_models": len(g), "n_answers": int(g.n_answers.sum()), "log_or_mean": mean, "log_or_sd": sd, "p_nonnull": g.p_nonnull.mean()})
    t = pd.DataFrame(rows).merge(variables[["variable", "label", "type"]], on="variable")
    folder = RESULTS / "31_revision_priors" / f"carotid_panel2_{mode}"
    folder.mkdir(parents=True, exist_ok=True)
    t.to_csv(folder / "prior_table_pooled.csv", index=False)
    return t.set_index("variable")


def one_repeat(arm, repeat, X, y, binary, prior, perms):
    register_ext()
    rows = []
    for fold, (tr, te) in enumerate(outer_splits(y, repeat), start=1):
        folds = rf.inner_folds(y[tr], seed=SEED + 36000 + 1000 * repeat + fold)
        def add(method, out, w=np.nan):
            for i, s in zip(te, out["score"]):
                rows.append({"arm": arm, "repeat": repeat, "fold": fold, "idx": int(i), "y": int(y[i]), "method": method, "score": float(s), "w": w})
        for fam in ("ridge", "simple", "proposed", "simple_ext", "proposed_ext"):
            o = rf.tune_and_fit(X[tr], y[tr], X[te], prior, binary, fam, folds)
            add(fam, o, o["config"].w)
        add("map", rf.fixed_map(X[tr], y[tr], X[te], prior, binary))
        for k, perm in enumerate(perms, start=1):
            for fam in ("simple", "proposed"):
                o = rf.tune_and_fit(X[tr], y[tr], X[te], prior.permuted(perm), binary, fam, folds)
                add(f"{fam}__shuffled_{k}", o, o["config"].w)
    return rows


def summarise(oof: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_rep = oof.groupby(["arm", "method", "repeat"]).apply(lambda g: pd.Series({"auc": roc_auc_score(g.y, g.score), "brier": np.mean((g.score - g.y) ** 2)})).reset_index()
    summary = per_rep.groupby(["arm", "method"]).agg(auc_mean=("auc", "mean"), auc_sd=("auc", "std"), brier_mean=("brier", "mean")).reset_index()
    rng = np.random.default_rng(SEED + 36500)
    contrasts = []
    for arm, g in oof.groupby("arm"):
        avg = g.groupby(["method", "idx"]).score.mean().unstack("method")
        yy = y[avg.index.to_numpy()]
        boots = [rng.integers(0, len(yy), len(yy)) for _ in range(N_BOOT)]
        for m in avg.columns:
            if m == "ridge":
                continue
            d = roc_auc_score(yy, avg[m]) - roc_auc_score(yy, avg["ridge"])
            bs = [roc_auc_score(yy[b], avg[m].to_numpy()[b]) - roc_auc_score(yy[b], avg["ridge"].to_numpy()[b]) for b in boots if 0 < yy[b].sum() < len(b)]
            contrasts.append({"arm": arm, "method": m, "score_averaged_delta_vs_ridge": d, "boot_low": np.quantile(bs, 0.025), "boot_high": np.quantile(bs, 0.975)})
    return summary, pd.DataFrame(contrasts)


def predictor_table(arm, X, y, binary, prior, cols):
    prep = rf.UnifiedPrep().fit(X)
    Z = prep.transform(X, cap=False)
    def cohort_coef(Zb, yb):
        return LogisticRegression(C=1.0, max_iter=5000).fit(Zb, yb).coef_[0]
    full = cohort_coef(Z, y)
    rng = np.random.default_rng(SEED + 36900)
    boot = np.array([cohort_coef(Z[b], y[b]) for b in (rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)) if 0 < y[b].sum() < len(b)])
    stability = (np.sign(boot) == np.sign(full)).mean(axis=0)
    mu, s, c = rf.prior_on_partition(prior, binary, prep)
    folds = rf.inner_folds(y, seed=SEED + 36777)
    fits = {fam: rf.tune_and_fit(X, y, X, prior, binary, fam, folds)["coef"][prep.active_] for fam in ("ridge", "simple", "proposed")}
    lit = pd.read_csv(RESULTS / "33_literature_density" / "counts.csv").query("setting == 'carotid_gsm'").set_index("variable").pubmed_count
    active_cols = [v for v, a in zip(cols, prep.active_) if a]
    t = pd.DataFrame({"arm": arm, "variable": active_cols, "tier": [TIER[v] for v in active_cols], "pubmed_count": [lit.get(v, np.nan) for v in active_cols],
                      "prior_mean_std": mu, "prior_sd_std": s, "prior_confidence": c, "coef_ridge": fits["ridge"], "coef_simple": fits["simple"],
                      "coef_proposed": fits["proposed"], "coef_cohort": full, "sign_stability": stability})
    t["stable"] = t.sign_stability >= 0.8
    t["sign_agrees"] = np.sign(t.prior_mean_std) == np.sign(t.coef_cohort)
    return t


def tier_summary(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (arm, tier), g in t.groupby(["arm", "tier"]):
        st = g[g.stable]
        rows.append({"arm": arm, "tier": tier, "n_predictors": len(g), "mean_confidence": g.prior_confidence.mean(), "mean_abs_prior": g.prior_mean_std.abs().mean(),
                     "mean_prior_sd": g.prior_sd_std.mean(), "median_pubmed_count": g.pubmed_count.median(), "sign_agreement_all": g.sign_agrees.mean(),
                     "n_stable": len(st), "sign_agreement_stable": st.sign_agrees.mean() if len(st) else np.nan,
                     "mean_sign_stability": g.sign_stability.mean()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--prior", choices=["all40", "first20"], default="all40")
    a = ap.parse_args()
    out = OUT / a.prior
    out.mkdir(parents=True, exist_ok=True)
    table = panel_prior(a.prior)
    df = load_dataset()
    y = df["gsm_high_75"].to_numpy(int)
    all_oof, tables = [], []
    t0 = time.time()
    for arm in ("C", "CD"):
        cols = ARMS[arm]
        t = table.reindex(cols)
        binary = t["type"].astype(str).str.startswith("binary").to_numpy()
        prior = rf.Prior(t.log_or_mean.to_numpy(float), t.log_or_sd.to_numpy(float), t.p_nonnull.to_numpy(float))
        X = df[cols].to_numpy(float)
        perms = [np.random.default_rng(SEED + 36100 + k).permutation(len(cols)) for k in range(N_SHUFFLES)]
        res = Parallel(n_jobs=a.jobs)(delayed(one_repeat)(arm, r, X, y, binary, prior, perms) for r in REPEATS)
        all_oof += [row for r in res for row in r]
        tables.append(predictor_table(arm, X, y, binary, prior, cols))
    oof = pd.DataFrame(all_oof)
    oof.to_csv(out / "oof.csv.gz", index=False)
    summary, contrasts = summarise(oof, y)
    summary.to_csv(out / "summary.csv", index=False)
    contrasts.to_csv(out / "contrasts_vs_ridge.csv", index=False)
    w = oof.drop_duplicates(["arm", "repeat", "fold", "method"]).query("method in ['simple','proposed','simple_ext','proposed_ext']")
    w.groupby(["arm", "method"]).w.value_counts(normalize=True).rename("share").reset_index().to_csv(out / "selected_prior_weight.csv", index=False)
    pt = pd.concat(tables)
    pt.to_csv(out / "predictor_table.csv", index=False)
    tier_summary(pt).to_csv(out / "tier_summary.csv", index=False)
    corr = {}
    for arm, g in pt.groupby("arm"):
        lc = np.log1p(g.pubmed_count)
        corr[arm] = {"spearman_logcount_confidence": stats.spearmanr(lc, g.prior_confidence)[0],
                     "spearman_logcount_abs_prior": stats.spearmanr(lc, g.prior_mean_std.abs())[0],
                     "spearman_logcount_agreement_stable": stats.spearmanr(lc[g.stable], g.sign_agrees[g.stable].astype(float))[0] if g.stable.sum() > 2 else None}
    (out / "literature_density_correlations.json").write_text(json.dumps(corr, indent=2))
    print(f"done in {time.time() - t0:.0f} s ->", out)


if __name__ == "__main__":
    main()
