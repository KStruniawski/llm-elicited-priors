#!/usr/bin/env python3
"""Unified re-analysis for the Article 3 major revision (frozen plan, Sections 1-3; models 1-13 of Section 2).

For each outcome x training size x sampling arm: one fixed natural-prevalence test set, up to 30 disjoint training draws,
all models fitted on the same draw with the same inner folds. Writes per-draw metrics, test-set predictions (for the
two-level bootstrap) and coefficients (for the stability analyses). Completed cells are skipped, so runs can resume.

Usage (from codes/):
  ../.venv_ml/bin/python 30_revision_unified.py --datasets gusto_death_30d --sizes 80 --arm enriched --jobs 8
  options: --prior-source original|<folder in results/31_revision_priors>  --tabpfn-sizes 80 320  --no-tabpfn  --max-draws 30
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one BLAS thread per worker; parallelism is across draws

import argparse
import hashlib
import json
import logging
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import revision_framework as rf
from common import RESULTS, SEED, configure_logging, make_model, predict_score

ROOT = RESULTS.parent
PLAN = ROOT / "revision" / "Revision_analysis_plan_2026-11-26.md"
OUT = Path(os.environ.get("ART3_REVISION_OUT", RESULTS / "30_revision_unified"))
DEV = ["brfss_diabetes", "ist_death_14d", "ist_death_6mo", "nhanes_ckd", "nhanes_hypertension", "readmission_30d", "support2_hospital_death"]
HELD = ["gusto_death_30d", "nhanes_diabetes_2011_14", "physionet2012_death"]
ALL = DEV + HELD   # fixed order: ds_index enters the seeds
N_SHUFFLES = 5
SHUFFLED_FAMILIES = ("simple", "proposed", "conf_only", "prec_only", "enet")
COEF_METHODS = ("ridge", "simple", "proposed", "conf_only", "prec_only", "prec_no_mean", "enet", "map")


def data_dir(ds: str) -> Path:
    return RESULTS / ("18_public_datasets" if ds in DEV else "26_confirmation_datasets") / ds


def prior_dir(ds: str, source: str) -> Path:
    if source == "original":
        return RESULTS / ("19_public_prior_elicitation" if ds in DEV else "26_confirmation_elicitation") / ds
    return RESULTS / "31_revision_priors" / source / ds


def load(ds: str, source: str):
    d = data_dir(ds)
    dictionary = pd.read_csv(d / "dictionary.csv")
    cols = list(dictionary.variable)
    pool, ref = pd.read_csv(d / "pool.csv.gz"), pd.read_csv(d / "reference.csv.gz")
    pt = pd.read_csv(prior_dir(ds, source) / "prior_table_pooled.csv").set_index("variable").reindex(cols)
    if pt.log_or_mean.isna().any():
        raise ValueError(f"{ds}: prior table lacks variables {list(pt.index[pt.log_or_mean.isna()])}")
    prior = rf.Prior(pt.log_or_mean.to_numpy(float), pt.log_or_sd.to_numpy(float), pt.p_nonnull.to_numpy(float))
    return (cols, dictionary.type.eq("binary").to_numpy(), pool[cols].to_numpy(float), pool.outcome.to_numpy(int),
            ref[cols].to_numpy(float), ref.outcome.to_numpy(int), prior)


def tabpfn_info(est) -> dict:
    info = {}
    for obj in (est, getattr(est, "steps", [[None, None]])[-1][-1] if hasattr(est, "steps") else None):
        if obj is None:
            continue
        for attr in ("model_path", "model_path_", "checkpoint_path", "model_version"):
            if hasattr(obj, attr):
                info[attr] = str(getattr(obj, attr))
    return info


def one_draw(ds, n, arm, draw, train_idx, test_idx, pi_pool, X, y, binary, prior, beta_ref, use_tabpfn):
    for noisy in ("lightning", "lightning.pytorch", "pytorch_lightning"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    ds_index = ALL.index(ds)
    Xtr, ytr, Xte, yte = X[train_idx], y[train_idx], X[test_idx], y[test_idx]
    folds = rf.inner_folds(ytr, seed=SEED + 32000 + 1000 * ds_index + n + 37 * draw)
    rng = np.random.default_rng(SEED + 33000 + 1000 * ds_index + 10 * n + draw + (500 if arm == "natural" else 0))
    pi_train = float(ytr.mean())
    rows, scores, coefs, extra_info = [], {}, [], {}

    def add(method, score, coef=None, **meta):
        scores[method] = score.astype(np.float32)
        row = {"dataset": ds, "n": n, "arm": arm, "draw": draw, "method": method, **rf.metrics(yte, score), **meta}
        if arm == "enriched":
            cm = rf.metrics(yte, rf.prior_correction(score, pi_pool, pi_train))
            row.update({f"{k}_corrected": v for k, v in cm.items() if k != "auc"})
        rows.append(row)
        if coef is not None and method in COEF_METHODS:
            coefs.append((method, coef))

    t0 = time.time()
    for fam in ("ridge", "simple", "proposed", "conf_only", "prec_only", "prec_no_mean", "enet"):
        o = rf.tune_and_fit(Xtr, ytr, Xte, prior, binary, fam, folds)
        c = o["config"]
        add(fam, o["score"], o["coef"], w=c.w, gamma=c.gamma, delta=c.delta, rho=c.rho, alpha=c.alpha, n_masked=o["n_masked"], max_abs_z_test=o["max_abs_z_test"])
    o = rf.fixed_map(Xtr, ytr, Xte, prior, binary)
    add("map", o["score"], o["coef"], n_masked=o["n_masked"])
    for k in range(1, N_SHUFFLES + 1):
        perm = rng.permutation(len(binary))
        for fam in SHUFFLED_FAMILIES:
            o = rf.tune_and_fit(Xtr, ytr, Xte, prior.permuted(perm), binary, fam, folds)
            add(f"{fam}__shuffled_{k}", o["score"], w=o["config"].w, alpha=o["config"].alpha)
    noise = 0.3 * np.std(beta_ref) * rng.standard_normal(len(beta_ref))
    ref_prior = rf.Prior(beta_ref + noise, np.full(len(beta_ref), 0.3), np.ones(len(beta_ref)), per_sd=True)
    o = rf.tune_and_fit(Xtr, ytr, Xte, ref_prior, binary, "simple", folds)
    add("reference_informed", o["score"], w=o["config"].w, alpha=o["config"].alpha)
    add("llm_lasso_type", rf.llm_lasso_type(Xtr, ytr, Xte, prior.p_nonnull, folds))
    seed = SEED + 77 * draw + n
    add("sklearn_ridge_original", predict_score(make_model("ridge", seed).fit(Xtr, ytr), Xte))
    if use_tabpfn:
        est = make_model("tabpfn_v2_5", seed).fit(Xtr, ytr)
        add("tabpfn_2_5", predict_score(est, Xte))
        extra_info = tabpfn_info(est)
    for row in rows:
        row["seconds_draw"] = round(time.time() - t0, 1)
    return rows, scores, coefs, extra_info


def run_cell(ds, n, arm, source, jobs, tabpfn_sizes, max_draws, log):
    out = OUT / source / arm
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{ds}__n{n}"
    if (stem.with_suffix(".csv")).exists():
        log.info("skip %s n=%s %s (exists)", ds, n, arm)
        return
    cols, binary, X, y, Xref, yref, prior = load(ds, source)
    ds_index = ALL.index(ds)
    test_idx, pool_idx = rf.fixed_test_split(y, seed=SEED + 30000 + ds_index)
    draws = rf.disjoint_draws(y, pool_idx, n, arm, seed=SEED + 31000 + 1000 * ds_index + 10 * n + (1 if arm == "natural" else 0), max_draws=max_draws)
    pi_pool = float(y[pool_idx].mean())
    beta_ref = rf.reference_beta(Xref, yref)
    use_tabpfn = n in tabpfn_sizes
    log.info("%s n=%s %s: test %d (prev %.3f), pool %d, R = %d disjoint draws, TabPFN %s", ds, n, arm, len(test_idx), y[test_idx].mean(), len(pool_idx), len(draws), use_tabpfn)
    t0 = time.time()
    res = Parallel(n_jobs=jobs)(delayed(one_draw)(ds, n, arm, r, tr, test_idx, pi_pool, X, y, binary, prior, beta_ref, use_tabpfn) for r, tr in enumerate(draws))
    rows = [row for r in res for row in r[0]]
    methods = list(res[0][1])
    np.savez_compressed(stem.parent / f"{stem.name}_scores.npz", y_test=y[test_idx].astype(np.int8), test_idx=test_idx, methods=np.array(methods),
                        scores=np.stack([np.stack([r[1][m] for m in methods]) for r in res]), train_idx=np.stack(draws))
    pd.DataFrame([{"draw": d, "method": m, "variable": v, "coef": c} for d, r in enumerate(res) for m, cf in r[2] for v, c in zip(cols, cf)]).to_csv(
        stem.parent / f"{stem.name}_coef.csv.gz", index=False)
    pd.DataFrame(rows).to_csv(stem.with_suffix(".csv"), index=False)   # written last: marks the cell complete
    info = {"dataset": ds, "n": n, "arm": arm, "prior_source": source, "R": len(draws), "test_n": len(test_idx), "test_prevalence": float(y[test_idx].mean()),
            "pool_n": len(pool_idx), "pool_prevalence": pi_pool, "test_idx_sha256": hashlib.sha256(test_idx.tobytes()).hexdigest(),
            "train_idx_sha256": hashlib.sha256(np.stack(draws).tobytes()).hexdigest(), "seconds": round(time.time() - t0, 1), "tabpfn": res[0][3]}
    (stem.parent / f"{stem.name}_cell.json").write_text(json.dumps(info, indent=2))
    log.info("done %s n=%s %s in %.0f s", ds, n, arm, time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=ALL)
    ap.add_argument("--sizes", nargs="+", type=int, default=[40, 80, 160, 320])
    ap.add_argument("--arm", choices=["enriched", "natural"], default="enriched")
    ap.add_argument("--prior-source", default="original")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--tabpfn-sizes", nargs="*", type=int, default=[80, 320])
    ap.add_argument("--no-tabpfn", action="store_true")
    ap.add_argument("--max-draws", type=int, default=rf.MAX_DRAWS)
    a = ap.parse_args()
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    if plan_sha != rf.PLAN_SHA256:
        sys.exit(f"Frozen plan checksum mismatch ({plan_sha}); record an amendment before running.")
    (OUT / a.prior_source / a.arm).mkdir(parents=True, exist_ok=True)
    log = configure_logging(OUT / a.prior_source / a.arm, "run")
    import numpy, scipy, sklearn
    manifest = {"argv": sys.argv, "plan_sha256": plan_sha, "python": platform.python_version(), "numpy": numpy.__version__, "pandas": pd.__version__,
                "scipy": scipy.__version__, "sklearn": sklearn.__version__, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import tabpfn
        manifest["tabpfn"] = getattr(tabpfn, "__version__", "unknown")
    except Exception:
        manifest["tabpfn"] = None
    (OUT / a.prior_source / a.arm / f"manifest_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(manifest, indent=2))
    sizes_tabpfn = [] if a.no_tabpfn else a.tabpfn_sizes
    for ds in a.datasets:
        for n in a.sizes:
            run_cell(ds, n, a.arm, a.prior_source, a.jobs, sizes_tabpfn, a.max_draws, log)


if __name__ == "__main__":
    main()
