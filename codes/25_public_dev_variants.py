#!/usr/bin/env python3
"""Development phase of the pipeline paper: variants of prior-anchored regression, evaluated on the seven DEVELOPMENT outcomes only.

Protocol (fixed before this run; see Confirmation_protocol.md): the seven public outcomes of script 18 are the development set; a separate, locked
confirmation set is used once, after the pipeline has been frozen. Variants (each one method, no extra tuning beyond the inner cross-validation on AUC):
  M0   ridge (comparator)                          M6   baseline anchored ridge (one global prior weight)
  V1   confidence-weighted: prior mean x (LLM probability of a non-null association)^gamma, gamma in {0,1,2}
  V2   precision-weighted: penalty weights from the width of the LLM's interval^delta, delta in {0,1}
  V12  V1 and V2 together
  V5   anchored elastic net: L1 share rho in {0.5, 1}
Controls for every variant that uses the prior: the same method with the prior table shuffled over the variables (rows of mean, confidence and precision permuted together; 5 shuffles).
Ceiling: oracle prior (coefficients from the reference split).
Selection rule (declared in advance): the final candidate is the variant with the highest pooled gain over ridge at n = 80 among those with (a) no outcome more than 0.01
below ridge and (b) pooled gain over its own shuffled control of at least 0.01; if none passes, the baseline M6 is kept.

Usage: python 25_public_dev_variants.py [--prior-root DIR] [--label NAME] [--sizes 40 80] [--draws 30] [--jobs 4] [--analyse-only]
Outputs (results/25_public_dev_variants/<label>/): runs/*.csv, paired_differences.csv, meta_analysis.csv, selection.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score

from anchor_methods import anchored_fit_predict, anchored_general_fit_predict
from common import RESULTS, SEED, configure_logging, make_model, predict_score, write_manifest

b21 = importlib.import_module("21_public_benchmark_runner")
a22 = importlib.import_module("22_public_analysis")
OUT = Path(os.environ.get("ART3_VARIANTS_OUT", RESULTS / "25_public_dev_variants"))
W = b21.WEIGHTS
N_SHUFFLES = 5
VARIANTS = ["M6_baseline", "V1_conf", "V2_prec", "V12_conf_prec", "V5_enet"]
SHUFFLED = ["M6_baseline", "V1_conf", "V2_prec", "V12_conf_prec"]


def load_prior(root, ds):
    dictionary = pd.read_csv(b21.DATA / ds / "dictionary.csv")
    prior = pd.read_csv(root / ds / "prior_table_pooled.csv").set_index("variable").reindex(dictionary.variable)
    return dictionary, prior


def fit_variant(name, Xtr, ytr, Xte, beta, conf, prec, seed):
    kw = {"M6_baseline": {}, "V1_conf": dict(conf=conf, gammas=(0.0, 1.0, 2.0)), "V2_prec": dict(prec=prec, deltas=(0.0, 1.0)),
          "V12_conf_prec": dict(conf=conf, prec=prec, gammas=(0.0, 1.0, 2.0), deltas=(0.0, 1.0)), "V5_enet": dict(rhos=(0.5, 1.0))}[name]
    return anchored_general_fit_predict(Xtr, ytr, Xte, beta, weights=W, seed=seed, **kw)


def one_draw(ds, n, draw, ds_index, pool, dictionary, prior, oracle, test_cap):
    for noisy in ("lightning", "lightning.pytorch", "pytorch_lightning"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    columns = list(dictionary.variable)
    X, y = pool[columns].to_numpy(float), pool.outcome.to_numpy(int)
    rng = np.random.default_rng(SEED + 21000 + 1000 * ds_index + 10 * n + draw)  # same draws as script 21
    tr, te = b21.make_draw(y, n, rng, test_cap)
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    seed = SEED + 77 * draw + n
    types = dictionary.type.to_numpy()
    llm = b21.to_standardised(prior.log_or_mean.to_numpy(float), types, Xtr)
    conf = prior.p_nonnull.to_numpy(float)
    sd_std = b21.to_standardised(np.maximum(prior.log_or_sd.to_numpy(float), 0.05), types, Xtr)
    prec = 1.0 / np.maximum(sd_std, 0.02) ** 2
    rows = []

    def add(method, score, **extra):
        rows.append({"dataset": ds, "n": n, "draw": draw, "method": method, "auc": roc_auc_score(yte, score), **extra})

    add("M0_ridge", predict_score(make_model("ridge", seed).fit(Xtr, ytr), Xte))
    for name in VARIANTS:
        o = fit_variant(name, Xtr, ytr, Xte, llm, conf, prec, seed)
        add(name, o["score"], gamma=o["gamma"], delta=o["delta"], rho=o["rho"], prior_weight=o["prior_weight"])
    for name in SHUFFLED:
        for k in range(1, N_SHUFFLES + 1):
            perm = rng.permutation(len(llm))
            o = fit_variant(name, Xtr, ytr, Xte, llm[perm], conf[perm], prec[perm], seed)
            add(f"{name}__shuffled_{k}", o["score"], prior_weight=o["prior_weight"])
    o = anchored_fit_predict(Xtr, ytr, Xte, oracle + 0.3 * np.std(oracle) * rng.standard_normal(len(oracle)), weights=W, seed=seed, criterion="auc")
    add("M9_oracle", o["score"], prior_weight=o["prior_weight"])
    return rows


def pooled(diffs, comparison, n, datasets=None):
    d = diffs[(diffs.comparison == comparison) & (diffs.n == n)]
    if datasets is not None:
        d = d[d.dataset.isin(datasets)]
    d = d.assign(study=d.dataset.map(lambda x: a22.STUDY.get(x, x)))
    s = d.groupby("study").agg(y=("mean_diff", "mean"), v=("se", lambda x: float(np.mean(x**2)))).reset_index()
    return a22.random_effects(s.y.to_numpy(), s.v.to_numpy())


def analyse(folder, log):
    sizes = sorted({int(p.stem.split("__n")[1]) for p in (folder / "runs").glob("*.csv")})
    rows = []
    for n in sizes:
        d = pd.concat([pd.read_csv(p) for p in sorted((folder / "runs").glob(f"*__n{n}.csv"))], ignore_index=True)
        for v in SHUFFLED:
            sh = d[d.method.str.startswith(f"{v}__shuffled_")].groupby(["dataset", "n", "draw"]).auc.mean().reset_index().assign(method=f"{v}__shuffled_mean")
            d = pd.concat([d, sh], ignore_index=True)
        w = d.pivot_table(index=["dataset", "n", "draw"], columns="method", values="auc").reset_index()
        for ds, g in w.groupby("dataset"):
            comps = {f"{v}_vs_M0": (v, "M0_ridge") for v in VARIANTS} | {f"{v}_vs_M6": (v, "M6_baseline") for v in VARIANTS if v != "M6_baseline"} | {f"{v}_vs_shuffled": (v, f"{v}__shuffled_mean") for v in SHUFFLED} | {"M9_vs_M0": ("M9_oracle", "M0_ridge")}
            for name, (a, b) in comps.items():
                diff = (g[a] - g[b]).to_numpy()
                se = diff.std(ddof=1) / np.sqrt(len(diff))
                rows.append({"dataset": ds, "n": n, "comparison": name, "mean_diff": diff.mean(), "se": se, "ci_low": diff.mean() - student_t.ppf(0.975, len(diff) - 1) * se, "ci_high": diff.mean() + student_t.ppf(0.975, len(diff) - 1) * se})
    diffs = pd.DataFrame(rows)
    diffs.to_csv(folder / "paired_differences.csv", index=False, encoding="utf-8")
    meta = pd.DataFrame([{"n": n, "comparison": c, **pooled(diffs, c, n)} for n in sizes for c in sorted(diffs.comparison.unique())])
    meta.to_csv(folder / "meta_analysis.csv", index=False, encoding="utf-8")
    show = meta[meta.comparison.str.endswith("_vs_M0") | meta.comparison.str.endswith("_vs_M6") | meta.comparison.str.endswith("_vs_shuffled")]
    log.info("Pooled differences:\n%s", show[["n", "comparison", "pooled", "ci_low", "ci_high", "i2"]].round(4).to_string(index=False))
    sel = {}
    d80 = diffs[diffs.n == 80]
    for v in VARIANTS:
        per = d80[d80.comparison == f"{v}_vs_M0"].set_index("dataset").mean_diff
        m0 = pooled(diffs, f"{v}_vs_M0", 80)
        sh = pooled(diffs, f"{v}_vs_shuffled", 80) if v in SHUFFLED else None
        sel[v] = {"pooled_gain_over_ridge_n80": m0["pooled"], "ci": [m0["ci_low"], m0["ci_high"]], "worst_outcome_gain": float(per.min()), "no_outcome_below_minus_0.01": bool(per.min() >= -0.01),
                  "pooled_gain_over_own_shuffled": None if sh is None else sh["pooled"], "passes_shuffled_ge_0.01": None if sh is None else bool(sh["pooled"] >= 0.01)}
    eligible = {v: s for v, s in sel.items() if s["no_outcome_below_minus_0.01"] and (s["passes_shuffled_ge_0.01"] in (True, None))}
    best = max(eligible, key=lambda v: eligible[v]["pooled_gain_over_ridge_n80"]) if eligible else "M6_baseline"
    out = {"variants": sel, "selected_by_rule": best, "oracle_gain_n80": pooled(diffs, "M9_vs_M0", 80)}
    (folder / "selection.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    log.info("Selection by the pre-declared rule: %s\n%s", best, json.dumps(sel, indent=1, default=float))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior-root", default=str(b21.PRIORS))
    parser.add_argument("--label", default="groq_baseline")
    parser.add_argument("--sizes", nargs="+", type=int, default=[40, 80])
    parser.add_argument("--draws", type=int, default=30)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--test-cap", type=int, default=6000)
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()
    folder = OUT / args.label
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    log = configure_logging(folder, "dev_variants")
    root, ids, t0 = importlib.import_module("pathlib").Path(args.prior_root), b21.dataset_ids(), time.time()
    if not args.analyse_only:
        for ds in ids:
            pool, ref, _, _ = b21.load(ds, "real")
            dictionary, prior = load_prior(root, ds)
            oracle = b21.oracle_beta(ref, list(dictionary.variable))
            for n in args.sizes:
                target = folder / "runs" / f"{ds}__n{n}.csv"
                if target.exists():
                    continue
                res = Parallel(n_jobs=args.jobs)(delayed(one_draw)(ds, n, d, ids.index(ds), pool, dictionary, prior, oracle, args.test_cap) for d in range(args.draws))
                frame = pd.DataFrame([r for chunk in res for r in chunk])
                frame.to_csv(target, index=False, encoding="utf-8")
                log.info("%s n=%d done (%.0f s): ridge %.3f, baseline %.3f, V12 %.3f", ds, n, time.time() - t0, frame[frame.method == "M0_ridge"].auc.mean(),
                         frame[frame.method == "M6_baseline"].auc.mean(), frame[frame.method == "V12_conf_prec"].auc.mean())
    analyse(folder, log)
    write_manifest(folder, "dev_variants", prior_root=str(root), sizes=args.sizes, draws=args.draws, variants=VARIANTS)


if __name__ == "__main__":
    main()
