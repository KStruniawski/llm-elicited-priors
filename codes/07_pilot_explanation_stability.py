#!/usr/bin/env python3
"""Pilot: stability of grouped held-out permutation importance, with a permuted-outcome null.

For every repeat, the five outer-fold models predict their held-out patients; each domain group of variables is then
permuted jointly within the held-out fold (same row permutation for all columns of the group) and the drop in pooled
out-of-fold AUC is the importance of that group. Importance is judged by stability across repeats and compared with the
same statistics under permuted outcomes (where any apparent importance is chance).

Stability measures: mean pairwise Spearman correlation of the group-importance profile across repeats; for each group the
frequency of being among the two most important groups, the share of repeats with positive importance, and the SD.
Real-data stability is computed on all triples of repeats so that it is comparable with the null (3 repeats per permuted data set).

Outputs (results/07_pilot_explanation_stability/): group_importance_by_repeat.csv, group_summary.csv, stability_summary.csv, null_stability.csv
"""

from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from common import ARMS, DERIVED, DOMAINS, RESULTS, SEED, auc, configure_logging, load_dataset, make_model, outer_splits, predict_score, write_manifest

OUT = RESULTS / "07_pilot_explanation_stability"


def group_columns(arm: str) -> dict[str, list[int]]:
    columns = ARMS[arm]
    groups = {}
    for domain, cols in DOMAINS.items():
        idx = [columns.index(c) for c in cols if c in columns]
        if idx:
            groups[domain] = idx
    return groups


def importance_for_repeat(model: str, arm: str, repeat: int, X: np.ndarray, y: np.ndarray, n_perm: int, seed_shift: int = 0) -> list[dict]:
    groups = group_columns(arm)
    folds = outer_splits(y, repeat)
    fitted = [make_model(model, SEED + 1000 * repeat + f + seed_shift, None).fit(X[tr], y[tr]) for f, (tr, te) in enumerate(folds, start=1)]
    base = np.zeros(len(y))
    for est, (tr, te) in zip(fitted, folds):
        base[te] = predict_score(est, X[te])
    baseline = auc(y, base)
    rng = np.random.default_rng(SEED + 17 * repeat + seed_shift)
    rows = []
    for name, idx in groups.items():
        drops = []
        for _ in range(n_perm):
            perm_scores = np.zeros(len(y))
            for est, (tr, te) in zip(fitted, folds):
                Xt = X[te].copy()
                Xt[:, idx] = Xt[rng.permutation(len(te))][:, idx]
                perm_scores[te] = predict_score(est, Xt)
            drops.append(baseline - auc(y, perm_scores))
        rows.append({"model": model, "arm": arm, "repeat": repeat, "group": name, "importance": float(np.mean(drops)), "baseline_auc": baseline})
    return rows


def profile_stats(matrix: np.ndarray) -> tuple[float, float]:
    """matrix: repeats x groups. Returns mean pairwise Spearman and the top-2 frequency of the most frequent group."""
    pairs = [spearmanr(matrix[i], matrix[j])[0] for i, j in itertools.combinations(range(len(matrix)), 2)]
    top2 = np.argsort(-matrix, axis=1)[:, :2]
    freq = np.bincount(top2.ravel(), minlength=matrix.shape[1]) / len(matrix)
    return float(np.nanmean(pairs)), float(freq.max())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats-cheap", type=int, default=10)
    parser.add_argument("--repeats-tabpfn", type=int, default=6)
    parser.add_argument("--n-perm", type=int, default=5)
    parser.add_argument("--null-datasets", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    log = configure_logging(OUT, "explanation_stability")
    df = load_dataset()
    y = df["gsm_high_75"].to_numpy(dtype=int)
    t0 = time.time()
    rows = []
    for arm in ("C", "CD"):
        X = df[ARMS[arm]].to_numpy(dtype=float)
        for model in ("ridge", "extratrees"):
            res = Parallel(n_jobs=args.jobs)(delayed(importance_for_repeat)(model, arm, r, X, y, args.n_perm) for r in range(args.repeats_cheap))
            rows += [row for chunk in res for row in chunk]
            log.info("done %s / %s (%.0f s)", model, arm, time.time() - t0)
        for r in range(args.repeats_tabpfn):
            rows += importance_for_repeat("tabpfn_v2", arm, r, X, y, args.n_perm)
        log.info("done tabpfn_v2 / %s (%.0f s)", arm, time.time() - t0)
    imp = pd.DataFrame(rows)
    imp.to_csv(OUT / "group_importance_by_repeat.csv", index=False, encoding="utf-8")

    group_summary = (
        imp.groupby(["model", "arm", "group"])["importance"].agg(mean_importance="mean", sd_importance="std", share_positive=lambda s: float((s > 0).mean())).reset_index()
    )
    top2 = []
    for (model, arm), g in imp.groupby(["model", "arm"]):
        wide = g.pivot(index="repeat", columns="group", values="importance")
        ranks = wide.rank(axis=1, ascending=False)
        for group in wide.columns:
            top2.append({"model": model, "arm": arm, "group": group, "top2_frequency": float((ranks[group] <= 2).mean())})
    group_summary = group_summary.merge(pd.DataFrame(top2), on=["model", "arm", "group"])
    group_summary.to_csv(OUT / "group_summary.csv", index=False, encoding="utf-8")

    stability_rows = []
    for (model, arm), g in imp.groupby(["model", "arm"]):
        wide = g.pivot(index="repeat", columns="group", values="importance").to_numpy()
        stat_all = profile_stats(wide)
        triples = [profile_stats(wide[list(t)]) for t in itertools.combinations(range(len(wide)), 3)]
        stability_rows.append(
            {
                "model": model, "arm": arm, "n_repeats": len(wide),
                "mean_pairwise_spearman_all_repeats": stat_all[0], "max_top2_frequency_all_repeats": stat_all[1],
                "mean_pairwise_spearman_triples": float(np.mean([t[0] for t in triples])), "max_top2_frequency_triples": float(np.mean([t[1] for t in triples])),
            }
        )
    stability = pd.DataFrame(stability_rows)
    stability.to_csv(OUT / "stability_summary.csv", index=False, encoding="utf-8")
    log.info("Stability on the real outcome:\n%s", stability.round(3).to_string(index=False))

    # ---- permuted-outcome null for the cheap models on arm C
    null_rows = []
    X = df[ARMS["C"]].to_numpy(dtype=float)
    for model in ("ridge", "extratrees"):
        def one(i: int) -> dict:
            yp = np.random.default_rng(SEED + 9000 + i).permutation(y)
            mats = []
            for r in range(3):
                res = importance_for_repeat(model, "C", r, X, yp, args.n_perm, seed_shift=10_000 * (i + 1))
                mats.append([row["importance"] for row in res])
            sp, tf = profile_stats(np.array(mats))
            return {"model": model, "dataset": i, "mean_pairwise_spearman_3_repeats": sp, "max_top2_frequency_3_repeats": tf}
        null_rows += Parallel(n_jobs=args.jobs)(delayed(one)(i) for i in range(args.null_datasets))
        log.info("null done for %s (%.0f s)", model, time.time() - t0)
    null = pd.DataFrame(null_rows)
    null.to_csv(OUT / "null_stability.csv", index=False, encoding="utf-8")
    log.info("Null stability (permuted outcomes), mean over data sets:\n%s", null.groupby("model")[["mean_pairwise_spearman_3_repeats", "max_top2_frequency_3_repeats"]].agg(["mean", "std"]).round(3).to_string())
    log.info("Finished in %.0f s.", time.time() - t0)
    write_manifest(OUT, "explanation_stability", repeats_cheap=args.repeats_cheap, repeats_tabpfn=args.repeats_tabpfn, permutations_per_group=args.n_perm, null_datasets=args.null_datasets)


if __name__ == "__main__":
    main()
