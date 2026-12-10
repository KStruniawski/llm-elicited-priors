#!/usr/bin/env python3
"""Pilot: learning curves. How does cross-validated AUC change with the number of patients used?

For n < 80, stratified random subsamples (same outcome proportion) are drawn; each subsample is evaluated with
5-fold cross-validation (one partition). For n = 80 the full cohort is evaluated with the same number of
different partitions. The curve shows whether performance is still rising at n = 80, which is the basis for
planning a larger validation or retraining cohort. Extrapolation beyond 80 is deliberately not attempted in the pilot.

Outputs (results/05_pilot_learning_curves/): learning_curve_draws.csv, learning_curve_summary.csv
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from common import ARMS, RESULTS, SEED, auc, configure_logging, load_dataset, make_model, predict_score, write_manifest

OUT = RESULTS / "05_pilot_learning_curves"
SIZES = (40, 55, 70, 80)


def one_draw(model: str, arm: str, n: int, draw: int, X: np.ndarray, y: np.ndarray) -> dict:
    rng = np.random.default_rng(SEED + 500 * n + draw)
    if n < len(y):
        n1 = int(round(n * y.mean()))
        idx = np.concatenate([rng.choice(np.flatnonzero(y == 1), n1, replace=False), rng.choice(np.flatnonzero(y == 0), n - n1, replace=False)])
    else:
        idx = np.arange(len(y))
    Xs, ys = X[idx], y[idx]
    oof = np.zeros(len(ys))
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + 11 * draw + n).split(Xs, ys), start=1):
        est = make_model(model, SEED + draw * 13 + fold).fit(Xs[tr], ys[tr])
        oof[te] = predict_score(est, Xs[te])
    return {"model": model, "arm": arm, "n": n, "draw": draw, "auc": auc(ys, oof)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=15)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    log = configure_logging(OUT, "learning_curves")
    df = load_dataset()
    y = df["gsm_high_75"].to_numpy(dtype=int)
    t0 = time.time()
    jobs = [(m, a, n, d) for m in ("ridge", "extratrees", "catboost", "tabpfn_v2") for a in ("B", "C") for n in SIZES for d in range(args.draws)]
    X = {a: df[ARMS[a]].to_numpy(dtype=float) for a in ("B", "C")}
    res = Parallel(n_jobs=args.jobs)(delayed(one_draw)(m, a, n, d, X[a], y) for m, a, n, d in jobs)
    draws = pd.DataFrame(res)
    draws.to_csv(OUT / "learning_curve_draws.csv", index=False, encoding="utf-8")
    summary = draws.groupby(["model", "arm", "n"])["auc"].agg(mean_auc="mean", sd_auc="std", n_draws="count").reset_index()
    summary.to_csv(OUT / "learning_curve_summary.csv", index=False, encoding="utf-8")
    log.info("Learning-curve summary:\n%s", summary.round(3).to_string(index=False))
    log.info("Finished in %.0f s.", time.time() - t0)
    write_manifest(OUT, "learning_curves", sizes=SIZES, draws=args.draws)


if __name__ == "__main__":
    main()
