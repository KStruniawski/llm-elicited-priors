#!/usr/bin/env python3
"""Pilot: repeated nested cross-validation of all models on all feature arms.

Usage: python 02_pilot_repeated_nested_cv.py [--arms B A ...] [--models ridge ...] [--repeats 10]

Each (arm, model) combination is written to results/02_pilot_repeated_nested_cv/oof/<arm>__<model>.csv as soon as it
finishes; existing files are skipped, so an interrupted run can simply be restarted. Several processes can work on
different arms in parallel.
"""

from __future__ import annotations

import argparse
import logging
import time

from common import ARMS, MODEL_NAMES, RESULTS, configure_logging, load_dataset, run_repeated_cv, write_manifest

OUT = RESULTS / "02_pilot_repeated_nested_cv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    for noisy in ("lightning", "lightning.pytorch", "pytorch_lightning"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    (OUT / "oof").mkdir(parents=True, exist_ok=True)
    tag = "_".join(args.arms)
    log = configure_logging(OUT, f"pilot_run_{tag}")
    df = load_dataset()
    log.info("Pilot run: arms %s, models %s, %d repeats x 5 outer folds, n = %d (%d events).", args.arms, args.models, args.repeats, len(df), int(df.gsm_high_75.sum()))
    for arm in args.arms:
        for model in args.models:
            target = OUT / "oof" / f"{arm}__{model}.csv"
            if target.exists():
                log.info("skip %s / %s (exists)", arm, model)
                continue
            t0 = time.time()
            oof = run_repeated_cv(model, arm, df, range(args.repeats))
            oof.to_csv(target, index=False, encoding="utf-8")
            log.info("done %s / %s in %.0f s", arm, model, time.time() - t0)
    write_manifest(OUT, f"pilot_run_{tag}", arms=args.arms, models=args.models, repeats=args.repeats, outer_folds=5, inner_folds=4)


if __name__ == "__main__":
    main()
