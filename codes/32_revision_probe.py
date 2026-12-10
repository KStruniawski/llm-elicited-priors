#!/usr/bin/env python3
"""Contamination probe for the three held-out datasets (frozen revision plan, Section 4; Reviewer 3, Comment 13).

Runs the unchanged method of script 20 (header continuation, 12 row-completion trials, dataset identification, no-memory guessers,
prespecified classification) on raw public files of the held-out sources, plus our derived NHANES 2011-2014 table as a negative control.
Raw files are converted once to CSV in data_public_cache/probe_csv/ with their original column and row order.

Usage (from codes/):  ../.venv_ml/bin/python 32_revision_probe.py --prepare
                      GROQ_API_KEY=... ../.venv_ml/bin/python 32_revision_probe.py --run      then  --score
                      ../.venv_ml/bin/python 32_revision_probe.py --mock                  (offline check of the probe machinery)
Outputs: results/32_revision_probe/
"""
from __future__ import annotations

import argparse
import importlib

import pandas as pd

from common import ROOT, RESULTS, acquire_lock, configure_logging

m20 = importlib.import_module("20_public_memorisation_probe")
CACHE = ROOT / "data_public_cache"
CSV = CACHE / "probe_csv"
m20.OUT = RESULTS / "32_revision_probe"
m20.SOURCES = {
    "gusto_rda": (CSV / "gusto.csv", "utf-8", "public"),
    "physionet2012_outcomes_a": (CACHE / "physionet2012" / "Outcomes-a.txt", "utf-8", "public"),
    "nhanes_demo_g_2011_12": (CSV / "DEMO_G.csv", "utf-8", "public"),
    "nhanes_diabetes_2011_14_derived": (RESULTS / "26_confirmation_datasets" / "nhanes_diabetes_2011_14" / "pool.csv.gz", "utf-8", "negative control"),
}


def prepare(log):
    import rdata
    CSV.mkdir(parents=True, exist_ok=True)
    converted = rdata.read_rda(str(CACHE / "gusto.rda"))
    gusto = next(iter(converted.values()))
    pd.DataFrame(gusto).to_csv(CSV / "gusto.csv", index=False)
    pd.read_sas(CACHE / "nhanes" / "DEMO_G.xpt", format="xport").to_csv(CSV / "DEMO_G.csv", index=False)
    for name, (path, _, kind) in m20.SOURCES.items():
        h, rows, skip = m20.load_source(name)
        log.info("%s (%s): %d columns used, %d rows, %d index-like columns skipped", name, kind, len(h), len(rows), len(skip))


def mock(log):
    """Offline check, as script 20's mock: a perfect memoriser must be flagged and a last-row copier must not."""
    import json
    out = m20.OUT / "_mock_test"
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for name in m20.SOURCES:
        header, rows, skip = m20.load_source(name)
        for model in ("mock_memoriser", "mock_guesser"):
            recs.append({"source": name, "model": model, "test": "header", "trial": 0,
                         "answer": "\n".join(m20.line(r) for r in rows[:3]) if model == "mock_memoriser" else "garbage"})
            recs.append({"source": name, "model": model, "test": "identify", "trial": 0, "answer": "unknown"})
            for t in range(m20.N_TRIALS):
                pr = m20.prompts_for(name, header, rows, t)
                recs.append({"source": name, "model": model, "test": "row", "trial": t,
                             "answer": m20.line(pr["truth"]) if model == "mock_memoriser" else m20.line(pr["context"][-1])})
    path = out / "trials.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    m20.score(path, out, log)
    cls = pd.read_csv(out / "classification.csv")
    assert (cls[cls.model == "mock_memoriser"].classification == "likely memorised").all(), cls
    assert (cls[cls.model == "mock_guesser"].classification != "likely memorised").all(), cls
    log.info("mock: memoriser flagged and guesser not flagged in all %d sources", len(m20.SOURCES))


def main():
    ap = argparse.ArgumentParser()
    for flag in ("prepare", "run", "score", "mock"):
        ap.add_argument(f"--{flag}", action="store_true")
    ap.add_argument("--models", nargs="+", default=m20.DEFAULT_MODELS)
    a = ap.parse_args()
    m20.OUT.mkdir(parents=True, exist_ok=True)
    log = configure_logging(m20.OUT, "probe")
    if a.prepare:
        prepare(log)
    if a.run:
        acquire_lock(m20.OUT / "run.lock")
        m20.run(a.models, log)
    if a.score:
        m20.score(m20.OUT / "trials.jsonl", m20.OUT, log)
    if a.mock:
        mock(log)


if __name__ == "__main__":
    main()
