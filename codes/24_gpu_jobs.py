#!/usr/bin/env python3
"""Local-panel elicitation on the GPU machine: create the job files, and ingest the answers afterwards.

make    writes gpu_bundle/jobs/<variant>__<dataset>.jsonl (prompts for the 4090 machine; nothing else needs to be installed there)
ingest  reads the answer files copied back from gpu_bundle/out/ and builds prior tables in the same layout as script 19:
          results/24_local_panel/local_<variant>/<dataset>/prior_table_pooled.csv      (local models only)
          results/24_local_panel/combined_baseline/<dataset>/prior_table_pooled.csv    (Groq panel + local baseline answers)

Variants:
  baseline   the prompt used for the Groq panel (independent associations)
  adjusted   the same prompt, but asks for the effect as it would appear in a multivariable logistic regression containing ALL the listed variables

Usage:
  python 24_gpu_jobs.py make [--datasets dev|all|id id ...] [--variants baseline adjusted] [--n-prompts 12]
  python 24_gpu_jobs.py ingest --answers PATH_TO_COPIED_out_FOLDER [--variants baseline adjusted]
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import shutil

import pandas as pd

from common import ROOT, RESULTS, configure_logging

p19 = importlib.import_module("19_public_prior_elicitation")
m14 = p19.m14
OUT = RESULTS / "24_local_panel"
JOBS = ROOT / "gpu_bundle" / "jobs"
ADJUSTED_SCALE = ("Scale of the odds ratio: for a binary variable, yes versus no (or present versus absent); for any other variable, per +1 standard deviation "
                  "of that variable in a typical patient population of this kind. An odds ratio of 1 means no association. Give the odds ratio as it would appear in a "
                  "multivariable logistic regression model that contains ALL the listed variables at once, that is, adjusted for all the other variables in the list.")
SCALES = {"baseline": None, "adjusted": ADJUSTED_SCALE}


def safe(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", model)


def make(args) -> None:
    JOBS.mkdir(parents=True, exist_ok=True)
    ids = p19.dataset_ids() if args.datasets in (["dev"], ["all"]) else args.datasets
    for variant in args.variants:
        for ds in ids:
            spec, variables = p19.load(ds)
            prompts = p19.build_prompts(ds, spec, variables, args.n_prompts, SCALES[variant])
            with (JOBS / f"{variant}__{ds}.jsonl").open("w", encoding="utf-8") as f:
                for p in prompts:
                    f.write(json.dumps({"job_id": f"{variant}|{ds}|{p['prompt_id']}", "system": m14.SYSTEM, "text": p["text"], "expected": list(variables.variable), "json_mode": True}, ensure_ascii=False) + "\n")
    print(f"wrote {len(list(JOBS.glob('*.jsonl')))} job files with {args.n_prompts} prompts each to {JOBS}")


def ingest(args) -> None:
    log = configure_logging(OUT, "ingest")
    answers = {}
    for path in sorted(args.answers.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            variant, ds, prompt_id = r["job_id"].split("|")
            answers.setdefault((variant, ds), {}).setdefault(r["model"], []).append({"prompt_id": int(prompt_id), "model": r["model"], "content": r["content"], "parsed_ok": r["parsed_ok"], "attempt": r["attempt"]})
    for (variant, ds), by_model in answers.items():
        raw = OUT / f"local_{variant}" / ds / "raw_answers"
        raw.mkdir(parents=True, exist_ok=True)
        for model, recs in by_model.items():
            (raw / f"{safe(model)}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
        m14.aggregate(raw, p19.load(ds)[1], OUT / f"local_{variant}" / ds, log)
        if variant == "baseline":  # combined panel: Groq answers + local answers for the same prompts
            comb = OUT / "combined_baseline" / ds / "raw_answers"
            comb.mkdir(parents=True, exist_ok=True)
            for src in list((p19.OUT / ds / "raw_answers").glob("*.jsonl")) + list(raw.glob("*.jsonl")):
                shutil.copy(src, comb / src.name)
            m14.aggregate(comb, p19.load(ds)[1], OUT / "combined_baseline" / ds, log)
    log.info("ingested: %s", {k: {m: len(v) for m, v in d.items()} for k, d in answers.items()})


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--datasets", nargs="+", default=["dev"])
    m.add_argument("--variants", nargs="+", default=["baseline", "adjusted"], choices=list(SCALES))
    m.add_argument("--n-prompts", type=int, default=12)
    i = sub.add_parser("ingest")
    i.add_argument("--answers", type=lambda s: __import__("pathlib").Path(s), required=True)
    i.add_argument("--variants", nargs="+", default=["baseline", "adjusted"])
    args = parser.parse_args()
    make(args) if args.cmd == "make" else ingest(args)


if __name__ == "__main__":
    main()
