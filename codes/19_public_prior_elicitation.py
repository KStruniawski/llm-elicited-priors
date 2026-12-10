#!/usr/bin/env python3
"""Public benchmark, step 3: elicit priors from the Groq LLM panel for every public dataset (generalisation of script 14).

Prompts contain only the population description, the outcome definition, and the predictor labels with units; no data, no dataset name,
no results. The key is read from GROQ_API_KEY. Answers are saved one by one, so a run can be stopped and resumed (including after a daily limit).

Usage (from codes/, with GROQ_API_KEY set):
  python 19_public_prior_elicitation.py --dry-run                 # write prompts only
  python 19_public_prior_elicitation.py --run [--datasets a b] [--models m1 m2] [--n-prompts 20]
  python 19_public_prior_elicitation.py --aggregate               # build the prior tables from the collected answers
  python 19_public_prior_elicitation.py --freeze                  # write checksums of the prior tables (do this before any benchmark run)
  python 19_public_prior_elicitation.py --mock                    # offline test with invented answers (writes to _mock_test only)

Outputs (results/19_public_prior_elicitation/<dataset>/): prompts.jsonl, raw_answers/<model>.jsonl, prior_table_by_model.csv, prior_table_pooled.csv
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import RESULTS, SEED, acquire_lock, configure_logging

m14 = importlib.import_module("14_prior_elicitation_llm")
OUT = Path(os.environ.get("ART3_ELICIT_OUT", RESULTS / "19_public_prior_elicitation"))  # set ART3_* variables to run the same script on the confirmation datasets
DATA = Path(os.environ.get("ART3_DATA_ROOT", RESULTS / "18_public_datasets"))
DEFAULT_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]  # the two independent families; gpt-oss-20b is left out here to save about 2 hours of Groq time
N_PROMPTS = 20
FRAMES = ["{p}", "Consider the following population. {p}", "A cohort is described as follows. {p}", "The data come from this setting: {p}"]


def dataset_ids() -> list[str]:
    return sorted(p.name for p in DATA.iterdir() if (p / "spec.json").exists())


def load(ds: str) -> tuple[dict, pd.DataFrame]:
    spec = json.loads((DATA / ds / "spec.json").read_text(encoding="utf-8"))
    d = pd.read_csv(DATA / ds / "dictionary.csv")
    d["type"] = np.where(d["type"] == "binary", "binary (yes = 1)", "continuous or ordinal (per +1 SD)")
    d["domain"] = ds
    return spec, d


def build_prompts(ds: str, spec: dict, variables: pd.DataFrame, n: int, scale: str | None = None) -> list[dict]:
    outcome = f"Outcome: {spec['outcome']}. All odds ratios refer to the odds of this outcome."
    prompts = []
    for i in range(n):
        rng = np.random.default_rng(SEED + 19000 + 100 * sorted(dataset_ids()).index(ds) + i)
        order = rng.permutation(len(variables))
        lines = [f"- {variables.variable[j]} | {variables.label[j]} | {variables.type[j]}" for j in order]
        task = m14.TASKS[(i // len(FRAMES)) % len(m14.TASKS)].replace("an echogenic plaque", "the outcome").replace("echogenic plaque (GSM >= 75)", "the outcome").replace("for echogenic plaque", "for the outcome")
        text = "\n\n".join([FRAMES[i % len(FRAMES)].format(p=spec["population"]), outcome, task, (scale or m14.SCALE), "Variables (name | description | type):\n" + "\n".join(lines), m14.FORMAT])
        prompts.append({"prompt_id": i, "text": text})
    return prompts


def run_dataset(ds: str, models: list[str], n: int, client, log, available: set[str]) -> bool:
    """Returns True when a daily limit stopped the run for one of the models."""
    spec, variables = load(ds)
    prompts = build_prompts(ds, spec, variables, n)
    folder = OUT / ds
    (folder / "raw_answers").mkdir(parents=True, exist_ok=True)
    with (folder / "prompts.jsonl").open("w", encoding="utf-8") as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    expected = set(variables.variable)
    for model in models:
        if model not in available:
            log.warning("model %s not available; skipped", model)
            continue
        path = folder / "raw_answers" / (model.replace("/", "__") + ".jsonl")
        done = {r["prompt_id"] for r in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()) if r.get("parsed_ok")} if path.exists() else set()
        window = m14.TokenWindow(m14.TPM_BUDGET)
        log.info("%s / %s: %d of %d prompts already answered", ds, model, len(done), len(prompts))
        for p in prompts:
            if p["prompt_id"] in done:
                continue
            stop = False
            for attempt in range(2):
                window.wait(4500)
                try:
                    content, usage = client.chat(model, m14.SYSTEM, p["text"], True, SEED + 100 * attempt + p["prompt_id"])
                except m14.DailyLimit as e:
                    log.warning("daily limit reached for %s (%s); rerun later to resume", model, str(e)[:100])
                    return True
                if content is None:
                    break
                window.add(int(usage.get("total_tokens", 4500)))
                ok = m14.parse_answer(content, expected) is not None
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"prompt_id": p["prompt_id"], "model": model, "attempt": attempt, "content": content, "usage": usage, "parsed_ok": ok, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")
                log.info("%s / %s prompt %d attempt %d: %s, %s tokens, %s", ds, model, p["prompt_id"], attempt, "ok" if ok else "PARSE FAILED", usage.get("total_tokens"), usage.get("finish_reason"))
                if ok:
                    break
    return False


def mock(ds: str, variables: pd.DataFrame, log) -> None:
    rng = np.random.default_rng(3)
    folder = OUT / "_mock_test" / ds
    (folder / "raw_answers").mkdir(parents=True, exist_ok=True)
    for model in ("mock_a", "mock_b"):
        with (folder / "raw_answers" / f"{model}.jsonl").open("w", encoding="utf-8") as f:
            for i in range(6):
                items = []
                for v in variables.variable:
                    med = float(np.exp(rng.normal(0, 0.3)))
                    items.append({"name": v, "direction": "higher" if med > 1 else "lower", "or_low": med * 0.7, "or_median": med, "or_high": med * 1.4, "p_nonnull": 0.5, "confidence": "low", "reason": "mock"})
                f.write(json.dumps({"prompt_id": i, "content": json.dumps({"variables": items})}) + "\n")
    m14.aggregate(folder / "raw_answers", variables, folder, log)


def main() -> None:
    parser = argparse.ArgumentParser()
    for flag in ("dry-run", "run", "aggregate", "freeze", "mock"):
        parser.add_argument(f"--{flag}", action="store_true")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--n-prompts", type=int, default=N_PROMPTS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = configure_logging(OUT, "run")
    datasets = args.datasets or dataset_ids()
    if args.dry_run:
        for ds in datasets:
            spec, variables = load(ds)
            prompts = build_prompts(ds, spec, variables, args.n_prompts)
            (OUT / ds).mkdir(exist_ok=True)
            (OUT / ds / "prompts.jsonl").write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in prompts) + "\n", encoding="utf-8")
            log.info("%s: %d prompts, %d variables, first prompt %d characters", ds, len(prompts), len(variables), len(prompts[0]["text"]))
    if args.run:
        acquire_lock(OUT / "run.lock")
        client = m14.Groq(log)
        available = set(client.list_models())
        # model by model, so that one model's daily limit does not block the others
        for model in args.models:
            for ds in datasets:
                if run_dataset(ds, [model], args.n_prompts, client, log, available):
                    break
    if args.mock:
        for ds in datasets:
            mock(ds, load(ds)[1], log)
    if args.aggregate:
        for ds in datasets:
            raw = OUT / ds / "raw_answers"
            if raw.exists() and any(raw.glob("*.jsonl")):
                m14.aggregate(raw, load(ds)[1], OUT / ds, log)
    if args.freeze:
        lines = []
        for ds in datasets:
            for name in ("prior_table_pooled.csv", "prior_table_by_model.csv"):
                p = OUT / ds / name
                if p.exists():
                    lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {ds}/{name}")
        (OUT / "prior_tables_FROZEN_checksums.txt").write_text("\n".join(lines) + f"\nFrozen {time.strftime('%Y-%m-%d %H:%M')} before any benchmark run uses an outcome. Do not edit.\n", encoding="utf-8")
        log.info("froze %d prior tables", len(lines))


if __name__ == "__main__":
    main()
