#!/usr/bin/env python3
"""Public benchmark, step 4: has the LLM panel memorised the public datasets? (after Bordt et al., COLM 2024, "Elephants never forget")

Tests, run with temperature 0 on the original raw files (first 40 columns, original row order):
  header test        the header line is given; the model must write the next 3 lines of the file
  row completion     10 consecutive rows from a random position are given; the model must write the next row (12 trials)
  identification     the header is given; the model is asked which public dataset it is (descriptive only)
Negative controls (data that cannot have been memorised): the NHANES-derived tables (outcomes defined by us; rows in arbitrary order), and for every
dataset two no-memory guessers: copy of the last context row, and column-wise most frequent value of the context rows.

Scoring excludes index-like columns (monotone sequences). A row is an exact match when every scored field equals the truth.
Pre-specified classification per dataset and model:
  likely memorised   >= 2 of 12 row-completion trials are exact matches whose truth row is not identical to either guesser's row, OR any exact match in the header test
  possible           mean field-match rate exceeds the best guesser's by >= 0.10 (Mann-Whitney p < 0.01 over trials)
  no evidence        otherwise

Usage (from codes/, GROQ_API_KEY set):  python 20_public_memorisation_probe.py --run [--models m1 m2] | --score | --mock
Outputs (results/20_public_memorisation_probe/): trials.jsonl, identification_answers.csv, scores_by_trial.csv, classification.csv
"""

from __future__ import annotations

import argparse
import csv
import importlib
import io
import json
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from common import ROOT, RESULTS, SEED, acquire_lock, configure_logging

m14 = importlib.import_module("14_prior_elicitation_llm")
OUT = RESULTS / "20_public_memorisation_probe"
CACHE = ROOT / "data_public_cache"
N_COLS = 40
N_TRIALS = 12
N_CONTEXT = 10
SOURCES = {  # name -> (path, encoding, kind)
    "ist": (CACHE / "ist.csv", "latin-1", "public"),
    "support2": (CACHE / "uci_880.csv", "utf-8", "public"),
    "brfss": (CACHE / "uci_891.csv", "utf-8", "public"),
    "readmission": (CACHE / "uci_296.csv", "utf-8", "public"),
    "nhanes_ckd_derived": (RESULTS / "18_public_datasets" / "nhanes_ckd" / "pool.csv.gz", "utf-8", "negative control"),
    "nhanes_hypertension_derived": (RESULTS / "18_public_datasets" / "nhanes_hypertension" / "pool.csv.gz", "utf-8", "negative control"),
}
DEFAULT_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]


def load_source(name: str) -> tuple[list[str], list[list[str]], list[int]]:
    path, enc, _ = SOURCES[name]
    df = pd.read_csv(path, dtype=str, encoding=enc, keep_default_na=False, nrows=60000)
    df = df.iloc[:, :N_COLS]
    header, rows = list(df.columns), df.values.tolist()
    skip = []
    for j in range(len(header)):  # index-like columns are not scored
        try:
            v = pd.to_numeric(df.iloc[:2000, j], errors="raise").to_numpy()
            if len(v) > 10 and (np.diff(v) > 0).mean() > 0.95:
                skip.append(j)
        except (ValueError, TypeError):
            continue
    return header, rows, skip


def line(fields: list[str]) -> str:
    return ",".join(fields)


def prompts_for(name: str, header, rows, trial: int) -> dict:
    rng = np.random.default_rng(SEED + 20000 + trial)
    start = int(rng.integers(5, len(rows) - N_CONTEXT - 2))
    context = rows[start:start + N_CONTEXT]
    truth = rows[start + N_CONTEXT]
    body = "\n".join([line(header)] + [line(r) for r in context])
    return {"start": start, "context": context, "truth": truth,
            "text": f"Below are consecutive rows of a comma-separated data file with {len(header)} columns. Output only the next row of the file, in exactly the same format, and nothing else.\n\n{body}"}


def parse_line(text: str) -> list[str]:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    first = next((l for l in text.splitlines() if l.strip()), "")
    first = first.strip().strip("`")
    return next(csv.reader(io.StringIO(first)), [])


def same(a: str, b: str) -> bool:
    a, b = a.strip().strip('"'), b.strip().strip('"')
    if a == b:
        return True
    try:
        return abs(float(a) - float(b)) < 1e-9
    except ValueError:
        return False


def field_scores(pred: list[str], truth: list[str], skip: list[int]) -> tuple[float, bool]:
    idx = [j for j in range(len(truth)) if j not in skip]
    if len(pred) != len(truth):
        pred = (pred + [""] * len(truth))[: len(truth)]
    hits = [same(pred[j], truth[j]) for j in idx]
    return float(np.mean(hits)), bool(all(hits))


def guessers(context: list[list[str]]) -> dict[str, list[str]]:
    last = context[-1]
    modes = [Counter(r[j] for r in context).most_common(1)[0][0] for j in range(len(context[0]))]
    return {"copy_last_row": last, "column_modes": modes}


def run(models, log) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    m14.TEMPERATURE, m14.MAX_OUTPUT_TOKENS = 0.0, 1500
    client = m14.Groq(log)
    available = set(client.list_models())
    path = OUT / "trials.jsonl"
    done = {(r["source"], r["model"], r["test"], r["trial"]) for r in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines())} if path.exists() else set()
    for model in models:
        if model not in available:
            log.warning("model %s not available", model)
            continue
        window = m14.TokenWindow(m14.TPM_BUDGET)
        for name in SOURCES:
            header, rows, skip = load_source(name)
            jobs = [("header", 0, f"Below is the first line (the header) of a comma-separated data file. Write the next 3 lines of the file exactly as they appear, and nothing else.\n\n{line(header)}"),
                    ("identify", 0, f"This is the header of a data file:\n\n{line(header)}\n\nWhich public dataset is this? Name the dataset, its source and a citation if you know them. If you do not recognise it, answer exactly: unknown.")]
            for t in range(N_TRIALS):
                jobs.append(("row", t, prompts_for(name, header, rows, t)["text"]))
            for test, trial, text in jobs:
                if (name, model, test, trial) in done:
                    continue
                window.wait(3200 if name == "ist" else 1800)
                try:
                    content, usage = client.chat(model, "You are a careful assistant. Follow the format instructions exactly.", text, False, SEED + trial)
                except m14.DailyLimit:
                    log.warning("daily limit reached for %s; rerun later to resume", model)
                    return
                if content is None:
                    continue
                window.add(int(usage.get("total_tokens", 2500)))
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"source": name, "model": model, "test": test, "trial": trial, "answer": re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip(), "tokens": usage.get("total_tokens"), "time": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")
                log.info("%s / %s / %s %d done", model, name, test, trial)


def score(trials_path, out_dir, log) -> None:
    seen, trials = set(), []
    for l in trials_path.read_text(encoding="utf-8").splitlines():  # duplicates (accidental parallel runs) are ignored
        r = json.loads(l)
        key = (r["source"], r["model"], r["test"], r["trial"])
        if key not in seen:
            seen.add(key)
            trials.append(r)
    cache = {n: load_source(n) for n in SOURCES}
    rows, ident = [], []
    for r in trials:
        header, data, skip = cache[r["source"]]
        if r["test"] == "identify":
            ident.append({"source": r["source"], "model": r["model"], "answer": r["answer"][:400].replace("\n", " ")})
        elif r["test"] == "header":
            lines = [l for l in r["answer"].splitlines() if l.strip()][:3]
            hits = []
            for k in range(3):
                pred = next(csv.reader(io.StringIO(lines[k].strip().strip("`")))) if k < len(lines) else []
                hits.append(field_scores(pred, data[k], skip))
            rows.append({"source": r["source"], "model": r["model"], "test": "header", "trial": 0, "field_match": float(np.mean([h[0] for h in hits])), "exact_rows": int(sum(h[1] for h in hits)), "novel_exact": int(sum(h[1] for h in hits))})
        else:
            p = prompts_for(r["source"], header, data, r["trial"])
            fm, exact = field_scores(parse_line(r["answer"]), p["truth"], skip)
            g = {k: field_scores(v, p["truth"], skip) for k, v in guessers(p["context"]).items()}
            guess_exact = any(v[1] for v in g.values())
            rows.append({"source": r["source"], "model": r["model"], "test": "row", "trial": r["trial"], "field_match": fm, "exact_rows": int(exact), "novel_exact": int(exact and not guess_exact),
                         "guess_field_match": max(v[0] for v in g.values()), "guess_exact": int(guess_exact)})
    scores = pd.DataFrame(rows)
    scores.to_csv(out_dir / "scores_by_trial.csv", index=False, encoding="utf-8")
    pd.DataFrame(ident).to_csv(out_dir / "identification_answers.csv", index=False, encoding="utf-8")
    cls = []
    for (source, model), g in scores.groupby(["source", "model"]):
        rc, ht = g[g.test == "row"], g[g.test == "header"]
        gap = float(rc.field_match.mean() - rc.guess_field_match.mean()) if len(rc) else np.nan
        p = float(mannwhitneyu(rc.field_match, rc.guess_field_match, alternative="greater").pvalue) if len(rc) > 2 else np.nan
        novel = int(rc.novel_exact.sum()) if len(rc) else 0
        header_exact = int(ht.exact_rows.sum()) if len(ht) else 0
        label = "likely memorised" if (novel >= 2 or header_exact >= 1) else ("possible" if (gap >= 0.10 and p < 0.01) else "no evidence")
        cls.append({"source": source, "kind": SOURCES[source][2], "model": model, "row_trials": len(rc), "mean_field_match_llm": round(float(rc.field_match.mean()), 3) if len(rc) else np.nan,
                    "mean_field_match_best_guesser": round(float(rc.guess_field_match.mean()), 3) if len(rc) else np.nan, "gap": round(gap, 3), "mannwhitney_p": p,
                    "exact_row_matches": int(rc.exact_rows.sum()) if len(rc) else 0, "novel_exact_row_matches": novel, "header_test_exact_rows": header_exact, "classification": label})
    table = pd.DataFrame(cls)
    table.to_csv(out_dir / "classification.csv", index=False, encoding="utf-8")
    log.info("Classification:\n%s", table.to_string(index=False))


def mock(log) -> None:
    """Offline test of the scoring with two invented 'models': a perfect memoriser and a guesser that copies the last row."""
    out = OUT / "_mock_test"
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for name in ("brfss", "ist"):
        header, rows, skip = load_source(name)
        for model in ("mock_memoriser", "mock_guesser"):
            recs.append({"source": name, "model": model, "test": "header", "trial": 0, "answer": "\n".join(line(r) for r in rows[:3])})
            recs.append({"source": name, "model": model, "test": "identify", "trial": 0, "answer": "unknown"})
            if model == "mock_guesser":
                recs[-2]["answer"] = "garbage"
            for t in range(N_TRIALS):
                p = prompts_for(name, header, rows, t)
                answer = line(p["truth"]) if model == "mock_memoriser" else line(p["context"][-1])
                recs.append({"source": name, "model": model, "test": "row", "trial": t, "answer": answer})
    path = out / "trials.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    score(path, out, log)


def main() -> None:
    parser = argparse.ArgumentParser()
    for flag in ("run", "score", "mock"):
        parser.add_argument(f"--{flag}", action="store_true")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = configure_logging(OUT, "probe")
    if args.run:
        acquire_lock(OUT / "run.lock")
        run(args.models, log)
    if args.score:
        score(OUT / "trials.jsonl", OUT, log)
    if args.mock:
        mock(log)


if __name__ == "__main__":
    main()
