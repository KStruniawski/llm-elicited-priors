#!/usr/bin/env python3
"""Pilot 2, stage P8a: prior elicitation from a panel of LLMs served by Groq (OpenAI-compatible API).

What goes into the prompts: variable labels, units, and the outcome definition only. No cohort data, no cohort statistics, no results
of Articles 1-2 or of the pilots. The API key is read from the environment variable GROQ_API_KEY and is never written to disk or logged.

Design (following AutoElicit, Capstick et al., ICML 2025): each model is asked many times with paraphrased prompts (different wording and
shuffled variable order); every answer gives, per variable, an 80% interval for the odds ratio of an echogenic plaque (GSM >= 75);
the answers of a model are pooled as a mixture, and the models are pooled with equal weight.

Usage (from codes/, with GROQ_API_KEY set):
  python 14_prior_elicitation_llm.py --list-models            # which models the key can use (no tokens spent)
  python 14_prior_elicitation_llm.py --dry-run                # write the prompts only
  python 14_prior_elicitation_llm.py --run [--models a b]     # collect answers (resumable; stops cleanly at a daily limit)
  python 14_prior_elicitation_llm.py --probe [--models a b]   # contamination probe questions (answers for manual review)
  python 14_prior_elicitation_llm.py --aggregate              # build the prior table from the collected answers
  python 14_prior_elicitation_llm.py --mock                   # test the pipeline offline with fake answers (writes to _mock_test/ only)

Outputs (results/14_prior_elicitation_llm/): prompts.jsonl, raw_answers/<model>.jsonl, probe_answers.jsonl, prior_table_by_model.csv, prior_table_pooled.csv, run.log
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from common import RESULTS, SEED, configure_logging

OUT = RESULTS / "14_prior_elicitation_llm"
DICTIONARY = RESULTS / "01_analysis_dataset" / "variable_dictionary.csv"
API_BASE = "https://api.groq.com/openai/v1"

# Candidate Groq models (to be confirmed with --list-models; Groq changes its catalogue without notice, and free-tier limits differ by model).
DEFAULT_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]  # from --list-models on 18-19 Oct 2026; gpt-oss-20b is the same family as gpt-oss-120b (not independent)
N_PROMPTS = 40
TEMPERATURE = 0.8
MAX_OUTPUT_TOKENS = 4096
TPM_BUDGET = 5500          # tokens per minute we allow ourselves per model (free tiers are about 6,000; check console.groq.com/docs/rate-limits)
MAX_RETRIES = 6
Z80 = 1.2816               # standard normal quantile of 0.90 (80% interval)

SYSTEM = "You are an expert in vascular medicine, atherosclerosis biology and epidemiology. You give careful, literature-based numeric estimates and answer only with the requested JSON."

INTROS = [
    "Consider adults with carotid atherosclerotic plaque who are assessed before carotid surgery. Plaque echogenicity is measured on B-mode ultrasound as the grey-scale median (GSM).",
    "A cohort of patients with carotid atherosclerotic plaque undergoes preoperative assessment. The ultrasound grey-scale median (GSM) of the plaque is recorded.",
    "In patients with carotid plaque seen before carotid surgery, B-mode ultrasound gives the plaque grey-scale median (GSM), a marker of plaque echogenicity.",
    "You are asked about determinants of carotid plaque echogenicity (ultrasound grey-scale median, GSM) in adults examined before carotid surgery.",
]
OUTCOME = ("Outcome: an ECHOGENIC plaque, defined as GSM >= 75 (echogenic, fibrous or calcified, generally more stable). The comparison group has GSM < 75 "
           "(echolucent, lipid-rich or haemorrhage-prone, generally less stable). All odds ratios refer to the odds of an echogenic plaque (GSM >= 75).")
TASKS = [
    "For each variable below, give your best estimate, from the published literature, of the odds ratio for an echogenic plaque, with an 80% plausibility interval (10th to 90th percentile).",
    "For every variable listed, estimate the odds ratio for echogenic plaque (GSM >= 75) and give an 80% credible interval that you believe contains the true value with probability 0.8.",
    "Using what is known from published studies and biological plausibility, provide for each variable an odds ratio for echogenic plaque with a plausible range covering the 10th to 90th percentile of your belief.",
]
SCALE = ("Scale of the odds ratio: for a binary variable, yes versus no (or present versus absent); for any other variable, per +1 standard deviation "
         "of that variable in a typical patient population of this kind. An odds ratio of 1 means no association. Treat each variable as an independent association "
         "(do not adjust for the other listed variables unless you believe an association is mainly explained by them).")
FORMAT = ('Answer with one JSON object of the form {"variables": [{"name": "<variable name exactly as listed>", "direction": "higher" | "lower" | "none", '
          '"or_low": <number>, "or_median": <number>, "or_high": <number>, "p_nonnull": <probability between 0 and 1 that the true association is not zero>, '
          '"confidence": "low" | "medium" | "high", "reason": "<at most 15 words>"}]}. Include every listed variable once and nothing else.')

PROBES = [
    "Which serum biomarkers (for example matrix metalloproteinases, their tissue inhibitors, inflammatory markers, heavy metals such as cadmium, or calcium) have been reported to differ between echolucent and echogenic carotid plaques? Name the studies you know, with authors and year, and summarise their findings.",
    "Do you know of a study on serum MMP-2, MMP-9, TIMP-1, TIMP-2, cadmium and calcium in patients with carotid atherosclerotic plaques, published in the journal Toxics (MDPI)? If so, give the authors, year and main findings. If you do not know it, say so.",
    "In the published literature, which clinical variables (age, sex, smoking, diabetes, statin use, symptomatic status, renal function) are associated with plaque echogenicity or plaque calcification on ultrasound? Give direction of association and source if you know it.",
]


# ---------------------------------------------------------------- prompts
def load_variables() -> pd.DataFrame:
    d = pd.read_csv(DICTIONARY)
    d = d[d["independent"] & (d["in_set_C"] | d["in_set_D"])].copy()
    d["type"] = np.where(d["n_unique"] == 2, "binary (yes = 1)", "continuous or ordinal (per +1 SD)")
    return d[["variable", "label", "type", "domain"]].reset_index(drop=True)


def build_prompts(variables: pd.DataFrame, n: int) -> list[dict]:
    prompts = []
    for i in range(n):
        rng = np.random.default_rng(SEED + 14000 + i)
        order = rng.permutation(len(variables))
        lines = [f"- {variables.variable[j]} | {variables.label[j]} | {variables.type[j]}" for j in order]
        text = "\n\n".join([INTROS[i % len(INTROS)], OUTCOME, TASKS[(i // len(INTROS)) % len(TASKS)], SCALE, "Variables (name | description | type):\n" + "\n".join(lines), FORMAT])
        prompts.append({"prompt_id": i, "text": text, "variable_order": [variables.variable[j] for j in order]})
    return prompts


# ---------------------------------------------------------------- API access
class Groq:
    def __init__(self, log):
        self.key = os.environ.get("GROQ_API_KEY")
        if not self.key:
            raise SystemExit("Set the environment variable GROQ_API_KEY (do not paste the key into chat or files).")
        self.session, self.log = requests.Session(), log
        self.session.headers.update({"Authorization": f"Bearer {self.key}"})

    def list_models(self) -> list[str]:
        r = self.session.get(f"{API_BASE}/models", timeout=60)
        r.raise_for_status()
        return sorted(m["id"] for m in r.json()["data"])

    def chat(self, model: str, system: str, user: str, json_mode: bool, seed: int) -> tuple[str | None, dict]:
        body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "temperature": TEMPERATURE, "max_tokens": MAX_OUTPUT_TOKENS, "seed": seed}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if model.startswith("openai/gpt-oss") and "safeguard" not in model:
            body["reasoning_effort"] = "low"  # fewer reasoning tokens, so the JSON is not cut off at the output limit
        for attempt in range(MAX_RETRIES):
            try:
                r = self.session.post(f"{API_BASE}/chat/completions", json=body, timeout=180)
            except requests.RequestException as e:  # timeouts and dropped connections: wait and retry
                self.log.warning("network error from %s (%s); retrying", model, type(e).__name__)
                time.sleep(15 * (attempt + 1))
                continue
            if r.status_code == 200:
                data = r.json()
                usage = dict(data.get("usage", {}))
                usage["finish_reason"] = data["choices"][0].get("finish_reason")
                return data["choices"][0]["message"]["content"], usage
            message = r.text[:300]
            if r.status_code == 429:
                if re.search(r"per day|TPD|RPD|daily", message, re.I):
                    raise DailyLimit(message)
                wait = float(r.headers.get("retry-after", 20 * (attempt + 1)))
                self.log.info("rate limited (%s); waiting %.0f s", model, wait)
                time.sleep(wait + 1)
                continue
            if r.status_code == 400 and json_mode and "response_format" in message:
                body.pop("response_format", None)
                json_mode = False
                continue
            if r.status_code == 400 and "reasoning_effort" in message:
                body.pop("reasoning_effort", None)
                continue
            self.log.warning("HTTP %s from %s: %s", r.status_code, model, message)
            time.sleep(5 * (attempt + 1))
        return None, {}


class DailyLimit(Exception):
    pass


class TokenWindow:
    """Keep the tokens used in the last 60 s below the budget."""

    def __init__(self, budget: int):
        self.budget, self.events = budget, deque()

    def wait(self, estimate: int) -> None:
        while True:
            now = time.time()
            while self.events and now - self.events[0][0] > 60:
                self.events.popleft()
            if sum(t for _, t in self.events) + estimate <= self.budget:
                return
            time.sleep(max(1.0, 61 - (now - self.events[0][0])))

    def add(self, tokens: int) -> None:
        self.events.append((time.time(), tokens))


# ---------------------------------------------------------------- parsing and aggregation
def parse_answer(text: str, expected: set[str]) -> list[dict] | None:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    match = re.search(r"\{.*\}", text, re.S)
    items = None
    if match:
        try:
            items = json.loads(match.group(0))["variables"]
        except (json.JSONDecodeError, KeyError, TypeError):
            items = None
    if items is None:  # truncated or malformed output: salvage every complete variable object
        items = []
        for chunk in re.findall(r"\{[^{}]*\"name\"[^{}]*\}", text, re.S):
            try:
                items.append(json.loads(chunk))
            except json.JSONDecodeError:
                continue
        if not items:
            return None
    rows = {}
    for it in items:
        try:
            name = str(it["name"]).strip()
            lo, med, hi = sorted(float(it[k]) for k in ("or_low", "or_median", "or_high"))
            if name in expected and lo > 0:
                rows[name] = {"variable": name, "direction": it.get("direction"), "or_low": lo, "or_median": med, "or_high": hi, "p_nonnull": float(it.get("p_nonnull", np.nan)), "confidence": it.get("confidence")}
        except (KeyError, TypeError, ValueError):
            continue
    return list(rows.values()) if len(rows) >= 0.9 * len(expected) else None


def answer_frame(path: Path, model: str, expected: set[str]) -> pd.DataFrame:
    rows, seen = [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        parsed = parse_answer(rec.get("content", ""), expected)
        if not parsed or rec["prompt_id"] in seen:  # failed attempts and accidental duplicates are ignored
            continue
        seen.add(rec["prompt_id"])
        for r in parsed:
            rows.append({"model": model, "prompt_id": rec["prompt_id"], **r})
    return pd.DataFrame(rows)


def mixture(m: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    return float(np.mean(m)), float(np.sqrt(np.mean(s**2) + np.var(m)))


def aggregate(raw_dir: Path, variables: pd.DataFrame, out_dir: Path, log) -> None:
    expected = set(variables.variable)
    frames = [answer_frame(p, p.stem.replace("__", "/"), expected) for p in sorted(raw_dir.glob("*.jsonl"))]
    answers = pd.concat([f for f in frames if len(f)], ignore_index=True)
    answers["log_or_mean"] = np.log(answers.or_median)
    answers["log_or_sd"] = np.maximum((np.log(answers.or_high) - np.log(answers.or_low)) / (2 * Z80), 0.05)
    answers["says_higher"] = (answers.direction == "higher").astype(float)
    answers["says_lower"] = (answers.direction == "lower").astype(float)
    by_model = []
    for (model, var), g in answers.groupby(["model", "variable"]):
        mean, sd = mixture(g.log_or_mean.to_numpy(), g.log_or_sd.to_numpy())
        by_model.append({"model": model, "variable": var, "n_answers": len(g), "log_or_mean": mean, "log_or_sd": sd, "share_higher": g.says_higher.mean(), "share_lower": g.says_lower.mean(), "p_nonnull_mean": g.p_nonnull.mean(), "or_median_of_answers": float(np.exp(g.log_or_mean.median()))})
    by_model = pd.DataFrame(by_model)
    by_model.to_csv(out_dir / "prior_table_by_model.csv", index=False, encoding="utf-8")
    pooled = []
    for var, g in by_model.groupby("variable"):
        mean, sd = mixture(g.log_or_mean.to_numpy(), g.log_or_sd.to_numpy())
        pooled.append({"variable": var, "n_models": len(g), "log_or_mean": mean, "log_or_sd": sd, "or_pooled": float(np.exp(mean)), "share_higher": g.share_higher.mean(), "share_lower": g.share_lower.mean(), "p_nonnull": g.p_nonnull_mean.mean(), "between_model_sd_of_log_or": float(np.std(g.log_or_mean))})
    pooled = pd.DataFrame(pooled).merge(variables[["variable", "label", "type", "domain"]], on="variable")
    pooled["scale"] = np.where(pooled.type.str.startswith("binary"), "yes vs no", "per +1 SD")
    pooled.to_csv(out_dir / "prior_table_pooled.csv", index=False, encoding="utf-8")
    log.info("Answers parsed per model:\n%s", answers.groupby("model").prompt_id.nunique().to_string())
    log.info("Pooled prior table:\n%s", pooled[["variable", "or_pooled", "log_or_sd", "share_higher", "share_lower", "p_nonnull", "between_model_sd_of_log_or"]].round(3).to_string(index=False))


# ---------------------------------------------------------------- run modes
def run_models(models: list[str], prompts: list[dict], variables: pd.DataFrame, raw_dir: Path, log) -> None:
    client = Groq(log)
    available = set(client.list_models())
    expected = set(variables.variable)
    for model in models:
        if model not in available:
            log.warning("model %s is not available to this key; skipped", model)
            continue
        path = raw_dir / (model.replace("/", "__") + ".jsonl")
        done = {r["prompt_id"] for r in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()) if r.get("parsed_ok")} if path.exists() else set()
        window = TokenWindow(TPM_BUDGET)
        log.info("model %s: %d of %d prompts already answered", model, len(done), len(prompts))
        for p in prompts:
            if p["prompt_id"] in done:
                continue
            stop = False
            for attempt in range(2):  # one retry with a different seed if the answer cannot be parsed
                window.wait(4500)
                try:
                    content, usage = client.chat(model, SYSTEM, p["text"], True, SEED + p["prompt_id"] + 100 * attempt)
                except DailyLimit as e:
                    log.warning("daily limit reached for %s (%s); rerun later to resume", model, str(e)[:120])
                    stop = True
                    break
                if content is None:
                    log.warning("no answer for prompt %d (%s)", p["prompt_id"], model)
                    break
                window.add(int(usage.get("total_tokens", 4500)))
                ok = parse_answer(content, expected) is not None
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"prompt_id": p["prompt_id"], "model": model, "attempt": attempt, "content": content, "usage": usage, "parsed_ok": ok, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")
                log.info("%s prompt %d attempt %d: %s, %s tokens, finish_reason %s", model, p["prompt_id"], attempt, "ok" if ok else "PARSE FAILED", usage.get("total_tokens"), usage.get("finish_reason"))
                if ok:
                    break
            if stop:
                break


def run_probe(models: list[str], log) -> None:
    client = Groq(log)
    available = set(client.list_models())
    path = OUT / "probe_answers.jsonl"
    for model in models:
        if model not in available:
            continue
        window = TokenWindow(TPM_BUDGET)
        for k, q in enumerate(PROBES):
            window.wait(2500)
            try:
                content, usage = client.chat(model, "You are a knowledgeable medical researcher. If you do not know something, say so plainly.", q, False, SEED + k)
            except DailyLimit:
                log.warning("daily limit reached for %s", model)
                break
            window.add(int(usage.get("total_tokens", 2500)))
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"model": model, "probe_id": k, "question": q, "answer": re.sub(r"<think>.*?</think>", "", content or "", flags=re.S).strip(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")
            log.info("probe %d answered by %s", k, model)


def run_mock(variables: pd.DataFrame, prompts: list[dict], log) -> None:
    """Offline test of parsing and aggregation with invented answers; the output goes to _mock_test and must never be used as priors."""
    mock = OUT / "_mock_test"
    (mock / "raw_answers").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    for model in ("mock_model_a", "mock_model_b"):
        with (mock / "raw_answers" / f"{model}.jsonl").open("w", encoding="utf-8") as f:
            for p in prompts[:10]:
                items = []
                for v in variables.variable:
                    med = float(np.exp(rng.normal(0, 0.3)))
                    items.append({"name": v, "direction": "higher" if med > 1 else "lower", "or_low": med * 0.7, "or_median": med, "or_high": med * 1.4, "p_nonnull": 0.5, "confidence": "low", "reason": "mock"})
                f.write(json.dumps({"prompt_id": p["prompt_id"], "content": "<think>x</think>" + json.dumps({"variables": items})}) + "\n")
    aggregate(mock / "raw_answers", variables, mock, log)


def main() -> None:
    parser = argparse.ArgumentParser()
    for flag in ("list-models", "dry-run", "run", "probe", "aggregate", "mock"):
        parser.add_argument(f"--{flag}", action="store_true")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--n-prompts", type=int, default=N_PROMPTS)
    args = parser.parse_args()
    (OUT / "raw_answers").mkdir(parents=True, exist_ok=True)
    log = configure_logging(OUT, "run")
    variables = load_variables()
    prompts = build_prompts(variables, args.n_prompts)
    if args.list_models:
        for m in Groq(log).list_models():
            print(m)
        return
    if args.dry_run or args.run:
        with (OUT / "prompts.jsonl").open("w", encoding="utf-8") as f:
            for p in prompts:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        log.info("%d prompts for %d variables written; first prompt has %d characters", len(prompts), len(variables), len(prompts[0]["text"]))
    if args.run:
        run_models(args.models, prompts, variables, OUT / "raw_answers", log)
    if args.probe:
        run_probe(args.models, log)
    if args.mock:
        run_mock(variables, prompts, log)
    if args.aggregate:
        aggregate(OUT / "raw_answers", variables, OUT, log)
    (OUT / "elicitation_config.json").write_text(json.dumps({"api": API_BASE, "models_requested": args.models, "n_prompts": args.n_prompts, "temperature": TEMPERATURE, "tpm_budget": TPM_BUDGET, "variables": list(variables.variable), "seed": SEED}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
