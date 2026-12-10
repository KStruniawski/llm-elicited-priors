#!/usr/bin/env python3
"""Literature-derived priors (frozen plan Section 5 with Amendment 1).

literature_grace         GUSTO-I priors from GRACE (Granger et al., Arch Intern Med 2003;163:2345-53, PMID 14581255; abstract-verified ORs):
                         age 1.7 per 10 years; Killip class 2.0 per class; systolic BP 1.4 per 20 mmHg decrease; heart rate 1.3 per 30 beats/min.
llm_restricted_grace     the original LLM priors for the same variables, all other variables set to mean 0 (fair-coverage comparison).
Per-unit ORs are converted to per-SD values with the reference-partition SD. Equal precision (log_or_sd 0.3) for every variable;
p_nonnull 1 for variables with an estimate, 0.01 otherwise. Output: results/31_revision_priors/<source>/gusto_death_30d/prior_table_pooled.csv
"""
from __future__ import annotations

import hashlib
import time

import numpy as np
import pandas as pd

from common import RESULTS

DS = "gusto_death_30d"
DATA = RESULTS / "26_confirmation_datasets" / DS
OUT = RESULTS / "31_revision_priors"
SOURCE = "Granger CB et al. Predictors of hospital mortality in the Global Registry of Acute Coronary Events. Arch Intern Med 2003;163:2345-53 (PMID 14581255)"
PER_UNIT = {  # variable: (log OR per unit, unit description)
    "age": (np.log(1.7) / 10, "OR 1.7 per 10 years"),
    "heart_rate": (np.log(1.3) / 30, "OR 1.3 per 30 beats/min increase"),
    "systolic_bp": (-np.log(1.4) / 20, "OR 1.4 per 20 mmHg decrease"),
}
KILLIP = {"killip_ii": 1, "killip_iii": 2, "killip_iv": 3}   # classes above class I; OR 2.0 per class


def table(values: dict[str, float], notes: dict[str, str], variables: list[str]) -> pd.DataFrame:
    rows = []
    for v in variables:
        has = v in values
        rows.append({"variable": v, "log_or_mean": values.get(v, 0.0), "log_or_sd": 0.3, "p_nonnull": 1.0 if has else 0.01,
                     "or_pooled": float(np.exp(values.get(v, 0.0))), "note": notes.get(v, "no literature estimate: mean 0")})
    return pd.DataFrame(rows)


def main():
    dictionary = pd.read_csv(DATA / "dictionary.csv")
    variables = list(dictionary.variable)
    ref = pd.read_csv(DATA / "reference.csv.gz")
    lit, notes = {}, {}
    for v, (per_unit, desc) in PER_UNIT.items():
        sd = float(ref[v].std())
        lit[v] = per_unit * sd
        notes[v] = f"GRACE {desc}; reference-partition SD {sd:.2f}; per-SD OR {np.exp(lit[v]):.3f}"
    for v, k in KILLIP.items():
        lit[v] = k * np.log(2.0)
        notes[v] = f"GRACE OR 2.0 per Killip class; class {k + 1} vs I = 2.0^{k}"
    folder = OUT / "literature_grace" / DS
    folder.mkdir(parents=True, exist_ok=True)
    t = table(lit, notes, variables)
    t["source"] = SOURCE
    t.to_csv(folder / "prior_table_pooled.csv", index=False)

    llm = pd.read_csv(RESULTS / "26_confirmation_elicitation" / DS / "prior_table_pooled.csv").set_index("variable")
    restricted = {v: float(llm.loc[v, "log_or_mean"]) for v in lit}
    folder2 = OUT / "llm_restricted_grace" / DS
    folder2.mkdir(parents=True, exist_ok=True)
    table(restricted, {v: "original LLM prior mean (restricted to the GRACE variables)" for v in lit}, variables).to_csv(folder2 / "prior_table_pooled.csv", index=False)

    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT)}" for p in (folder / "prior_table_pooled.csv", folder2 / "prior_table_pooled.csv")]
    (OUT / "literature_FROZEN_checksums.txt").write_text("\n".join(lines) + f"\nFrozen {time.strftime('%Y-%m-%d %H:%M')} before any modelling run uses these priors.\n")
    print(t[t.p_nonnull == 1][["variable", "log_or_mean", "or_pooled", "note"]].to_string(index=False))


if __name__ == "__main__":
    main()
