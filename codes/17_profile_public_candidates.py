#!/usr/bin/env python3
"""Public-benchmark planning, step 1: download candidate public clinical datasets and profile how learnable their outcome is.

For each candidate: size, outcome prevalence, number of predictor columns after dummy coding, ridge AUC on the full data (5-fold, at most
20,000 rows) and ridge AUC when only n = 80 patients are used for training (20 stratified draws, test on the remaining patients, at most
5,000). The comparison shows which datasets resemble the carotid cohort's regime (weak to moderate signal, small n).

Raw files go to data_public_cache/ (not part of the results; do not commit). Outputs (results/17_public_candidates/): profile.csv, source_manifest.json
Sources (all open, no registration, checked 19-20 Oct 2026): UCI Machine Learning Repository ids 891, 296, 880; Edinburgh DataShare International Stroke Trial (10283/124).
Predictor choices: only baseline variables; pre-computed risk scores, treatment allocations, post-baseline variables and identifiers are excluded.
"""

from __future__ import annotations

import json
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import RESULTS, ROOT, SEED, configure_logging

warnings.filterwarnings("ignore")
OUT = RESULTS / "17_public_candidates"
CACHE = ROOT / "data_public_cache"
SOURCES = {
    "uci_891": "https://archive.ics.uci.edu/static/public/891/data.csv",
    "uci_296": "https://archive.ics.uci.edu/static/public/296/data.csv",
    "uci_880": "https://archive.ics.uci.edu/static/public/880/data.csv",
    "ist": "https://datashare.ed.ac.uk/bitstream/handle/10283/124/IST_corrected.csv",
}
IST_BASELINE = ["RDELAY", "RCONSC", "SEX", "AGE", "RSLEEP", "RATRIAL", "RCT", "RVISINF", "RHEP24", "RASP3", "RSBP", "RDEF1", "RDEF2", "RDEF3", "RDEF4", "RDEF5", "RDEF6", "RDEF7", "RDEF8", "STYPE"]
READMIT = ["race", "gender", "age", "admission_type_id", "discharge_disposition_id", "admission_source_id", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses", "A1Cresult", "insulin", "change", "diabetesMed"]
SUPPORT2 = ["age", "sex", "dzgroup", "dzclass", "num.co", "edu", "income", "scoma", "race", "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili", "crea", "sod", "ph", "glucose", "bun", "urine", "adlsc"]


def download() -> dict[str, Path]:
    CACHE.mkdir(exist_ok=True)
    paths = {}
    for name, url in SOURCES.items():
        path = CACHE / f"{name}.csv"
        if not path.exists():
            urllib.request.urlretrieve(url, path)
        paths[name] = path
    return paths


def dummies(X: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(X, drop_first=True, dtype=float).astype(float)


def build(paths: dict[str, Path]) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    sets = {}
    d = pd.read_csv(paths["uci_891"])
    sets["BRFSS diabetes (UCI 891)"] = (dummies(d.drop(columns=["ID", "Diabetes_binary"])), d.Diabetes_binary.to_numpy())
    d = pd.read_csv(paths["uci_296"], na_values="?")
    X = d[READMIT].copy()
    for c in ("admission_type_id", "discharge_disposition_id", "admission_source_id"):
        X[c] = X[c].astype(str)
    sets["Hospital readmission < 30 d (UCI 296)"] = (dummies(X), (d.readmitted == "<30").astype(int).to_numpy())
    d = pd.read_csv(paths["uci_880"])
    keep = [c for c in SUPPORT2 if c in d.columns]
    m = d.hospdead.notna()
    sets["SUPPORT2 hospital death (UCI 880)"] = (dummies(d.loc[m, keep]), d.loc[m, "hospdead"].astype(int).to_numpy())
    d = pd.read_csv(paths["ist"], low_memory=False, encoding="latin-1")
    for name, col in (("IST death within 6 months", "FDEAD"), ("IST death within 14 days", "DDEAD")):
        m = d[col].isin(["Y", "N"])
        sets[name] = (dummies(d.loc[m, IST_BASELINE].replace({"Y": 1, "N": 0})), (d.loc[m, col] == "Y").astype(int).to_numpy())
    return sets


def profile(sets, log) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for name, (X, y) in sets.items():
        X = X.reset_index(drop=True)
        idx = rng.choice(len(y), min(len(y), 20000), replace=False)
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        p = cross_val_predict(pipe, X.iloc[idx], y[idx], cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        small = []
        for s in range(20):
            tr, te = train_test_split(np.arange(len(y)), train_size=80, stratify=y, random_state=s)
            te = rng.choice(te, min(len(te), 5000), replace=False)
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegressionCV(Cs=[0.003, 0.01, 0.03, 0.1, 0.3, 1], cv=4, scoring="roc_auc", max_iter=2000)).fit(X.iloc[tr], y[tr])
            small.append(roc_auc_score(y[te], model.predict_proba(X.iloc[te])[:, 1]))
        rows.append({"dataset": name, "n": len(y), "events": int(y.sum()), "prevalence": round(float(y.mean()), 3), "predictor_columns": X.shape[1], "auc_full_data_ridge": round(roc_auc_score(y[idx], p), 3),
                     "auc_n80_ridge_mean": round(float(np.mean(small)), 3), "auc_n80_sd_over_draws": round(float(np.std(small)), 3)})
        log.info("%s", rows[-1])
    return pd.DataFrame(rows)


def main() -> None:
    log = configure_logging(OUT, "profile")
    paths = download()
    table = profile(build(paths), log)
    table.to_csv(OUT / "profile.csv", index=False, encoding="utf-8")
    (OUT / "source_manifest.json").write_text(json.dumps({"sources": SOURCES, "accessed": "2026-10-19/20", "note": "check each dataset's licence page before publication; UCI datasets are normally CC BY 4.0"}, indent=2), encoding="utf-8")
    log.info("\n%s", table.to_string(index=False))


if __name__ == "__main__":
    main()
