#!/usr/bin/env python3
"""Confirmation set for the pipeline paper: three fresh public outcomes, built in a folder separate from the development datasets.

  gusto_death_30d        GUSTO-I (hbiostat.org, 40,830 patients with acute myocardial infarction): death within 30 days; randomised treatment, hospital and region variables excluded;
                         only variables whose meaning is certain from the file's own labels and standard coding are kept
  physionet2012_death    PhysioNet/CinC Challenge 2012 (training sets a and b; about 8,000 adult ICU stays): in-hospital death; static descriptors and the median (minimum for the Glasgow
                         coma score, maximum for mechanical ventilation, sum for urine) of 33 measurements over the first 48 hours; severity scores (SAPS-I, SOFA) excluded
  nhanes_diabetes_2011_14  NHANES 2011-2014 (cycles G and H): diabetes = told by a doctor or HbA1c >= 6.5%; HbA1c and the diabetes question are not predictors

These tables are only BUILT here (counts and prevalence are printed); no model is fitted to them until the pipeline is frozen (Confirmation_protocol.md).
Same layout as results/18_public_datasets: <id>/pool.csv.gz, reference.csv.gz, dictionary.csv, spec.json. Output: results/26_confirmation_datasets/.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import re
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import ROOT, RESULTS, SEED, configure_logging

warnings.filterwarnings("ignore")
b18 = importlib.import_module("18_public_datasets_build")
OUT = RESULTS / "26_confirmation_datasets"
CACHE = ROOT / "data_public_cache"
B, C = "binary", "continuous"
PHYSIONET = "https://physionet.org/files/challenge-2012/1.0.0/"


def fetch(url: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size < 100:
        urllib.request.urlretrieve(url, path)
    return path


# ---------------------------------------------------------------- GUSTO-I
def build_gusto():
    import rdata

    path = fetch("https://hbiostat.org/data/repo/gusto.rda", CACHE / "gusto.rda")
    d = rdata.conversion.convert(rdata.parser.parse_file(path))["gusto"]
    d = d[d.day30.notna()].reset_index(drop=True)
    X = pd.DataFrame({
        "age": d.age.astype(float), "sex_male": (d.sex.astype(str) == "male").astype(float),
        "killip_ii": (d.Killip.astype(str) == "II").astype(float), "killip_iii": (d.Killip.astype(str) == "III").astype(float), "killip_iv": (d.Killip.astype(str) == "IV").astype(float),
        "heart_rate": d.pulse.astype(float), "systolic_bp": d.sysbp.astype(float), "st_elevation_leads": d.ste.astype(float),
        "mi_anterior": (d.miloc.astype(str) == "Anterior").astype(float), "mi_other_location": (d.miloc.astype(str) == "Other").astype(float),
        "diabetes": d.dia.astype(float), "chest_pain_relief_over_1h": d.ttr.astype(float), "height": d.height.astype(float), "weight": d.weight.astype(float),
        "previous_mi": (d.pmi.astype(str) == "yes").astype(float), "smoker_current": (d.smk.astype(str) == "current").astype(float), "smoker_former": (d.smk.astype(str) == "former").astype(float),
    })
    dictionary = [
        ("age", "Age, years", C), ("sex_male", "Male sex", B), ("killip_ii", "Killip class II (versus class I)", B), ("killip_iii", "Killip class III (versus class I)", B),
        ("killip_iv", "Killip class IV, cardiogenic shock (versus class I)", B), ("heart_rate", "Heart rate, beats per minute", C), ("systolic_bp", "Systolic blood pressure, mmHg", C),
        ("st_elevation_leads", "Number of ECG leads with ST elevation", C), ("mi_anterior", "Anterior location of the infarct (versus inferior)", B),
        ("mi_other_location", "Other location of the infarct (versus inferior)", B), ("diabetes", "Diabetes", B), ("chest_pain_relief_over_1h", "Chest pain not relieved within 1 hour", B),
        ("height", "Height, cm", C), ("weight", "Weight, kg", C), ("previous_mi", "Previous myocardial infarction", B), ("smoker_current", "Current smoker (versus never)", B), ("smoker_former", "Former smoker (versus never)", B),
    ]
    return X, d.day30.astype(int).to_numpy(), dictionary


# ---------------------------------------------------------------- PhysioNet 2012
PHYS_SERIES = [  # (parameter, summary, column name, label)
    ("Albumin", "median", "albumin", "Serum albumin, g/dL"), ("ALP", "median", "alkaline_phosphatase", "Alkaline phosphatase, IU/L"), ("ALT", "median", "alt", "Alanine transaminase, IU/L"),
    ("AST", "median", "ast", "Aspartate transaminase, IU/L"), ("Bilirubin", "median", "bilirubin", "Bilirubin, mg/dL"), ("BUN", "median", "bun", "Blood urea nitrogen, mg/dL"),
    ("Cholesterol", "median", "cholesterol", "Cholesterol, mg/dL"), ("Creatinine", "median", "creatinine", "Serum creatinine, mg/dL"), ("GCS", "min", "gcs_lowest", "Lowest Glasgow coma score (3-15)"),
    ("Glucose", "median", "glucose", "Serum glucose, mg/dL"), ("HCO3", "median", "bicarbonate", "Serum bicarbonate, mmol/L"), ("HCT", "median", "hematocrit", "Hematocrit, %"),
    ("HR", "median", "heart_rate", "Heart rate, beats per minute"), ("K", "median", "potassium", "Serum potassium, mEq/L"), ("Lactate", "median", "lactate", "Lactate, mmol/L"),
    ("Mg", "median", "magnesium", "Serum magnesium, mmol/L"), ("MAP", "median", "mean_arterial_pressure", "Invasive mean arterial blood pressure, mmHg"), ("MechVent", "max", "mechanical_ventilation", "Mechanical ventilation"),
    ("Na", "median", "sodium", "Serum sodium, mEq/L"), ("PaCO2", "median", "paco2", "Partial pressure of arterial carbon dioxide, mmHg"), ("PaO2", "median", "pao2", "Partial pressure of arterial oxygen, mmHg"),
    ("pH", "median", "arterial_ph", "Arterial pH"), ("Platelets", "median", "platelets", "Platelet count, cells per nanolitre"), ("RespRate", "median", "respiratory_rate", "Respiration rate, breaths per minute"),
    ("SysABP", "median", "systolic_bp_invasive", "Invasive systolic arterial blood pressure, mmHg"), ("NISysABP", "median", "systolic_bp_noninvasive", "Non-invasive systolic arterial blood pressure, mmHg"),
    ("Temp", "median", "temperature", "Body temperature, degrees Celsius"), ("TroponinI", "median", "troponin_i", "Troponin I, microgram/L"), ("TroponinT", "median", "troponin_t", "Troponin T, microgram/L"),
    ("Urine", "sum", "urine_output_48h", "Total urine output in the first 48 hours, mL"), ("WBC", "median", "wbc", "White blood cell count, cells per nanolitre"), ("FiO2", "median", "fio2", "Fraction of inspired oxygen"),
    ("SaO2", "median", "sao2", "Oxygen saturation in haemoglobin, %"), ("DiasABP", "median", "diastolic_bp_invasive", "Invasive diastolic arterial blood pressure, mmHg"),
]


def parse_physionet_record(text: str) -> dict:
    rows = [l.split(",") for l in text.strip().splitlines()[1:]]
    series: dict[str, list[float]] = {}
    static: dict[str, float] = {}
    for t, p, v in rows:
        try:
            value = float(v)
        except ValueError:
            continue
        if t == "00:00" and p in ("RecordID", "Age", "Gender", "Height", "ICUType", "Weight"):
            static[p] = value
        elif value >= 0:
            series.setdefault(p, []).append(value)
    out = {"RecordID": static.get("RecordID"), "age": static.get("Age"), "male": static.get("Gender") if static.get("Gender") in (0.0, 1.0) else np.nan,
           "height": static.get("Height") if static.get("Height", -1) > 0 else np.nan, "weight": static.get("Weight") if static.get("Weight", -1) > 0 else np.nan, "icu_type": static.get("ICUType")}
    for param, how, name, _ in PHYS_SERIES:
        v = series.get(param)
        out[name] = (np.nan if not v else {"median": np.median, "min": np.min, "max": np.max, "sum": np.sum}[how](v))
    out["mechanical_ventilation"] = 1.0 if series.get("MechVent") else 0.0
    return out


def build_physionet():
    records, outcomes = [], []
    for s in "ab":
        z = zipfile.ZipFile(io.BytesIO(fetch(PHYSIONET + f"set-{s}.zip", CACHE / "physionet2012" / f"set-{s}.zip").read_bytes()))
        for name in z.namelist():
            if name.endswith(".txt"):
                records.append(parse_physionet_record(z.read(name).decode("utf-8", "replace")))
        outcomes.append(pd.read_csv(io.StringIO(fetch(PHYSIONET + f"Outcomes-{s}.txt", CACHE / "physionet2012" / f"Outcomes-{s}.txt").read_text())))
    d = pd.DataFrame(records).dropna(subset=["RecordID"]).merge(pd.concat(outcomes)[["RecordID", "In-hospital_death"]].astype({"RecordID": float}), on="RecordID").reset_index(drop=True)
    d = d[d.age >= 16].reset_index(drop=True)
    X = pd.DataFrame({"age": d.age, "sex_male": d.male, "height": d.height, "weight": d.weight, "icu_coronary_care": (d.icu_type == 1).astype(float), "icu_cardiac_surgery": (d.icu_type == 2).astype(float),
                      "icu_surgical": (d.icu_type == 4).astype(float), **{name: d[name] for _, _, name, _ in PHYS_SERIES}})
    dictionary = [("age", "Age, years", C), ("sex_male", "Male sex", B), ("height", "Height, cm", C), ("weight", "Weight at admission, kg", C), ("icu_coronary_care", "Admitted to a coronary care unit (versus a medical ICU)", B),
                  ("icu_cardiac_surgery", "Admitted to a cardiac surgery recovery unit (versus a medical ICU)", B), ("icu_surgical", "Admitted to a surgical ICU (versus a medical ICU)", B)]
    for param, how, name, label in PHYS_SERIES:
        prefix = {"median": "Median over the first 48 hours: ", "min": "", "max": "", "sum": ""}[how]
        dictionary.append((name, prefix + label, B if name == "mechanical_ventilation" else C))
    return X, d["In-hospital_death"].astype(int).to_numpy(), dictionary


# ---------------------------------------------------------------- NHANES 2011-2014 diabetes
def build_nhanes_diabetes():
    b18.NHANES_CYCLES = [("2011", "G"), ("2013", "H")]
    t = b18.nhanes_table()
    ok = t.hba1c.notna() | (t.diabetes_told == 1)
    t = t[ok].reset_index(drop=True)
    y = ((t.diabetes_told == 1) | (t.hba1c >= 6.5)).astype(int).to_numpy()
    cols = [c for c in b18.NH_COMMON if c[0] not in ("hba1c", "diabetes_told")] + b18.NH_BP
    return t[[c[0] for c in cols]], y, cols


SPECS = {
    "gusto_death_30d": dict(title="GUSTO-I: death within 30 days of a myocardial infarction", builder=build_gusto,
                            population="Adults with an acute myocardial infarction with ST-segment elevation, seen within 6 hours of the onset of chest pain; the variables were recorded on admission.",
                            outcome="death within 30 days"),
    "physionet2012_death": dict(title="PhysioNet 2012: in-hospital death after an ICU admission", builder=build_physionet,
                                population="Adults admitted to an intensive care unit for at least 48 hours; descriptors at admission and measurements taken during the first 48 hours.",
                                outcome="death during the hospital stay"),
    "nhanes_diabetes_2011_14": dict(title="NHANES 2011-2014: diabetes", builder=build_nhanes_diabetes,
                                    population="Adults aged 20 years or more in a national health examination survey in the United States (examination and questionnaire data; glycaemic measures are not among the variables).",
                                    outcome="diabetes, defined as a doctor's diagnosis or glycated haemoglobin of 6.5% or more"),
}


def main() -> None:
    log = configure_logging(OUT, "build")
    rows, sums = [], []
    for key, spec in SPECS.items():
        X, y, dictionary = spec["builder"]()
        assert list(X.columns) == [v for v, _, _ in dictionary], (key, [c for c in X.columns if c not in [v for v, _, _ in dictionary]])
        assert set(np.unique(y)) == {0, 1}
        folder = OUT / key
        folder.mkdir(parents=True, exist_ok=True)
        pool, ref = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
        frame = X.copy()
        frame["outcome"] = y
        frame.iloc[pool].to_csv(folder / "pool.csv.gz", index=False)
        frame.iloc[ref].to_csv(folder / "reference.csv.gz", index=False)
        pd.DataFrame(dictionary, columns=["variable", "label", "type"]).to_csv(folder / "dictionary.csv", index=False)
        meta = {"id": key, "title": spec["title"], "population": spec["population"], "outcome": spec["outcome"], "n_pool": int(len(pool)), "n_reference": int(len(ref)), "events_pool": int(y[pool].sum()), "n_predictors": X.shape[1]}
        (folder / "spec.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        rows.append({**meta, "prevalence": round(float(y.mean()), 3), "share_missing_cells": round(float(X.isna().mean().mean()), 3)})
        for f in ("pool.csv.gz", "reference.csv.gz", "dictionary.csv", "spec.json"):
            sums.append(f"{hashlib.sha256((folder / f).read_bytes()).hexdigest()}  {key}/{f}")
        log.info("%s: n=%d, events=%d (%.1f%%), %d predictors, missing %.1f%%", key, len(y), y.sum(), 100 * y.mean(), X.shape[1], 100 * X.isna().mean().mean())
    pd.DataFrame(rows).to_csv(OUT / "dataset_summary.csv", index=False)
    (OUT / "checksums.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
