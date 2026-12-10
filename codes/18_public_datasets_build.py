#!/usr/bin/env python3
"""Public benchmark, step 2: build the analysis datasets (fixed predictor lists, labels, outcome definitions) and split off a reference part.

Seven outcomes from five sources, all open without registration (see Public_benchmark_plan.md):
  ist_death_6mo, ist_death_14d   International Stroke Trial (Edinburgh DataShare 10283/124), baseline variables only
  support2_hospital_death        SUPPORT2 (UCI 880), physiology and diagnosis; pre-computed risk scores excluded
  brfss_diabetes                 CDC BRFSS diabetes health indicators (UCI 891)
  readmission_30d                Diabetes 130-US hospitals (UCI 296), first admission per patient, excluding deaths and hospice discharges
  nhanes_ckd, nhanes_hypertension  NHANES 2015-2016 and 2017-2018 (CDC), adults >= 20 y, outcomes defined here (never published as such)

Each dataset is split once (seeded, stratified) into a 20% reference part (used only to derive "oracle" coefficients as an upper bound for expert
knowledge) and an 80% pool (training draws and test sets). The predictor lists, labels and outcome definitions are fixed here, before any model is run.

Outputs (results/18_public_datasets/<id>/): pool.csv.gz, reference.csv.gz, dictionary.csv, spec.json; and dataset_summary.csv, checksums.txt
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import ROOT, RESULTS, SEED, configure_logging

OUT = RESULTS / "18_public_datasets"
CACHE = ROOT / "data_public_cache"
NHANES_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}_{suffix}.xpt"
NHANES_FILES = ["DEMO", "BMX", "BPX", "TCHOL", "HDL", "GHB", "BIOPRO", "ALB_CR", "SMQ", "DIQ", "BPQ", "MCQ", "PAQ", "DR1TOT"]
NHANES_CYCLES = [("2015", "I"), ("2017", "J")]

B, C = "binary", "continuous"  # type of a predictor: yes/no (yes = 1) or continuous/ordinal (effect per +1 SD)


def yn(s: pd.Series, yes: str = "Y", no: str = "N") -> pd.Series:
    return s.map({yes: 1.0, no: 0.0})


# ---------------------------------------------------------------- builders: return (X, y, dictionary[(var, label, type)])
def build_ist(outcome_col: str):
    d = pd.read_csv(CACHE / "ist.csv", low_memory=False, encoding="latin-1")
    d = d[d[outcome_col].isin(["Y", "N"])].reset_index(drop=True)
    X = pd.DataFrame({
        "age": d.AGE, "sex_male": (d.SEX == "M").astype(float), "delay_hours": d.RDELAY, "systolic_bp": d.RSBP,
        "drowsy": (d.RCONSC == "D").astype(float), "unconscious": (d.RCONSC == "U").astype(float),
        "symptoms_on_waking": yn(d.RSLEEP), "atrial_fibrillation": yn(d.RATRIAL), "ct_before_randomisation": yn(d.RCT), "infarct_visible_on_ct": yn(d.RVISINF),
        "heparin_within_24h": yn(d.RHEP24), "aspirin_within_3_days": yn(d.RASP3),
        **{name: yn(d[col]) for name, col in (("deficit_face", "RDEF1"), ("deficit_arm_hand", "RDEF2"), ("deficit_leg_foot", "RDEF3"), ("dysphasia", "RDEF4"),
                                              ("hemianopia", "RDEF5"), ("visuospatial_disorder", "RDEF6"), ("brainstem_cerebellar_signs", "RDEF7"), ("other_deficit", "RDEF8"))},
        **{f"subtype_{s.lower()}": (d.STYPE == s).astype(float) for s in ("TACS", "PACS", "POCS", "LACS")},
    })
    dictionary = [
        ("age", "Age, years", C), ("sex_male", "Male sex", B), ("delay_hours", "Delay from stroke onset to randomisation, hours (1-48)", C), ("systolic_bp", "Systolic blood pressure at randomisation, mmHg", C),
        ("drowsy", "Drowsy at randomisation (versus fully alert)", B), ("unconscious", "Unconscious at randomisation (versus fully alert)", B),
        ("symptoms_on_waking", "Stroke symptoms noted on waking", B), ("atrial_fibrillation", "Atrial fibrillation", B), ("ct_before_randomisation", "CT scan done before randomisation", B),
        ("infarct_visible_on_ct", "Infarct visible on CT", B), ("heparin_within_24h", "Heparin given in the 24 hours before randomisation", B), ("aspirin_within_3_days", "Aspirin taken in the 3 days before randomisation", B),
        ("deficit_face", "Face deficit", B), ("deficit_arm_hand", "Arm or hand deficit", B), ("deficit_leg_foot", "Leg or foot deficit", B), ("dysphasia", "Dysphasia", B),
        ("hemianopia", "Hemianopia", B), ("visuospatial_disorder", "Visuospatial disorder", B), ("brainstem_cerebellar_signs", "Brainstem or cerebellar signs", B), ("other_deficit", "Other neurological deficit", B),
        ("subtype_tacs", "Total anterior circulation stroke syndrome", B), ("subtype_pacs", "Partial anterior circulation stroke syndrome", B),
        ("subtype_pocs", "Posterior circulation stroke syndrome", B), ("subtype_lacs", "Lacunar stroke syndrome", B),
    ]
    return X, (d[outcome_col] == "Y").astype(int).to_numpy(), dictionary


def build_support2():
    d = pd.read_csv(CACHE / "uci_880.csv")
    d = d[d.hospdead.notna()].reset_index(drop=True)
    groups = {"ARF/MOSF w/Sepsis": "dx_resp_failure_multiorgan_sepsis", "CHF": "dx_heart_failure", "COPD": "dx_copd", "Cirrhosis": "dx_cirrhosis",
              "Colon Cancer": "dx_colon_cancer", "Coma": "dx_coma", "Lung Cancer": "dx_lung_cancer", "MOSF w/Malig": "dx_multiorgan_failure_malignancy"}
    X = pd.DataFrame({"age": d.age, "sex_male": (d.sex == "male").astype(float), "num_comorbidities": d["num.co"], "coma_score": d.scoma, "mean_bp": d.meanbp, "wbc": d.wblc, "heart_rate": d.hrt,
                      "resp_rate": d.resp, "temperature": d.temp, "pafi": d.pafi, "albumin": d.alb, "bilirubin": d.bili, "creatinine": d.crea, "sodium": d.sod, "ph": d.ph,
                      "glucose": d.glucose, "bun": d.bun, "urine_output": d.urine, **{v: (d.dzgroup == k).astype(float) for k, v in groups.items()}})
    dictionary = [
        ("age", "Age, years", C), ("sex_male", "Male sex", B), ("num_comorbidities", "Number of comorbid conditions", C), ("coma_score", "Coma score on a 0-100 scale (0 = alert, higher = deeper coma)", C),
        ("mean_bp", "Mean arterial blood pressure, mmHg", C), ("wbc", "White blood cell count, 1000 per microlitre", C), ("heart_rate", "Heart rate, beats per minute", C), ("resp_rate", "Respiratory rate, breaths per minute", C),
        ("temperature", "Body temperature, degrees Celsius", C), ("pafi", "PaO2/FiO2 ratio", C), ("albumin", "Serum albumin, g/dL", C), ("bilirubin", "Serum bilirubin, mg/dL", C),
        ("creatinine", "Serum creatinine, mg/dL", C), ("sodium", "Serum sodium, mEq/L", C), ("ph", "Arterial blood pH", C), ("glucose", "Blood glucose, mg/dL", C),
        ("bun", "Blood urea nitrogen, mg/dL", C), ("urine_output", "Urine output over 24 hours, mL", C),
        ("dx_resp_failure_multiorgan_sepsis", "Diagnosis group: acute respiratory failure or multiorgan failure with sepsis (versus all other groups)", B),
        ("dx_heart_failure", "Diagnosis group: congestive heart failure (versus all other groups)", B), ("dx_copd", "Diagnosis group: chronic obstructive pulmonary disease (versus all other groups)", B),
        ("dx_cirrhosis", "Diagnosis group: cirrhosis (versus all other groups)", B), ("dx_colon_cancer", "Diagnosis group: colon cancer (versus all other groups)", B),
        ("dx_coma", "Diagnosis group: coma (versus all other groups)", B), ("dx_lung_cancer", "Diagnosis group: lung cancer (versus all other groups)", B),
        ("dx_multiorgan_failure_malignancy", "Diagnosis group: multiorgan failure with malignancy (versus all other groups)", B),
    ]
    return X, d.hospdead.astype(int).to_numpy(), dictionary


def build_brfss():
    d = pd.read_csv(CACHE / "uci_891.csv")
    labels = {
        "HighBP": ("Told by a doctor that blood pressure is high", B), "HighChol": ("Told by a doctor that cholesterol is high", B), "CholCheck": ("Had a cholesterol check in the past 5 years", B),
        "BMI": ("Body mass index, kg/m2", C), "Smoker": ("Has smoked at least 100 cigarettes in lifetime", B), "Stroke": ("Ever told by a doctor of having had a stroke", B),
        "HeartDiseaseorAttack": ("Ever told of coronary heart disease or myocardial infarction", B), "PhysActivity": ("Physical activity in the past 30 days outside of work", B),
        "Fruits": ("Eats fruit one or more times per day", B), "Veggies": ("Eats vegetables one or more times per day", B),
        "HvyAlcoholConsump": ("Heavy drinker (more than 14 drinks per week for men, more than 7 for women)", B), "AnyHealthcare": ("Has any health care coverage", B),
        "NoDocbcCost": ("Needed to see a doctor in the past year but could not because of cost", B), "GenHlth": ("Self-rated general health (1 = excellent, 5 = poor)", C),
        "MentHlth": ("Days of poor mental health in the past 30 days (0-30)", C), "PhysHlth": ("Days of poor physical health in the past 30 days (0-30)", C),
        "DiffWalk": ("Serious difficulty walking or climbing stairs", B), "Sex": ("Male sex", B), "Age": ("Age category (1 = 18-24 years, increasing in 5-year steps, 13 = 80 or older)", C),
        "Education": ("Education level (1 = never attended school, 6 = college graduate)", C), "Income": ("Household income category (1 = lowest, 8 = highest)", C),
    }
    X = d[list(labels)].astype(float)
    X = X.rename(columns={"Sex": "sex_male"})
    dictionary = [(("sex_male" if k == "Sex" else k), v[0], v[1]) for k, v in labels.items()]
    return X, d.Diabetes_binary.astype(int).to_numpy(), dictionary


def build_readmission():
    d = pd.read_csv(CACHE / "uci_296.csv", na_values="?", low_memory=False)
    d = d[~d.discharge_disposition_id.isin([11, 13, 14, 19, 20, 21])]  # died or went to hospice: cannot be readmitted
    d = d[d.gender.isin(["Male", "Female"])].sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first").reset_index(drop=True)
    mid = {"[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35, "[40-50)": 45, "[50-60)": 55, "[60-70)": 65, "[70-80)": 75, "[80-90)": 85, "[90-100)": 95}
    adm, src, dis = d.admission_type_id, d.admission_source_id, d.discharge_disposition_id
    X = pd.DataFrame({
        "age": d.age.map(mid), "sex_male": (d.gender == "Male").astype(float), "days_in_hospital": d.time_in_hospital, "lab_tests": d.num_lab_procedures, "procedures": d.num_procedures,
        "medications": d.num_medications, "outpatient_visits_prior_year": d.number_outpatient, "emergency_visits_prior_year": d.number_emergency, "inpatient_stays_prior_year": d.number_inpatient,
        "diagnoses_entered": d.number_diagnoses, "hba1c_above_7": d.A1Cresult.isin([">7", ">8"]).astype(float), "hba1c_above_8": (d.A1Cresult == ">8").astype(float),
        "insulin_steady": (d.insulin == "Steady").astype(float), "insulin_increased": (d.insulin == "Up").astype(float), "insulin_decreased": (d.insulin == "Down").astype(float),
        "medication_changed": (d.change == "Ch").astype(float), "diabetes_medication": (d.diabetesMed == "Yes").astype(float),
        "admission_emergency": (adm == 1).astype(float), "admission_urgent": (adm == 2).astype(float), "admission_elective": (adm == 3).astype(float),
        "admitted_via_emergency_room": (src == 7).astype(float), "admitted_via_referral": src.isin([1, 2, 3]).astype(float),
        "discharged_home": (dis == 1).astype(float), "discharged_home_health": dis.isin([6, 8]).astype(float), "discharged_to_facility": dis.isin([2, 3, 4, 5, 22, 23, 24, 27, 28, 29, 30]).astype(float),
    })
    dictionary = [
        ("age", "Age, years (midpoint of the 10-year band)", C), ("sex_male", "Male sex", B), ("days_in_hospital", "Length of the index stay, days", C), ("lab_tests", "Number of laboratory tests during the stay", C),
        ("procedures", "Number of procedures (other than laboratory tests) during the stay", C), ("medications", "Number of distinct medications given during the stay", C),
        ("outpatient_visits_prior_year", "Outpatient visits in the year before admission", C), ("emergency_visits_prior_year", "Emergency visits in the year before admission", C),
        ("inpatient_stays_prior_year", "Inpatient stays in the year before admission", C), ("diagnoses_entered", "Number of diagnoses entered for the stay", C),
        ("hba1c_above_7", "HbA1c measured and above 7%", B), ("hba1c_above_8", "HbA1c measured and above 8%", B), ("insulin_steady", "Insulin continued at a steady dose", B),
        ("insulin_increased", "Insulin dose increased during the stay", B), ("insulin_decreased", "Insulin dose decreased during the stay", B),
        ("medication_changed", "Diabetes medication changed during the stay", B), ("diabetes_medication", "Any diabetes medication prescribed", B),
        ("admission_emergency", "Emergency admission", B), ("admission_urgent", "Urgent admission", B), ("admission_elective", "Elective admission", B),
        ("admitted_via_emergency_room", "Admitted through the emergency room", B), ("admitted_via_referral", "Admitted on physician or clinic referral", B),
        ("discharged_home", "Discharged to home", B), ("discharged_home_health", "Discharged to home with home health service", B),
        ("discharged_to_facility", "Discharged to a hospital, nursing facility or rehabilitation unit", B),
    ]
    return X, (d.readmitted == "<30").astype(int).to_numpy(), dictionary


# ---------------------------------------------------------------- NHANES
def nhanes_download() -> None:
    (CACHE / "nhanes").mkdir(parents=True, exist_ok=True)
    for year, suffix in NHANES_CYCLES:
        for name in NHANES_FILES:
            path = CACHE / "nhanes" / f"{name}_{suffix}.xpt"
            if not path.exists() or path.stat().st_size < 1000:
                urllib.request.urlretrieve(NHANES_BASE.format(year=year, name=name, suffix=suffix), path)


def nhanes_table() -> pd.DataFrame:
    nhanes_download()
    cycles = []
    for _, suffix in NHANES_CYCLES:
        read = lambda n: pd.read_sas(CACHE / "nhanes" / f"{n}_{suffix}.xpt", format="xport")
        d = read("DEMO")[["SEQN", "RIDAGEYR", "RIAGENDR", "DMDEDUC2", "INDFMPIR"]]
        for name in NHANES_FILES[1:]:
            d = d.merge(read(name), on="SEQN", how="left")
        cycles.append(d)
    d = pd.concat(cycles, ignore_index=True)
    d = d[d.RIDAGEYR >= 20].reset_index(drop=True)
    sy = d[["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"]].replace(0, np.nan)
    di = d[["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"]].replace(0, np.nan)
    out = pd.DataFrame({"SEQN": d.SEQN, "age": d.RIDAGEYR, "sex_male": (d.RIAGENDR == 1).astype(float),
                        "education_level": d.DMDEDUC2.where(d.DMDEDUC2.between(1, 5)), "income_poverty_ratio": d.INDFMPIR, "bmi": d.BMXBMI, "waist": d.BMXWAIST,
                        "total_cholesterol": d.LBXTC, "hdl_cholesterol": d.LBDHDD, "hba1c": d.LBXGH,
                        "diabetes_told": d.DIQ010.map({1.0: 1.0, 2.0: 0.0, 3.0: 0.0}), "ever_smoked": d.SMQ020.map({1.0: 1.0, 2.0: 0.0}),
                        "current_smoker": d.SMQ040.map({1.0: 1.0, 2.0: 1.0, 3.0: 0.0}).where(d.SMQ020 == 1, 0.0),
                        "recreational_activity": ((d.PAQ650 == 1) | (d.PAQ665 == 1)).astype(float).where(d.PAQ650.notna() | d.PAQ665.notna()),
                        "heart_failure": d.MCQ160B.map({1.0: 1.0, 2.0: 0.0}), "coronary_disease": d.MCQ160C.map({1.0: 1.0, 2.0: 0.0}), "heart_attack": d.MCQ160E.map({1.0: 1.0, 2.0: 0.0}),
                        "stroke": d.MCQ160F.map({1.0: 1.0, 2.0: 0.0}), "sodium_intake": d.DR1TSODI, "potassium_intake": d.DR1TPOTA,
                        "systolic_bp": sy.mean(axis=1), "diastolic_bp": di.mean(axis=1), "told_high_bp": d.BPQ020.map({1.0: 1.0, 2.0: 0.0}), "bp_medication": d.BPQ050A.map({1.0: 1.0, 2.0: 0.0}),
                        "creatinine": d.LBXSCR, "acr": d.URDACT})
    # BP used for the hypertension outcome: mean of readings 2-4 when at least two exist, otherwise the available readings
    sy_use = sy[["BPXSY2", "BPXSY3", "BPXSY4"]].mean(axis=1).where(sy[["BPXSY2", "BPXSY3", "BPXSY4"]].notna().sum(axis=1) >= 2, sy.mean(axis=1))
    di_use = di[["BPXDI2", "BPXDI3", "BPXDI4"]].mean(axis=1).where(di[["BPXDI2", "BPXDI3", "BPXDI4"]].notna().sum(axis=1) >= 2, di.mean(axis=1))
    out["_sbp_outcome"], out["_dbp_outcome"] = sy_use, di_use
    return out


NH_COMMON = [
    ("age", "Age, years", C), ("sex_male", "Male sex", B), ("education_level", "Education level (1 = less than 9th grade, 5 = college graduate or above)", C),
    ("income_poverty_ratio", "Family income to poverty ratio (0-5; higher = higher income)", C), ("bmi", "Body mass index, kg/m2", C), ("waist", "Waist circumference, cm", C),
    ("total_cholesterol", "Total cholesterol, mg/dL", C), ("hdl_cholesterol", "HDL cholesterol, mg/dL", C), ("hba1c", "Glycated haemoglobin (HbA1c), %", C),
    ("diabetes_told", "Ever told by a doctor of having diabetes", B), ("ever_smoked", "Has smoked at least 100 cigarettes in lifetime", B), ("current_smoker", "Current smoker", B),
    ("recreational_activity", "Any vigorous or moderate recreational physical activity", B), ("heart_failure", "Ever told of congestive heart failure", B),
    ("coronary_disease", "Ever told of coronary heart disease", B), ("heart_attack", "Ever told of a heart attack", B), ("stroke", "Ever told of a stroke", B),
    ("sodium_intake", "Dietary sodium intake on the recall day, mg", C), ("potassium_intake", "Dietary potassium intake on the recall day, mg", C),
]
NH_BP = [("systolic_bp", "Systolic blood pressure (mean of readings), mmHg", C), ("diastolic_bp", "Diastolic blood pressure (mean of readings), mmHg", C),
         ("told_high_bp", "Ever told by a doctor of having high blood pressure", B), ("bp_medication", "Currently taking medication for high blood pressure", B)]


def build_nhanes_ckd():
    t = nhanes_table()
    scr, age, male = t.creatinine, t.age, t.sex_male == 1
    kappa, alpha = np.where(male, 0.9, 0.7), np.where(male, -0.302, -0.241)
    egfr = 142 * np.minimum(scr / kappa, 1) ** alpha * np.maximum(scr / kappa, 1) ** -1.2 * 0.9938**age * np.where(male, 1.0, 1.012)
    ok = scr.notna() & t.acr.notna()
    t = t[ok].reset_index(drop=True)
    y = ((np.asarray(egfr)[ok.to_numpy()] < 60) | (t.acr.to_numpy() >= 30)).astype(int)
    cols = NH_COMMON + NH_BP
    return t[[c[0] for c in cols]], y, cols


def build_nhanes_htn():
    t = nhanes_table()
    ok = t._sbp_outcome.notna() & t._dbp_outcome.notna()
    t = t[ok].reset_index(drop=True)
    y = ((t._sbp_outcome >= 140) | (t._dbp_outcome >= 90) | (t.bp_medication == 1)).astype(int).to_numpy()
    return t[[c[0] for c in NH_COMMON]], y, NH_COMMON


SPECS = {
    "ist_death_6mo": dict(title="International Stroke Trial: death within 6 months", builder=lambda: build_ist("FDEAD"),
                          population="Adults with acute ischaemic stroke seen within 48 hours of onset; the variables were recorded at enrolment into a clinical study, before any study treatment.",
                          outcome="death within 6 months of the stroke"),
    "ist_death_14d": dict(title="International Stroke Trial: death within 14 days", builder=lambda: build_ist("DDEAD"),
                          population="Adults with acute ischaemic stroke seen within 48 hours of onset; the variables were recorded at enrolment into a clinical study, before any study treatment.",
                          outcome="death within 14 days of enrolment"),
    "support2_hospital_death": dict(title="SUPPORT2: death during the hospital stay", builder=build_support2,
                                    population="Seriously ill hospitalised adults with acute respiratory failure, multiorgan failure, COPD, heart failure, cirrhosis, cancer or coma; physiological variables were measured early in the stay.",
                                    outcome="death during the index hospitalisation"),
    "brfss_diabetes": dict(title="BRFSS: diabetes or prediabetes", builder=build_brfss,
                           population="Adults in a national telephone health survey in the United States; all variables are self-reported.",
                           outcome="a doctor's diagnosis of diabetes or prediabetes"),
    "readmission_30d": dict(title="Hospital readmission within 30 days (patients with diabetes)", builder=build_readmission,
                            population="Adults with diabetes admitted to hospitals in the United States, first admission of each patient, discharged alive.",
                            outcome="unplanned readmission to hospital within 30 days of discharge"),
    "nhanes_ckd": dict(title="NHANES 2015-2018: chronic kidney disease", builder=build_nhanes_ckd,
                       population="Adults aged 20 years or more in a national health examination survey in the United States (examination, laboratory and questionnaire data).",
                       outcome="chronic kidney disease, defined as estimated glomerular filtration rate below 60 mL/min/1.73 m2 or urine albumin-to-creatinine ratio of 30 mg/g or more"),
    "nhanes_hypertension": dict(title="NHANES 2015-2018: hypertension", builder=build_nhanes_htn,
                                population="Adults aged 20 years or more in a national health examination survey in the United States (examination, laboratory and questionnaire data).",
                                outcome="hypertension, defined as measured blood pressure of 140/90 mmHg or higher, or current use of blood pressure medication"),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    log = configure_logging(OUT, "build")
    rows, sums = [], []
    for key, spec in SPECS.items():
        X, y, dictionary = spec["builder"]()
        assert list(X.columns) == [v for v, _, _ in dictionary], key
        assert set(np.unique(y)) == {0, 1}
        folder = OUT / key
        folder.mkdir(parents=True, exist_ok=True)
        idx = np.arange(len(y))
        pool, ref = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
        frame = X.copy()
        frame["outcome"] = y
        frame.iloc[pool].to_csv(folder / "pool.csv.gz", index=False)
        frame.iloc[ref].to_csv(folder / "reference.csv.gz", index=False)
        pd.DataFrame(dictionary, columns=["variable", "label", "type"]).to_csv(folder / "dictionary.csv", index=False)
        meta = {"id": key, "title": spec["title"], "population": spec["population"], "outcome": spec["outcome"], "n_pool": int(len(pool)), "n_reference": int(len(ref)), "events_pool": int(y[pool].sum()), "n_predictors": X.shape[1]}
        (folder / "spec.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        rows.append({**meta, "prevalence": round(float(y.mean()), 3), "share_missing_cells": round(float(X.isna().mean().mean()), 3), "n_binary": sum(t == B for _, _, t in dictionary)})
        for f in ("pool.csv.gz", "reference.csv.gz", "dictionary.csv", "spec.json"):
            sums.append(f"{sha(folder / f)}  {key}/{f}")
        log.info("%s: n=%d, events=%d (%.1f%%), %d predictors, missing %.1f%%", key, len(y), y.sum(), 100 * y.mean(), X.shape[1], 100 * X.isna().mean().mean())
    pd.DataFrame(rows).to_csv(OUT / "dataset_summary.csv", index=False)
    (OUT / "checksums.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
