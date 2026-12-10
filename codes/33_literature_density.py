#!/usr/bin/env python3
"""Literature density (frozen revision plan, Section 7a): PubMed record counts for every predictor-outcome pair.

Step 1 (--terms): write revision/literature_terms.csv from the term lists below and record its SHA-256 (freeze) before any count
         is linked to a prior or a result.
Step 2 (--count): NCBI E-utilities esearch, count only, publication dates up to 2024-12-31; only the query text is sent.
Outputs: revision/literature_terms.csv (+ .sha256), results/33_literature_density/counts.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request

import pandas as pd

from common import RESULTS, ROOT

TERMS_CSV = ROOT / "revision" / "literature_terms.csv"
OUT = RESULTS / "33_literature_density"
DATE = '("1800/01/01"[dp] : "2024/12/31"[dp])'

OUTCOME = {
    "brfss_diabetes": ["diabetes", "prediabetes"],
    "ist_death_14d": [["ischemic stroke", "ischaemic stroke", "acute stroke"], ["mortality", "death", "case fatality"]],
    "ist_death_6mo": [["ischemic stroke", "ischaemic stroke", "acute stroke"], ["mortality", "death", "case fatality"]],
    "nhanes_ckd": ["chronic kidney disease", "CKD", "albuminuria", "reduced eGFR"],
    "nhanes_hypertension": ["hypertension", "high blood pressure"],
    "readmission_30d": [["readmission", "rehospitalization", "rehospitalisation"], ["diabetes", "diabetic"]],
    "support2_hospital_death": [["critically ill", "seriously ill", "intensive care", "hospitalized"], ["mortality", "death"]],
    "gusto_death_30d": [["myocardial infarction", "STEMI"], ["mortality", "death"]],
    "nhanes_diabetes_2011_14": ["diabetes"],
    "physionet2012_death": [["intensive care", "ICU", "critically ill"], ["mortality", "death"]],
    "carotid_gsm": [["carotid"], ["plaque"], ["echogenicity", "gray-scale median", "grey-scale median", "echolucent", "echolucency", "plaque composition", "vulnerable", "vulnerability"]],
}

_COMMON = {
    "age": ["age", "aged", "older"], "sex_male": ["sex", "gender", "male"], "bmi": ["body mass index", "BMI", "obesity"],
    "waist": ["waist circumference", "abdominal obesity"], "total_cholesterol": ["total cholesterol", "hypercholesterolemia"],
    "hdl_cholesterol": ["HDL cholesterol", "high-density lipoprotein"], "hba1c": ["HbA1c", "glycated hemoglobin", "glycated haemoglobin"],
    "diabetes_told": ["diabetes", "diabetic"], "diabetes": ["diabetes", "diabetic"], "ever_smoked": ["smoking", "smoker", "tobacco"],
    "current_smoker": ["smoking", "smoker", "tobacco"], "recreational_activity": ["physical activity", "exercise"], "heart_failure": ["heart failure"],
    "coronary_disease": ["coronary heart disease", "coronary artery disease"], "heart_attack": ["myocardial infarction", "heart attack"],
    "stroke": ["stroke"], "sodium_intake": ["sodium intake", "salt intake", "dietary sodium"], "potassium_intake": ["potassium intake", "dietary potassium"],
    "systolic_bp": ["systolic blood pressure", "systolic pressure"], "diastolic_bp": ["diastolic blood pressure"],
    "told_high_bp": ["hypertension", "high blood pressure"], "hypertension": ["hypertension", "high blood pressure"],
    "bp_medication": ["antihypertensive", "blood pressure medication"], "education_level": ["education", "educational attainment"],
    "income_poverty_ratio": ["income", "poverty", "socioeconomic status"], "heart_rate": ["heart rate", "tachycardia"],
    "temperature": ["body temperature", "fever", "hypothermia"], "albumin": ["albumin", "hypoalbuminemia"], "bilirubin": ["bilirubin"],
    "creatinine": ["creatinine", "acute kidney injury"], "sodium": ["serum sodium", "hyponatremia", "hypernatremia"], "glucose": ["glucose", "hyperglycemia"],
    "bun": ["blood urea nitrogen", "urea"], "wbc": ["white blood cell", "leukocyte", "leukocytosis"], "height": ["body height", "height", "short stature"],
    "weight": ["body weight", "weight"],
}
TERMS = {
    "brfss_diabetes": {"HighBP": ["hypertension", "high blood pressure"], "HighChol": ["hypercholesterolemia", "high cholesterol", "dyslipidemia"],
                       "CholCheck": ["cholesterol screening", "cholesterol testing"], "BMI": _COMMON["bmi"], "Smoker": _COMMON["ever_smoked"],
                       "Stroke": ["stroke"], "HeartDiseaseorAttack": ["coronary heart disease", "myocardial infarction"], "PhysActivity": _COMMON["recreational_activity"],
                       "Fruits": ["fruit intake", "fruit consumption"], "Veggies": ["vegetable intake", "vegetable consumption"],
                       "HvyAlcoholConsump": ["heavy drinking", "heavy alcohol", "alcohol consumption"], "AnyHealthcare": ["health insurance", "healthcare coverage"],
                       "NoDocbcCost": ["cost-related", "cost barrier", "unmet need"], "GenHlth": ["self-rated health", "self-reported health"],
                       "MentHlth": ["mental health", "depression"], "PhysHlth": ["physical health", "poor physical health"],
                       "DiffWalk": ["walking difficulty", "mobility limitation", "mobility disability"], "sex_male": _COMMON["sex_male"], "Age": _COMMON["age"],
                       "Education": _COMMON["education_level"], "Income": _COMMON["income_poverty_ratio"]},
    "ist": {"age": _COMMON["age"], "sex_male": _COMMON["sex_male"], "delay_hours": ["time to treatment", "onset to treatment", "time from onset", "onset-to-randomization"],
            "systolic_bp": ["systolic blood pressure", "blood pressure"], "drowsy": ["drowsiness", "level of consciousness", "reduced consciousness"],
            "unconscious": ["unconscious", "coma", "level of consciousness"], "symptoms_on_waking": ["wake-up stroke", "on awakening"],
            "atrial_fibrillation": ["atrial fibrillation"], "ct_before_randomisation": ["computed tomography", "CT scan"],
            "infarct_visible_on_ct": ["visible infarct", "early ischemic changes", "early ischaemic changes", "hypodensity"], "heparin_within_24h": ["heparin"],
            "aspirin_within_3_days": ["aspirin"], "deficit_face": ["facial weakness", "facial palsy"], "deficit_arm_hand": ["arm weakness", "upper limb weakness", "motor deficit"],
            "deficit_leg_foot": ["leg weakness", "lower limb weakness"], "dysphasia": ["dysphasia", "aphasia"], "hemianopia": ["hemianopia", "hemianopsia"],
            "visuospatial_disorder": ["visuospatial", "neglect"], "brainstem_cerebellar_signs": ["brainstem", "cerebellar"], "other_deficit": ["neurological deficit"],
            "subtype_tacs": ["total anterior circulation"], "subtype_pacs": ["partial anterior circulation"], "subtype_pocs": ["posterior circulation"], "subtype_lacs": ["lacunar"]},
    "nhanes": {k: _COMMON[k] for k in ("age", "sex_male", "education_level", "income_poverty_ratio", "bmi", "waist", "total_cholesterol", "hdl_cholesterol", "hba1c",
                                         "diabetes_told", "ever_smoked", "current_smoker", "recreational_activity", "heart_failure", "coronary_disease", "heart_attack",
                                         "stroke", "sodium_intake", "potassium_intake", "systolic_bp", "diastolic_bp", "told_high_bp", "bp_medication")},
    "readmission_30d": {"age": _COMMON["age"], "sex_male": _COMMON["sex_male"], "days_in_hospital": ["length of stay"], "lab_tests": ["laboratory tests", "laboratory testing"],
                        "procedures": ["number of procedures", "procedural"], "medications": ["polypharmacy", "number of medications"],
                        "outpatient_visits_prior_year": ["outpatient visits"], "emergency_visits_prior_year": ["emergency department visits", "emergency visits"],
                        "inpatient_stays_prior_year": ["prior hospitalization", "previous admissions", "prior admissions"],
                        "diagnoses_entered": ["comorbidity", "comorbidities", "number of diagnoses"], "hba1c_above_7": ["HbA1c", "glycemic control"],
                        "hba1c_above_8": ["HbA1c", "glycemic control"], "insulin_steady": ["insulin"], "insulin_increased": ["insulin"], "insulin_decreased": ["insulin"],
                        "medication_changed": ["medication change", "treatment intensification"], "diabetes_medication": ["glucose-lowering", "antidiabetic", "hypoglycemic agents"],
                        "admission_emergency": ["emergency admission"], "admission_urgent": ["urgent admission"], "admission_elective": ["elective admission"],
                        "admitted_via_emergency_room": ["emergency department"], "admitted_via_referral": ["referral"], "discharged_home": ["discharge home", "discharge destination"],
                        "discharged_home_health": ["home health"], "discharged_to_facility": ["skilled nursing facility", "post-acute care", "discharge destination"]},
    "support2_hospital_death": {**{k: _COMMON[k] for k in ("age", "sex_male", "wbc", "heart_rate", "temperature", "albumin", "bilirubin", "creatinine", "sodium", "glucose", "bun")},
                                "num_comorbidities": ["comorbidity", "comorbidities"], "coma_score": ["coma", "Glasgow Coma Scale"], "mean_bp": ["mean arterial pressure"],
                                "resp_rate": ["respiratory rate"], "pafi": ["PaO2/FiO2", "oxygenation index", "hypoxemia"], "ph": ["acidosis", "arterial pH"],
                                "urine_output": ["urine output", "oliguria"], "dx_resp_failure_multiorgan_sepsis": ["sepsis", "multiple organ failure", "respiratory failure"],
                                "dx_heart_failure": ["heart failure"], "dx_copd": ["COPD", "chronic obstructive pulmonary disease"], "dx_cirrhosis": ["cirrhosis"],
                                "dx_colon_cancer": ["colon cancer", "colorectal cancer"], "dx_coma": ["coma"], "dx_lung_cancer": ["lung cancer"],
                                "dx_multiorgan_failure_malignancy": ["multiple organ failure", "malignancy"]},
    "gusto_death_30d": {"age": _COMMON["age"], "sex_male": _COMMON["sex_male"], "killip_ii": ["Killip class", "Killip"], "killip_iii": ["Killip class", "Killip"],
                        "killip_iv": ["Killip class", "Killip", "cardiogenic shock"], "heart_rate": _COMMON["heart_rate"], "systolic_bp": ["systolic blood pressure", "hypotension"],
                        "st_elevation_leads": ["ST elevation", "ST-segment elevation"], "mi_anterior": ["anterior infarction", "anterior myocardial infarction", "anterior wall"],
                        "mi_other_location": ["infarct location", "inferior myocardial infarction"], "diabetes": _COMMON["diabetes"],
                        "chest_pain_relief_over_1h": ["persistent chest pain", "chest pain", "ongoing ischemia"], "height": _COMMON["height"], "weight": _COMMON["weight"],
                        "previous_mi": ["previous myocardial infarction", "prior myocardial infarction"], "smoker_current": ["smoking", "smoker", "smoker's paradox"],
                        "smoker_former": ["smoking", "smoker", "former smoker"]},
    "physionet2012_death": {**{k: _COMMON[k] for k in ("age", "sex_male", "height", "weight", "albumin", "bilirubin", "bun", "creatinine", "glucose", "heart_rate", "sodium",
                                                         "temperature", "wbc")},
                            "icu_coronary_care": ["coronary care unit"], "icu_cardiac_surgery": ["cardiac surgery"], "icu_surgical": ["surgical intensive care", "surgical ICU"],
                            "alkaline_phosphatase": ["alkaline phosphatase"], "alt": ["alanine aminotransferase", "alanine transaminase"],
                            "ast": ["aspartate aminotransferase", "aspartate transaminase"], "cholesterol": ["cholesterol"], "gcs_lowest": ["Glasgow Coma Scale"],
                            "bicarbonate": ["bicarbonate"], "hematocrit": ["hematocrit", "haematocrit", "anemia"], "potassium": ["potassium", "hyperkalemia", "hypokalemia"],
                            "lactate": ["lactate", "hyperlactatemia"], "magnesium": ["magnesium"], "mean_arterial_pressure": ["mean arterial pressure"],
                            "mechanical_ventilation": ["mechanical ventilation"], "paco2": ["PaCO2", "hypercapnia"], "pao2": ["PaO2", "hypoxemia"],
                            "arterial_ph": ["arterial pH", "acidosis"], "platelets": ["platelet", "thrombocytopenia"], "respiratory_rate": ["respiratory rate"],
                            "systolic_bp_invasive": ["systolic blood pressure"], "systolic_bp_noninvasive": ["systolic blood pressure"], "troponin_i": ["troponin"],
                            "troponin_t": ["troponin"], "urine_output_48h": ["urine output", "oliguria"], "fio2": ["FiO2", "fraction of inspired oxygen"],
                            "sao2": ["oxygen saturation", "SaO2"], "diastolic_bp_invasive": ["diastolic blood pressure"]},
    "carotid_gsm": {"serum_mmp9": ["MMP-9", "MMP9", "matrix metalloproteinase-9"], "serum_mmp2": ["MMP-2", "MMP2", "matrix metalloproteinase-2"],
                    "serum_timp1": ["TIMP-1", "TIMP1", "tissue inhibitor of metalloproteinase"], "serum_timp2": ["TIMP-2", "TIMP2"],
                    "serum_il6": ["interleukin-6", "IL-6"], "serum_tnf": ["tumor necrosis factor", "TNF-alpha"], "wbc": _COMMON["wbc"],
                    "current_smoker": ["smoking", "smoker"], "pack_years": ["pack-years", "smoking"], "smoking_years": ["smoking duration", "smoking"],
                    "age": _COMMON["age"], "sex_male": _COMMON["sex_male"], "bmi": _COMMON["bmi"], "hypertension": _COMMON["hypertension"],
                    "coronary_disease": _COMMON["coronary_disease"], "diabetes": _COMMON["diabetes"],
                    "tia": ["transient ischemic attack", "transient ischaemic attack", "TIA"], "stroke": ["stroke"], "symptomatic": ["symptomatic"],
                    "statin": ["statin", "statins"], "antiplatelet_therapy": ["antiplatelet", "aspirin", "clopidogrel"], "anticoagulant_therapy": ["anticoagulant", "warfarin"],
                    "raas_blocker": ["ACE inhibitor", "angiotensin-converting enzyme", "angiotensin receptor blocker"],
                    "egfr": ["glomerular filtration rate", "renal function", "kidney function"], "cadmium_blood": ["cadmium"], "cadmium_urine": ["cadmium"],
                    "calcium_serum": ["serum calcium"], "calcium_urine": ["urinary calcium"], "diet_meat": ["meat"], "diet_fish": ["fish", "omega-3"],
                    "diet_dairy": ["dairy", "milk"], "diet_fruit": ["fruit"], "diet_vegetables": ["vegetable", "vegetables"],
                    "diet_bread_cereal": ["cereal", "whole grain", "bread"], "diet_sweets": ["sweets", "sugar"], "alcohol_any": ["alcohol"],
                    "alcohol_per_month": ["alcohol"], "coffee_any": ["coffee", "caffeine"], "coffee_cups_per_day": ["coffee", "caffeine"]},
}
GROUP = {"ist_death_14d": "ist", "ist_death_6mo": "ist", "nhanes_ckd": "nhanes", "nhanes_hypertension": "nhanes", "nhanes_diabetes_2011_14": "nhanes"}


def ors(words):
    return "(" + " OR ".join(f'"{w}"[tiab]' for w in words) + ")"


def outcome_query(setting):
    o = OUTCOME[setting]
    return " AND ".join(ors(g) for g in o) if isinstance(o[0], list) else ors(o)


def write_terms():
    rows = []
    for setting in OUTCOME:
        terms = TERMS[GROUP.get(setting, setting)]
        if setting in ("nhanes_hypertension",):   # hypertension outcome: BP variables are not predictors there
            terms = {k: v for k, v in terms.items() if k not in ("systolic_bp", "diastolic_bp", "told_high_bp", "bp_medication")}
        if setting == "nhanes_diabetes_2011_14":
            terms = {k: v for k, v in terms.items() if k not in ("hba1c", "diabetes_told")}
        for var, words in terms.items():
            rows.append({"setting": setting, "variable": var, "predictor_terms": ors(words), "outcome_terms": outcome_query(setting),
                         "query": f"{ors(words)} AND {outcome_query(setting)} AND {DATE}"})
    df = pd.DataFrame(rows)
    df.to_csv(TERMS_CSV, index=False)
    sha = hashlib.sha256(TERMS_CSV.read_bytes()).hexdigest()
    TERMS_CSV.with_suffix(".csv.sha256").write_text(f"{sha}  literature_terms.csv\nFrozen {time.strftime('%Y-%m-%d %H:%M')} before any count was linked to a prior or result.\n")
    print(f"{len(df)} predictor-outcome queries; SHA-256 {sha}")


def check_against_dictionaries():
    """Every modelled predictor must have terms (catches typos in the lists)."""
    df = pd.read_csv(TERMS_CSV)
    for setting in OUTCOME:
        if setting == "carotid_gsm":
            continue
        base = RESULTS / ("26_confirmation_datasets" if setting in ("gusto_death_30d", "nhanes_diabetes_2011_14", "physionet2012_death") else "18_public_datasets") / setting
        need = set(pd.read_csv(base / "dictionary.csv").variable)
        have = set(df[df.setting == setting].variable)
        if need != have:
            raise SystemExit(f"{setting}: missing {sorted(need - have)}, extra {sorted(have - need)}")
    print("terms cover every predictor of the 10 public outcomes")


def count():
    df = pd.read_csv(TERMS_CSV)
    OUT.mkdir(parents=True, exist_ok=True)
    counts = []
    for q in df["query"]:
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urllib.parse.urlencode(
            {"db": "pubmed", "term": q, "rettype": "count", "retmode": "json", "tool": "article3_revision"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    counts.append(int(json.load(r)["esearchresult"]["count"]))
                break
            except Exception:
                time.sleep(2 + 3 * attempt)
        else:
            counts.append(None)
        time.sleep(0.4)   # NCBI: at most 3 requests per second without an API key
    df["pubmed_count"] = counts
    df["queried"] = time.strftime("%Y-%m-%d %H:%M")
    df.to_csv(OUT / "counts.csv", index=False)
    print(f"{df.pubmed_count.notna().sum()} of {len(df)} counts retrieved")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--terms", action="store_true")
    ap.add_argument("--count", action="store_true")
    a = ap.parse_args()
    if a.terms:
        write_terms()
        check_against_dictionaries()
    if a.count:
        count()
