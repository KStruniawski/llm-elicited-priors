#!/usr/bin/env python3
"""New elicitation round for the major revision (frozen plan, Section 4).

Same Groq panel, temperature, answer format and aggregation as the original elicitation (scripts 14 and 19), with three prompt sets:
  L1_corrected  generic clinical-epidemiology system prompt (no vascular framing); readmission = any readmission within 30 days;
                GUSTO-I without the claim that variables were recorded on admission; otherwise as the original prompts.
  L2_adjusted   L1 asking for mutually adjusted odds ratios (same wording as the development-phase adjusted prompt, script 24).
  L3_blinded    L1 with neutral variable identifiers (v01, v02, ...), reworded descriptions and a minimal population description
                without country, survey or dataset hints.
Access (Amendment 2, 27 November 2026): the Groq free tier stopped both models at its daily token limit and Groq upgrades were unavailable, so
the run continues through OpenRouter (--backend openrouter, the default) with each model pinned to one provider and no fallback:
  openai/gpt-oss-120b -> Groq (the same provider as before; its 66 answers obtained directly from Groq are kept)
  qwen/qwen3.8-27b    -> Alibaba (the model's developer; all Qwen prompts are re-asked there, the 53 earlier Groq answers are kept apart
                         in raw_answers_groq_superseded/ for a provider-sensitivity check), with reasoning disabled (Amendment 3), as Qwen
                         effectively ran on Groq; 28 answers obtained on Alibaba with default thinking are kept in raw_answers_alibaba_thinking_superseded/
Keys are read at run time from OPENROUTER_API_KEY (or GROQ_API_KEY with --backend groq) and are never written anywhere.

Usage (from codes/):
  ../.venv_ml/bin/python 31_revision_elicitation.py --dry-run                   # write all prompts for inspection
  ../.venv_ml/bin/python 31_revision_elicitation.py --mock                      # offline end-to-end test (writes to _mock_test)
  ../.venv_ml/bin/python 31_revision_elicitation.py --smoke                     # one real call per model: provider, tokens, cost, parse check; writes no answers
  ../.venv_ml/bin/python 31_revision_elicitation.py --run [--models ...] [--sources L1_corrected ...] [--datasets ...]
  ../.venv_ml/bin/python 31_revision_elicitation.py --aggregate
  ../.venv_ml/bin/python 31_revision_elicitation.py --freeze                    # before any modelling run uses these priors
Outputs: results/31_revision_priors/<source>/<dataset>/{prompts.jsonl, raw_answers/, prior_table_by_model.csv, prior_table_pooled.csv}
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from common import RESULTS, SEED, acquire_lock, configure_logging

m14 = importlib.import_module("14_prior_elicitation_llm")
OUT = RESULTS / "31_revision_priors"
DEV = ["brfss_diabetes", "ist_death_14d", "ist_death_6mo", "nhanes_ckd", "nhanes_hypertension", "readmission_30d", "support2_hospital_death"]
HELD = ["gusto_death_30d", "nhanes_diabetes_2011_14", "physionet2012_death"]
ALL = DEV + HELD
SOURCES = ["L1_corrected", "L2_adjusted", "L3_blinded"]
MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
N_PROMPTS = 20
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
REASONING_WARN = 300
PROVIDER_PIN = {"openai/gpt-oss-120b": ("groq", "Groq"), "qwen/qwen3.8-27b": ("alibaba", "Alibaba")}   # Amendment 2: (OpenRouter provider slug, reported name)
FRAMES = ["{p}", "Consider the following population. {p}", "A cohort is described as follows. {p}", "The data come from this setting: {p}"]  # as script 19
SYSTEM_GENERIC = ("You are an expert in clinical epidemiology and the medical literature. "
                  "You give careful, literature-based numeric estimates and answer only with the requested JSON.")
ADJUSTED_SCALE = ("Scale of the odds ratio: for a binary variable, yes versus no (or present versus absent); for any other variable, per +1 standard deviation "
                  "of that variable in a typical patient population of this kind. An odds ratio of 1 means no association. Give the odds ratio as it would appear in a "
                  "multivariable logistic regression model that contains ALL the listed variables at once, that is, adjusted for all the other variables in the list.")  # = script 24

OUTCOME_FIX = {"readmission_30d": "any readmission to hospital within 30 days of discharge"}
POPULATION_FIX = {"gusto_death_30d": "Adults with an acute myocardial infarction with ST-segment elevation, seen within 6 hours of the onset of chest pain."}
POPULATION_MINIMAL = {
    "brfss_diabetes": "Adults taking part in a health survey; all variables are self-reported.",
    "ist_death_14d": "Adults with acute ischaemic stroke, assessed early after onset.",
    "ist_death_6mo": "Adults with acute ischaemic stroke, assessed early after onset.",
    "nhanes_ckd": "Adults aged 20 years or more in a health examination study (examination, laboratory and questionnaire data).",
    "nhanes_hypertension": "Adults aged 20 years or more in a health examination study (examination, laboratory and questionnaire data).",
    "readmission_30d": "Adults with diabetes discharged alive after a hospital stay.",
    "support2_hospital_death": "Seriously ill hospitalised adults; physiological variables were measured early in the stay.",
    "gusto_death_30d": "Adults with acute ST-elevation myocardial infarction treated early after symptom onset.",
    "nhanes_diabetes_2011_14": "Adults aged 20 years or more in a health examination study (examination and questionnaire data; glycaemic measures are not among the variables).",
    "physionet2012_death": "Adults treated in an intensive care unit for at least 48 hours; measurements come from the first 48 hours.",
}
_NHANES = {"age": "Age in years", "sex_male": "Sex: male", "education_level": "Educational attainment (5 ordered levels, lowest to highest)",
           "income_poverty_ratio": "Ratio of family income to the poverty threshold (0-5)", "bmi": "Body mass index (kg/m2)", "waist": "Waist circumference (cm)",
           "total_cholesterol": "Serum total cholesterol (mg/dL)", "hdl_cholesterol": "Serum HDL cholesterol (mg/dL)", "hba1c": "Glycated haemoglobin, % (HbA1c)",
           "diabetes_told": "Previously diagnosed with diabetes by a physician", "ever_smoked": "Lifetime consumption of at least 100 cigarettes",
           "current_smoker": "Smokes at present", "recreational_activity": "Takes part in moderate or vigorous leisure-time exercise",
           "heart_failure": "History of heart failure", "coronary_disease": "History of coronary heart disease", "heart_attack": "History of myocardial infarction",
           "stroke": "History of stroke", "sodium_intake": "Sodium intake from a 24-hour dietary recall (mg)", "potassium_intake": "Potassium intake from a 24-hour dietary recall (mg)",
           "systolic_bp": "Average measured systolic blood pressure (mmHg)", "diastolic_bp": "Average measured diastolic blood pressure (mmHg)",
           "told_high_bp": "Previously diagnosed with hypertension by a physician", "bp_medication": "Currently using antihypertensive drugs"}
_IST = {"age": "Age in years", "sex_male": "Sex: male", "delay_hours": "Hours from symptom onset to study entry (1-48)", "systolic_bp": "Systolic blood pressure at study entry (mmHg)",
        "drowsy": "Reduced alertness (drowsy) at study entry, compared with fully alert", "unconscious": "Unresponsive (unconscious) at study entry, compared with fully alert",
        "symptoms_on_waking": "Symptoms first noticed on waking up", "atrial_fibrillation": "Atrial fibrillation present", "ct_before_randomisation": "Brain CT performed before study entry",
        "infarct_visible_on_ct": "Ischaemic lesion seen on brain CT", "heparin_within_24h": "Received heparin in the 24 hours before study entry",
        "aspirin_within_3_days": "Took aspirin in the 3 days before study entry", "deficit_face": "Facial weakness", "deficit_arm_hand": "Weakness of the arm or hand",
        "deficit_leg_foot": "Weakness of the leg or foot", "dysphasia": "Language disturbance (dysphasia)", "hemianopia": "Visual field loss (hemianopia)",
        "visuospatial_disorder": "Visuospatial impairment", "brainstem_cerebellar_signs": "Signs of brainstem or cerebellar involvement", "other_deficit": "Any other neurological deficit",
        "subtype_tacs": "Clinical syndrome: total anterior circulation infarct", "subtype_pacs": "Clinical syndrome: partial anterior circulation infarct",
        "subtype_pocs": "Clinical syndrome: posterior circulation infarct", "subtype_lacs": "Clinical syndrome: lacunar infarct"}
PARAPHRASE = {
    "brfss_diabetes": {"HighBP": "Has been diagnosed with high blood pressure by a physician", "HighChol": "Has been diagnosed with raised blood cholesterol by a physician",
                       "CholCheck": "Blood cholesterol tested within the last five years", "BMI": "Body mass index (kg/m2)", "Smoker": "Lifetime consumption of at least 100 cigarettes",
                       "Stroke": "History of physician-diagnosed stroke", "HeartDiseaseorAttack": "History of coronary heart disease or heart attack",
                       "PhysActivity": "Any leisure-time physical activity in the last month", "Fruits": "Eats fruit at least once a day", "Veggies": "Eats vegetables at least once a day",
                       "HvyAlcoholConsump": "Heavy alcohol use (over 14 drinks a week in men or over 7 in women)", "AnyHealthcare": "Has some form of health insurance",
                       "NoDocbcCost": "Skipped a needed doctor visit in the last year because of cost", "GenHlth": "Self-assessed overall health, 1 (excellent) to 5 (poor)",
                       "MentHlth": "Number of days with poor mental health in the last 30 days", "PhysHlth": "Number of days with poor physical health in the last 30 days",
                       "DiffWalk": "Major difficulty walking or climbing stairs", "sex_male": "Sex: male",
                       "Age": "Age group (13 ordered 5-year categories from 18-24 to 80 or older)", "Education": "Highest education (6 ordered categories from none to college degree)",
                       "Income": "Household income (8 ordered categories, lowest to highest)"},
    "ist_death_14d": _IST, "ist_death_6mo": _IST, "nhanes_ckd": _NHANES, "nhanes_hypertension": _NHANES, "nhanes_diabetes_2011_14": _NHANES,
    "readmission_30d": {"age": "Age in years (centre of a 10-year age band)", "sex_male": "Sex: male", "days_in_hospital": "Length of hospital stay (days)",
                        "lab_tests": "Count of laboratory tests during the admission", "procedures": "Count of non-laboratory procedures during the admission",
                        "medications": "Count of different drugs given during the admission", "outpatient_visits_prior_year": "Number of outpatient visits in the previous 12 months",
                        "emergency_visits_prior_year": "Number of emergency department visits in the previous 12 months",
                        "inpatient_stays_prior_year": "Number of hospital admissions in the previous 12 months", "diagnoses_entered": "Count of diagnoses recorded for the admission",
                        "hba1c_above_7": "HbA1c tested and greater than 7%", "hba1c_above_8": "HbA1c tested and greater than 8%", "insulin_steady": "Insulin given at an unchanged dose",
                        "insulin_increased": "Insulin dose raised during the admission", "insulin_decreased": "Insulin dose lowered during the admission",
                        "medication_changed": "Change in glucose-lowering therapy during the admission", "diabetes_medication": "Any glucose-lowering drug prescribed",
                        "admission_emergency": "Admission type: emergency", "admission_urgent": "Admission type: urgent", "admission_elective": "Admission type: elective",
                        "admitted_via_emergency_room": "Admission source: emergency department", "admitted_via_referral": "Admission source: physician or clinic referral",
                        "discharged_home": "Discharged home", "discharged_home_health": "Discharged home with home health care",
                        "discharged_to_facility": "Discharged to another hospital, a nursing facility or rehabilitation"},
    "support2_hospital_death": {"age": "Age in years", "sex_male": "Sex: male", "num_comorbidities": "Count of coexisting chronic conditions",
                                "coma_score": "Coma scale, 0 (alert) to 100 (deepest coma)", "mean_bp": "Mean arterial pressure (mmHg)", "wbc": "Leukocyte count (10^3 per microlitre)",
                                "heart_rate": "Pulse rate (beats per minute)", "resp_rate": "Breathing rate (breaths per minute)", "temperature": "Body temperature (degrees C)",
                                "pafi": "Ratio of arterial oxygen tension to inspired oxygen fraction (PaO2/FiO2)", "albumin": "Serum albumin (g/dL)",
                                "bilirubin": "Serum total bilirubin (mg/dL)", "creatinine": "Serum creatinine (mg/dL)", "sodium": "Serum sodium (mEq/L)", "ph": "Arterial pH",
                                "glucose": "Blood glucose (mg/dL)", "bun": "Blood urea nitrogen (mg/dL)", "urine_output": "24-hour urine volume (mL)",
                                "dx_resp_failure_multiorgan_sepsis": "Main disease group: respiratory failure or multiple organ failure with sepsis (versus other groups)",
                                "dx_heart_failure": "Main disease group: heart failure (versus other groups)", "dx_copd": "Main disease group: COPD (versus other groups)",
                                "dx_cirrhosis": "Main disease group: liver cirrhosis (versus other groups)", "dx_colon_cancer": "Main disease group: colorectal cancer (versus other groups)",
                                "dx_coma": "Main disease group: coma (versus other groups)", "dx_lung_cancer": "Main disease group: lung cancer (versus other groups)",
                                "dx_multiorgan_failure_malignancy": "Main disease group: multiple organ failure with cancer (versus other groups)"},
    "gusto_death_30d": {"age": "Age in years", "sex_male": "Sex: male", "killip_ii": "Killip class II, compared with class I", "killip_iii": "Killip class III, compared with class I",
                        "killip_iv": "Killip class IV (cardiogenic shock), compared with class I", "heart_rate": "Pulse rate (beats per minute)", "systolic_bp": "Systolic blood pressure (mmHg)",
                        "st_elevation_leads": "Count of ECG leads showing ST elevation", "mi_anterior": "Anterior infarct, compared with inferior",
                        "mi_other_location": "Infarct in another location, compared with inferior", "diabetes": "Diabetes mellitus",
                        "chest_pain_relief_over_1h": "Chest pain persisting beyond 1 hour", "height": "Body height (cm)", "weight": "Body weight (kg)",
                        "previous_mi": "Prior myocardial infarction", "smoker_current": "Smokes at present (compared with never smoked)", "smoker_former": "Ex-smoker (compared with never smoked)"},
    "physionet2012_death": {"age": "Age in years", "sex_male": "Sex: male", "height": "Body height (cm)", "weight": "Body weight on admission (kg)",
                            "icu_coronary_care": "Unit type: coronary care (versus medical ICU)", "icu_cardiac_surgery": "Unit type: cardiac surgical recovery (versus medical ICU)",
                            "icu_surgical": "Unit type: surgical ICU (versus medical ICU)", "albumin": "48-hour median serum albumin (g/dL)",
                            "alkaline_phosphatase": "48-hour median alkaline phosphatase (IU/L)", "alt": "48-hour median ALT (IU/L)", "ast": "48-hour median AST (IU/L)",
                            "bilirubin": "48-hour median total bilirubin (mg/dL)", "bun": "48-hour median urea nitrogen (mg/dL)", "cholesterol": "48-hour median serum cholesterol (mg/dL)",
                            "creatinine": "48-hour median serum creatinine (mg/dL)", "gcs_lowest": "Worst Glasgow Coma Scale score (3-15)", "glucose": "48-hour median serum glucose (mg/dL)",
                            "bicarbonate": "48-hour median serum bicarbonate (mmol/L)", "hematocrit": "48-hour median haematocrit (%)", "heart_rate": "48-hour median pulse rate (beats per minute)",
                            "potassium": "48-hour median serum potassium (mEq/L)", "lactate": "48-hour median blood lactate (mmol/L)", "magnesium": "48-hour median serum magnesium (mmol/L)",
                            "mean_arterial_pressure": "48-hour median invasively measured mean arterial pressure (mmHg)", "mechanical_ventilation": "Received mechanical ventilation",
                            "sodium": "48-hour median serum sodium (mEq/L)", "paco2": "48-hour median arterial PCO2 (mmHg)", "pao2": "48-hour median arterial PO2 (mmHg)",
                            "arterial_ph": "48-hour median arterial pH", "platelets": "48-hour median platelet count (per nanolitre)",
                            "respiratory_rate": "48-hour median breathing rate (breaths per minute)", "systolic_bp_invasive": "48-hour median invasively measured systolic pressure (mmHg)",
                            "systolic_bp_noninvasive": "48-hour median cuff-measured systolic pressure (mmHg)", "temperature": "48-hour median body temperature (degrees C)",
                            "troponin_i": "48-hour median troponin I (microgram/L)", "troponin_t": "48-hour median troponin T (microgram/L)",
                            "urine_output_48h": "Total urine volume over the first 48 hours (mL)", "wbc": "48-hour median leukocyte count (per nanolitre)",
                            "fio2": "48-hour median inspired oxygen fraction", "sao2": "48-hour median arterial oxygen saturation (%)",
                            "diastolic_bp_invasive": "48-hour median invasively measured diastolic pressure (mmHg)"},
}


def data_dir(ds):
    return RESULTS / ("18_public_datasets" if ds in DEV else "26_confirmation_datasets") / ds


def variables_for(ds: str, source: str) -> tuple[dict, pd.DataFrame]:
    """Population/outcome text and the variable table (real names, or neutral identifiers for L3, with column 'real')."""
    spec = json.loads((data_dir(ds) / "spec.json").read_text(encoding="utf-8"))
    spec["outcome"] = OUTCOME_FIX.get(ds, spec["outcome"])
    spec["population"] = POPULATION_MINIMAL[ds] if source == "L3_blinded" else POPULATION_FIX.get(ds, spec["population"])
    d = pd.read_csv(data_dir(ds) / "dictionary.csv")
    d["type"] = np.where(d["type"] == "binary", "binary (yes = 1)", "continuous or ordinal (per +1 SD)")
    d["domain"], d["real"] = ds, d["variable"]
    if source == "L3_blinded":
        missing = set(d.variable) - set(PARAPHRASE[ds])
        if missing:
            raise ValueError(f"{ds}: no paraphrase for {sorted(missing)}")
        rng = np.random.default_rng(SEED + 31500 + ALL.index(ds))
        ids = [f"v{k + 1:02d}" for k in rng.permutation(len(d))]
        d["label"] = d["variable"].map(PARAPHRASE[ds])
        d["variable"] = ids
    return spec, d


def build_prompts(ds: str, source: str, spec: dict, variables: pd.DataFrame, n: int) -> list[dict]:
    outcome = f"Outcome: {spec['outcome']}. All odds ratios refer to the odds of this outcome."
    scale = ADJUSTED_SCALE if source == "L2_adjusted" else m14.SCALE
    prompts = []
    for i in range(n):
        rng = np.random.default_rng(SEED + 31000 + 100 * ALL.index(ds) + i)
        order = rng.permutation(len(variables))
        lines = [f"- {variables.variable.iloc[j]} | {variables.label.iloc[j]} | {variables.type.iloc[j]}" for j in order]
        task = m14.TASKS[(i // len(FRAMES)) % len(m14.TASKS)].replace("an echogenic plaque", "the outcome").replace("echogenic plaque (GSM >= 75)", "the outcome").replace("for echogenic plaque", "for the outcome")
        text = "\n\n".join([FRAMES[i % len(FRAMES)].format(p=spec["population"]), outcome, task, scale, "Variables (name | description | type):\n" + "\n".join(lines), m14.FORMAT])
        prompts.append({"prompt_id": i, "source": source, "system": SYSTEM_GENERIC, "text": text})
    return prompts


class OpenRouter:
    """OpenAI-compatible client for OpenRouter with the model pinned to one provider (no fallback). Same request as the Groq client of script 14:
    temperature, max_tokens, seed, JSON mode, and low reasoning effort for gpt-oss."""

    def __init__(self, log):
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise SystemExit("Set the environment variable OPENROUTER_API_KEY (read -s OPENROUTER_API_KEY; export OPENROUTER_API_KEY). Do not paste the key into chat or files.")
        self.session, self.log = requests.Session(), log
        self.session.headers.update({"Authorization": f"Bearer {key}"})

    def list_models(self) -> list[str]:
        """Models whose pinned provider is currently listed by OpenRouter."""
        ok = []
        for model, (slug, _) in PROVIDER_PIN.items():
            r = self.session.get(f"{OPENROUTER_BASE}/models/{model}/endpoints", timeout=60)
            if r.status_code == 200:
                tags = {e.get("tag", "").split("/")[0] for e in r.json()["data"]["endpoints"]}
                if slug in tags:
                    ok.append(model)
                else:
                    self.log.warning("%s: pinned provider %s not listed by OpenRouter (listed: %s)", model, slug, sorted(tags))
        return ok

    def chat(self, model: str, system: str, user: str, json_mode: bool, seed: int) -> tuple[str | None, dict]:
        slug, name = PROVIDER_PIN[model]
        body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "temperature": m14.TEMPERATURE,
                "max_tokens": m14.MAX_OUTPUT_TOKENS, "seed": seed, "usage": {"include": True},
                "provider": {"order": [slug], "allow_fallbacks": False, "require_parameters": True}}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if model.startswith("openai/gpt-oss"):
            body["reasoning"] = {"effort": "low"}   # = reasoning_effort "low" in script 14
        elif model.startswith("qwen/"):
            body["reasoning"] = {"enabled": False}  # Amendment 3: on Groq Qwen answered without hidden reasoning; Alibaba thinks by default (~20k tokens)
        for attempt in range(m14.MAX_RETRIES):
            try:
                r = self.session.post(f"{OPENROUTER_BASE}/chat/completions", json=body, timeout=300)
            except requests.RequestException as e:
                self.log.warning("network error from %s (%s); retrying", model, type(e).__name__)
                time.sleep(15 * (attempt + 1))
                continue
            message = r.text[:300]
            if r.status_code == 200:
                data = r.json()
                if not data.get("choices") or data["choices"][0].get("error"):
                    self.log.warning("empty or failed completion from %s: %s", model, message)
                    time.sleep(10 * (attempt + 1))
                    continue
                choice = data["choices"][0]
                usage = dict(data.get("usage", {}))
                usage.update({"finish_reason": choice.get("finish_reason"), "backend": "openrouter", "provider": data.get("provider")})
                reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                if model.startswith("qwen/") and reasoning > REASONING_WARN:
                    self.log.warning("%s used %d reasoning tokens although reasoning is disabled", model, reasoning)
                if data.get("provider") != name:
                    self.log.warning("%s answered by %s, expected %s", model, data.get("provider"), name)
                return choice["message"].get("content"), usage
            if r.status_code == 402 or (r.status_code == 403 and re.search(r"budget|limit|credit", message, re.I)):
                raise m14.DailyLimit("OpenRouter credits or key budget exhausted: " + message)
            if r.status_code == 404 and re.search(r"no endpoints", message, re.I):
                raise SystemExit(f"OpenRouter has no endpoint for {model} on {slug} with these parameters or your privacy settings ({message}). "
                                 "Check openrouter.ai/settings/privacy; do not switch provider without a plan amendment.")
            if r.status_code in (429, 502, 503):
                wait = float(r.headers.get("retry-after", 20 * (attempt + 1)))
                self.log.info("HTTP %s from %s; waiting %.0f s", r.status_code, model, wait)
                time.sleep(wait + 1)
                continue
            self.log.warning("HTTP %s from %s: %s", r.status_code, model, message)
            time.sleep(5 * (attempt + 1))
        return None, {}


def make_client(backend: str, log):
    return OpenRouter(log) if backend == "openrouter" else m14.Groq(log)


def smoke(client, models, log):
    """One real call per model on the first L1 prompt; prints what came back and writes no answers."""
    ds, source = ALL[0], SOURCES[0]
    spec, variables = variables_for(ds, source)
    p = build_prompts(ds, source, spec, variables, 1)[0]
    for model in models:
        t0 = time.time()
        content, usage = client.chat(model, SYSTEM_GENERIC, p["text"], True, SEED + 39000)
        ok = content is not None and m14.parse_answer(content, set(variables.variable)) is not None
        log.info("smoke %s: provider %s, finish %s, tokens in/out %s/%s (reasoning %s), cost %s USD, parsed %s, %.0f s", model, usage.get("provider"),
                 usage.get("finish_reason"), usage.get("prompt_tokens"), usage.get("completion_tokens"),
                 (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"), usage.get("cost"), ok, time.time() - t0)


def run_one(ds, source, model, n, client, log, root, tpm=m14.TPM_BUDGET) -> bool:
    spec, variables = variables_for(ds, source)
    prompts = build_prompts(ds, source, spec, variables, n)
    folder = root / source / ds
    (folder / "raw_answers").mkdir(parents=True, exist_ok=True)
    (folder / "prompts.jsonl").write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in prompts) + "\n", encoding="utf-8")
    expected = set(variables.variable)
    path = folder / "raw_answers" / (model.replace("/", "__") + ".jsonl")
    done = {r["prompt_id"] for r in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()) if r.get("parsed_ok")} if path.exists() else set()
    window = m14.TokenWindow(tpm)
    log.info("%s / %s / %s: %d of %d answered", source, ds, model, len(done), len(prompts))
    for p in prompts:
        if p["prompt_id"] in done:
            continue
        for attempt in range(2):
            window.wait(4500)
            try:
                content, usage = client.chat(model, SYSTEM_GENERIC, p["text"], True, SEED + 31000 + 100 * attempt + p["prompt_id"])
            except m14.DailyLimit as e:
                log.warning("limit reached for %s (%s); rerun later to resume", model, str(e)[:160])
                return True
            if content is None:
                break
            window.add(int(usage.get("total_tokens", 4500)))
            ok = m14.parse_answer(content, expected) is not None
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"prompt_id": p["prompt_id"], "model": model, "attempt": attempt, "content": content, "usage": usage, "parsed_ok": ok,
                                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")
            log.info("%s / %s / %s prompt %d attempt %d: %s (out %s, reasoning %s, %s)", source, ds, model, p["prompt_id"], attempt, "ok" if ok else "PARSE FAILED",
                     usage.get("completion_tokens"), (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"), usage.get("provider", "groq-direct"))
            if ok:
                break
    return False


def aggregate(ds, source, root, log):
    spec, variables = variables_for(ds, source)
    folder = root / source / ds
    m14.aggregate(folder / "raw_answers", variables, folder, log)
    if source == "L3_blinded":   # map neutral identifiers back to the dataset's variable names
        back = dict(zip(variables.variable, variables.real))
        for name in ("prior_table_pooled.csv", "prior_table_by_model.csv"):
            t = pd.read_csv(folder / name)
            t.insert(0, "variable_neutral", t["variable"])
            t["variable"] = t["variable"].map(back)
            t.to_csv(folder / name, index=False)


def mock(root, log):
    rng = np.random.default_rng(7)
    for source in SOURCES:
        for ds in ALL:
            spec, variables = variables_for(ds, source)
            folder = root / source / ds
            (folder / "raw_answers").mkdir(parents=True, exist_ok=True)
            build_prompts(ds, source, spec, variables, 3)
            for model in ("mock_a", "mock_b"):
                with (folder / "raw_answers" / f"{model}.jsonl").open("w", encoding="utf-8") as f:
                    for i in range(3):
                        items = []
                        for v in variables.variable:
                            med = float(np.exp(rng.normal(0, 0.3)))
                            items.append({"name": v, "direction": "higher" if med > 1 else "lower", "or_low": med * 0.7, "or_median": med, "or_high": med * 1.4,
                                          "p_nonnull": 0.5, "confidence": "low", "reason": "mock"})
                        f.write(json.dumps({"prompt_id": i, "content": json.dumps({"variables": items}), "parsed_ok": True}) + "\n")
            aggregate(ds, source, root, log)
            t = pd.read_csv(folder / "prior_table_pooled.csv")
            real = list(pd.read_csv(data_dir(ds) / "dictionary.csv").variable)
            assert sorted(t.variable) == sorted(real), (source, ds)
    log.info("mock: all %d source x dataset prior tables built with the dataset's variable names", len(SOURCES) * len(ALL))


def main():
    ap = argparse.ArgumentParser()
    for flag in ("dry-run", "smoke", "run", "aggregate", "freeze", "mock"):
        ap.add_argument(f"--{flag}", action="store_true")
    ap.add_argument("--sources", nargs="+", default=SOURCES)
    ap.add_argument("--datasets", nargs="+", default=ALL)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--n-prompts", type=int, default=N_PROMPTS)
    ap.add_argument("--backend", choices=["openrouter", "groq"], default="openrouter")
    ap.add_argument("--tpm", type=int, default=None, help="tokens per minute per model (default 60000 on OpenRouter, the script-14 budget on Groq); pacing only")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = configure_logging(OUT, "run")
    if a.dry_run:
        for source in a.sources:
            for ds in a.datasets:
                spec, variables = variables_for(ds, source)
                folder = OUT / source / ds
                folder.mkdir(parents=True, exist_ok=True)
                prompts = build_prompts(ds, source, spec, variables, a.n_prompts)
                (folder / "prompts.jsonl").write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in prompts) + "\n", encoding="utf-8")
                variables[["variable", "real", "label", "type"]].to_csv(folder / "prompt_variables.csv", index=False)
        log.info("dry run: prompts written for %d sources x %d datasets", len(a.sources), len(a.datasets))
    if a.mock:
        mock(OUT / "_mock_test", log)
    if a.smoke:
        smoke(make_client(a.backend, log), a.models, log)
    if a.run:
        tag = "_".join(m.split("/")[-1] for m in a.models)
        acquire_lock(OUT / f"run_{tag}.lock")   # one process per model may run in parallel
        client = make_client(a.backend, log)
        tpm = a.tpm or (60000 if a.backend == "openrouter" else m14.TPM_BUDGET)
        available = set(client.list_models())
        config = {"models": a.models, "available": sorted(m for m in a.models if m in available), "n_prompts": a.n_prompts, "temperature": m14.TEMPERATURE,
                  "max_tokens": m14.MAX_OUTPUT_TOKENS, "system": SYSTEM_GENERIC, "sources": a.sources, "seed": SEED, "backend": a.backend, "tpm": tpm,
                  "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        if a.backend == "openrouter":
            config["provider_pin"] = {m: PROVIDER_PIN[m][0] for m in a.models}
        (OUT / f"elicitation_config_{tag}_{a.backend}.json").write_text(json.dumps(config, indent=2))
        missing = [m for m in a.models if m not in available]
        if missing:
            raise SystemExit(f"Models not available on {a.backend} (pinned provider): {missing}. Stop; substitution needs a plan amendment.")
        for model in a.models:
            stop = False
            for source in a.sources:
                for ds in a.datasets:
                    if run_one(ds, source, model, a.n_prompts, client, log, OUT, tpm):
                        stop = True
                        break
                if stop:
                    break
    if a.aggregate:
        for source in a.sources:
            for ds in a.datasets:
                if (OUT / source / ds / "raw_answers").exists():
                    aggregate(ds, source, OUT, log)
    if a.freeze:
        lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT)}" for p in sorted(OUT.glob("L*/*/prior_table_*.csv"))]
        (OUT / "prior_tables_FROZEN_checksums.txt").write_text("\n".join(lines) + f"\nFrozen {time.strftime('%Y-%m-%d %H:%M')} before any modelling run uses these priors.\n")
        log.info("froze %d tables", len(lines))


if __name__ == "__main__":
    main()
