"""Shared definitions for the Article 3 pilot: paths, feature arms, model factory, and the repeated nested cross-validation runner.

Design rules (see ../Applied_Sciences_ML_study_concept.md):
- every preprocessing, screening, tuning, and stacking step is fitted inside the training part of each outer split;
- outer partitions depend only on the repeat index, so they are identical for every model and feature arm;
- all randomness is seeded.
"""

from __future__ import annotations

import json
import logging
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DATASET = RESULTS / "01_analysis_dataset" / "analysis_dataset.csv"
SEED = 20261018
N_OUTER = 5
N_INNER = 4

# ---------------------------------------------------------------- domains and feature arms
DOMAINS: dict[str, list[str]] = {
    "MMP/TIMP": ["serum_mmp9", "serum_mmp2", "serum_timp1", "serum_timp2", "serum_ratio_mmp9_timp1", "serum_ratio_mmp2_timp2"],
    "Inflammation": ["serum_il6", "serum_tnf", "wbc"],
    "Smoking": ["current_smoker", "former_smoker_only", "pack_years", "smoking_years"],
    "Demographics": ["age", "sex_male", "bmi"],
    "Cardiovascular history": ["hypertension", "coronary_disease", "diabetes", "tia", "stroke", "previous_cerebrovascular_event", "symptomatic"],
    "Medication": ["statin", "antiplatelet_therapy", "anticoagulant_therapy", "raas_blocker"],
    "Renal": ["egfr"],
    "Metals": ["cadmium_blood", "cadmium_urine", "calcium_serum", "calcium_urine"],
    "Diet and lifestyle": [
        "diet_meat", "diet_fish", "diet_dairy", "diet_fruit", "diet_vegetables", "diet_bread_cereal", "diet_sweets",
        "alcohol_any", "alcohol_per_month", "coffee_any", "coffee_cups_per_day",
    ],
}
DERIVED = {"serum_ratio_mmp9_timp1", "serum_ratio_mmp2_timp2", "former_smoker_only", "previous_cerebrovascular_event"}
DIET = DOMAINS["Diet and lifestyle"]
SET_A = ["serum_timp2", "wbc", "sex_male"]
SET_B = [
    "age", "sex_male", "bmi", "symptomatic", "pack_years", "hypertension", "diabetes", "coronary_disease", "previous_cerebrovascular_event",
    "statin", "antiplatelet_therapy", "anticoagulant_therapy", "raas_blocker", "wbc", "egfr", "serum_mmp9", "serum_mmp2", "serum_timp1", "serum_timp2",
]
SET_C = [v for domain, cols in DOMAINS.items() if domain != "Diet and lifestyle" for v in cols if v not in DERIVED]
ARMS: dict[str, list[str]] = {"A": SET_A, "B": SET_B, "C": SET_C, "D": DIET, "CD": SET_C + DIET, "S": SET_C}
SCREEN_K = {"S": 5}  # arm S: univariable screening of Set C inside every training fold, k = 5
assert len(SET_A) == 3 and len(SET_B) == 19 and len(SET_C) == 28 and len(DIET) == 11


def configure_logging(out: Path, name: str) -> logging.Logger:
    out.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.FileHandler(out / f"{name}.log", encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def environment_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    from importlib import metadata

    for module, distribution in (("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"), ("sklearn", "scikit-learn"), ("matplotlib", "matplotlib"), ("torch", "torch"), ("catboost", "catboost"), ("tabpfn", "tabpfn"), ("pytabkit", "pytabkit"), ("shap", "shap")):
        try:
            info[module] = metadata.version(distribution)
        except Exception:  # noqa: BLE001
            info[module] = "not installed"
    return info


def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATASET)


def auc(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score))


# ---------------------------------------------------------------- model components
class UnivariableScreen(BaseEstimator, TransformerMixin):
    """Keep the k variables with the largest univariable F statistic (fitted on training data only)."""

    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, X, y):
        scores, _ = f_classif(X, y)
        self.idx_ = np.argsort(-np.nan_to_num(scores))[: self.k]
        return self

    def transform(self, X):
        return X[:, self.idx_]


def _pre(scale: bool, screen_k: int | None) -> list:
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    if screen_k:
        steps.append(("screen", UnivariableScreen(screen_k)))
    return steps


def _tuned(steps: list, estimator, grid: dict, seed: int) -> GridSearchCV:
    pipe = Pipeline(steps + [("clf", estimator)])
    cv = StratifiedKFold(N_INNER, shuffle=True, random_state=seed)
    return GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=1, refit=True, error_score=0.5)


def _tabpfn(seed: int, version: str = "V2"):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    return TabPFNClassifier.create_default_for_version(getattr(ModelVersion, version), random_state=seed)


def _realmlp(seed: int):
    from pytabkit import RealMLP_TD_S_Classifier

    return RealMLP_TD_S_Classifier(device="cpu", random_state=seed, verbosity=0)


def _catboost(seed: int, **kwargs):
    from catboost import CatBoostClassifier

    return CatBoostClassifier(iterations=150, learning_rate=0.05, verbose=0, thread_count=1, random_seed=seed, allow_writing_files=False, **kwargs)


def _lr(l1_ratio: float | None = None, C: float = 1.0):
    if l1_ratio is None:
        return LogisticRegression(C=C, solver="lbfgs", max_iter=5000)
    return LogisticRegression(C=C, solver="saga", l1_ratio=l1_ratio, max_iter=5000)


TABPFN_VERSIONS = {"tabpfn_v2": "V2", "tabpfn_v2_5": "V2_5", "tabpfn_v2_6": "V2_6", "tabpfn_v3": "V3", "tabpfn_v3_5": "V3_5"}
MODEL_NAMES = ["prevalence", "ridge", "elasticnet", "extratrees", "svm_rbf", "catboost", "realmlp", "tabpfn_v2", "stack"]


class CrossFittedStack:
    """Super-learner style stack. Weights (non-negative, sum to one) minimize log loss on inner-fold
    out-of-fold predictions of the base learners; base learners are then refitted on the whole training part."""

    def __init__(self, seed: int, screen_k: int | None = None):
        self.seed, self.screen_k = seed, screen_k

    def _bases(self):
        s = self.seed
        return {
            "ridge": Pipeline(_pre(True, self.screen_k) + [("clf", _lr(C=0.1))]),
            "extratrees": Pipeline(_pre(False, self.screen_k) + [("clf", ExtraTreesClassifier(n_estimators=200, min_samples_leaf=3, random_state=s, n_jobs=1))]),
            "catboost": Pipeline(_pre(False, self.screen_k) + [("clf", _catboost(s, depth=3))]),
            "tabpfn_v2": Pipeline(_pre(False, self.screen_k) + [("clf", _tabpfn(s))]),
        }

    def fit(self, X, y):
        names = list(self._bases())
        oof = np.zeros((len(y), len(names)))
        for tr, va in StratifiedKFold(N_INNER, shuffle=True, random_state=self.seed).split(X, y):
            for j, name in enumerate(names):
                model = self._bases()[name].fit(X[tr], y[tr])
                oof[va, j] = model.predict_proba(X[va])[:, 1]
        oof = np.clip(oof, 1e-4, 1 - 1e-4)

        def loss(w):
            p = np.clip(oof @ w, 1e-6, 1 - 1e-6)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

        k = len(names)
        result = minimize(loss, np.full(k, 1 / k), method="SLSQP", bounds=[(0, 1)] * k, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
        self.weights_ = dict(zip(names, np.round(result.x, 4)))
        self.models_ = {name: self._bases()[name].fit(X, y) for name in names}
        return self

    def predict_proba(self, X):
        p = sum(self.weights_[n] * self.models_[n].predict_proba(X)[:, 1] for n in self.models_)
        return np.column_stack([1 - p, p])


def make_model(name: str, seed: int, screen_k: int | None = None):
    if name == "prevalence":
        return Pipeline(_pre(False, None) + [("clf", DummyClassifier(strategy="prior"))])
    if name == "ridge":
        return _tuned(_pre(True, screen_k), _lr(), {"clf__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]}, seed)
    if name == "elasticnet":
        return _tuned(_pre(True, screen_k), _lr(0.5), {"clf__C": [0.03, 0.1, 0.3, 1.0], "clf__l1_ratio": [0.3, 0.7]}, seed)
    if name == "extratrees":
        return _tuned(_pre(False, screen_k), ExtraTreesClassifier(n_estimators=200, random_state=seed, n_jobs=1), {"clf__min_samples_leaf": [1, 3]}, seed)
    if name == "svm_rbf":
        return _tuned(_pre(True, screen_k), SVC(kernel="rbf", gamma="scale"), {"clf__C": [0.3, 1.0, 3.0]}, seed)
    if name == "catboost":
        return _tuned(_pre(False, screen_k), _catboost(seed), {"clf__depth": [2, 4], "clf__l2_leaf_reg": [3, 10]}, seed)
    if name == "realmlp":
        return Pipeline(_pre(False, screen_k) + [("clf", _realmlp(seed))])
    if name in TABPFN_VERSIONS:
        return Pipeline(_pre(False, screen_k) + [("clf", _tabpfn(seed, TABPFN_VERSIONS[name]))])
    if name == "stack":
        return CrossFittedStack(seed, screen_k)
    raise KeyError(name)


def predict_score(estimator, X) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X)[:, 1], dtype=float)
    return np.asarray(estimator.decision_function(X), dtype=float)


def outer_splits(y: np.ndarray, repeat: int):
    return list(StratifiedKFold(N_OUTER, shuffle=True, random_state=SEED + repeat).split(np.zeros(len(y)), y))


def run_repeated_cv(model_name: str, arm: str, df: pd.DataFrame, repeats: range, y_override: np.ndarray | None = None, seed_shift: int = 0) -> pd.DataFrame:
    """Out-of-fold scores for every patient, repeat, and outer fold (long format)."""
    columns = ARMS[arm]
    X = df[columns].to_numpy(dtype=float)
    y = df["gsm_high_75"].to_numpy(dtype=int) if y_override is None else y_override
    rows = []
    for repeat in repeats:
        for fold, (train, test) in enumerate(outer_splits(y, repeat), start=1):
            t0 = time.time()
            estimator = make_model(model_name, SEED + 1000 * repeat + fold + seed_shift, SCREEN_K.get(arm)).fit(X[train], y[train])
            score = predict_score(estimator, X[test])
            seconds = time.time() - t0
            for index, value in zip(test, score):
                rows.append((arm, model_name, repeat, fold, df["record_id"].iloc[index], int(y[index]), float(value), seconds))
    return pd.DataFrame(rows, columns=["arm", "model", "repeat", "fold", "record_id", "y", "score", "fit_seconds_for_fold"])


def repeat_level_auc(oof: pd.DataFrame) -> pd.DataFrame:
    """One AUC per repeat from the pooled out-of-fold scores (as in Article 2)."""
    rows = []
    for (arm, model, repeat), g in oof.groupby(["arm", "model", "repeat"]):
        rows.append({"arm": arm, "model": model, "repeat": repeat, "auc": auc(g["y"].to_numpy(), g["score"].to_numpy())})
    return pd.DataFrame(rows)


def write_manifest(out: Path, name: str, **extra) -> None:
    (out / f"{name}_manifest.json").write_text(json.dumps({"analysis_name": name, "seed": SEED, "environment": environment_info(), **extra}, indent=2, default=str), encoding="utf-8")


def acquire_lock(lock_path: Path) -> None:
    """Refuse to start if another live process holds the lock (guards against launching the same long job twice)."""
    import os

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.exists():
        try:
            pid = int(lock_path.read_text().strip())
            os.kill(pid, 0)
        except (ValueError, ProcessLookupError, PermissionError):
            pass
        else:
            raise SystemExit(f"Another run is already active (pid {pid}); not starting a second one.")
    lock_path.write_text(str(os.getpid()))
