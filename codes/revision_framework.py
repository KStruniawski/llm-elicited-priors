"""Unified modelling framework for the Article 3 major revision.

Implements Sections 1-3 of the frozen plan `revision/Revision_analysis_plan_2026-11-26.md`
(SHA-256 c2d87da7d6acad3222766598d13ce389fec32693f5efe85a270ae93c4f3bdcde):
- every penalized model shares one preprocessing pipeline, one optimizer, one alpha grid, the same inner folds and the
  pooled inner out-of-fold AUC criterion; ridge is the special case w = 0, gamma = delta = 0;
- preprocessing, predictor masks and the binary-predictor prior scaling are fitted on the fitting partition only;
- disjoint training draws and one fixed natural-prevalence test set per outcome.
The original analysis code (anchor_methods.py, scripts 21-29) is left unchanged.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from anchor_methods import _fit_anchor_general  # same L-BFGS-B / FISTA optimizer as the original anchored models

PLAN_SHA256 = "c2d87da7d6acad3222766598d13ce389fec32693f5efe85a270ae93c4f3bdcde"
MIN_OBSERVED = 10          # predictors with fewer observed values in the fitting partition are neutralized
REL_SD_FLOOR = 1e-8        # near-constant: SD <= 1e-8 * max(1, |mean|)
Z_CAP = 10.0               # winsorization of standardized values in validation and test transforms
ALPHAS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
WEIGHTS = (0.0, 0.5, 1.0, 2.0, 4.0)
GAMMAS = (0.0, 1.0, 2.0)
DELTAS = (0.0, 1.0)
RHOS = (0.5, 1.0)
N_INNER = 4
SD_FLOOR_ELICITED, SD_FLOOR_STD = 0.05, 0.02
CONF_CLIP, OMEGA_CLIP = (0.01, 1.0), (0.1, 10.0)
TEST_CAP, TEST_SHARE, MAX_DRAWS = 6000, 0.25, 30

FAMILIES = {  # Section 2, models 1-6 and 8
    "ridge": dict(weights=(0.0,), gammas=(0.0,), deltas=(0.0,), rhos=(0.0,)),
    "simple": dict(weights=WEIGHTS, gammas=(0.0,), deltas=(0.0,), rhos=(0.0,)),
    "proposed": dict(weights=WEIGHTS, gammas=GAMMAS, deltas=DELTAS, rhos=(0.0,)),
    "conf_only": dict(weights=WEIGHTS, gammas=GAMMAS, deltas=(0.0,), rhos=(0.0,)),
    "prec_only": dict(weights=WEIGHTS, gammas=(0.0,), deltas=DELTAS, rhos=(0.0,)),
    "prec_no_mean": dict(weights=(0.0,), gammas=(0.0,), deltas=DELTAS, rhos=(0.0,)),
    "enet": dict(weights=WEIGHTS, gammas=(0.0,), deltas=(0.0,), rhos=RHOS),
}


@dataclass(frozen=True)
class Config:
    w: float
    gamma: float
    delta: float
    rho: float
    alpha: float


def grid(family: str, alphas=ALPHAS) -> list[Config]:
    """Grid in a fixed order (w ascending first), so ties in inner AUC resolve to the smallest prior weight.
    With w = 0 the confidence exponent has no effect, so only gamma = 0 is kept."""
    f = FAMILIES[family]
    out = []
    for w, g, d, r, a in itertools.product(f["weights"], f["gammas"], f["deltas"], f["rhos"], alphas):
        if w == 0.0 and g != 0.0:
            continue
        out.append(Config(w, g, d, r, a))
    return out


class UnifiedPrep:
    """Median imputation, neutralization of sparse/near-constant predictors, standardization; fitted on one partition."""

    def fit(self, X: np.ndarray) -> "UnifiedPrep":
        X = np.asarray(X, float)
        observed = (~np.isnan(X)).sum(axis=0)
        with np.errstate(all="ignore"):
            med = np.nanmedian(np.where(np.isnan(X).all(axis=0), 0.0, X), axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        filled = np.where(np.isnan(X), med, X)
        mean, sd = filled.mean(axis=0), filled.std(axis=0)
        self.active_ = (observed >= MIN_OBSERVED) & (sd > REL_SD_FLOOR * np.maximum(1.0, np.abs(mean)))
        self.median_, self.mean_, self.raw_sd_ = med, mean, sd
        self.sd_ = np.where(self.active_, sd, 1.0)
        return self

    def transform(self, X: np.ndarray, cap: bool = True) -> np.ndarray:
        X = np.asarray(X, float)
        Z = (np.where(np.isnan(X), self.median_, X) - self.mean_) / self.sd_
        if cap:
            Z = np.clip(Z, -Z_CAP, Z_CAP)
        return Z[:, self.active_]


@dataclass
class Prior:
    """Per-predictor elicited quantities on the original prior scale (log-OR per SD for continuous, yes vs no for binary)."""
    log_or: np.ndarray
    log_or_sd: np.ndarray
    p_nonnull: np.ndarray
    per_sd: bool = False   # True when every log_or is already on the standardized scale (reference-informed prior)

    def permuted(self, perm: np.ndarray) -> "Prior":
        return Prior(self.log_or[perm], self.log_or_sd[perm], self.p_nonnull[perm], self.per_sd)


def prior_on_partition(prior: Prior, binary: np.ndarray, prep: UnifiedPrep):
    """Prior mean, SD and confidence for the active predictors, with binary predictors scaled by the fitting partition's SD."""
    scale = np.ones(len(binary)) if prior.per_sd else np.where(binary, prep.raw_sd_, 1.0)
    mu = prior.log_or * scale
    s = np.maximum(np.maximum(prior.log_or_sd, SD_FLOOR_ELICITED) * scale, SD_FLOOR_STD)
    conf = np.clip(prior.p_nonnull, *CONF_CLIP)
    a = prep.active_
    return mu[a], s[a], conf[a]


def _fit(Z, y, mu, s, conf, cfg: Config):
    if Z.shape[1] == 0:
        return np.zeros(0), float(logit(np.clip(y.mean(), 1e-6, 1 - 1e-6)))
    target = cfg.w * mu * conf ** cfg.gamma
    P = 1.0 / s**2
    pen_w = np.clip((P / P.mean()) ** cfg.delta, *OMEGA_CLIP)
    return _fit_anchor_general(Z, y, target, cfg.alpha, pen_w, cfg.rho)


def inner_folds(y: np.ndarray, seed: int):
    return list(StratifiedKFold(N_INNER, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def full_coef(prep: UnifiedPrep, beta: np.ndarray) -> np.ndarray:
    out = np.full(len(prep.active_), np.nan)
    out[prep.active_] = beta
    return out


def tune_and_fit(Xtr, ytr, Xte, prior: Prior, binary, family: str, folds, alphas=ALPHAS) -> dict:
    """Select the configuration on pooled inner out-of-fold AUC; refit on the whole training sample."""
    configs = grid(family, alphas)
    oof = {c: np.zeros(len(ytr)) for c in configs}
    for tr, va in folds:
        prep = UnifiedPrep().fit(Xtr[tr])
        Zr, Zv = prep.transform(Xtr[tr], cap=False), prep.transform(Xtr[va])
        mu, s, conf = prior_on_partition(prior, binary, prep)
        for c in configs:
            beta, b = _fit(Zr, ytr[tr], mu, s, conf, c)
            oof[c][va] = expit(b + Zv @ beta)
    best = max(configs, key=lambda c: roc_auc_score(ytr, oof[c]))  # first maximum in grid order
    prep = UnifiedPrep().fit(Xtr)
    mu, s, conf = prior_on_partition(prior, binary, prep)
    beta, b = _fit(prep.transform(Xtr, cap=False), ytr, mu, s, conf, best)
    Zte = prep.transform(Xte)
    return {"score": expit(b + Zte @ beta), "coef": full_coef(prep, beta), "config": best, "n_masked": int((~prep.active_).sum()),
            "max_abs_z_test": float(np.abs(prep.transform(Xte, cap=False)).max()) if Zte.size else 0.0}


def fixed_map(Xtr, ytr, Xte, prior: Prior, binary) -> dict:
    """Gaussian-prior MAP with the elicited means and SDs and no tuning (AutoElicit / Gouk-and-Gao style).
    Objective = mean log-loss + (1/2n) sum (beta_j - mu_j)^2 / s_j^2, i.e. the negative log posterior divided by n."""
    prep = UnifiedPrep().fit(Xtr)
    mu, s, _ = prior_on_partition(prior, binary, prep)
    Z = prep.transform(Xtr, cap=False)
    if Z.shape[1] == 0:
        beta, b = np.zeros(0), float(logit(ytr.mean()))
    else:
        beta, b = _fit_anchor_general(Z, ytr, mu, 1.0 / len(ytr), 1.0 / s**2, 0.0)
    return {"score": expit(b + prep.transform(Xte) @ beta), "coef": full_coef(prep, beta), "n_masked": int((~prep.active_).sum())}


def reference_beta(Xref, yref) -> np.ndarray:
    """Multivariable reference coefficients on the reference partition's standardized scale (masked predictors = 0)."""
    prep = UnifiedPrep().fit(Xref)
    coef = LogisticRegression(C=1.0, max_iter=5000).fit(prep.transform(Xref, cap=False), yref).coef_[0]
    out = np.zeros(len(prep.active_))
    out[prep.active_] = coef
    return out


def llm_lasso_type(Xtr, ytr, Xte, importance: np.ndarray, folds) -> np.ndarray:
    """The study's LLM-Lasso-type comparator (not the published method), with the unified preprocessing."""
    imp_all = np.clip(importance / np.nanmean(importance), 0.05, None)
    configs = [(g, c) for g in (0.0, 1.0, 2.0) for c in (0.03, 0.1, 0.3, 1.0)]

    def fit(Xa, ya, Xb, g, c):
        prep = UnifiedPrep().fit(Xa)
        scale = imp_all[prep.active_] ** g
        if scale.size == 0:
            return np.full(len(Xb), ya.mean())
        m = LogisticRegression(penalty="l1", solver="saga", C=c, max_iter=5000).fit(prep.transform(Xa, cap=False) * scale, ya)
        return m.predict_proba(prep.transform(Xb) * scale)[:, 1]

    oof = {k: np.zeros(len(ytr)) for k in configs}
    for tr, va in folds:
        for g, c in configs:
            oof[(g, c)][va] = fit(Xtr[tr], ytr[tr], Xtr[va], g, c)
    best = max(configs, key=lambda k: roc_auc_score(ytr, oof[k]))
    return fit(Xtr, ytr, Xte, *best)


# ---------------------------------------------------------------- sampling (Section 1)
def fixed_test_split(y: np.ndarray, seed: int):
    """One stratified natural-prevalence test set per outcome; returns (test_idx, train_pool_idx)."""
    rng = np.random.default_rng(seed)
    T = min(TEST_CAP, int(TEST_SHARE * len(y)))
    ev, ne = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    t_ev = int(round(T * len(ev) / len(y)))
    test = np.sort(np.concatenate([rng.choice(ev, t_ev, replace=False), rng.choice(ne, T - t_ev, replace=False)]))
    return test, np.setdiff1d(np.arange(len(y)), test)


def events_per_draw(n: int, prevalence: float, arm: str) -> int:
    p = float(np.clip(prevalence, 0.30, 0.60)) if arm == "enriched" else prevalence
    return int(round(n * p))


def disjoint_draws(y: np.ndarray, train_pool: np.ndarray, n: int, arm: str, seed: int, max_draws: int = MAX_DRAWS) -> list[np.ndarray]:
    """Up to 30 training samples that do not overlap each other (the pool already excludes the test set)."""
    rng = np.random.default_rng(seed)
    ev, ne = train_pool[y[train_pool] == 1], train_pool[y[train_pool] == 0]
    e = events_per_draw(n, float(y[train_pool].mean()), arm)
    R = min(max_draws, len(ev) // max(e, 1), len(ne) // max(n - e, 1))
    ev, ne = rng.permutation(ev), rng.permutation(ne)
    return [np.sort(np.concatenate([ev[r * e:(r + 1) * e], ne[r * (n - e):(r + 1) * (n - e)]])) for r in range(R)]


# ---------------------------------------------------------------- metrics (Section 3)
def prior_correction(p: np.ndarray, pi_pool: float, pi_train: float) -> np.ndarray:
    """Intercept correction for outcome-enriched training samples; pi_pool comes from the training pool, never the test set."""
    lp = logit(np.clip(p, 1e-12, 1 - 1e-12)) + logit(pi_pool) - logit(pi_train)
    return expit(lp)


def calibration(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Calibration intercept (calibration-in-the-large, slope fixed at 1) and slope, by logistic recalibration."""
    lp = np.clip(logit(np.clip(p, 1e-12, 1 - 1e-12)), -30, 30)

    def nll(theta, slope_free):
        a, b = (theta[0], theta[1]) if slope_free else (theta[0], 1.0)
        eta = a + b * lp
        return np.mean(np.logaddexp(0, eta) - y * eta)

    try:
        cil = minimize(nll, [0.0], args=(False,), method="BFGS").x[0]
        res = minimize(nll, [0.0, 1.0], args=(True,), method="BFGS")
        slope = res.x[1] if res.success or np.isfinite(res.fun) else np.nan
    except Exception:
        cil, slope = np.nan, np.nan
    return float(cil), float(slope)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    pc = np.clip(p, 1e-15, 1 - 1e-15)
    cil, slope = calibration(y, p)
    return {"auc": float(roc_auc_score(y, p)), "brier": float(np.mean((p - y) ** 2)),
            "logloss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))), "cal_intercept": cil, "cal_slope": slope,
            "frac_extreme": float(np.mean((p < 1e-6) | (p > 1 - 1e-6)))}
