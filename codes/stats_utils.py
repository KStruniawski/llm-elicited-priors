"""Small statistical helpers shared by the pilot-2 scripts."""

from __future__ import annotations

import numpy as np
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression

ROPE = 0.03
RHO = 0.2  # Nadeau-Bengio correlation 1/K for K = 5 outer folds


def bayesian_correlated_t(differences: np.ndarray, rope: float = ROPE, rho: float = RHO) -> dict:
    """Benavoli et al. (2017) correlated t-test on paired fold-level differences."""
    n = len(differences)
    mean, var = differences.mean(), differences.var(ddof=1)
    scale = np.sqrt((1 / n + rho / (1 - rho)) * var) if var > 0 else 1e-9
    dist = student_t(df=n - 1, loc=mean, scale=scale)
    return {
        "p_below_rope": float(dist.cdf(-rope)),
        "p_in_rope": float(dist.cdf(rope) - dist.cdf(-rope)),
        "p_above_rope": float(1 - dist.cdf(rope)),
        "bayes_interval_low": float(dist.ppf(0.025)),
        "bayes_interval_high": float(dist.ppf(0.975)),
    }


def boot_indices(y: np.ndarray, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Stratified patient-level bootstrap indices."""
    zero, one = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    return [np.concatenate([rng.choice(zero, len(zero)), rng.choice(one, len(one))]) for _ in range(n)]


def calibration_slope(y: np.ndarray, p: np.ndarray) -> float:
    """Slope of a logistic regression of the outcome on the logit of the predicted probability (1 = ideal)."""
    p = np.clip(p, 1e-4, 1 - 1e-4)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    return float(LogisticRegression(C=1e6, max_iter=1000).fit(z, y).coef_[0, 0])


def expected_auc(p_true: np.ndarray, score: np.ndarray) -> float:
    """AUC that a score achieves against outcomes with known probabilities p_true (no sampling noise; ties ignored)."""
    order = np.argsort(score, kind="mergesort")
    p, q = p_true[order], 1 - p_true[order]
    negatives_below = np.cumsum(q) - q
    numerator = float(np.sum(p * negatives_below))
    denominator = float(p.sum() * q.sum() - np.sum(p * q))
    return numerator / denominator
