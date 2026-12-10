"""Tests for 35_revision_analysis.py helpers. Run: ../.venv_ml/bin/python test_revision_analysis.py"""
import importlib
import numpy as np
from sklearn.metrics import roc_auc_score

a35 = importlib.import_module("35_revision_analysis")
rng = np.random.default_rng(0)
y = (rng.random(500) < 0.2).astype(int)
s = rng.standard_normal(500) + y
s[:50] = np.round(s[:50], 0)                       # ties
s[50:80] = 1.0                                     # saturated block
W = np.ones((1, 500))
assert np.isclose(a35.weighted_auc_matrix(s, y, W)[0], roc_auc_score(y, s))
w = rng.integers(0, 4, 500)
rep = np.repeat(np.arange(500), w)
assert np.isclose(a35.weighted_auc_matrix(s, y, w[None, :].astype(float))[0], roc_auc_score(y[rep], s[rep]))
print("PASS 1: weighted AUC equals scikit-learn with unit weights, frequency weights and ties")

R, T = 6, 400
yt = (rng.random(T) < 0.3).astype(int)
scores = np.stack([np.stack([rng.standard_normal(T) + 1.2 * yt, rng.standard_normal(T) + 0.8 * yt]) for _ in range(R)])
bd = a35.bootstrap_deltas(scores, ["m", "ridge"], yt, [("m", "ridge")], B=400, seed=1)[("m", "ridge")]
point = np.mean([roc_auc_score(yt, scores[r, 0]) - roc_auc_score(yt, scores[r, 1]) for r in range(R)])
assert abs(bd.mean() - point) < 0.01 and bd.std() > 0
print("PASS 2: two-level bootstrap is centred on the point estimate")

mu, lo, hi, tau2 = a35.hk_random_effects(np.array([0.01, 0.02, 0.03]), np.array([0.005, 0.005, 0.005]))
assert np.isclose(mu, 0.02) and lo < 0.02 < hi and tau2 > 0
mu2, lo2, hi2, t2 = a35.hk_random_effects(np.array([0.02, 0.02, 0.02]), np.array([0.005, 0.005, 0.005]))
assert t2 == 0 and np.isclose(mu2, 0.02)
print("PASS 3: random-effects pooling")
