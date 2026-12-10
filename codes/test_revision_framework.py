"""Unit tests for revision_framework.py (frozen plan, Section 9 step 2). Run: ../.venv_ml/bin/python test_revision_framework.py"""
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

import revision_framework as rf

rng = np.random.default_rng(1)
n, p = 120, 6
X = rng.standard_normal((n, p))
X[:, 5] = (rng.random(n) < 0.3).astype(float)                      # binary predictor
y = (rng.random(n) < expit(X[:, 0] - 0.7 * X[:, 1] + 0.5 * X[:, 5])).astype(int)
binary = np.array([False] * 5 + [True])
prior = rf.Prior(np.array([0.8, -0.5, 0.0, 0.1, 0.0, 0.6]), np.full(p, 0.3), np.array([0.9, 0.8, 0.3, 0.4, 0.2, 0.7]))

# 1. Ridge = the w = 0, gamma = delta = 0 special case, and equals scikit-learn ridge with C = 1/(n * alpha).
prep = rf.UnifiedPrep().fit(X)
Z = prep.transform(X, cap=False)
mu, s, conf = rf.prior_on_partition(prior, binary, prep)
for a in (0.03, 1.0):
    b1, i1 = rf._fit(Z, y, mu, s, conf, rf.Config(0.0, 0.0, 0.0, 0.0, a))
    b2, i2 = rf._fit(Z, y, mu * 5, s * 2, conf * 0.1, rf.Config(0.0, 0.0, 0.0, 0.0, a))
    assert np.allclose(b1, b2) and np.isclose(i1, i2), "w = 0 must not depend on the prior"
    sk = LogisticRegression(C=1 / (n * a), max_iter=10000, tol=1e-10).fit(Z, y)
    assert np.allclose(b1, sk.coef_[0], atol=2e-4) and np.isclose(i1, sk.intercept_[0], atol=2e-4), "ridge must match scikit-learn"
assert len(rf.grid("ridge")) == 7 and len(rf.grid("proposed")) == 14 + 168 and rf.grid("simple")[0].w == 0.0
print("PASS 1: ridge is the w = 0 special case and matches scikit-learn ridge; grids as specified")

# 2. Preprocessing, masks and binary prior scaling depend only on the fitting partition.
tr, va = np.arange(0, 90), np.arange(90, n)
pa = rf.UnifiedPrep().fit(X[tr])
X2 = X.copy(); X2[va] = X2[va] * 100 + 50
pb = rf.UnifiedPrep().fit(X2[tr])
assert all(np.array_equal(getattr(pa, k), getattr(pb, k)) for k in ("median_", "mean_", "raw_sd_", "active_"))
mu_a = rf.prior_on_partition(prior, binary, pa)[0]
assert np.isclose(mu_a[-1], prior.log_or[-1] * X[tr, 5].std()), "binary prior must be scaled by the fitting partition SD"
print("PASS 2: preprocessing and prior scaling use the fitting partition only")

# 3. Masks: fewer than 10 observed values, near-constant and all-missing columns are neutralized, without warnings.
M = rng.standard_normal((50, 4))
M[9:, 0] = np.nan          # 9 observed  -> inactive
M[10:, 1] = np.nan         # 10 observed -> active
M[:, 2] = 3.0              # constant    -> inactive
M[:, 3] = np.nan           # all missing -> inactive
with warnings.catch_warnings():
    warnings.simplefilter("error")
    pm = rf.UnifiedPrep().fit(M)
assert pm.active_.tolist() == [False, True, False, False] and pm.transform(M).shape == (50, 1)
print("PASS 3: sparse, constant and all-missing predictors are neutralized")

# 4. Test transforms are capped at +/-10; the fitting transform is not.
far = np.zeros((1, p)); far[0, 0] = 1e6
assert pa.transform(far)[0, 0] == rf.Z_CAP and pa.transform(far, cap=False)[0, 0] > rf.Z_CAP
print("PASS 4: test-time winsorization at +/-10 only")

# 5. Fixed test set and disjoint draws.
yy = (rng.random(20000) < 0.12).astype(int)
test, pool = rf.fixed_test_split(yy, seed=5)
assert len(test) == 5000 and abs(yy[test].mean() - yy.mean()) < 0.002 and len(np.intersect1d(test, pool)) == 0
t2, _ = rf.fixed_test_split(yy, seed=5); assert np.array_equal(test, t2)
for arm, nn in (("enriched", 80), ("natural", 320)):
    draws = rf.disjoint_draws(yy, pool, nn, arm, seed=9)
    allidx = np.concatenate(draws)
    assert len(allidx) == len(np.unique(allidx)) and len(np.intersect1d(allidx, test)) == 0 and all(len(d) == nn for d in draws)
    assert all(yy[d].sum() == rf.events_per_draw(nn, yy[pool].mean(), arm) for d in draws)
small = rf.disjoint_draws(yy, pool[:3000], 320, "enriched", seed=9)
ev = int((yy[pool[:3000]] == 1).sum())
assert len(small) == min(30, ev // 96, (3000 - ev) // 224)
print("PASS 5: stratified fixed test set; disjoint draws never touch the test set; R follows the event/non-event limits")

# 6. Prior correction is the identity when prevalences agree and shifts log-odds otherwise.
pp = np.array([0.2, 0.5, 0.8])
assert np.allclose(rf.prior_correction(pp, 0.3, 0.3), pp)
assert np.allclose(np.log(rf.prior_correction(pp, 0.1, 0.3) / (1 - rf.prior_correction(pp, 0.1, 0.3))) - np.log(pp / (1 - pp)), np.log(0.1 / 0.9) - np.log(0.3 / 0.7))
print("PASS 6: prior correction")

# 7. Fixed Gaussian MAP = minimum of the negative log posterior with N(mu, s^2) priors and a flat intercept.
r = rf.fixed_map(X, y, X, prior, binary)
mu, s, _ = rf.prior_on_partition(prior, binary, prep)
def nlp(t):
    eta = t[0] + Z @ t[1:]
    return np.sum(np.logaddexp(0, eta) - y * eta) + np.sum((t[1:] - mu) ** 2 / (2 * s**2))
direct = minimize(nlp, np.zeros(p + 1), method="BFGS", options={"gtol": 1e-9}).x
assert np.allclose(r["coef"], direct[1:], atol=1e-4)
print("PASS 7: fixed MAP equals the Bayesian posterior mode")

# 8. Tuning runs for every family, shuffled priors work, and coefficients are reported on the full predictor index.
folds = rf.inner_folds(y, seed=3)
for fam in rf.FAMILIES:
    out = rf.tune_and_fit(X, y, X, prior.permuted(np.arange(p)[::-1]) if fam == "simple" else prior, binary, fam, folds, alphas=(0.1, 1.0))
    assert len(out["coef"]) == p and out["score"].shape == (n,) and np.all((out["score"] > 0) & (out["score"] < 1))
assert rf.tune_and_fit(X, y, X, prior, binary, "ridge", folds, alphas=(0.1, 1.0))["config"].w == 0.0
print("PASS 8: all model families tune and refit; shuffled priors accepted")

# 9. Calibration of correctly specified probabilities: intercept about 0 and slope about 1.
lp = rng.standard_normal(200000); pt = expit(lp); yt = (rng.random(len(pt)) < pt).astype(int)
cil, slope = rf.calibration(yt, pt)
assert abs(cil) < 0.02 and abs(slope - 1) < 0.03
m = rf.metrics(yt, pt); assert 0.6 < m["auc"] < 0.8 and m["frac_extreme"] == 0
print("PASS 9: calibration intercept and slope")
