"""ANCHOR methods used by the pilot-2 scripts: catalytic projection to a small model, and prior-anchored regression.

Everything here takes raw training data (NaN allowed) and returns predictions for new raw data; every data-dependent step
(imputation, standardisation, teacher, synthetic records, selection, tuning) uses the training data only.

Catalytic student (objective used for both variable selection and final fit, for a chosen subset S of variables):
    sum over real patients of logloss(y_i, p_i(S))
  + (tau * n / M) * sum over M synthetic records of soft-label logloss(teacher probability, p(S))
  + (alpha / 2) * W * ||beta||^2,   W = total weight
tau = 0 gives ordinary forward selection on the real labels; large tau approaches projection on the teacher.
Synthetic records: covariates are resampled from the training patients independently within each domain (keeps the
correlation inside a domain) and labelled by the teacher; the teacher is never asked to predict its own training rows.

Anchored regression: logistic regression with penalty (alpha / 2) * ||beta - w * beta0||^2 on standardised variables, where
beta0 are prior means (log-odds per SD); the prior weight w in {0, 0.5, 1} and alpha are chosen by inner cross-validation.
w = 0 is ordinary ridge, so the method can fall back to ridge when the prior does not help.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from common import DOMAINS, make_model

EPS = 1e-6


class Prep:
    """Median imputation and standardisation fitted on training data."""

    def fit(self, X: np.ndarray) -> "Prep":
        self.median_ = np.nan_to_num(np.nanmedian(X, axis=0))  # a variable unobserved in the whole training part imputes to 0 (the standardised mean)
        filled = self.impute(X)
        self.mean_, sd = filled.mean(axis=0), filled.std(axis=0)
        self.sd_ = np.where(sd == 0, 1.0, sd)
        return self

    def impute(self, X: np.ndarray) -> np.ndarray:
        return np.where(np.isnan(X), self.median_, X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (self.impute(X) - self.mean_) / self.sd_


def domain_groups(columns: list[str]) -> list[np.ndarray]:
    index = {c: i for i, c in enumerate(columns)}
    groups, used = [], set()
    for cols in DOMAINS.values():
        idx = [index[c] for c in cols if c in index]
        if idx:
            groups.append(np.array(idx))
            used.update(idx)
    groups += [np.array([i]) for i in range(len(columns)) if i not in used]
    return groups


def synthetic_rows(X_imputed: np.ndarray, groups: list[np.ndarray], m: int, rng: np.random.Generator) -> np.ndarray:
    out = np.empty((m, X_imputed.shape[1]))
    for g in groups:
        out[:, g] = X_imputed[rng.integers(0, len(X_imputed), m)][:, g]
    return out


# ---------------------------------------------------------------- teachers
class EnsembleTeacher:
    """Average of tuned ridge and a TabPFN version."""

    def __init__(self, seed: int, tabpfn: str = "tabpfn_v2_5"):
        self.parts = [make_model("ridge", seed), make_model(tabpfn, seed)]

    def fit(self, X, y):
        for part in self.parts:
            part.fit(X, y)
        return self

    def predict_proba(self, X):
        p = np.mean([part.predict_proba(X)[:, 1] for part in self.parts], axis=0)
        return np.column_stack([1 - p, p])


def make_teacher(name: str, seed: int):
    if name == "ridge" or name.startswith("tabpfn"):
        return make_model(name, seed)
    if name.startswith("ens_ridge_"):
        return EnsembleTeacher(seed, name.removeprefix("ens_ridge_"))
    raise KeyError(name)


# ---------------------------------------------------------------- weighted soft-label logistic regression
def _fit_soft(Zr, yr, Zs, ps, ws, cols, alpha):
    if len(cols) == 0:
        p_bar = (yr.sum() + ws * ps.sum()) / (len(yr) + ws * len(ps))
        return np.zeros(0), float(np.log(p_bar / (1 - p_bar)))
    parts_X, parts_y, parts_w = [Zr[:, cols]], [yr], [np.ones(len(yr))]
    if ws > 0:
        Xs = Zs[:, cols]
        parts_X += [Xs, Xs]
        parts_y += [np.ones(len(ps)), np.zeros(len(ps))]
        parts_w += [ws * ps, ws * (1 - ps)]
    w = np.concatenate(parts_w)
    model = LogisticRegression(C=1.0 / (alpha * w.sum()), solver="lbfgs", max_iter=500)
    model.fit(np.vstack(parts_X), np.concatenate(parts_y), sample_weight=w)
    return model.coef_[0], float(model.intercept_[0])


def _soft_objective(Zr, yr, Zs, ps, ws, cols, coef, b):
    def ll(Z, t):
        p = np.clip(expit(Z[:, cols] @ coef + b) if len(cols) else np.full(len(Z), expit(b)), EPS, 1 - EPS)
        return -(t * np.log(p) + (1 - t) * np.log(1 - p))

    total = ll(Zr, yr).sum()
    if ws > 0:
        total += ws * ll(Zs, ps).sum()
    return total


def forward_path(Zr, yr, Zs, ps, ws, kmax, alpha) -> list[int]:
    chosen: list[int] = []
    remaining = list(range(Zr.shape[1]))
    for _ in range(min(kmax, Zr.shape[1])):
        best_j, best_loss = None, np.inf
        for j in remaining:
            cols = chosen + [j]
            coef, b = _fit_soft(Zr, yr, Zs, ps, ws, cols, alpha)
            loss = _soft_objective(Zr, yr, Zs, ps, ws, cols, coef, b)
            if loss < best_loss:
                best_j, best_loss = j, loss
        chosen.append(best_j)
        remaining.remove(best_j)
    return chosen


def _logloss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def student_fit_predict(X_train, y_train, X_test, columns, teacher: str, taus=(0.0, 0.5, 1.0, 2.0, 4.0), kmax=8, m=400, alpha=0.1, seed=0, n_inner=4) -> dict:
    """Catalytic student with (tau, size) chosen by inner cross-validation on held-out real log-loss and a one-standard-error rule on size."""
    groups = domain_groups(columns)
    rng = np.random.default_rng(seed)
    losses: dict[tuple[float, int], list[float]] = {}
    for tr, va in StratifiedKFold(n_inner, shuffle=True, random_state=seed).split(X_train, y_train):
        prep = Prep().fit(X_train[tr])
        Zr, Zv = prep.transform(X_train[tr]), prep.transform(X_train[va])
        Xs_raw = synthetic_rows(prep.impute(X_train[tr]), groups, m, rng)
        Zs = prep.transform(Xs_raw)
        ps = None
        if any(t > 0 for t in taus):
            ps = np.clip(make_teacher(teacher, seed).fit(X_train[tr], y_train[tr]).predict_proba(Xs_raw)[:, 1], 0.01, 0.99)
        for tau in taus:
            ws = tau * len(tr) / m
            path = forward_path(Zr, y_train[tr], Zs, ps, ws, kmax, alpha)
            for k in range(1, len(path) + 1):
                coef, b = _fit_soft(Zr, y_train[tr], Zs, ps, ws, path[:k], alpha)
                losses.setdefault((tau, k), []).append(_logloss(y_train[va], expit(Zv[:, path[:k]] @ coef + b)))
    mean = {key: float(np.mean(v)) for key, v in losses.items()}
    best_tau = min({t for t, _ in mean}, key=lambda t: min(mean[(t, k)] for tt, k in mean if tt == t))
    sizes = sorted(k for t, k in mean if t == best_tau)
    k_best = min(sizes, key=lambda k: mean[(best_tau, k)])
    se = float(np.std(losses[(best_tau, k_best)], ddof=1) / np.sqrt(n_inner))
    k_final = min(k for k in sizes if mean[(best_tau, k)] <= mean[(best_tau, k_best)] + se)

    prep = Prep().fit(X_train)
    Zr, Zt = prep.transform(X_train), prep.transform(X_test)
    Xs_raw = synthetic_rows(prep.impute(X_train), groups, m, rng)
    Zs = prep.transform(Xs_raw)
    ps = None
    ws = best_tau * len(y_train) / m
    if best_tau > 0:
        ps = np.clip(make_teacher(teacher, seed).fit(X_train, y_train).predict_proba(Xs_raw)[:, 1], 0.01, 0.99)
    path = forward_path(Zr, y_train, Zs, ps, ws, kmax, alpha)[:k_final]
    coef, b = _fit_soft(Zr, y_train, Zs, ps, ws, path, alpha)
    return {"score": expit(Zt[:, path] @ coef + b), "selected": [columns[i] for i in path], "tau": best_tau, "size": k_final, "coef": dict(zip([columns[i] for i in path], coef.round(4)))}


# ---------------------------------------------------------------- anchored regression
def _fit_anchor(Z, y, target, alpha):
    p = Z.shape[1]

    def fun(theta):
        b, beta = theta[0], theta[1:]
        eta = b + Z @ beta
        loss = np.mean(np.logaddexp(0, eta) - y * eta) + 0.5 * alpha * np.sum((beta - target) ** 2)
        resid = expit(eta) - y
        grad = np.concatenate([[resid.mean()], Z.T @ resid / len(y) + alpha * (beta - target)])
        return loss, grad

    res = minimize(fun, np.zeros(p + 1), jac=True, method="L-BFGS-B")
    return res.x[1:], float(res.x[0])


def anchored_fit_predict(X_train, y_train, X_test, beta0: np.ndarray, weights=(0.0, 0.5, 1.0), alphas=(0.03, 0.1, 0.3, 1.0, 3.0), seed=0, n_inner=4, criterion: str = "logloss") -> dict:
    """criterion: 'logloss' (default; used in P4 and P5) or 'auc' (pooled inner out-of-fold AUC) for choosing the prior weight and penalty."""
    from sklearn.metrics import roc_auc_score

    inner = list(StratifiedKFold(n_inner, shuffle=True, random_state=seed).split(X_train, y_train))
    losses: dict[tuple[float, float], list[float]] = {}
    oof: dict[tuple[float, float], np.ndarray] = {(w, a): np.zeros(len(y_train)) for w in weights for a in alphas}
    for tr, va in inner:
        prep = Prep().fit(X_train[tr])
        Zr, Zv = prep.transform(X_train[tr]), prep.transform(X_train[va])
        for w in weights:
            for a in alphas:
                beta, b = _fit_anchor(Zr, y_train[tr], w * beta0, a)
                p = expit(b + Zv @ beta)
                oof[(w, a)][va] = p
                losses.setdefault((w, a), []).append(_logloss(y_train[va], p))
    if criterion == "auc":
        w, a = max(oof, key=lambda key: roc_auc_score(y_train, oof[key]))
    else:
        w, a = min(losses, key=lambda key: np.mean(losses[key]))
    prep = Prep().fit(X_train)
    beta, b = _fit_anchor(prep.transform(X_train), y_train, w * beta0, a)
    return {"score": expit(b + prep.transform(X_test) @ beta), "prior_weight": w, "alpha": a}


# ---------------------------------------------------------------- general anchored fit (pilot-2 development variants)
def _fit_anchor_general(Z, y, target, alpha, pen_w, rho):
    """Logistic loss + alpha * [(1 - rho)/2 * sum w_j (beta_j - t_j)^2 + rho * sum w_j |beta_j - t_j|]. rho = 0 is the anchored ridge; rho > 0 uses FISTA."""
    if rho == 0.0:
        p = Z.shape[1]

        def fun(theta):
            b, beta = theta[0], theta[1:]
            eta = b + Z @ beta
            d = beta - target
            loss = np.mean(np.logaddexp(0, eta) - y * eta) + 0.5 * alpha * np.sum(pen_w * d**2)
            resid = expit(eta) - y
            return loss, np.concatenate([[resid.mean()], Z.T @ resid / len(y) + alpha * pen_w * d])

        res = minimize(fun, np.zeros(p + 1), jac=True, method="L-BFGS-B")
        return res.x[1:], float(res.x[0])
    n, p = Z.shape
    lip = np.linalg.eigvalsh(Z.T @ Z / n).max() / 4 + alpha * (1 - rho) * pen_w.max() + 1e-9
    step = 1.0 / lip
    d, d_prev, b = np.zeros(p), np.zeros(p), 0.0
    yk, bk, t = d.copy(), 0.0, 1.0
    for _ in range(400):
        eta = bk + Z @ (yk + target)
        resid = expit(eta) - y
        grad = Z.T @ resid / n + alpha * (1 - rho) * pen_w * yk
        z = yk - step * grad
        thr = step * alpha * rho * pen_w
        d_new = np.sign(z) * np.maximum(np.abs(z) - thr, 0.0)
        b_new = bk - step * resid.mean()
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        yk = d_new + (t - 1) / t_new * (d_new - d)
        bk = b_new + (t - 1) / t_new * (b_new - b)
        if np.max(np.abs(d_new - d)) < 1e-6:
            d, b = d_new, b_new
            break
        d, b, t = d_new, b_new, t_new
    return d + target, float(b)


def anchored_general_fit_predict(X_train, y_train, X_test, beta0, conf=None, prec=None, gammas=(0.0,), deltas=(0.0,), rhos=(0.0,), weights=(0.0, 0.5, 1.0, 2.0, 4.0),
                                 alphas=(0.03, 0.1, 0.3, 1.0, 3.0), seed=0, n_inner=4) -> dict:
    """Anchored regression with: prior means scaled by confidence**gamma, penalty weights precision**delta (normalised), optional L1 part rho; all chosen on inner out-of-fold AUC.
    With gammas = deltas = rhos = (0,) this is exactly anchored_fit_predict(criterion='auc')."""
    from sklearn.metrics import roc_auc_score

    conf = np.ones(len(beta0)) if conf is None else np.clip(np.asarray(conf, float), 0.01, 1.0)
    prec = np.ones(len(beta0)) if prec is None else np.asarray(prec, float)
    omega = prec / prec.mean()
    grid = [(g, dl, r, w, a) for g in gammas for dl in deltas for r in rhos for w in weights for a in alphas]
    oof = {k: np.zeros(len(y_train)) for k in grid}
    for tr, va in StratifiedKFold(n_inner, shuffle=True, random_state=seed).split(X_train, y_train):
        prep = Prep().fit(X_train[tr])
        Zr, Zv = prep.transform(X_train[tr]), prep.transform(X_train[va])
        for g, dl, r, w, a in grid:
            beta, b = _fit_anchor_general(Zr, y_train[tr], w * beta0 * conf**g, a, np.clip(omega**dl, 0.1, 10.0), r)
            oof[(g, dl, r, w, a)][va] = expit(b + Zv @ beta)
    best = max(grid, key=lambda k: roc_auc_score(y_train, oof[k]))
    g, dl, r, w, a = best
    prep = Prep().fit(X_train)
    beta, b = _fit_anchor_general(prep.transform(X_train), y_train, w * beta0 * conf**g, a, np.clip(omega**dl, 0.1, 10.0), r)
    return {"score": expit(b + prep.transform(X_test) @ beta), "gamma": g, "delta": dl, "rho": r, "prior_weight": w, "alpha": a}
