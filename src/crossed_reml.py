"""Exact REML for a linear mixed model with crossed random intercepts (e.g. person, partner, conversation).
Penalised least squares formulation of lme4 (Bates et al. 2015, J Stat Softw 67(1), section 3). With relative scales
theta_k = sigma_k / sigma and Lambda = diag(theta of each level):
    A = Lambda Z'Z Lambda + I = L L'  (sparse Cholesky, CHOLMOD via scikit-sparse; symbolic analysis done once per design)
    RZX = L^{-1} Lambda Z'X,  S = X'X - RZX'RZX = Rx'Rx,  beta = S^{-1}(X'y - RZX' cu),  cu = L^{-1} Lambda Z'y,
    r2 = y'y - cu'cu - (X'y - RZX'cu)' beta,
    REML deviance = log|A| + log|S| + (n - p) * (1 + log(2 pi r2 / (n - p))),  Var(beta) = sigma^2 S^{-1}.
The deviance is optimised with L-BFGS-B over theta >= 0 (bounded at 20). Correction of 16 Dec 2026 (research plan 17l, 17m, 17o): the deviance
depends on theta^2, so its slope in theta is zero at theta = 0 and a component that reaches 0 cannot leave it; on the real stretch tables the fit then
stopped above the REML optimum in most cells. Every fit now runs two searches and keeps the lower deviance: (A) the original search over theta from the
warm start, and (B) a search over the variances v = theta^2 (whose slope at 0 is not zero) from a fixed cold start. Rejected: (B) alone (from a warm
start it can stop on a flat stretch far from the optimum; Paper 2 round three, negation_rate: deviance 80,131 against 80,028), and extra searches started
from (A)'s end point (they stayed above the optimum in 25 of 176 clock-bin cells).
Tested against statsmodels MixedLM and against a derivative-free search (tests/test_crossed_reml.py).
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
import sksparse.cholmod as cholmod


class Crossed:
    """Design for one fit: X (n x p dense), factor codes (list of int arrays, one per random term). values (optional, aligned with factors): None for a
    random intercept (a column of ones), or an array for a random slope (the term's design column carries that covariate; one variance per term,
    uncorrelated with every other term, lme4's (1 + x || g); research plan 17p, 17as)."""

    def __init__(self, X, factors, values=None):
        self.X = np.asarray(X, float)
        self.n, self.p = self.X.shape
        codes, self.sizes = [], []
        off = 0
        for f in factors:
            _, c = np.unique(f, return_inverse=True)
            codes.append(c + off)
            self.sizes.append(int(c.max() + 1))
            off += self.sizes[-1]
        self.q = off
        rows = np.repeat(np.arange(self.n), len(factors))
        cols = np.column_stack(codes).ravel()
        if values is None:
            vals = np.ones(rows.size)
        else:
            if len(values) != len(factors):
                raise ValueError("values must be aligned with factors")
            vals = np.column_stack([np.ones(self.n) if v is None else np.asarray(v, float) for v in values]).ravel()
        self.Z = sp.csc_matrix((vals, (rows, cols)), shape=(self.n, self.q))
        self.ZtZ = (self.Z.T @ self.Z).tocsc()
        self.ZtZ.sort_indices()
        self.ZtX = np.asarray(self.Z.T @ self.X)
        self.XtX = self.X.T @ self.X
        self.fac_of = np.repeat(np.arange(len(factors)), self.sizes)
        # entry-wise scaling of ZtZ by lam_i * lam_j: keep row/col index of every stored entry
        self._r = self.ZtZ.indices
        self._c = np.repeat(np.arange(self.q), np.diff(self.ZtZ.indptr))
        self._chol = None

    def _A(self, lam):
        A = self.ZtZ.copy()
        A.data = A.data * lam[self._r] * lam[self._c]
        return A

    def _parts(self, theta, ZtY, XtY):
        lam = np.asarray(theta, float)[self.fac_of]
        A = self._A(lam)
        if self._chol is None:
            self._chol = cholmod.cho_factor(A, beta=1.0, lower=True)
        else:
            self._chol.factorize(A, beta=1.0)
        F = self._chol
        W = F.solve(lam[:, None] * self.ZtX)                 # A^{-1} Lambda Z'X
        u = F.solve(lam * ZtY)                               # A^{-1} Lambda Z'y
        LZX, LZY = lam[:, None] * self.ZtX, lam * ZtY
        S = self.XtX - LZX.T @ W
        rhs = XtY - LZX.T @ u
        return F, S, rhs, LZY @ u

    def deviance(self, theta, ZtY, XtY, yy):
        F, S, rhs, cc = self._parts(theta, ZtY, XtY)
        sign, ldS = np.linalg.slogdet(S)
        if sign <= 0:
            return 1e30, None, None
        beta = np.linalg.solve(S, rhs)
        r2 = yy - cc - rhs @ beta
        npp = self.n - self.p
        return F.logdet() + ldS + npp * (1 + np.log(2 * np.pi * max(r2, 1e-300) / npp)), beta, (S, r2)

    def fit(self, y, start=None):
        """Return dict(beta, se, sigma2, var (per factor), theta, converged, nfev). start = theta of an earlier fit (warm start)."""
        y = np.asarray(y, float)
        ZtY, XtY, yy = self.Z.T @ y, self.X.T @ y, y @ y
        k = len(self.sizes)
        def dev(th):           # a factorization that fails at an extreme point counts as a very large deviance (the search then steps back)
            try:
                return self.deviance(th, ZtY, XtY, yy)[0]
            except (cholmod.CholmodError, np.linalg.LinAlgError):
                return 1e30
        ft = lambda th: dev(np.abs(th))
        fv = lambda v: dev(np.sqrt(np.maximum(v, 0.0)))
        # (A) the original search: L-BFGS-B over theta >= 0, from the warm start when one is given
        x0 = np.full(k, 0.5) if start is None else np.maximum(np.asarray(start, float), 1e-3)
        a = minimize(ft, x0, method="L-BFGS-B", bounds=[(0, 20)] * k, options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 200})
        # (B) L-BFGS-B over the variances v = theta^2 >= 0 from a fixed cold start (v = 0.25): the slope at v = 0 is not zero, so a component can leave 0.
        # (A) alone stops at zero components above the optimum; (B) alone, warm-started, can stop on a flat stretch far from it (plan 17l, 17o).
        b = minimize(fv, np.full(k, 0.25), method="L-BFGS-B", bounds=[(0, 400)] * k, options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 500})
        cands = [(a.fun, np.abs(a.x), bool(a.success)), (b.fun, np.sqrt(np.maximum(b.x, 0.0)), bool(b.success) or _flat(fv, b.x, b.fun, 400))]
        nfev = a.nfev + b.nfev + 2 * k
        dev_best, th, ok = min(cands, key=lambda z: z[0])     # the lower deviance of (A) and (B)
        _, beta, (S, r2) = self.deviance(th, ZtY, XtY, yy)
        s2 = r2 / (self.n - self.p)
        cov = np.linalg.inv(S) * s2
        # at_bound: a scale at the upper bound means the REML deviance has no minimum (the intercepts absorb the data, residual variance -> 0) and the
        # slope is arbitrary; the W analyses count such a fit as failed (study plan 17w). Existing callers ignore the key.
        return dict(beta=beta, se=np.sqrt(np.maximum(np.diag(cov), 0)), sigma2=s2, var=s2 * th ** 2, theta=th,
                    converged=bool(ok), nfev=int(nfev), at_bound=bool(np.max(th) >= 19.9))
def _flat(f, x, fx, upper, h=1e-5):
    """True when the projected gradient of f at x (central differences, bounds 0 and `upper`) is below 1e-6 x |f| per unit, scaled by max(1, x):
    a line search that stops at the optimum for want of floating-point precision is then counted as converged."""
    k = x.size
    gr = np.array([(f(x + h * e) - f(np.maximum(x - h * e, 0.0))) / (h + min(h, x[i])) for i, e in enumerate(np.eye(k))])
    pg = np.where((x <= 0.0) & (gr > 0), 0.0, np.where((x >= upper) & (gr < 0), 0.0, gr))
    return bool(np.max(np.abs(pg) * np.maximum(1.0, x)) < 1e-6 * max(1.0, abs(fx)))
