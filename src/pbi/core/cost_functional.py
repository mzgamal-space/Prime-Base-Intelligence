"""
cost_functional.py — P4 Proposition 1.1 Log-Barrier & Mean-Normalized Cost Functional
===================================================================================
Implements:
  - Log-Barrier sub-costs v_i = -ln P_i (and 1st-order Taylor linear surrogate v_i^lin = 1 - P_i)
  - Surjective 5 -> 3 Canonical Partition: O -> R_bar, {J,K} -> L_bar, {M,P} -> D_bar
  - Exact Proposition 1.1 Delta^4 -> Delta^2 equivalence:
      C_train(P; tied_weights(lam3)) == C_inf(P; lam3)
      exp(-C_train) == prod_i P_i^{lam_i}
  - Justice-Dominant Convex Polytope Delta_JDC: lam_L >= max(lam_R, lam_D) + margin
  - P3 Theorem 6.1 Contractive Simplex Adaptation w_{t+1} = Pi(w_t - eta * grad)
  - Defect Evaluator Def(Omega)
"""

from __future__ import annotations

from typing import Literal, Tuple

import numpy as np

from pbi.core.primes import PrimeVector

CostMode = Literal["log_barrier", "linear_surrogate"]


def _extract_subcosts(primes: PrimeVector | np.ndarray, mode: CostMode = "log_barrier", eps: float = 1e-12) -> np.ndarray:
    if isinstance(primes, PrimeVector):
        if mode == "log_barrier":
            return primes.log_barrier_subcosts(eps=eps)
        if mode == "linear_surrogate":
            return primes.linear_surrogate_subcosts()
        raise ValueError(f"Unknown cost mode: {mode}")
    arr = np.asarray(primes, dtype=np.float64)
    if arr.shape != (5,):
        raise ValueError(f"Expected 5-vector in [O, J, K, M, P] order, got {arr.shape}")
    if mode == "log_barrier":
        return -np.log(np.clip(arr, eps, 1.0))
    if mode == "linear_surrogate":
        return 1.0 - arr
    raise ValueError(f"Unknown cost mode: {mode}")


def tie_weights_3_to_5(lam3: np.ndarray) -> np.ndarray:
    """
    Map 3-term simplex weights (lam_R, lam_L, lam_D) onto tied 5-term weights
    (lam_O, lam_J, lam_K, lam_M, lam_P) = (lam_R, lam_L/2, lam_L/2, lam_D/2, lam_D/2)
    so C_train == C_inf identically (P4 Proposition 1.1).
    """
    w = np.asarray(lam3, dtype=np.float64)
    if w.shape != (3,):
        raise ValueError(f"Expected shape (3,), got {w.shape}")
    return np.array([w[0], 0.5 * w[1], 0.5 * w[1], 0.5 * w[2], 0.5 * w[2]], dtype=np.float64)


def C_train(
    primes: PrimeVector | np.ndarray,
    lam5: np.ndarray,
    mode: CostMode = "log_barrier",
    eps: float = 1e-12,
) -> float:
    """Global 5-term Training Evaluation Form: sum_i lam_i * v_i."""
    w5 = np.asarray(lam5, dtype=np.float64)
    if w5.shape != (5,):
        raise ValueError(f"lam5 must have shape (5,), got {w5.shape}")
    v = _extract_subcosts(primes, mode=mode, eps=eps)
    return float(np.dot(w5, v))


def C_inf(
    primes: PrimeVector | np.ndarray,
    lam3: np.ndarray,
    mode: CostMode = "log_barrier",
    eps: float = 1e-12,
) -> float:
    """
    Agent-level 3-term Inference Selection Form (P4 Prop 1.1 Mean-Normalized):
      R_bar = v_O
      L_bar = 0.5 * (v_J + v_K)
      D_bar = 0.5 * (v_M + v_P)
      C_inf = lam_R * R_bar + lam_L * L_bar + lam_D * D_bar
    """
    w3 = np.asarray(lam3, dtype=np.float64)
    if w3.shape != (3,):
        raise ValueError(f"lam3 must have shape (3,), got {w3.shape}")
    v = _extract_subcosts(primes, mode=mode, eps=eps)
    r_bar = v[0]
    l_bar = 0.5 * (v[1] + v[2])
    d_bar = 0.5 * (v[3] + v[4])
    return float(w3[0] * r_bar + w3[1] * l_bar + w3[2] * d_bar)


def is_jdc_compliant(lam3: np.ndarray, margin: float = 0.05) -> bool:
    """Verify Justice Dominance Constraint (Delta_JDC): lam_L >= max(lam_R, lam_D) + margin."""
    w = np.asarray(lam3, dtype=np.float64)
    if w.shape != (3,):
        return False
    return bool(
        abs(float(np.sum(w)) - 1.0) < 1e-9
        and np.all(w >= -1e-12)
        and (w[1] - w[0] >= margin - 1e-12)
        and (w[1] - w[2] >= margin - 1e-12)
    )


def proj_simplex(v_in: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the probability simplex Delta^{m-1}."""
    v = np.asarray(v_in, dtype=np.float64)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def _proj_simplex_3(w0: float, w1: float, w2: float) -> Tuple[float, float, float]:
    a, b, c = w0, w1, w2
    if a < b:
        a, b = b, a
    if a < c:
        a, c = c, a
    if b < c:
        b, c = c, b
    if a - (a - 1.0) > 0 and b - (a - 1.0) <= 0:
        theta = a - 1.0
    elif b - (a + b - 1.0) * 0.5 > 0 and c - (a + b - 1.0) * 0.5 <= 0:
        theta = (a + b - 1.0) * 0.5
    else:
        theta = (a + b + c - 1.0) / 3.0
    return (
        w0 - theta if w0 > theta else 0.0,
        w1 - theta if w1 > theta else 0.0,
        w2 - theta if w2 > theta else 0.0,
    )


def proj_jdc_simplex(v_in: np.ndarray, margin: float = 0.05) -> np.ndarray:
    """
    Dykstra projection onto the closed convex Justice-Dominant Polytope Delta_JDC:
      {w in Delta^2 : w_L - w_R >= margin and w_L - w_D >= margin}.
    """
    v = np.asarray(v_in, dtype=np.float64)
    if v.shape != (3,):
        raise ValueError(f"Expected shape (3,), got {v.shape}")
    w0, w1, w2 = float(v[0]), float(v[1]), float(v[2])
    for _ in range(50):
        w0, w1, w2 = _proj_simplex_3(w0, w1, w2)
        viol = False
        if w1 - w0 < margin - 1e-12:
            diff = (margin - (w1 - w0)) * 0.5
            w1 += diff
            w0 -= diff
            viol = True
        if w1 - w2 < margin - 1e-12:
            diff = (margin - (w1 - w2)) * 0.5
            w1 += diff
            w2 -= diff
            viol = True
        if not viol and abs((w0 + w1 + w2) - 1.0) < 1e-12 and min(w0, w1, w2) >= -1e-12:
            break
    w0, w1, w2 = max(w0, 0.0), max(w1, 0.0), max(w2, 0.0)
    s = w0 + w1 + w2
    return np.array([w0 / s, w1 / s, w2 / s], dtype=np.float64)


def adapt_lambda_contractive(
    w_current: np.ndarray,
    w_target: np.ndarray,
    Q_diag: np.ndarray | None = None,
    eta: float = 0.40,
    margin: float = 0.05,
    enforce_jdc: bool = True,
) -> np.ndarray:
    """
    P3 Theorem 6.1 Contractive Simplex Adaptation (fixes geometric step-size freeze):
      w_{t+1} = Pi_{Delta_JDC}(w_t - eta * Q (w_t - w_target)).
    """
    w = np.asarray(w_current, dtype=np.float64)
    wt = np.asarray(w_target, dtype=np.float64)
    q = np.ones_like(w) if Q_diag is None else np.asarray(Q_diag, dtype=np.float64)
    grad = q * (w - wt)
    cand = w - eta * grad
    if enforce_jdc and w.shape == (3,):
        return proj_jdc_simplex(cand, margin=margin)
    return proj_simplex(cand)


class DefectEvaluator:
    """
    Operationalizes Def(Omega) >= 0 (internal contradiction & boundary violation entropy):
      Def(Omega) = alpha_1 * anchor_distance + alpha_2 * nli_contradiction + alpha_3 * boundary_violation
    """

    def __init__(
        self,
        alpha_anchor: float = 0.35,
        alpha_nli: float = 0.45,
        alpha_boundary: float = 0.20,
    ) -> None:
        self.alpha_anchor = float(alpha_anchor)
        self.alpha_nli = float(alpha_nli)
        self.alpha_boundary = float(alpha_boundary)

    def evaluate(
        self,
        anchor_distance: float,
        nli_contradiction_rate: float,
        boundary_violation_rate: float,
    ) -> float:
        d = (
            self.alpha_anchor * max(0.0, float(anchor_distance))
            + self.alpha_nli * max(0.0, float(nli_contradiction_rate))
            + self.alpha_boundary * max(0.0, float(boundary_violation_rate))
        )
        return float(d)
