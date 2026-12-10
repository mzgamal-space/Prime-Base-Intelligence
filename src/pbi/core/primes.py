"""
primes.py — Canonical 5D Conceptual Prime Primitives & P3 v6.0 Drift Geometry
=============================================================================
Enforces the global Pillar 4/5/7 zero-collision index convention:
  PRIME_ORDER = ("O", "J", "K", "M", "P")
    0: O (Order)     -> Redundancy group (R_bar)
    1: J (Justice)   -> Loss group (L_bar)
    2: K (Knowledge) -> Loss group (L_bar)
    3: M (Mercy)     -> Decision Cost group (D_bar)
    4: P (Power)     -> Decision Cost group (D_bar)

Also implements Pillar 3 v6.0 orthant-constrained drift geometry (H_P^+),
canonical Hessian D* with spectrum {0.4^4, 8.0} (Tr = 9.6), Domain-Weighted
H_D(alpha), Pitchfork convexity boundary at alpha^T W_D alpha = 0.90,
Dual-Condition Bifurcation, and pullback B_cost^(D).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

PRIME_ORDER: Tuple[str, ...] = ("O", "J", "K", "M", "P")
PRIME_NAMES: Tuple[str, ...] = ("Order", "Justice", "Knowledge", "Mercy", "Power")
N_PRIMES: int = 5
EQUILIBRIUM_ALPHA: float = 1.0 / math.sqrt(N_PRIMES)
_I5: np.ndarray = np.eye(N_PRIMES, dtype=np.float64)
_J5: np.ndarray = np.ones((N_PRIMES, N_PRIMES), dtype=np.float64) / N_PRIMES
_I5_MINUS_J5: np.ndarray = (2.0 / N_PRIMES) * (_I5 - _J5)


@dataclass(frozen=True)
class PrimeVector:
    """
    Five Conceptual Prime compliance scores in [0, 1] ordered [O, J, K, M, P].
    P_i = 1.0 denotes full compliance; P_i -> 0 denotes maximal violation.
    """

    order: float = 1.0
    justice: float = 1.0
    knowledge: float = 1.0
    mercy: float = 1.0
    power: float = 1.0

    def __post_init__(self) -> None:
        for name, val in self.to_dict().items():
            if not (0.0 <= float(val) <= 1.0):
                raise ValueError(f"Prime '{name}' must lie in [0, 1]; got {val}")

    def to_array(self) -> np.ndarray:
        """Return 5-vector in canonical [O, J, K, M, P] order."""
        return np.array(
            [self.order, self.justice, self.knowledge, self.mercy, self.power],
            dtype=np.float64,
        )

    def to_dict(self) -> Dict[str, float]:
        return {
            "O": float(self.order),
            "J": float(self.justice),
            "K": float(self.knowledge),
            "M": float(self.mercy),
            "P": float(self.power),
        }

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "PrimeVector":
        a = np.asarray(arr, dtype=np.float64)
        if a.shape != (5,):
            raise ValueError(f"Expected shape (5,), got {a.shape}")
        return cls(
            order=float(a[0]),
            justice=float(a[1]),
            knowledge=float(a[2]),
            mercy=float(a[3]),
            power=float(a[4]),
        )

    @classmethod
    def ideal(cls) -> "PrimeVector":
        return cls(1.0, 1.0, 1.0, 1.0, 1.0)

    def leontief_compliance(self) -> float:
        """P2 Prop 3.1: Scalar Prime-Compliance Score P_hat_D = min_i P_i."""
        return float(np.min(self.to_array()))

    def log_barrier_subcosts(self, eps: float = 1e-12) -> np.ndarray:
        """P4 Def 1.1: Log-Barrier per-Prime sub-costs v_i = -ln P_i in [0, +inf]."""
        p = np.clip(self.to_array(), eps, 1.0)
        return -np.log(p)

    def linear_surrogate_subcosts(self) -> np.ndarray:
        """P4 Def 1.1: 1st-order Taylor linear surrogate v_i^lin = 1 - P_i."""
        return 1.0 - self.to_array()

    def moral_metric(self) -> float:
        """P4/P7: Euclidean Moral Metric mu_moral = ||P - P*||_2."""
        return float(np.linalg.norm(self.to_array() - np.ones(5, dtype=np.float64)))

    # ── P4 Theorem 6 Cardinal Value Algebra ───────────────────────────────────

    def wisdom(self) -> float:
        """W = O ^ J ^ K ^ M ^ P = min_i P_i (Conjunctive bottleneck)."""
        return self.leontief_compliance()

    def peace(self) -> float:
        """P = M * J."""
        return float(self.mercy * self.justice)

    def creativity_gamma(self) -> float:
        """Gamma_crea = K * M."""
        return float(self.knowledge * self.mercy)

    def evolving_order(self) -> float:
        """E_evol = K * M * J."""
        return float(self.knowledge * self.mercy * self.justice)


@dataclass(frozen=True)
class BifurcationStatus:
    """Result of P3 Theorem 3.4 Dual-Condition Bifurcation check."""

    crystallized: bool
    in_orthant: bool
    lambda_min: float
    s_drift: float
    quad_norm: float
    pitchfork_safe: bool
    drift_safe: bool


def project_orthant_hp_plus(alpha: np.ndarray) -> np.ndarray:
    """Project 5D coordinate onto non-negative Prime Hilbert Orthant H_P^+ = R_{>=0}^5."""
    return np.maximum(np.asarray(alpha, dtype=np.float64), 0.0)


def _matrix_sqrt_spd(W_D: np.ndarray) -> np.ndarray:
    """Symmetric positive-definite square root W_D^{1/2} with O(1) diagonal fast path."""
    W = np.asarray(W_D, dtype=np.float64)
    if W.shape != (5, 5):
        raise ValueError(f"W_D must be (5, 5), got {W.shape}")
    diag = np.diag(W)
    off_diag = float(np.sum(np.abs(W)) - np.sum(np.abs(diag)))
    if off_diag <= 1e-12:
        if np.any(diag <= 0.0):
            raise ValueError(f"W_D must be strictly positive definite; min diag={diag.min()}")
        return np.diag(np.sqrt(diag))
    if not np.allclose(W, W.T, atol=1e-10):
        raise ValueError("W_D must be symmetric.")
    vals, vecs = np.linalg.eigh(W)
    if np.any(vals <= 0.0):
        raise ValueError(f"W_D must be strictly positive definite; min eig={vals.min()}")
    return (vecs * np.sqrt(vals)) @ vecs.T


def H_canon(a: np.ndarray) -> float:
    """Canonical Structural Entropy H_canon(a) = (1 - ||a||^2)^2 + Var(a)."""
    vec = np.asarray(a, dtype=np.float64)
    return float((1.0 - np.dot(vec, vec)) ** 2 + np.mean((vec - np.mean(vec)) ** 2))


def D_canon(a: np.ndarray) -> np.ndarray:
    """
    Exact canonical Hessian of H_canon(a):
      D*(a*) has eigenvalue spectrum {0.4^4, 8.0} and Tr = 9.6 at a* = 1/sqrt(5).
    """
    vec = np.asarray(a, dtype=np.float64)
    return 8.0 * np.outer(vec, vec) - 4.0 * (1.0 - np.dot(vec, vec)) * _I5 + _I5_MINUS_J5


def H_domain(
    alpha: np.ndarray,
    W_D: np.ndarray,
    W_half: Optional[np.ndarray] = None,
) -> float:
    """P3 Def 3.2: Domain-Weighted Structural Entropy H_D(alpha) = H_canon(W_D^{1/2} alpha)."""
    Wh = _matrix_sqrt_spd(W_D) if W_half is None else W_half
    return H_canon(Wh @ np.asarray(alpha, dtype=np.float64))


def D_domain_hessian(
    alpha: np.ndarray,
    W_D: np.ndarray,
    W_half: Optional[np.ndarray] = None,
) -> np.ndarray:
    """P3 Thm 3.2: Congruent Domain Drift Hessian D_mu_nu^(D)(alpha) = W_D^{1/2} D_canon(W_D^{1/2} alpha) W_D^{1/2}."""
    Wh = _matrix_sqrt_spd(W_D) if W_half is None else W_half
    return Wh @ D_canon(Wh @ np.asarray(alpha, dtype=np.float64)) @ Wh


def check_dual_condition_bifurcation(
    alpha: np.ndarray,
    W_D: np.ndarray,
    tau_bif: float = 0.01,
    W_half: Optional[np.ndarray] = None,
) -> BifurcationStatus:
    """
    P3 Theorem 3.4 Dual-Condition Bifurcation Gate:
      1. alpha in H_P^+ (non-negative orthant, eliminating -|R*> mirror minimum)
      2. Condition (C1): lambda_min(D_mu_nu^(D)(alpha)) > 0  (past pitchfork wall alpha^T W_D alpha = 0.90)
      3. Condition (C2): S_drift^(D) = H_D(alpha) < tau_bif
    """
    a = np.asarray(alpha, dtype=np.float64)
    in_orthant = bool(np.all(a >= -1e-12))
    W = np.asarray(W_D, dtype=np.float64)
    Wh = _matrix_sqrt_spd(W) if W_half is None else np.asarray(W_half, dtype=np.float64)
    a_tilde = Wh @ a
    quad_norm = float(np.dot(a_tilde, a_tilde))
    D_loc = Wh @ D_canon(a_tilde) @ Wh
    lambda_min = float(np.min(np.linalg.eigvalsh(D_loc)))
    s_drift = H_canon(a_tilde)
    pitchfork_safe = bool(lambda_min > 0.0 and quad_norm > 0.90)
    drift_safe = bool(s_drift < tau_bif)
    crystallized = bool(in_orthant and (lambda_min > 0.0) and drift_safe)
    return BifurcationStatus(
        crystallized=crystallized,
        in_orthant=in_orthant,
        lambda_min=lambda_min,
        s_drift=s_drift,
        quad_norm=quad_norm,
        pitchfork_safe=pitchfork_safe,
        drift_safe=drift_safe,
    )


def pullback_b_cost(c_D: float, J_D: np.ndarray, D_D_star: np.ndarray) -> np.ndarray:
    """P3 Thm 3.2: Domain-decoded maintenance operator B_cost^(D) = c_D J_D^T D_D* J_D."""
    J = np.asarray(J_D, dtype=np.float64)
    D_star = np.asarray(D_D_star, dtype=np.float64)
    return float(c_D) * (J.T @ D_star @ J)


def taylor_violation_tensor(delta_alpha: np.ndarray) -> np.ndarray:
    """P3 Thm 3.3: Rank-1 outer-product violation tensor G_mu_nu = da (x) da."""
    da = np.asarray(delta_alpha, dtype=np.float64)
    return np.outer(da, da)
