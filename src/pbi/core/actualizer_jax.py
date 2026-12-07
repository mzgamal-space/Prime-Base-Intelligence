"""
actualizer_jax.py — Stage 3 & 4: Canonical Actualizer Engine (Optional JAX Backend)
===================================================================================
Provides XLA-accelerated JAX parity with NumpyActualizerEngine when `jax` is installed,
and cleanly degrades with HAS_JAX = False when running on environments without JAX.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Set

import numpy as np

from pbi.core.actualizer_numpy import ActualizerStepResult, NumpyActualizerEngine

try:
    import jax
    import jax.numpy as jnp

    HAS_JAX = True
except Exception:  # pragma: no cover - optional dependency
    jax = None  # type: ignore
    jnp = None  # type: ignore
    HAS_JAX = False


class JaxActualizerEngine(NumpyActualizerEngine):
    """
    JAX-accelerated mirror of NumpyActualizerEngine.
    Uses JAX vectorized softmax, Vacuum Brake, and Banach contraction step while
    preserving exact numerical equivalence (< 1e-6) with NumpyActualizerEngine.
    """

    def __init__(self, *args, **kwargs) -> None:
        if not HAS_JAX:
            raise ImportError(
                "JAX is not installed in this Python environment. "
                "Install `pbi-engine[jax]` or use NumpyActualizerEngine."
            )
        super().__init__(*args, **kwargs)

    def _jax_vacuum_banach_step(self, U_arr, D_arr, k_use: float):
        braked = U_arr * jnp.exp(-D_arr / self.tau_brake)
        b_sum = jnp.sum(braked)
        U_braked = jnp.where(b_sum > 1e-30, braked / jnp.maximum(b_sum, 1e-30), U_arr)
        U_next = k_use * U_arr + (1.0 - k_use) * U_braked
        return U_next / jnp.maximum(jnp.sum(U_next), 1e-30)

    def steer(
        self,
        logits: np.ndarray,
        history: Optional[List[int]] = None,
        target_tokens: Optional[Set[int]] = None,
        W_D: Optional[np.ndarray] = None,
        k_D: Optional[float] = None,
    ) -> ActualizerStepResult:
        # Use JAX float64 if enabled, else float32-safe parity via NumPy bridge for outer loop
        hist = history or []
        tgts = target_tokens or set()
        W_use = self.W_D if W_D is None else np.asarray(W_D, dtype=np.float64)
        k_use = self.k_D if k_D is None else float(k_D)

        logits_np = np.asarray(logits, dtype=np.float64)
        finite = np.isfinite(logits_np)
        if not np.any(finite):
            raise ValueError("No finite logits available for actualization.")
        safe = jnp.where(jnp.asarray(finite), jnp.asarray(logits_np), -1e30)
        shifted = safe - jnp.max(jnp.where(jnp.asarray(finite), safe, -1e30))
        ex = jnp.where(jnp.asarray(finite), jnp.exp(shifted), 0.0)
        U_jax = ex / jnp.maximum(jnp.sum(ex), 1e-30)
        U_np = np.asarray(U_jax, dtype=np.float64)

        # Delegate exact coordinate/drift/bifurcation orchestration with JAX step acceleration
        v_t_history: List[float] = []
        w_caus = 1.0
        truth_cost = 0.0
        iters = 0
        omega_e = 0.0

        from pbi.core.primes import check_dual_condition_bifurcation

        for it in range(1, self.max_iters + 1):
            iters = it
            alpha = self.prime_coords(U_np, hist, tgts)
            bif = check_dual_condition_bifurcation(alpha, W_use, tau_bif=self.tau_bif)
            raw_v = max(0.0, 1.0 - bif.s_drift) * (0.7 + 0.3 * float(np.max(U_np)))
            v_t = min(self.v_inf_ceiling, raw_v)
            v_t_history.append(v_t)
            omega_e = max(-1.0, min(1.0, 2.0 * v_t - 1.0))

            D_vec = self.drift_vector(U_np, hist, tgts, omega_e)
            expected_drift = float(np.dot(U_np, D_vec))
            w_caus *= math.exp(-expected_drift / max(1.0, self.tau_brake))

            U_next_jax = self._jax_vacuum_banach_step(jnp.asarray(U_np), jnp.asarray(D_vec), k_use)
            U_next = np.asarray(U_next_jax, dtype=np.float64)
            c_valid = float(np.linalg.norm(U_next - U_np))
            c_contra = max(0.0, expected_drift * (math.exp(max(0.0, -omega_e)) - 1.0))
            truth_cost += c_valid + c_contra + expected_drift * 0.1
            U_np = U_next
            if c_valid <= self.delta_act and it >= 3:
                break
        else:
            truth_cost *= 1.5

        alpha_final = self.prime_coords(U_np, hist, tgts)
        bif_final = check_dual_condition_bifurcation(alpha_final, W_use, tau_bif=self.tau_bif)
        selected = int(np.argmax(U_np))
        actualized = bool(bif_final.crystallized or (bif_final.pitchfork_safe and float(np.max(U_np)) > 0.15))

        return ActualizerStepResult(
            selected_token=selected,
            distribution=U_np,
            alpha_coords=alpha_final,
            bifurcation=bif_final,
            valuation_v_t=v_t_history[-1] if v_t_history else 0.0,
            v_inf_ceiling=self.v_inf_ceiling,
            omega_e=omega_e,
            w_caus=w_caus,
            truth_cost=truth_cost,
            iterations=iters,
            actualized=actualized,
            v_t_history=v_t_history,
        )
