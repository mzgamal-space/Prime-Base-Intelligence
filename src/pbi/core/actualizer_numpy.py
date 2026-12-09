"""
actualizer_numpy.py — Stage 3 & 4: Canonical Actualizer Engine (NumPy Backend)
==============================================================================
Implements the refactored Pillar 7 Actualizer Engine strictly compliant with P1-P6:
  - Canonical 5-Prime coordinates in [O, J, K, M, P] projected onto H_P^+ = R_{>=0}^5
  - Domain-Weighted H_D(alpha) & exact P3 Hessian D_mu_nu^(D)(alpha)
  - Dual-Condition Bifurcation Gate (lambda_min > 0 past 0.90 wall AND S_drift < tau_bif)
  - Dimensionless Vacuum Brake exp(-D / delta_act)
  - Contractive Banach operator T_M with domain-decoded k_D in (0, 1)
  - Dimensionless Causation Path Functional W_caus
  - Coupled Saturation Ceiling v_inf = 1 / (1 + gamma_dom * N_eff)
  - Principal Ultrafilter Snap v* on B_fin
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

import numpy as np

from pbi.core.caki import compute_v_inf
from pbi.core.primes import (
    BifurcationStatus,
    _matrix_sqrt_spd,
    check_dual_condition_bifurcation,
    project_orthant_hp_plus,
)


@dataclass
class ActualizerStepResult:
    selected_token: int
    distribution: np.ndarray
    alpha_coords: np.ndarray
    bifurcation: BifurcationStatus
    valuation_v_t: float
    v_inf_ceiling: float
    omega_e: float
    w_caus: float
    truth_cost: float
    iterations: int
    actualized: bool
    v_t_history: List[float]


class NumpyActualizerEngine:
    """
    Canonical Stage 3-4 Vectorized NumPy Actualizer Engine.
    """

    def __init__(
        self,
        vocab_size: int,
        k_D: float = 0.45,
        delta_act: float = 1e-4,
        tau_brake: float = 1.0,
        tau_bif: float = 0.25,
        max_iters: int = 60,
        rep_penalty: float = 2.0,
        glob_penalty: float = 1.5,
        gamma_dom: float = 0.0,
        n_eff: float = 1.0,
        contradiction_lambda: float = 1.5,
        W_D: Optional[np.ndarray] = None,
        prime_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        if not (0.0 < k_D < 1.0):
            raise ValueError(f"k_D must be in (0, 1), got {k_D}")
        if delta_act <= 0.0:
            raise ValueError("delta_act must be strictly positive.")
        self.V = int(vocab_size)
        self.k_D = float(k_D)
        self.delta_act = float(delta_act)
        self.tau_brake = float(tau_brake)
        self.tau_bif = float(tau_bif)
        self.max_iters = int(max_iters)
        self.rep_penalty = float(rep_penalty)
        self.glob_penalty = float(glob_penalty)
        self.gamma_dom = float(gamma_dom)
        self.n_eff = float(n_eff)
        self.contradiction_lambda = float(contradiction_lambda)

        pw = prime_weights or {"O": 0.30, "J": 0.30, "K": 0.20, "M": 0.10, "P": 0.10}
        self.w_O = float(pw.get("O", 0.30))
        self.w_J = float(pw.get("J", 0.30))
        self.w_K = float(pw.get("K", 0.20))
        self.w_M = float(pw.get("M", 0.10))
        self.w_P = float(pw.get("P", 0.10))

        self.W_D = (
            np.asarray(W_D, dtype=np.float64)
            if W_D is not None
            else np.diag(5.0 * np.array([self.w_O, self.w_J, self.w_K, self.w_M, self.w_P], dtype=np.float64))
        )
        self.v_inf_ceiling = compute_v_inf(self.gamma_dom, self.n_eff)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        finite = np.isfinite(logits)
        if not np.any(finite):
            raise ValueError("No finite logits available for actualization.")
        safe = np.where(finite, logits, -1e38)
        shifted = safe - np.max(safe[finite])
        ex = np.where(finite, np.exp(shifted), 0.0)
        tot = float(np.sum(ex))
        return ex / (tot if tot > 0.0 else 1.0)

    def prime_coords(
        self,
        U: np.ndarray,
        history: List[int],
        target_tokens: Set[int],
        active_map: Optional[Dict[int, int]] = None,
    ) -> np.ndarray:
        """
        Map distribution U in Delta^{V-1} onto 5D Prime orthant coordinate alpha in H_P^+
        using canonical [O, J, K, M, P] ordering, normalized to unit L2 radius for H_D stability.
        """
        U_len = len(U)
        lookback = history[-8:]
        if active_map is None:
            rep_density = (
                sum(1 for t in lookback if 0 <= t < U_len and U[t] > 1e-6) / max(1, len(lookback))
            )
            tgt = np.array([t for t in target_tokens if 0 <= t < U_len], dtype=np.int64)
            has_tgt = len(tgt) > 0
        else:
            rep_density = (
                sum(1 for t in lookback if t in active_map and U[active_map[t]] > 1e-6)
                / max(1, len(lookback))
            )
            tgt = np.array([active_map[t] for t in target_tokens if t in active_map], dtype=np.int64)
            has_tgt = any(0 <= t < self.V for t in target_tokens)

        p_O = max(0.05, 1.0 - rep_density)

        if has_tgt:
            p_J = float(np.sum(U[tgt])) if len(tgt) > 0 else 0.0
        else:
            p_J = float(np.max(U))

        safe_U = U[U > 1e-300]
        entropy = float(-np.dot(safe_U, np.log(safe_U)))
        max_ent = max(1e-6, math.log(max(2, int(np.sum(U > 1e-12)))))
        p_K = max(0.05, 1.0 - min(1.0, entropy / max_ent))
        p_M = max(0.05, 1.0 - float(np.max(U)) * 0.5)
        p_P = max(0.05, float(np.max(U)))

        raw_vec = project_orthant_hp_plus(np.array([p_O, p_J, p_K, p_M, p_P], dtype=np.float64))
        norm = float(np.linalg.norm(raw_vec))
        target_radius = 1.0 / math.sqrt(float(np.mean(np.diag(self.W_D))))
        if norm > 1e-12:
            return raw_vec * (target_radius / norm)
        return np.full(5, target_radius / math.sqrt(5.0), dtype=np.float64)

    def drift_vector(
        self,
        U: np.ndarray,
        history: List[int],
        target_tokens: Set[int],
        omega_e: float,
        active_map: Optional[Dict[int, int]] = None,
    ) -> np.ndarray:
        """Compute token-level dimensionless drift energy D(v) >= 0."""
        U_len = len(U)
        D = np.zeros(U_len, dtype=np.float64)

        lookback = history[-8:]
        for step_back, tok in enumerate(reversed(lookback)):
            pos = active_map.get(tok, -1) if active_map is not None else (tok if 0 <= tok < U_len else -1)
            if pos >= 0:
                D[pos] += self.w_O * self.rep_penalty * math.exp(-0.4 * step_back)

        if active_map is None:
            tgt = np.array([t for t in target_tokens if 0 <= t < U_len], dtype=np.int64)
            has_tgt = len(tgt) > 0
        else:
            tgt = np.array([active_map[t] for t in target_tokens if t in active_map], dtype=np.int64)
            has_tgt = any(0 <= t < self.V for t in target_tokens)

        if has_tgt:
            off_target = np.ones(U_len, dtype=np.float64)
            if len(tgt) > 0:
                off_target[tgt] = 0.0
            D += self.w_J * self.glob_penalty * off_target
            if len(tgt) > 0:
                D[tgt] = np.maximum(0.0, D[tgt] - self.w_M * 0.4)

        safe_U = np.where(U > 1e-300, U, 1e-300)
        # Positive entropy surprisal normalized to [0, 1+] using global V
        D += self.w_K * np.maximum(0.0, -np.log(safe_U) / max(1.0, math.log(self.V)))

        max_p = float(np.max(U))
        if max_p > 0.0:
            D += self.w_P * (np.abs(U - max_p) / max_p)

        contra_amp = math.exp(self.contradiction_lambda * max(0.0, -omega_e))
        align_relief = math.exp(-0.3 * max(0.0, omega_e))
        return D * contra_amp * align_relief

    def steer(
        self,
        logits: np.ndarray,
        history: Optional[List[int]] = None,
        target_tokens: Optional[Set[int]] = None,
        W_D: Optional[np.ndarray] = None,
        k_D: Optional[float] = None,
    ) -> ActualizerStepResult:
        """
        Execute Stage 3 (Vacuum Brake + Banach T_M) & Stage 4 (Dual-Condition Bifurcation + Ultrafilter Snap).
        Executes Banach updates algebraically exclusively on finite active_idx after FDSA/QCA pruning.
        """
        hist = history or []
        tgts = target_tokens or set()
        W_use = self.W_D if W_D is None else np.asarray(W_D, dtype=np.float64)
        W_half = _matrix_sqrt_spd(W_use)
        k_use = self.k_D if k_D is None else float(k_D)

        arr = np.asarray(logits, dtype=np.float64)
        active_idx = np.where(np.isfinite(arr))[0]
        if len(active_idx) == 0:
            raise ValueError("No finite logits available for actualization.")

        use_sparse = len(active_idx) < self.V
        if use_sparse:
            active_map: Optional[Dict[int, int]] = {int(tok): i for i, tok in enumerate(active_idx)}
            U = self._softmax(arr[active_idx])
        else:
            active_map = None
            U = self._softmax(arr)

        v_t_history: List[float] = []
        w_caus = 1.0
        truth_cost = 0.0
        iters = 0
        bif = check_dual_condition_bifurcation(
            self.prime_coords(U, hist, tgts, active_map=active_map),
            W_use,
            tau_bif=self.tau_bif,
            W_half=W_half,
        )
        omega_e = 0.0

        for it in range(1, self.max_iters + 1):
            iters = it
            alpha = self.prime_coords(U, hist, tgts, active_map=active_map)
            bif = check_dual_condition_bifurcation(
                alpha, W_use, tau_bif=self.tau_bif, W_half=W_half
            )

            # Valuation v_t capped at coupled ceiling v_inf (P3 Thm 6.2)
            raw_v = max(0.0, 1.0 - bif.s_drift) * (0.7 + 0.3 * float(np.max(U)))
            v_t = min(self.v_inf_ceiling, raw_v)
            v_t_history.append(v_t)

            # Event orientation omega_e in [-1, +1]
            omega_e = max(-1.0, min(1.0, 2.0 * v_t - 1.0))

            # Token drift vector + dimensionless Vacuum Brake
            D_vec = self.drift_vector(U, hist, tgts, omega_e, active_map=active_map)
            expected_drift = float(np.dot(U, D_vec))
            w_caus *= math.exp(-expected_drift / max(1.0, self.tau_brake))

            braked = U * np.exp(-D_vec / self.tau_brake)
            b_sum = float(np.sum(braked))
            U_braked = braked / b_sum if b_sum > 1e-300 else U

            # Contractive Banach step T_M(U)
            U_next = k_use * U + (1.0 - k_use) * U_braked
            s_next = float(np.sum(U_next))
            if s_next > 0.0:
                U_next = U_next / s_next

            c_valid = float(np.linalg.norm(U_next - U))
            c_contra = max(0.0, expected_drift * (math.exp(max(0.0, -omega_e)) - 1.0))
            c_friction = expected_drift * 0.1
            truth_cost += c_valid + c_contra + c_friction

            delta_l2 = c_valid
            U = U_next
            if delta_l2 <= self.delta_act and it >= 3:
                break
        else:
            # Haste penalty on iteration budget exhaustion (P5 Thm 6.1)
            truth_cost *= 1.5

        alpha_final = self.prime_coords(U, hist, tgts, active_map=active_map)
        bif_final = check_dual_condition_bifurcation(
            alpha_final, W_use, tau_bif=self.tau_bif, W_half=W_half
        )
        v_final = v_t_history[-1] if v_t_history else 0.0

        # Principal Ultrafilter Snap v* on B_fin gated by Dual-Condition Bifurcation
        local_sel = int(np.argmax(U))
        selected = int(active_idx[local_sel]) if use_sparse else local_sel
        actualized = bool(bif_final.crystallized or (bif_final.pitchfork_safe and float(np.max(U)) > 0.15))

        if use_sparse:
            U_full = np.zeros(self.V, dtype=np.float64)
            U_full[active_idx] = U
        else:
            U_full = U

        return ActualizerStepResult(
            selected_token=selected,
            distribution=U_full,
            alpha_coords=alpha_final,
            bifurcation=bif_final,
            valuation_v_t=v_final,
            v_inf_ceiling=self.v_inf_ceiling,
            omega_e=omega_e,
            w_caus=w_caus,
            truth_cost=truth_cost,
            iterations=iters,
            actualized=actualized,
            v_t_history=v_t_history,
        )
