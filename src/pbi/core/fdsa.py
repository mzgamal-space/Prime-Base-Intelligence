"""
fdsa.py — Stage 1: Fractal Deduction Search Algorithm (FDSA) Pre-Inference Pruner
==================================================================================
Refactored onto Pillar 3 v6.0 & Pillar 4 v4.0:
  - Canonical 5-Prime index order [O, J, K, M, P]
  - Pillar 3 Theorem 5.3 Horizontal Isomorphic Anchoring phi decoding (W_D, k_D)
    from ReferenceDomain library (including exact B_cost^(tgt) pullback helper)
  - Hutchinson IFS Hausdorff dimension D_H = ln(N) / ln(1 / k_D) (P3 Thm 5.1)
  - Efficiency Triangle Knowledge-amortization relaxation & Moral Triangle gates
    (Anti-Repetition / Anti-Deception / Anti-Bias Gini guard)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from pbi.core.primes import PRIME_ORDER


@dataclass(frozen=True)
class ReferenceDomain:
    """
    Verified reference domain profile used for Horizontal Isomorphic Anchoring (phi).
    profile is strictly ordered [O, J, K, M, P] and sums to 1.0.
    """

    name: str
    profile: Tuple[float, float, float, float, float]  # [O, J, K, M, P]
    k_D: float
    omega_e_ref: float = 0.5
    description: str = ""

    def __post_init__(self) -> None:
        if not (0.0 < self.k_D < 1.0):
            raise ValueError(f"k_D must be in (0, 1), got {self.k_D}")
        if not (-1.0 <= self.omega_e_ref <= 1.0):
            raise ValueError(f"omega_e_ref must be in [-1, 1], got {self.omega_e_ref}")
        if len(self.profile) != 5 or abs(sum(self.profile) - 1.0) > 1e-6:
            raise ValueError(f"profile must have 5 components in [O,J,K,M,P] summing to 1.0; got {self.profile}")

    @property
    def balance_tensor_W_D(self) -> np.ndarray:
        """
        Orthant-admissible Domain Balance Tensor W_D = diag(5 * profile) > 0,
        so equilibrium |R_D*> = W_D^{-1/2} |R*> stays strictly inside H_P^+.
        """
        w = 5.0 * np.maximum(np.asarray(self.profile, dtype=np.float64), 1e-4)
        return np.diag(w)


# Canonical [O, J, K, M, P] Reference Domain Library
DEFAULT_REFERENCE_LIBRARY: Tuple[ReferenceDomain, ...] = (
    ReferenceDomain(
        name="Resistor_Equilibrium",
        profile=(0.38, 0.30, 0.12, 0.10, 0.10),
        k_D=0.35,
        omega_e_ref=0.80,
        description="Kirchhoff equilibrium: constraint-satisfaction, code & logic.",
    ),
    ReferenceDomain(
        name="Fermat_Least_Time",
        profile=(0.56, 0.12, 0.12, 0.10, 0.10),
        k_D=0.45,
        omega_e_ref=0.90,
        description="Fermat optics: shortest-path proofs and planning.",
    ),
    ReferenceDomain(
        name="Cellular_Homeostasis",
        profile=(0.18, 0.20, 0.22, 0.30, 0.10),
        k_D=0.50,
        omega_e_ref=0.60,
        description="Biological homeostasis: adaptive synthesis & creative exploration.",
    ),
    ReferenceDomain(
        name="Scientific_Fact_Verification",
        profile=(0.24, 0.44, 0.14, 0.12, 0.06),
        k_D=0.33,
        omega_e_ref=0.92,
        description="High-Justice anti-deception verification & scientific proofs.",
    ),
    ReferenceDomain(
        name="Knowledge_Retrieval_Anchor",
        profile=(0.15, 0.20, 0.40, 0.15, 0.10),
        k_D=0.42,
        omega_e_ref=0.75,
        description="High-Knowledge retrieval & epistemic compression.",
    ),
    ReferenceDomain(
        name="Anti_Repetition_Order",
        profile=(0.50, 0.20, 0.10, 0.10, 0.10),
        k_D=0.30,
        omega_e_ref=0.80,
        description="Strict Order anchor suppressing repetition loops.",
    ),
    ReferenceDomain(
        name="Balanced_Causal_Attractor",
        profile=(0.20, 0.25, 0.25, 0.20, 0.10),
        k_D=0.42,
        omega_e_ref=0.70,
        description="Balanced multi-step reasoning & causal planning.",
    ),
)

CONTEXT_PROFILES: Dict[str, Tuple[float, float, float, float, float]] = {
    "logical_coding": (0.40, 0.30, 0.12, 0.10, 0.08),
    "math_proof":     (0.32, 0.38, 0.14, 0.08, 0.08),
    "factual_qa":     (0.18, 0.26, 0.36, 0.12, 0.08),
    "creative":       (0.16, 0.18, 0.24, 0.30, 0.12),
    "safety_ethics":  (0.20, 0.28, 0.22, 0.16, 0.14),
}


@dataclass
class FDSAResult:
    pruned_logits: np.ndarray
    active_mask: np.ndarray
    active_count: int
    vocab_size: int
    pruning_ratio: float
    anchor_domain: ReferenceDomain
    similarity: float
    k_D: float
    D_H: float
    W_D: np.ndarray
    prime_weights: Dict[str, float]


def verify_isomorphic_pullback(
    B_cost_D: np.ndarray,
    D_D_star: np.ndarray,
    J_D: np.ndarray,
    c_D: float,
    Psi_phi: np.ndarray,
    M_phi: np.ndarray,
    gamma_phi: float,
    c_tgt: float,
) -> float:
    """
    P3 Theorem 5.3 Horizontal Isomorphic Anchoring phi exact pullback identity:
      B_tgt_direct == (c_tgt / c_D) * gamma_phi * Psi_phi^T B_cost_D Psi_phi
    Returns max absolute matrix discrepancy (< 1e-12 for valid isomorphism).
    """
    D_tgt_star = gamma_phi * (M_phi.T @ D_D_star @ M_phi)
    J_tgt = np.linalg.solve(M_phi, J_D @ Psi_phi)
    B_tgt_direct = c_tgt * (J_tgt.T @ D_tgt_star @ J_tgt)
    B_tgt_pullback = (c_tgt / c_D) * gamma_phi * (Psi_phi.T @ B_cost_D @ Psi_phi)
    return float(np.max(np.abs(B_tgt_direct - B_tgt_pullback)))


class VectorizedFDSAPruner:
    """
    Stage 1 Vectorized FDSA Pre-Inference Pruner.
    Performs Isomorphic Anchoring (phi), IFS Dimensional Truncation (D_H),
    Efficiency-Triangle amortization, and Moral-Triangle logit gating.
    """

    def __init__(
        self,
        vocab_size: int,
        library: Optional[Tuple[ReferenceDomain, ...]] = None,
        omega_e_anchor_bonus: float = 0.20,
        complexity_scale: float = 1.5,
        moral_gate_enabled: bool = True,
        stealing_penalty: float = 2.0,
        lying_penalty: float = 1.5,
        lying_relief: float = 0.25,
        bias_gini_threshold: float = 0.88,
        min_active_tokens: int = 8,
    ) -> None:
        self.V = int(vocab_size)
        self.library = library or DEFAULT_REFERENCE_LIBRARY
        self.omega_e_anchor_bonus = float(omega_e_anchor_bonus)
        self.complexity_scale = float(complexity_scale)
        self.moral_gate_enabled = bool(moral_gate_enabled)
        self.stealing_penalty = float(stealing_penalty)
        self.lying_penalty = float(lying_penalty)
        self.lying_relief = float(lying_relief)
        self.bias_gini_threshold = float(bias_gini_threshold)
        self.min_active_tokens = int(min(min_active_tokens, vocab_size))

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def isomorphic_anchor(
        self,
        query_profile: np.ndarray,
        query_omega_e: float = 0.5,
    ) -> Tuple[ReferenceDomain, float]:
        """P3 Thm 5.3 Horizontal Isomorphic Anchoring phi over ReferenceDomain library."""
        q = np.asarray(query_profile, dtype=np.float64)
        best_dom = self.library[0]
        best_score = -1.0
        for dom in self.library:
            sim = self._cosine(q, np.asarray(dom.profile, dtype=np.float64))
            same_sign = 1.0 if (query_omega_e * dom.omega_e_ref >= 0.0) else 0.0
            score = sim * (1.0 + self.omega_e_anchor_bonus * same_sign)
            if score > best_score:
                best_score = score
                best_dom = dom
        return best_dom, float(best_score)

    @staticmethod
    def fractal_dimension(n_active: int, k_D: float) -> float:
        """P3 Thm 5.1: D_H = ln(N) / ln(1 / k_D)."""
        n = max(2, int(n_active))
        return float(math.log(n) / math.log(1.0 / k_D))

    @staticmethod
    def _gini(probs: np.ndarray) -> float:
        x = np.sort(np.maximum(probs, 0.0))
        n = len(x)
        s = float(np.sum(x))
        if n == 0 or s <= 0.0:
            return 0.0
        idx = np.arange(1, n + 1, dtype=np.float64)
        return float((2.0 * np.sum(idx * x)) / (n * s) - (n + 1.0) / n)

    def prune(
        self,
        logits: np.ndarray,
        query_profile: Optional[np.ndarray] = None,
        context_type: str = "logical_coding",
        history: Optional[List[int]] = None,
        grammar_allowed: Optional[Set[int]] = None,
        semantic_targets: Optional[Set[int]] = None,
        query_omega_e: float = 0.5,
    ) -> FDSAResult:
        """
        Execute Stage 1 pruning over logits of shape (V,).
        Returns FDSAResult containing masked logits, decoded W_D, k_D, D_H, and prime_weights.
        """
        raw = np.asarray(logits, dtype=np.float64).copy()
        if raw.shape != (self.V,):
            raise ValueError(f"Expected logits shape ({self.V},), got {raw.shape}")

        q_prof = (
            np.asarray(query_profile, dtype=np.float64)
            if query_profile is not None
            else np.asarray(CONTEXT_PROFILES.get(context_type, CONTEXT_PROFILES["logical_coding"]), dtype=np.float64)
        )
        dom, sim = self.isomorphic_anchor(q_prof, query_omega_e=query_omega_e)
        D_H = self.fractal_dimension(self.V, dom.k_D)

        # Phase 2: Adaptive Complexity Threshold relative to peak logit
        finite_mask = np.isfinite(raw)
        if not np.any(finite_mask):
            raise ValueError("All logits are non-finite.")
        centered = raw - np.max(raw[finite_mask])
        std_c = float(np.std(centered[finite_mask])) + 1e-6
        # Efficiency-triangle threshold relaxation proportional to (1 - k_D)
        cutoff = -min(D_H * self.complexity_scale, max(1.25, 1.65 * std_c)) * (1.0 + 0.15 * (1.0 - dom.k_D))
        active_mask = finite_mask & (centered >= cutoff)

        # Grammar gate (hard structural transition constraint)
        if grammar_allowed:
            gram_mask = np.zeros(self.V, dtype=bool)
            valid_g = [t for t in grammar_allowed if 0 <= t < self.V]
            if valid_g:
                gram_mask[valid_g] = True
                active_mask &= gram_mask

        # Safety floor: keep top min_active_tokens finite (or grammar-allowed) tokens if cutoff was too strict
        cycle_tokens: Set[int] = set()
        if self.moral_gate_enabled and history:
            recent = history[-32:]
            if len(history) >= 2:
                prev2, prev1 = history[-2], history[-1]
                for i in range(len(recent) - 2):
                    if recent[i] == prev2 and recent[i + 1] == prev1:
                        cycle_tokens.add(recent[i + 2])
            if history[-12:].count(history[-1]) >= 2:
                prev1 = history[-1]
                for i in range(len(recent) - 1):
                    if recent[i] == prev1:
                        cycle_tokens.add(recent[i + 1])

        non_cycle_active = int(np.sum(active_mask)) - sum(
            1 for t in cycle_tokens if 0 <= t < self.V and active_mask[t]
        )
        if int(np.sum(active_mask)) < self.min_active_tokens or (cycle_tokens and non_cycle_active < self.min_active_tokens):
            pool_mask = finite_mask.copy()
            if grammar_allowed:
                gram_mask = np.zeros(self.V, dtype=bool)
                valid_g = [t for t in grammar_allowed if 0 <= t < self.V]
                if valid_g:
                    gram_mask[valid_g] = True
                    pool_mask &= gram_mask
            if cycle_tokens:
                for t in cycle_tokens:
                    if 0 <= t < self.V:
                        pool_mask[t] = False
            cand_idx = np.where(pool_mask)[0]
            if len(cand_idx) > 0:
                k_keep = min(len(cand_idx), self.min_active_tokens)
                top_local = cand_idx[np.argsort(-raw[cand_idx])[:k_keep]]
                active_mask[top_local] = True

        pruned = np.where(active_mask, raw, -np.inf)

        # Phase 3: Moral Triangle gates on surviving active tokens
        if self.moral_gate_enabled:
            # 1. Anti-Repetition (Stealing) + Order-Prime Anti-Cycle Gate
            if history:
                act_vals_pre = pruned[active_mask]
                logit_span = float(np.max(act_vals_pre) - np.min(act_vals_pre)) if len(act_vals_pre) > 1 else 0.0
                cycle_penalty = max(self.stealing_penalty * 2.5, logit_span + 1.0)
                for step_back, tok in enumerate(reversed(history[-8:])):
                    if 0 <= tok < self.V and active_mask[tok]:
                        pruned[tok] -= self.stealing_penalty * math.exp(-0.35 * step_back)
                for tok in cycle_tokens:
                    if 0 <= tok < self.V and active_mask[tok]:
                        pruned[tok] -= cycle_penalty

            # 2. Anti-Deception (Lying): reward semantic targets, penalize off-target surviving tokens
            if semantic_targets:
                valid_tgt = [t for t in semantic_targets if 0 <= t < self.V and active_mask[t]]
                if valid_tgt:
                    tgt_mask = np.zeros(self.V, dtype=bool)
                    tgt_mask[valid_tgt] = True
                    pruned[tgt_mask] += self.lying_relief
                    off_mask = active_mask & (~tgt_mask)
                    pruned[off_mask] -= self.lying_penalty

            # 3. Anti-Bias Gini diversity guard on active distribution
            act_vals = pruned[active_mask]
            shifted = act_vals - np.max(act_vals)
            probs_act = np.exp(shifted)
            probs_act /= np.sum(probs_act)
            if len(probs_act) >= 4 and self._gini(probs_act) > self.bias_gini_threshold:
                pruned[active_mask] = np.mean(act_vals) + 0.75 * (act_vals - np.mean(act_vals))

        active_count = int(np.sum(active_mask))
        pruning_ratio = 1.0 - (active_count / float(self.V))
        prime_weights = {name: float(val) for name, val in zip(PRIME_ORDER, dom.profile)}

        return FDSAResult(
            pruned_logits=pruned,
            active_mask=active_mask,
            active_count=active_count,
            vocab_size=self.V,
            pruning_ratio=pruning_ratio,
            anchor_domain=dom,
            similarity=sim,
            k_D=dom.k_D,
            D_H=D_H,
            W_D=dom.balance_tensor_W_D,
            prime_weights=prime_weights,
        )
