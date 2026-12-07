"""
branching.py — Living-Knowledge Branching Engine (PCS v6 §12 + P-19/P-20 + Theorem D)
====================================================================================
Implements:
  1. Immutable L0-L3 Canonical Anchors + versioned child branches (never overwrite parents)
  2. P-20 Capability-Indexed, Co-Existence-Floored Maturity Function alpha_b(CAKI_b)
       alpha_b = delta_coexist + (1 - delta_coexist) * clamp((CAKI_b - thresh)/(CAKI_canon - thresh), 0, 1)
     with Justice-fallback when no canonical exists
  3. P-19 Co-Existence Conflict-Zone Floor Router (Corollary 1d):
       eps_conflict = 0.05 * lam_L
       If |C_a - C_b| >= eps_conflict -> pure argmin C_inf
       Else -> share(i) = alpha_i / (alpha_i + alpha_j) >= delta_coexist / (1 + delta_coexist) > 0
       Logs expected excess cost bounded by eps_conflict (LR-3 transparent telemetry)
  4. 3-Condition Phase-Transition Gate (CAKI >= 0.90*CAKI_canon, Def < Def_canon, C_inf < C_canon)
  5. Theorem D Evolutionary Resolution:
       On persistent stalemate (stalemate_cycles >= N_stalemate), invokes Creativity Gamma_crea
       (OpenCI) under Delta C_inf <= delta_M, arbitrated by Wisdom (Lemma W):
         P_hat_D(SC_c) >= max(P_hat_D(SC_a), P_hat_D(SC_b))  AND  C_inf(SC_c) < min(C_a, C_b)
  6. L4 -> L3 -> L2 upward discovery propagation & CAKI_total < 1 - k_min invariant (LR-4)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

from pbi.core.primes import PrimeVector
from pbi.knowledge.mce import KnowledgeLayer


class BranchStatus(str, Enum):
    CANDIDATE = "CANDIDATE"
    ACTIVE = "ACTIVE"
    CANONICAL = "CANONICAL"
    SYNTHESIZED = "SYNTHESIZED"
    ARCHIVED = "ARCHIVED"


@dataclass
class KnowledgeBranch:
    branch_id: str
    domain: str
    layer: KnowledgeLayer
    parent_id: Optional[str]
    version: int
    caki: float
    def_omega: float
    c_inf: float
    prime_vector: PrimeVector
    status: BranchStatus = BranchStatus.ACTIVE
    stalemate_cycles: int = 0
    cooldown_remaining: int = 0
    contradiction_with_parent: bool = False
    mce_ids: List[str] = field(default_factory=list)
    summary: str = ""

    def __post_init__(self) -> None:
        if not (0.0 <= self.caki < 1.0):
            raise ValueError(f"Branch CAKI must lie in [0, 1), got {self.caki}")
        if self.def_omega < 0.0 or self.c_inf < 0.0:
            raise ValueError("def_omega and c_inf must be non-negative.")

    @property
    def p_hat_D(self) -> float:
        return self.prime_vector.leontief_compliance()


@dataclass(frozen=True)
class RoutingDecision:
    branch_a_id: str
    branch_b_id: str
    in_conflict_zone: bool
    cost_diff: float
    eps_conflict: float
    share_a: float
    share_b: float
    alpha_a: float
    alpha_b: float
    expected_excess_cost: float
    selected_branch_id: str


@dataclass(frozen=True)
class TheoremDResult:
    triggered: bool
    admitted: bool
    synthesized_branch: Optional[KnowledgeBranch]
    delta_c_ok: bool
    wisdom_ok: bool
    reason: str


def compute_branch_maturity(
    caki_b: float,
    caki_canonical: Optional[float],
    threshold_branch: float = 0.60,
    delta_coexist: float = 0.20,
) -> float:
    """
    P-20 Capability-Indexed, Co-Existence-Floored Maturity Function alpha_b in [delta_coexist, 1.0].
    Falls back to delta_coexist (Justice-fallback) if no canonical exists or denom <= 0.
    """
    if not (0.0 < delta_coexist < 1.0):
        raise ValueError("delta_coexist must lie in (0, 1).")
    if caki_canonical is None or caki_canonical <= threshold_branch + 1e-12:
        return float(delta_coexist)
    ratio = (float(caki_b) - float(threshold_branch)) / (float(caki_canonical) - float(threshold_branch))
    clamped = max(0.0, min(1.0, ratio))
    return float(delta_coexist + (1.0 - delta_coexist) * clamped)


class LivingKnowledgePool:
    """
    Manages versioned L0-L4 branches, P-19 conflict-zone routing, P-20 maturity,
    3-condition Gödel phase transitions, and Theorem D Creativity-Wisdom synthesis.
    """

    def __init__(
        self,
        threshold_branch: float = 0.60,
        delta_coexist: float = 0.20,
        lam_L: float = 0.45,
        n_stalemate: int = 500,
        delta_M: float = 0.05,
        k_min: float = 1e-3,
    ) -> None:
        self.threshold_branch = float(threshold_branch)
        self.delta_coexist = float(delta_coexist)
        self.lam_L = float(lam_L)
        self.eps_conflict = 0.05 * self.lam_L
        self.n_stalemate = int(n_stalemate)
        self.delta_M = float(delta_M)
        self.k_min = float(k_min)
        self.branches: Dict[str, KnowledgeBranch] = {}

    def register_canonical(self, branch: KnowledgeBranch) -> None:
        if branch.branch_id in self.branches:
            raise PermissionError(f"Immutable anchor '{branch.branch_id}' already exists; spawn a child branch.")
        branch.status = BranchStatus.CANONICAL
        self.branches[branch.branch_id] = branch

    def create_branch(
        self,
        branch_id: str,
        parent_id: str,
        caki: float,
        def_omega: float,
        c_inf: float,
        prime_vector: PrimeVector,
        layer: Optional[KnowledgeLayer] = None,
        contradiction_with_parent: bool = False,
        summary: str = "",
    ) -> KnowledgeBranch:
        """Create a new versioned branch extending parent without mutating parent."""
        if parent_id not in self.branches:
            raise KeyError(f"Parent branch '{parent_id}' not found.")
        if branch_id in self.branches:
            raise ValueError(f"Branch '{branch_id}' already exists.")
        parent = self.branches[parent_id]
        if caki < self.threshold_branch:
            raise ValueError(
                f"Branch admission requires CAKI >= threshold_branch ({self.threshold_branch}); got {caki}"
            )
        if contradiction_with_parent:
            raise ValueError("Branch admission rejected: global contradiction with parent anchor.")

        child = KnowledgeBranch(
            branch_id=branch_id,
            domain=parent.domain,
            layer=layer if layer is not None else parent.layer,
            parent_id=parent_id,
            version=parent.version + 1,
            caki=caki,
            def_omega=def_omega,
            c_inf=c_inf,
            prime_vector=prime_vector,
            status=BranchStatus.ACTIVE,
            summary=summary,
        )
        self.branches[branch_id] = child
        return child

    def get_canonical_for_domain(self, domain: str) -> Optional[KnowledgeBranch]:
        cands = [b for b in self.branches.values() if b.domain == domain and b.status == BranchStatus.CANONICAL]
        if not cands:
            return None
        return max(cands, key=lambda b: b.caki)

    def branch_maturity(self, branch_id: str) -> float:
        b = self.branches[branch_id]
        canon = self.get_canonical_for_domain(b.domain)
        c_canon = canon.caki if canon is not None else None
        return compute_branch_maturity(
            caki_b=b.caki,
            caki_canonical=c_canon,
            threshold_branch=self.threshold_branch,
            delta_coexist=self.delta_coexist,
        )

    def route_query(
        self,
        branch_a_id: str,
        branch_b_id: str,
        c_inf_a: Optional[float] = None,
        c_inf_b: Optional[float] = None,
        deterministic_pick: bool = True,
    ) -> RoutingDecision:
        """
        P-19 Conflict-Zone Co-Existence Floor Router (Corollary 1d).
        Guarantees share(i) >= delta_coexist / (1 + delta_coexist) > 0 inside conflict zone.
        """
        ba = self.branches[branch_a_id]
        bb = self.branches[branch_b_id]
        ca = ba.c_inf if c_inf_a is None else float(c_inf_a)
        cb = bb.c_inf if c_inf_b is None else float(c_inf_b)
        diff = abs(ca - cb)

        alpha_a = self.branch_maturity(branch_a_id)
        alpha_b = self.branch_maturity(branch_b_id)

        if diff >= self.eps_conflict:
            in_zone = False
            if ca <= cb:
                share_a, share_b = 1.0, 0.0
                sel = branch_a_id
            else:
                share_a, share_b = 0.0, 1.0
                sel = branch_b_id
            excess = 0.0
        else:
            in_zone = True
            total_alpha = alpha_a + alpha_b
            share_a = alpha_a / total_alpha
            share_b = alpha_b / total_alpha
            ba.stalemate_cycles += 1
            bb.stalemate_cycles += 1
            if ba.cooldown_remaining > 0:
                ba.cooldown_remaining -= 1
            if bb.cooldown_remaining > 0:
                bb.cooldown_remaining -= 1

            # Expected excess cost relative to pure argmin (bounded by eps_conflict, LR-3)
            min_c = min(ca, cb)
            expected_c = share_a * ca + share_b * cb
            excess = max(0.0, expected_c - min_c)
            sel = branch_a_id if (share_a >= share_b if deterministic_pick else True) else branch_b_id

        return RoutingDecision(
            branch_a_id=branch_a_id,
            branch_b_id=branch_b_id,
            in_conflict_zone=in_zone,
            cost_diff=diff,
            eps_conflict=self.eps_conflict,
            share_a=share_a,
            share_b=share_b,
            alpha_a=alpha_a,
            alpha_b=alpha_b,
            expected_excess_cost=excess,
            selected_branch_id=sel,
        )

    def check_phase_transition(self, branch_id: str, canonical_id: str) -> bool:
        """
        3-Condition Gödel Phase-Transition Gate (PCS §11.5):
          CAKI(SC_d') >= 0.90 * CAKI(SC_d) AND Def(SC_d') < Def(SC_d) AND C_inf(SC_d') < C_inf(SC_d).
        """
        b = self.branches[branch_id]
        c = self.branches[canonical_id]
        return bool(
            (b.caki >= 0.90 * c.caki)
            and (b.def_omega < c.def_omega)
            and (b.c_inf < c.c_inf)
        )

    def promote_branch(self, branch_id: str, target_layer: Optional[KnowledgeLayer] = None) -> bool:
        """
        L4 -> L3 -> L2 upward propagation protocol & canonical promotion.
        """
        b = self.branches[branch_id]
        canon = self.get_canonical_for_domain(b.domain)
        if target_layer is not None and target_layer < b.layer:
            # Upward layer propagation requires cross-domain CAKI >= 0.72 and low Def
            if b.caki >= 0.72 and b.def_omega <= 0.10:
                b.layer = target_layer
        if canon is None:
            if b.caki >= 0.72:
                b.status = BranchStatus.CANONICAL
                return True
            return False
        if self.check_phase_transition(branch_id, canon.branch_id):
            canon.status = BranchStatus.ARCHIVED
            b.status = BranchStatus.CANONICAL
            return True
        return False

    def attempt_theorem_d_synthesis(
        self,
        branch_a_id: str,
        branch_b_id: str,
        synthesized_id: str,
        synthesizer_fn: Optional[Callable[[KnowledgeBranch, KnowledgeBranch], KnowledgeBranch]] = None,
        cooldown_steps: int = 25,
    ) -> TheoremDResult:
        """
        Theorem D (P-19/P-20 Co-Existence Resolution):
          Triggers on persistent stalemate (stalemate_cycles >= N_stalemate).
          Invokes Creativity Gamma_crea (subject to Delta C_inf <= delta_M) and
          arbitrates via Wisdom (Lemma W):
            P_hat_D(SC_c) >= max(P_hat_D(SC_a), P_hat_D(SC_b))  AND  C_inf(SC_c) < min(C_a, C_b).
        """
        ba = self.branches[branch_a_id]
        bb = self.branches[branch_b_id]
        if min(ba.stalemate_cycles, bb.stalemate_cycles) < self.n_stalemate:
            return TheoremDResult(
                triggered=False,
                admitted=False,
                synthesized_branch=None,
                delta_c_ok=False,
                wisdom_ok=False,
                reason="Stalemate threshold not yet reached.",
            )
        if ba.cooldown_remaining > 0 or bb.cooldown_remaining > 0:
            return TheoremDResult(
                triggered=False,
                admitted=False,
                synthesized_branch=None,
                delta_c_ok=False,
                wisdom_ok=False,
                reason="Mercy cooldown active.",
            )

        if synthesizer_fn is not None:
            cand = synthesizer_fn(ba, bb)
        else:
            # Default Gamma_crea synthesis: upper-envelope Prime merge + reduced contradiction defect
            pa = ba.prime_vector.to_array()
            pb = bb.prime_vector.to_array()
            merged_p = np.maximum(pa, pb)
            # Creativity-Wisdom lift when parents complement one another
            merged_p = np.minimum(0.995, merged_p + 0.02 * (1.0 - merged_p))
            pv = PrimeVector.from_array(merged_p)
            cand_c_inf = min(ba.c_inf, bb.c_inf) * 0.85
            cand = KnowledgeBranch(
                branch_id=synthesized_id,
                domain=ba.domain,
                layer=min(ba.layer, bb.layer),
                parent_id=ba.branch_id,
                version=max(ba.version, bb.version) + 1,
                caki=min(0.999, max(ba.caki, bb.caki) + 0.04 * (1.0 - max(ba.caki, bb.caki))),
                def_omega=min(ba.def_omega, bb.def_omega) * 0.70,
                c_inf=cand_c_inf,
                prime_vector=pv,
                status=BranchStatus.SYNTHESIZED,
                summary=f"Theorem D synthesis of {ba.branch_id} + {bb.branch_id}",
            )

        delta_c_ok = (cand.c_inf - min(ba.c_inf, bb.c_inf)) <= self.delta_M
        wisdom_ok = (cand.p_hat_D >= max(ba.p_hat_D, bb.p_hat_D)) and (cand.c_inf < min(ba.c_inf, bb.c_inf))

        if delta_c_ok and wisdom_ok:
            cand.status = BranchStatus.SYNTHESIZED
            self.branches[cand.branch_id] = cand
            ba.stalemate_cycles = 0
            bb.stalemate_cycles = 0
            return TheoremDResult(
                triggered=True,
                admitted=True,
                synthesized_branch=cand,
                delta_c_ok=True,
                wisdom_ok=True,
                reason="Theorem D synthesis admitted under Lemma W.",
            )

        ba.cooldown_remaining = cooldown_steps
        bb.cooldown_remaining = cooldown_steps
        return TheoremDResult(
            triggered=True,
            admitted=False,
            synthesized_branch=cand,
            delta_c_ok=delta_c_ok,
            wisdom_ok=wisdom_ok,
            reason="Synthesis failed Lemma W / delta_M gate; Mercy cooldown applied.",
        )

    def compute_total_caki(self) -> float:
        """
        Aggregate library CAKI_total strictly bounded below 1 - k_min (LR-4 verified):
          Convex combination of canonical anchors + maturity-weighted branches.
        """
        active = [b for b in self.branches.values() if b.status != BranchStatus.ARCHIVED]
        if not active:
            return 0.0
        weights: List[float] = []
        terms: List[float] = []
        for b in active:
            if b.status == BranchStatus.CANONICAL:
                weights.append(1.0)
                terms.append(b.caki)
            else:
                alpha_b = self.branch_maturity(b.branch_id)
                weights.append(alpha_b)
                terms.append(b.caki * alpha_b)
        w_sum = sum(weights)
        total = sum(w * t for w, t in zip(weights, terms)) / max(w_sum, 1e-12)
        return float(min(total, 1.0 - self.k_min - 1e-9))


# Needed for default synthesis array math
import numpy as np  # noqa: E402
