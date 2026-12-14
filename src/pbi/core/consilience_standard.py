"""
consilience_standard.py — Runtime Core of the Complete Understanding & Epistemic Consilience Standard (v1.3)
=============================================================================================================
Brings Phi_comp mathematics directly into pbi.core as stateful, pickle-safe runtime primitives:
  1. Canonical 11-Question-Operator KKT Blind-Man Substitution Excess Matrix Delta_C(omega_q <- omega_a) > 0
     across all 110 off-diagonal pairs (P5 Thm 3.3 / Consilience Standard Thm 2.1).
  2. Canonical 7x11 P1-P7 Epistemic Co-Operation Partition Matrix (PRIMARY / CO-OP / DELEGATE).
  3. Dual-Level Strict Certification (U_strict) and Continuous Graded Diagnostic (U_graded).
  4. Stateful ConversationConsilienceSession & L4-topic ledger starting strictly at 0/11 fulfilled operators:
       - Per-turn non-compensatory operator coverage C(omega) weighted by Order (P_O), Knowledge (P_K),
         contradiction indicator (chi_contra == 0), and Blind-Man mismatch friction exp(-Delta_C).
       - Pillar 4 Contractive CAKI Stock-Flow ODE (growing cleanly < v_inf = 0.904977 under coherent turns,
         eroding under Corollary 4.1 when chi_contra > 0, and recovering via explicit corrective turns).
       - Live PromotionReadiness diagnostics & missing-operator question prompts for L4 -> L3 graduation.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from pbi.core.caki import compute_v_inf, evaluate_caki, step_stock_ode
from pbi.core.question_ops import CANONICAL_QUESTION_OPS, OP_BY_NAME, QuestionOperatorParser

CANONICAL_OP_NAMES: Tuple[str, ...] = tuple(spec.name for spec in CANONICAL_QUESTION_OPS)
PILLAR_IDS: Tuple[str, ...] = ("P1", "P2", "P3", "P4", "P5", "P6", "P7")

# Canonical 7x11 P1-P7 Epistemic Co-Operation Partition Matrix (Standard v1.3 §4)
P1_P7_COOPERATION_MATRIX: Dict[str, Dict[str, str]] = {
    "What": {"P1": "PRIMARY", "P2": "CO-OP", "P3": "DELEGATE", "P4": "DELEGATE", "P5": "CO-OP", "P6": "CO-OP", "P7": "CO-OP"},
    "Where": {"P1": "DELEGATE", "P2": "PRIMARY", "P3": "CO-OP", "P4": "DELEGATE", "P5": "DELEGATE", "P6": "CO-OP", "P7": "DELEGATE"},
    "Why": {"P1": "PRIMARY", "P2": "DELEGATE", "P3": "CO-OP", "P4": "DELEGATE", "P5": "CO-OP", "P6": "CO-OP", "P7": "DELEGATE"},
    "How": {"P1": "DELEGATE", "P2": "DELEGATE", "P3": "PRIMARY", "P4": "DELEGATE", "P5": "CO-OP", "P6": "CO-OP", "P7": "CO-OP"},
    "Who": {"P1": "CO-OP", "P2": "DELEGATE", "P3": "DELEGATE", "P4": "DELEGATE", "P5": "PRIMARY", "P6": "DELEGATE", "P7": "CO-OP"},
    "When": {"P1": "PRIMARY", "P2": "PRIMARY", "P3": "CO-OP", "P4": "DELEGATE", "P5": "CO-OP", "P6": "CO-OP", "P7": "DELEGATE"},
    "How much": {"P1": "CO-OP", "P2": "CO-OP", "P3": "CO-OP", "P4": "PRIMARY", "P5": "DELEGATE", "P6": "CO-OP", "P7": "CO-OP"},
    "Which": {"P1": "DELEGATE", "P2": "DELEGATE", "P3": "PRIMARY", "P4": "CO-OP", "P5": "CO-OP", "P6": "DELEGATE", "P7": "CO-OP"},
    "Whether/If": {"P1": "CO-OP", "P2": "PRIMARY", "P3": "DELEGATE", "P4": "PRIMARY", "P5": "CO-OP", "P6": "CO-OP", "P7": "DELEGATE"},
    "What if": {"P1": "DELEGATE", "P2": "DELEGATE", "P3": "DELEGATE", "P4": "CO-OP", "P5": "PRIMARY", "P6": "DELEGATE", "P7": "CO-OP"},
    "Should/Ought": {"P1": "CO-OP", "P2": "DELEGATE", "P3": "DELEGATE", "P4": "CO-OP", "P5": "PRIMARY", "P6": "DELEGATE", "P7": "CO-OP"},
}

DEFAULT_OPERATOR_HINTS: Dict[str, str] = {
    "Why": "Causal law / explanation: Why does this mechanism hold?",
    "How much": "Quantitative magnitude / bounds: How much does it measure or scale?",
    "What": "Ontological identity / boundary: What is the core entity or invariant?",
    "Who": "Sovereign agent accountability: Who is responsible for authorizing or owning it?",
    "When": "Temporal phase ordering: When or under what sequence does it activate or hold?",
    "Where": "Domain localization: Where across domains or spaces does this scope apply?",
    "How": "Executable procedure: How does the step-by-step mechanism operate?",
    "Which": "Comparative selection: Which candidate or branch outperforms alternatives?",
    "Whether/If": "Modal falsifiability boundary: Whether/if it holds under edge conditions?",
    "What if": "Counterfactual stress horizon: What if assumptions or inputs shift radically?",
    "Should/Ought": "Normative governance gate: Should/ought this rule be authorized under safety limits?",
}


def solve_kkt_lagrange_mu(w5: np.ndarray, b_energy: float = 11.0) -> float:
    """Solve sum_i ln(1 + w_i / mu) = b_energy uniquely by bisection."""
    if b_energy <= 0.0:
        raise ValueError(f"b_energy must be > 0, got {b_energy}")
    lo, hi = 1e-8, 100.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(np.sum(np.log(1.0 + w5 / mid))) > b_energy:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@functools.lru_cache(maxsize=16)
def _cached_blind_man_matrix(b_energy: float) -> Tuple[np.ndarray, Dict[str, float], Dict[Tuple[str, str], float]]:
    n = len(CANONICAL_QUESTION_OPS)
    weights = np.array([spec.w5_array for spec in CANONICAL_QUESTION_OPS], dtype=np.float64)
    p_star = np.zeros((n, 5), dtype=np.float64)
    for i in range(n):
        w = weights[i]
        mu = solve_kkt_lagrange_mu(w, b_energy)
        p_star[i] = w / (w + mu)
    v_cost = -np.log(p_star)

    delta_c = np.zeros((n, n), dtype=np.float64)
    by_pair: Dict[Tuple[str, str], float] = {}
    for i, sq in enumerate(CANONICAL_QUESTION_OPS):
        base = float(v_cost[i] @ weights[i])
        for j, sa in enumerate(CANONICAL_QUESTION_OPS):
            val = max(0.0, float(v_cost[j] @ weights[i]) - base) if i != j else 0.0
            delta_c[i, j] = val
            by_pair[(sq.name, sa.name)] = val

    off_diag = delta_c[~np.eye(n, dtype=bool)]
    summary = {
        "min_off_diag": float(np.min(off_diag)),
        "mean_off_diag": float(np.mean(off_diag)),
        "max_off_diag": float(np.max(off_diag)),
        "blind_10op_mean": float(np.mean(np.sum(delta_c, axis=0))),
        "positive_pairs": int(np.sum(off_diag > 0.0)),
        "total_off_diag_pairs": int(off_diag.size),
    }
    delta_c.setflags(write=False)
    return delta_c, summary, by_pair


def compute_blind_man_excess_matrix(b_energy: float = 11.0) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Return exact (11x11 Delta_C matrix, summary metrics) matching Consilience Standard v1.3 Thm 2.1.
    Row/Col order strictly follows CANONICAL_QUESTION_OPS.
    """
    delta_c, summary, _ = _cached_blind_man_matrix(float(b_energy))
    return delta_c.copy(), dict(summary)


def blind_man_mismatch_penalty(query_op: str, answer_op: str, b_energy: float = 11.0) -> float:
    """Exact off-diagonal substitution cost Delta_C(omega_q <- omega_a) >= 0."""
    q_norm = QuestionOperatorParser.get_operator(query_op).name
    a_norm = QuestionOperatorParser.get_operator(answer_op).name
    _, _, by_pair = _cached_blind_man_matrix(float(b_energy))
    return float(by_pair[(q_norm, a_norm)])


def verify_cooperation_matrix_invariants() -> bool:
    """Confirm 11/11 PRIMARY ownership closure and inanimate delegation of Who."""
    for op in CANONICAL_OP_NAMES:
        roles = P1_P7_COOPERATION_MATRIX.get(op, {})
        if not any(r == "PRIMARY" for r in roles.values()):
            return False
    return all(P1_P7_COOPERATION_MATRIX["Who"][p] == "DELEGATE" for p in ("P2", "P3", "P4", "P6"))


@dataclass(frozen=True)
class OperatorCertificateRecord:
    operator_name: str
    owning_partner: str
    coverage_score: float
    source: Literal["TURN_VERIFIED", "DELEGATED", "UNFULFILLED"]
    turn_index: Optional[int] = None
    note: str = ""


@dataclass(frozen=True)
class TurnConsilienceRecord:
    turn_index: int
    query: str
    response_text: str
    query_operators: Tuple[str, ...]
    answer_operator: str
    order_score: float
    knowledge_score: float
    chi_contra: float
    blind_man_penalty: float
    operator_coverages: Dict[str, float]
    resolves_prior_contradiction: bool
    caki_after: float
    worker_pid: Optional[int] = None
    rationale: str = ""


@dataclass(frozen=True)
class PromotionReadiness:
    ready: bool
    fulfilled_count: int
    total_operators: int
    missing_operators: List[str]
    weak_operators: Dict[str, float]
    phi_comp_certified: bool
    u_strict: float
    u_graded: float
    active_chi_contra: float
    c_friction: float
    l4_caki: float
    required_l3_caki: float
    caki_dominance_ok: bool
    caki_gap: float
    human_signoff_present: bool
    blockers: List[str]
    suggested_next_questions: List[str]


@dataclass
class ConsilienceEvaluation:
    scope: Literal["active_conversation", "full_11_operators"]
    phi_comp_certified: bool
    full_11op_certified: bool
    u_strict: float
    u_graded: float
    min_coverage: float
    mean_coverage: float
    chi_contra: float
    c_friction: float
    order_score: float
    knowledge_score: float
    fulfilled_count: int
    unfulfilled_operators: List[str]
    conversation_caki: float
    v_inf_ceiling: float
    operator_ledger: Dict[str, OperatorCertificateRecord]
    trace_log: List[str] = field(default_factory=list)


class ConsilienceStandard:
    """Stateless mathematical helper bundling Consilience Standard v1.3 equations & invariants."""

    DEFAULT_TAU_COV = 0.85
    DEFAULT_TAU_ORDER = 0.70
    DEFAULT_TAU_KNOWLEDGE = 0.70
    DEFAULT_EPS_MERCY = 0.025
    DEFAULT_BASE_FRICTION = 0.016
    DEFAULT_DELTA_ACT = 1.0
    DEFAULT_E0_CONTRA = 1.0
    DEFAULT_LAM_CONTRA = 1.5
    DEFAULT_GAMMA_F = 5.0
    DEFAULT_V_INF_7 = compute_v_inf(gamma_dom=0.015, n_eff=7.0)  # 0.9049773755656109

    @staticmethod
    def score_turn_coverage(
        order_score: float,
        knowledge_score: float,
        chi_contra: float,
        blind_man_penalty: float,
        tau_order: float = 0.70,
        tau_knowledge: float = 0.70,
        external_grounded: bool = True,
    ) -> float:
        p_o = max(0.0, min(1.0, float(order_score)))
        p_k = max(0.0, min(1.0, float(knowledge_score)))
        chi = max(0.0, float(chi_contra))
        if (not external_grounded) or chi > 0.0 or p_o < tau_order or p_k < tau_knowledge:
            return 0.0
        cov = math.sqrt(p_o * p_k) * math.exp(-max(0.0, float(blind_man_penalty)))
        return float(max(0.0, min(1.0, cov)))

    @staticmethod
    def compute_dual_utilities(
        coverages: Sequence[float],
        chi_contra: float,
        c_friction: float,
        delta_act: float = 1.0,
        e0_contra: float = 1.0,
        lam_contra: float = 1.5,
        gamma_f: float = 5.0,
    ) -> Tuple[float, float, float, float]:
        if not coverages:
            return 0.0, 0.0, 0.0, 0.0
        c_arr = np.clip(np.asarray(coverages, dtype=np.float64), 0.0, 1.0)
        c_min = float(np.min(c_arr))
        c_mean = float(np.mean(c_arr))
        chi = max(0.0, float(chi_contra))
        fric = max(0.0, float(c_friction))
        ind_zero = 1.0 if chi == 0.0 else 0.0
        u_strict = ind_zero * c_min * math.exp(-fric / max(delta_act, 1e-12))
        denom = 1.0 + e0_contra * (math.exp(lam_contra * chi) - 1.0) + gamma_f * fric
        u_graded = (0.60 * c_mean + 0.40 * c_min) / max(denom, 1e-12)
        return float(u_strict), float(u_graded), c_min, c_mean


class ConversationConsilienceSession:
    """
    Stateful dynamic evaluator for both:
      - Simple multi-turn conversations (scope='active_conversation'), and
      - Entire L4 knowledge topics targeting L4 -> L3 promotion (scope='full_11_operators').

    Every session starts strictly at 0/11 operators fulfilled (zero static fallback).
    Each operator Q_omega must be earned either by a validated conversation/evidence turn
    or an explicit topic-specific PartnerDelegationCertificate.
    """

    def __init__(
        self,
        topic_id: str = "default",
        tau_cov: float = ConsilienceStandard.DEFAULT_TAU_COV,
        tau_order: float = ConsilienceStandard.DEFAULT_TAU_ORDER,
        tau_knowledge: float = ConsilienceStandard.DEFAULT_TAU_KNOWLEDGE,
        eps_mercy: float = ConsilienceStandard.DEFAULT_EPS_MERCY,
        base_friction: float = ConsilienceStandard.DEFAULT_BASE_FRICTION,
        delta_act: float = ConsilienceStandard.DEFAULT_DELTA_ACT,
        e0_contra: float = ConsilienceStandard.DEFAULT_E0_CONTRA,
        lam_contra: float = ConsilienceStandard.DEFAULT_LAM_CONTRA,
        gamma_f: float = ConsilienceStandard.DEFAULT_GAMMA_F,
        i_cap: float = 1000.0,
        i_scale: float = 260.0,
        k_d: float = 0.42,
        gamma_ssot: float = 0.015,
        n_pillars: float = 7.0,
        initial_i_nc: float = 65.0,
    ) -> None:
        self.topic_id = str(topic_id)
        self.tau_cov = float(tau_cov)
        self.tau_order = float(tau_order)
        self.tau_knowledge = float(tau_knowledge)
        self.eps_mercy = float(eps_mercy)
        self.base_friction = float(base_friction)
        self.delta_act = float(delta_act)
        self.e0_contra = float(e0_contra)
        self.lam_contra = float(lam_contra)
        self.gamma_f = float(gamma_f)

        self.i_cap = float(i_cap)
        self.i_scale = float(i_scale)
        self.k_d = float(k_d)
        self.gamma_ssot = float(gamma_ssot)
        self.n_pillars = float(n_pillars)
        self.v_inf_ceiling = compute_v_inf(self.gamma_ssot, self.n_pillars)

        self.i_nc = float(initial_i_nc)
        self.current_caki = self._eval_caki_snapshot(order_score=1.0, c_mean=0.0, friction=self.base_friction)

        # Strictly 0/11 fulfilled at initialization
        self.operator_ledger: Dict[str, OperatorCertificateRecord] = {
            name: OperatorCertificateRecord(
                operator_name=name,
                owning_partner="",
                coverage_score=0.0,
                source="UNFULFILLED",
                turn_index=None,
                note="Awaiting validated turn or explicit delegation certificate.",
            )
            for name in CANONICAL_OP_NAMES
        }
        self.turns: List[TurnConsilienceRecord] = []
        self.active_contradictions: Dict[int, float] = {}
        self.recent_bm_penalties: List[float] = []
        self.queried_operators: List[str] = []

    def _eval_caki_snapshot(self, order_score: float, c_mean: float, friction: float) -> float:
        rho = 0.42 + 0.55 * max(0.0, min(1.0, float(c_mean)))
        sigma = max(0.03, 0.25 * (1.0 - max(0.0, min(1.0, float(order_score)))))
        s_drift = 0.02 + max(0.0, float(friction))
        state = evaluate_caki(
            I_nc=self.i_nc,
            I_scale=self.i_scale,
            k_D=self.k_d,
            rho_nc=rho,
            sigma=sigma,
            s_drift=s_drift,
            delta_act=self.delta_act,
            gamma_dom=self.gamma_ssot,
            n_eff=self.n_pillars,
        )
        return float(min(state.caki, self.v_inf_ceiling - 1e-7))

    def register_delegation(
        self,
        operator_name: str,
        owning_partner: str,
        coverage_score: float = 1.0,
        note: str = "",
    ) -> OperatorCertificateRecord:
        op = QuestionOperatorParser.get_operator(operator_name).name
        cov = max(0.0, min(1.0, float(coverage_score)))
        rec = OperatorCertificateRecord(
            operator_name=op,
            owning_partner=str(owning_partner),
            coverage_score=cov,
            source="DELEGATED",
            turn_index=None,
            note=note or "Explicit topic-specific delegation certificate.",
        )
        self.operator_ledger[op] = rec
        # Advance small verification stock only proportional to explicit delegation weight
        c_arr_11 = [r.coverage_score for r in self.operator_ledger.values()]
        c_mean_11 = float(np.mean(c_arr_11))
        self.current_caki = self._eval_caki_snapshot(
            order_score=self.turns[-1].order_score if self.turns else 1.0,
            c_mean=c_mean_11,
            friction=self.current_c_friction(),
        )
        return rec

    def current_c_friction(self) -> float:
        if not self.recent_bm_penalties:
            return float(self.base_friction)
        window = self.recent_bm_penalties[-8:]
        return float(self.base_friction + float(np.mean(window)))

    def fulfilled_operators(self) -> List[str]:
        return [
            name
            for name in CANONICAL_OP_NAMES
            if self.operator_ledger[name].source != "UNFULFILLED"
            and self.operator_ledger[name].coverage_score >= self.tau_cov
        ]

    def missing_operators(self) -> List[str]:
        fulfilled = set(self.fulfilled_operators())
        return [name for name in CANONICAL_OP_NAMES if name not in fulfilled]

    def record_turn(
        self,
        query: str,
        response_text: str,
        query_operators: Sequence[str],
        answer_operator: str,
        order_score: float,
        knowledge_score: float,
        chi_contra: float,
        resolves_prior_contradiction: bool = False,
        external_grounded: bool = True,
        worker_pid: Optional[int] = None,
        rationale: str = "",
    ) -> TurnConsilienceRecord:
        turn_idx = len(self.turns) + 1
        q_ops: Tuple[str, ...] = tuple(
            QuestionOperatorParser.get_operator(op).name for op in (query_operators or ("What",))
        )
        a_op = QuestionOperatorParser.get_operator(answer_operator).name
        p_o = max(0.0, min(1.0, float(order_score)))
        p_k = max(0.0, min(1.0, float(knowledge_score)))
        chi = max(0.0, float(chi_contra))

        for qn in q_ops:
            if qn not in self.queried_operators:
                self.queried_operators.append(qn)

        if (
            resolves_prior_contradiction
            and chi == 0.0
            and p_o >= self.tau_order
            and p_k >= self.tau_knowledge
            and external_grounded
        ):
            self.active_contradictions.clear()

        if chi > 0.0:
            self.active_contradictions[turn_idx] = chi
            # Penalize previously touched operators matching these query ops under contradiction
            for qn in q_ops:
                existing = self.operator_ledger[qn]
                if existing.source == "TURN_VERIFIED":
                    penalized_cov = existing.coverage_score * math.exp(-self.lam_contra * chi)
                    self.operator_ledger[qn] = OperatorCertificateRecord(
                        operator_name=qn,
                        owning_partner=existing.owning_partner,
                        coverage_score=float(penalized_cov),
                        source="TURN_VERIFIED" if penalized_cov > 0.0 else "UNFULFILLED",
                        turn_index=turn_idx,
                        note=f"Penalized by turn {turn_idx} contradiction (chi={chi:.3f}).",
                    )

        op_covs: Dict[str, float] = {}
        bm_penalties_turn: List[float] = []
        for qn in q_ops:
            bm = blind_man_mismatch_penalty(qn, a_op)
            bm_penalties_turn.append(bm)
            cov = ConsilienceStandard.score_turn_coverage(
                order_score=p_o,
                knowledge_score=p_k,
                chi_contra=chi,
                blind_man_penalty=bm,
                tau_order=self.tau_order,
                tau_knowledge=self.tau_knowledge,
                external_grounded=external_grounded,
            )
            op_covs[qn] = cov
            if cov > 0.0:
                existing = self.operator_ledger[qn]
                if cov >= existing.coverage_score or existing.source == "UNFULFILLED":
                    self.operator_ledger[qn] = OperatorCertificateRecord(
                        operator_name=qn,
                        owning_partner=f"P7:Turn_{turn_idx}",
                        coverage_score=cov,
                        source="TURN_VERIFIED",
                        turn_index=turn_idx,
                        note=f"Verified live (P_O={p_o:.3f}, P_K={p_k:.3f}, bm={bm:.5f}).",
                    )

        mean_turn_bm = float(np.mean(bm_penalties_turn)) if bm_penalties_turn else 0.0
        self.recent_bm_penalties.append(mean_turn_bm)

        # Pillar 4 Contractive CAKI Stock-Flow ODE step (with Corollary 4.1 contradiction erosion)
        active_chi = float(sum(self.active_contradictions.values()))
        c_arr_11 = [self.operator_ledger[n].coverage_score for n in CANONICAL_OP_NAMES]
        c_mean_11 = float(np.mean(c_arr_11))
        c_min_11 = float(np.min(c_arr_11))
        turn_quality = math.sqrt(p_o * p_k)

        if active_chi == 0.0 and chi == 0.0 and p_o >= self.tau_order and p_k >= self.tau_knowledge and external_grounded:
            i_dot = 210.0 * (0.55 * c_mean_11 + 0.45 * max(c_min_11, 0.40 * turn_quality))
        else:
            i_dot = 0.0

        for _ in range(4):
            self.i_nc = step_stock_ode(
                I_nc=self.i_nc,
                I_cap=self.i_cap,
                I_dot_valid=i_dot,
                chi_contra=active_chi,
                gamma_erode=0.22,
                lam_contra=self.lam_contra,
                dt=0.35,
            )

        friction = self.current_c_friction()
        self.current_caki = self._eval_caki_snapshot(order_score=p_o, c_mean=c_mean_11, friction=friction)

        rec = TurnConsilienceRecord(
            turn_index=turn_idx,
            query=query,
            response_text=response_text,
            query_operators=q_ops,
            answer_operator=a_op,
            order_score=p_o,
            knowledge_score=p_k,
            chi_contra=chi,
            blind_man_penalty=mean_turn_bm,
            operator_coverages=op_covs,
            resolves_prior_contradiction=resolves_prior_contradiction,
            caki_after=self.current_caki,
            worker_pid=worker_pid,
            rationale=rationale,
        )
        self.turns.append(rec)
        return rec

    def evaluate(
        self,
        scope: Literal["active_conversation", "full_11_operators"] = "full_11_operators",
    ) -> ConsilienceEvaluation:
        active_chi = float(sum(self.active_contradictions.values()))
        friction = self.current_c_friction()
        fulfilled = self.fulfilled_operators()
        unfulfilled = self.missing_operators()
        last_o = self.turns[-1].order_score if self.turns else 1.0
        last_k = self.turns[-1].knowledge_score if self.turns else 1.0

        all_11_covs = [self.operator_ledger[n].coverage_score for n in CANONICAL_OP_NAMES]
        u_str_11, _, min_11, _ = ConsilienceStandard.compute_dual_utilities(
            all_11_covs, active_chi, friction, self.delta_act, self.e0_contra, self.lam_contra, self.gamma_f
        )
        full_11_ok = bool(
            (active_chi == 0.0)
            and (min_11 >= self.tau_cov)
            and (friction <= self.eps_mercy)
            and (len(fulfilled) == len(CANONICAL_OP_NAMES))
            and (last_o >= self.tau_order)
            and (last_k >= self.tau_knowledge)
            and (u_str_11 > 0.0)
        )

        if scope == "active_conversation":
            active_names: List[str] = list(dict.fromkeys(self.queried_operators))
            for n in CANONICAL_OP_NAMES:
                if self.operator_ledger[n].source != "UNFULFILLED" and n not in active_names:
                    active_names.append(n)
            target_covs = [self.operator_ledger[n].coverage_score for n in active_names] if active_names else []
        else:
            target_covs = all_11_covs

        u_strict, u_graded, min_cov, mean_cov = ConsilienceStandard.compute_dual_utilities(
            target_covs, active_chi, friction, self.delta_act, self.e0_contra, self.lam_contra, self.gamma_f
        )
        certified = bool(
            (len(target_covs) > 0)
            and (active_chi == 0.0)
            and (min_cov >= self.tau_cov)
            and (friction <= self.eps_mercy)
            and (last_o >= self.tau_order)
            and (last_k >= self.tau_knowledge)
        )
        if scope == "full_11_operators":
            certified = full_11_ok

        trace: List[str] = []
        for n in CANONICAL_OP_NAMES:
            rec = self.operator_ledger[n]
            trace.append(
                f"[{rec.source}] {n:12s} | C={rec.coverage_score:.3f}"
                + (f" | {rec.owning_partner}" if rec.owning_partner else "")
            )

        return ConsilienceEvaluation(
            scope=scope,
            phi_comp_certified=certified,
            full_11op_certified=full_11_ok,
            u_strict=u_strict,
            u_graded=u_graded,
            min_coverage=min_cov,
            mean_coverage=mean_cov,
            chi_contra=active_chi,
            c_friction=friction,
            order_score=last_o,
            knowledge_score=last_k,
            fulfilled_count=len(fulfilled),
            unfulfilled_operators=unfulfilled,
            conversation_caki=self.current_caki,
            v_inf_ceiling=self.v_inf_ceiling,
            operator_ledger=dict(self.operator_ledger),
            trace_log=trace,
        )

    def check_l4_promotion_readiness(
        self,
        l3_reference_caki: Optional[float] = None,
        l3_caki_floor: float = 0.75,
        branch_caki: Optional[float] = None,
        branch_def_omega: float = 0.0,
        human_signoff_present: bool = False,
    ) -> PromotionReadiness:
        ev = self.evaluate(scope="full_11_operators")
        req_caki = float(l3_reference_caki) if l3_reference_caki is not None else float(l3_caki_floor)
        eff_l4_caki = float(branch_caki) if branch_caki is not None else ev.conversation_caki
        caki_gap = eff_l4_caki - req_caki
        caki_ok = eff_l4_caki > req_caki

        missing = list(ev.unfulfilled_operators)
        weak = {
            name: rec.coverage_score
            for name, rec in ev.operator_ledger.items()
            if rec.source != "UNFULFILLED" and rec.coverage_score < self.tau_cov
        }

        blockers: List[str] = []
        if missing:
            blockers.append(f"Incomplete operators ({ev.fulfilled_count}/11): missing {missing}.")
        if weak:
            blockers.append(f"Sub-threshold operator coverage (< {self.tau_cov:.2f}): {weak}.")
        if ev.chi_contra > 0.0:
            blockers.append(f"Unresolved contradiction active (chi_contra={ev.chi_contra:.4f} > 0).")
        if ev.c_friction > self.eps_mercy:
            blockers.append(f"Blind-Man interface friction {ev.c_friction:.4f} exceeds eps_mercy={self.eps_mercy:.4f}.")
        if ev.order_score < self.tau_order:
            blockers.append(f"Latest Order score P_O={ev.order_score:.3f} < {self.tau_order:.2f}.")
        if ev.knowledge_score < self.tau_knowledge:
            blockers.append(f"Latest Knowledge score P_K={ev.knowledge_score:.3f} < {self.tau_knowledge:.2f}.")
        if not caki_ok:
            ref_lbl = f"L3 anchor ({req_caki:.4f})" if l3_reference_caki is not None else f"L3 floor ({req_caki:.4f})"
            blockers.append(f"L4 CAKI ({eff_l4_caki:.4f}) must strictly exceed {ref_lbl}.")
        if branch_def_omega > 0.10:
            blockers.append(f"Structural defect def_omega={branch_def_omega:.4f} exceeds 0.10 limit.")
        if not human_signoff_present:
            blockers.append("Hard Sovereignty gate: human_signoff_present=True is required for L4 -> L3 promotion.")

        suggestions = [
            f"{op}: {DEFAULT_OPERATOR_HINTS.get(op, 'Provide verified evidence for this Question Operator.')}"
            for op in missing
        ]
        ready = (
            ev.full_11op_certified
            and not missing
            and not weak
            and caki_ok
            and (branch_def_omega <= 0.10)
            and bool(human_signoff_present)
        )
        return PromotionReadiness(
            ready=ready,
            fulfilled_count=ev.fulfilled_count,
            total_operators=len(CANONICAL_OP_NAMES),
            missing_operators=missing,
            weak_operators=weak,
            phi_comp_certified=ev.full_11op_certified,
            u_strict=ev.u_strict,
            u_graded=ev.u_graded,
            active_chi_contra=ev.chi_contra,
            c_friction=ev.c_friction,
            l4_caki=eff_l4_caki,
            required_l3_caki=req_caki,
            caki_dominance_ok=caki_ok,
            caki_gap=caki_gap,
            human_signoff_present=bool(human_signoff_present),
            blockers=blockers,
            suggested_next_questions=suggestions,
        )
