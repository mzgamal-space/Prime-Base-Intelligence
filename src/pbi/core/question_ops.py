"""
question_ops.py — Stage A0: Engineering Instantiation of Pillar 5's 11 Question Operators
=========================================================================================
Imports all 11 canonical Question Operators Q_omega verbatim from Pillar 5 v4.1
(Def 3.1, Thms 3.1-3.4) in canonical [O, J, K, M, P] index order:
  Why, How much, What, Who, When, Where, How, Which, Whether/If, What if, Should/Ought

Maps each operator to:
  - 5D Prime profile w5 in [O, J, K, M, P]
  - 3-term Delta_JDC weights lam3 = (lam_R, lam_L, lam_D) with margin >= 0.05
  - Cognitive Epistemic Aperture alpha_omega = atan2(lambda_M, lambda_J) -> DIEPT theta_target
  - Domain Lens Switch_omega for MCE-Search & FDSA anchoring
"""

from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class QuestionOperatorSpec:
    name: str
    primary_primes: str
    domain_lens: str
    w5: Tuple[float, float, float, float, float]  # [O, J, K, M, P]

    @property
    def w5_array(self) -> np.ndarray:
        return np.array(self.w5, dtype=np.float64)

    @property
    def lam3(self) -> Tuple[float, float, float]:
        """Surjective coarse-graining onto (lam_R, lam_L, lam_D)."""
        return (self.w5[0], self.w5[1] + self.w5[2], self.w5[3] + self.w5[4])

    @property
    def jdc_margin(self) -> float:
        lr, ll, ld = self.lam3
        return float(ll - max(lr, ld))

    @property
    def alpha_rad(self) -> float:
        """Epistemic aperture alpha_omega = atan2(lambda_M, lambda_J) == DIEPT theta_target."""
        return float(math.atan2(self.w5[3], self.w5[1]))

    @property
    def alpha_deg(self) -> float:
        return float(math.degrees(self.alpha_rad))

    @property
    def theta_target(self) -> float:
        """P7 Ch 4 calibration: DIEPT theta_target := alpha_omega."""
        return self.alpha_rad


# Canonical 11 operators ordered strictly as in Pillar 5 v4.1 validate_pillar5_consciousness.py
CANONICAL_QUESTION_OPS: Tuple[QuestionOperatorSpec, ...] = (
    QuestionOperatorSpec("Why",          "J",   "Causal_Law",        (0.17, 0.56, 0.16, 0.05, 0.06)),
    QuestionOperatorSpec("How much",     "K",   "Metric_Bounds",     (0.18, 0.25, 0.36, 0.04, 0.17)),
    QuestionOperatorSpec("What",         "O+K", "Intrinsic_Identity",(0.31, 0.23, 0.26, 0.06, 0.14)),
    QuestionOperatorSpec("Who",          "P+J", "Agent_Sovereignty", (0.12, 0.34, 0.15, 0.10, 0.29)),
    QuestionOperatorSpec("When",         "K+J", "Temporal_Phase",    (0.19, 0.30, 0.28, 0.10, 0.13)),
    QuestionOperatorSpec("Where",        "O+K", "Domain_Locator",    (0.30, 0.22, 0.23, 0.08, 0.17)),
    QuestionOperatorSpec("How",          "P+O", "Execution_Mechanism",(0.24, 0.23, 0.21, 0.10, 0.22)),
    QuestionOperatorSpec("Which",        "J+M", "Selection_Choice",  (0.20, 0.31, 0.16, 0.21, 0.12)),
    QuestionOperatorSpec("Whether/If",   "M",   "Modal_Horizon",     (0.13, 0.26, 0.20, 0.28, 0.13)),
    QuestionOperatorSpec("What if",      "KxM", "OpenCI_Counterfactual",(0.11, 0.18, 0.29, 0.29, 0.13)),
    QuestionOperatorSpec("Should/Ought", "W",   "Normative_Ethics",  (0.20, 0.26, 0.22, 0.16, 0.16)),
)

OP_BY_NAME: Dict[str, QuestionOperatorSpec] = {op.name.lower(): op for op in CANONICAL_QUESTION_OPS}

_KEYWORD_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Why", ("why", "cause", "because", "reason", "explain why")),
    ("How much", ("how much", "how many", "measure", "quantify", "magnitude", "count")),
    ("What if", ("what if", "suppose", "counterfactual", "imagine if", "hypothetical")),
    ("Whether/If", ("whether", "is it true", "does it hold", "if and only if", "verify if")),
    ("Should/Ought", ("should", "ought", "ethical", "moral", "safe to", "must we")),
    ("Who", ("who", "which agent", "whose", "person", "responsible")),
    ("When", ("when", "how long", "timeline", "before", "after", "epoch")),
    ("Where", ("where", "location", "domain", "in what space", "coordinate")),
    ("How", ("how", "mechanism", "algorithm", "steps to", "implement")),
    ("Which", ("which", "choose", "select between", "prefer", "compare")),
    ("What", ("what", "define", "identity", "meaning of")),
)

_COMPILED_KEYWORD_PATTERNS: Tuple[Tuple[QuestionOperatorSpec, Tuple[re.Pattern[str], ...]], ...] = tuple(
    (
        OP_BY_NAME[op_name.lower()],
        tuple(re.compile(r"\b" + re.escape(pat) + r"\b") for pat in pats),
    )
    for op_name, pats in _KEYWORD_PATTERNS
)


@functools.lru_cache(maxsize=256)
def _parse_query_cached(
    q_norm: str,
) -> Tuple[Tuple[QuestionOperatorSpec, ...], Tuple[float, ...], float, str]:
    matched: List[QuestionOperatorSpec] = []
    remaining = q_norm
    for spec, compiled_pats in _COMPILED_KEYWORD_PATTERNS:
        for pat_re in compiled_pats:
            if pat_re.search(remaining):
                if spec not in matched:
                    matched.append(spec)
                remaining = pat_re.sub(" ", remaining)
                break
    if not matched:
        matched = [OP_BY_NAME["what"]]

    if len(matched) == 1:
        w5 = matched[0].w5_array
    else:
        rest = np.mean([m.w5_array for m in matched[1:]], axis=0)
        w5 = 0.65 * matched[0].w5_array + 0.35 * rest
        w5 = w5 / np.sum(w5)

    theta_target = float(math.atan2(w5[3], w5[1]))
    w5_tup = tuple(float(x) for x in w5)
    return tuple(matched), w5_tup, theta_target, matched[0].domain_lens


class QuestionOperatorParser:
    """
    Stage A0 Pre-Processor:
      Maps single or compound natural-language queries onto the 11 canonical Q_omega
      operators, producing Delta_JDC-compliant weights, domain lens, and DIEPT theta_target.
    """

    @staticmethod
    def get_operator(name: str) -> QuestionOperatorSpec:
        key = name.strip().lower()
        alias = {
            "whether": "whether/if",
            "if": "whether/if",
            "should": "should/ought",
            "ought": "should/ought",
        }
        key = alias.get(key, key)
        if key not in OP_BY_NAME:
            raise KeyError(f"Unknown Question Operator '{name}'. Valid: {[o.name for o in CANONICAL_QUESTION_OPS]}")
        return OP_BY_NAME[key]

    @classmethod
    def parse_query(cls, query_text: str) -> Tuple[List[QuestionOperatorSpec], np.ndarray, float, str]:
        """
        Parse natural-language query into:
          (matched_operators, blended_w5, blended_theta_target, primary_domain_lens).
        Defaults gracefully to 'What' if no explicit interrogative token appears.
        """
        matched_tup, w5_tup, theta_target, lens = _parse_query_cached(query_text.strip().lower())
        return list(matched_tup), np.array(w5_tup, dtype=np.float64), theta_target, lens


def compute_pareto_excess_matrix(b_energy: float = 11.0, n_candidates: int = 500, seed: int = 2026) -> np.ndarray:
    """
    Reproduce Pillar 5 Theorem 3.3 / Consilience Standard Theorem 1:
    Solves KKT Lagrange Pareto profiles across 11 Question Operators and returns
    the 11x11 off-diagonal substitution excess matrix Delta C(omega_q <- omega_a) > 0.
    """
    rng = np.random.default_rng(seed)

    def solve_mu(w5_vec: np.ndarray, b_val: float) -> float:
        lo, hi = 1e-8, 100.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if float(np.sum(np.log(1.0 + w5_vec / mid))) > b_val:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    P_pool = np.zeros((n_candidates, 5), dtype=np.float64)
    for k, spec in enumerate(CANONICAL_QUESTION_OPS):
        w5 = spec.w5_array
        P_pool[k] = w5 / (w5 + solve_mu(w5, b_energy))
    for r in range(11, n_candidates):
        w_rnd = rng.dirichlet(np.ones(5) * 1.4)
        P_pool[r] = w_rnd / (w_rnd + solve_mu(w_rnd, float(rng.uniform(5.0, b_energy * 0.99))))
    V_pool = -np.log(P_pool)

    winners = [int(np.argmin(V_pool @ spec.w5_array)) for spec in CANONICAL_QUESTION_OPS]
    delta_c = np.zeros((11, 11), dtype=np.float64)
    for q_idx, spec_q in enumerate(CANONICAL_QUESTION_OPS):
        w_q = spec_q.w5_array
        base_c = float(V_pool[winners[q_idx]] @ w_q)
        for a_idx in range(11):
            delta_c[q_idx, a_idx] = float(V_pool[winners[a_idx]] @ w_q) - base_c
    return delta_c
