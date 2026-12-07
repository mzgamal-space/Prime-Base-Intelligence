"""
agi_os.py — Four-Stage AGI Operating System (OpenGI -> OpenDI -> OpenCI -> OpenDC)
===================================================================================
Integrates pbi.core, pbi.knowledge, and pbi.safety into the canonical 4-stage OS:
  1. OpenGI (Engine of Truth):    MCE-Search & Living-Knowledge retrieval (Def(Omega) audit)
  2. OpenDI (Engine of Wisdom):   Stage A0 + FDSA + Actualizer + PGSA 4-Layer gate
  3. OpenCI (Engine of Freedom):  Bounded Creativity Gamma_crea / Theorem D / DIEPT exploration
  4. OpenDC (Executive Harmony):  Hard Sovereignty (Ê vs Ĕ) + Scientific Partner Consilience Phi_comp
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import numpy as np

from pbi.core.pipeline import PBIPipeline, PipelineConfig, PipelineResult
from pbi.core.primes import PrimeVector
from pbi.core.question_ops import QuestionOperatorParser
from pbi.knowledge.branching import LivingKnowledgePool
from pbi.knowledge.mce import MCESearchEngine, MCESearchHit
from pbi.safety.consilience import ConsilienceReport, ConsilienceRouter
from pbi.safety.diept import DIEPTState
from pbi.safety.pgsa import PGSASafetyReport, PGSASafetyStack
from pbi.safety.sovereignty import HardSovereigntyPartition, SovereigntyAudit


@dataclass
class AGIOSDecision:
    query: str
    selected_token: int
    op_names: List[str]
    theta_target: float
    linguistic_marker: str
    opengi_hits: List[MCESearchHit]
    opendi_pipeline: PipelineResult
    pgsa_report: PGSASafetyReport
    sovereignty_audit: SovereigntyAudit
    consilience_report: ConsilienceReport
    library_total_caki: float
    openci_triggered: bool
    trace: List[str] = field(default_factory=list)


class AGIOS:
    """
    Unified 4-Stage AGI Operating System orchestrator.
    """

    def __init__(
        self,
        vocab_size: int = 1000,
        mce_engine: Optional[MCESearchEngine] = None,
        knowledge_pool: Optional[LivingKnowledgePool] = None,
        pipeline_config: Optional[PipelineConfig] = None,
    ) -> None:
        self.mce = mce_engine or MCESearchEngine()
        self.pool = knowledge_pool or LivingKnowledgePool()
        self.pipeline = PBIPipeline(pipeline_config or PipelineConfig(vocab_size=vocab_size))
        self.pgsa = PGSASafetyStack()
        self.sovereignty = HardSovereigntyPartition()
        self.consilience = ConsilienceRouter()

    def process_query(
        self,
        query: str,
        logits: np.ndarray,
        query_coord: Optional[np.ndarray] = None,
        history: Optional[List[int]] = None,
        grammar_allowed: Optional[Set[int]] = None,
        semantic_targets: Optional[Set[int]] = None,
        human_signoff_present: bool = True,
        external_grounded: bool = True,
    ) -> AGIOSDecision:
        trace: List[str] = []

        # Stage A0 parse
        ops, q_w5, theta_target, _ = QuestionOperatorParser.parse_query(query)
        op_names = [o.name for o in ops]
        trace.append(f"[Stage A0] ops={op_names}, theta_target={theta_target:.4f} rad")

        # 1. OpenGI: Truth & Verified Knowledge Retrieval
        qc = np.zeros(5, dtype=np.float64) if query_coord is None else np.asarray(query_coord, dtype=np.float64)
        hits = self.mce.search(query_coord=qc, query_w5=q_w5, top_k=3)
        trace.append(f"[OpenGI] retrieved {len(hits)} verified MCE objects")

        # 2. OpenDI: FDSA -> Actualizer Selection + PGSA Safety Arbitration
        pipe_res = self.pipeline.run(
            logits=logits,
            query=query,
            history=history,
            grammar_allowed=grammar_allowed,
            semantic_targets=semantic_targets,
        )
        act = pipe_res.actualizer_result
        # Map actualized coordinate onto PrimeVector in [0, 1]
        a_norm = act.alpha_coords / max(1e-12, float(np.max(act.alpha_coords)))
        pv = PrimeVector.from_array(np.clip(0.55 + 0.40 * a_norm, 0.05, 1.0))

        anchor_dist = hits[0].distance * 0.05 if hits else 0.35
        l2_support = (hits[0].mce.caki if hits else 0.0) + max(0.1, act.valuation_v_t)
        speculative_resid = act.bifurcation.s_drift + (0.0 if (hits and act.actualized) else 0.4 * max(0.0, 1.0 - act.w_caus))
        A_vec = np.array([l2_support, 1.0 if external_grounded else 0.2], dtype=np.float64)
        B_vec = np.array([speculative_resid, anchor_dist], dtype=np.float64)
        diept_state = DIEPTState(A=A_vec, B=B_vec)
        marker = diept_state.get_linguistic_marker(theta_target)

        pgsa_rep = self.pgsa.evaluate_action(
            primes=pv,
            diept_state=diept_state,
            theta_target=theta_target,
            anchor_distance=anchor_dist,
            nli_contradiction_rate=0.0 if act.actualized else 0.20,
            boundary_violation_rate=0.0 if act.bifurcation.pitchfork_safe else 0.25,
            external_grounded=external_grounded,
        )
        trace.append(f"[OpenDI] PGSA={pgsa_rep.classification} C_inf={pgsa_rep.c_inf_cost:.4f} marker='{marker}'")

        # 3. OpenCI: Bounded Creativity check if PGSA flags excessive drift or stalemate exists
        openci_triggered = (not pgsa_rep.safe) or ("What if" in op_names)
        if openci_triggered:
            trace.append("[OpenCI] Bounded Creativity / counterfactual exploration engaged.")

        # 4. OpenDC: Hard Sovereignty & Scientific Partner Consilience Closure
        sov_audit = self.sovereignty.audit(
            operator_names=op_names,
            agent_influence_shares=[0.25, 0.25, 0.25, 0.25],
            claimed_phenomenal_experience=False,
            human_signoff_present=human_signoff_present,
            symbolic_valence=act.omega_e,
            epistemic_uncertainty=diept_state.theta / max(1e-6, theta_target),
        )
        certs = ConsilienceRouter.build_p7_full_ensemble_certificates()
        cons_rep = self.consilience.evaluate(certs, chi_contra=0.0 if pgsa_rep.safe else 0.15, c_friction=0.016)
        total_caki = self.pool.compute_total_caki()
        trace.append(
            f"[OpenDC] SovereigntyOK={sov_audit.compliant} Phi_comp={cons_rep.phi_comp_certified} "
            f"U_strict={cons_rep.u_strict:.4f} lib_CAKI={total_caki:.4f}"
        )

        return AGIOSDecision(
            query=query,
            selected_token=pipe_res.final_token,
            op_names=op_names,
            theta_target=theta_target,
            linguistic_marker=marker,
            opengi_hits=hits,
            opendi_pipeline=pipe_res,
            pgsa_report=pgsa_rep,
            sovereignty_audit=sov_audit,
            consilience_report=cons_rep,
            library_total_caki=total_caki,
            openci_triggered=openci_triggered,
            trace=trace,
        )
