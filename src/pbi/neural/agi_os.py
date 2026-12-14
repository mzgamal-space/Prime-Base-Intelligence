"""
agi_os.py — Four-Stage AGI Operating System (OpenCI Collect -> [OpenDI Calculate || BG OpenGI Check/Compare] -> OpenDC Decide)
=============================================================================================================================
Integrates pbi.core, pbi.knowledge, and pbi.safety into the canonical 4-stage division of labor:
  1. OpenCI (Collect Data):              Stage A0 Question Ops, query context, L0-L3 MCE & L4 branch evidence retrieval
  2. OpenDI (Calculate - Foreground):    FDSA -> [QCA] -> Actualizer, PrimeVector, DIEPT & PGSA cost calculations
  3. OpenGI (Check & Compare - BG Proc): Separate background OS process running ConsilienceLLMJudge (Order P_O,
                                         Knowledge P_K, Contradiction chi_contra, and 11x11 Blind-Man comparison)
                                         concurrently while OpenDI calculates in the foreground
  4. OpenDC (Decide When & How Update):  Joins OpenDI + OpenGI, enforces Hard Sovereignty (Ê vs Ĕ), and decides
                                         whether to update Conversation, update L4, hold/quarantine, or promote L4 -> L3
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Set, Tuple

import numpy as np

from pbi.core.consilience_standard import ConversationConsilienceSession, PromotionReadiness
from pbi.core.pipeline import PBIPipeline, PipelineConfig, PipelineResult
from pbi.core.primes import PrimeVector
from pbi.core.question_ops import QuestionOperatorParser
from pbi.knowledge.branching import LivingKnowledgePool
from pbi.knowledge.mce import KnowledgeLayer, MCESearchEngine, MCESearchHit
from pbi.safety.consilience import (
    BackgroundConsilienceExecutor,
    ConsilienceLLMJudge,
    ConsilienceReport,
    ConsilienceRouter,
    JudgeScore,
    JudgeTurnPayload,
    JudgeWorkerConfig,
)
from pbi.safety.diept import DIEPTState
from pbi.safety.pgsa import PGSASafetyReport, PGSASafetyStack
from pbi.safety.sovereignty import HardSovereigntyPartition, SovereigntyAudit


@dataclass(frozen=True)
class OpenCIDataCollection:
    """Stage 1 (OpenCI): Collected query context, prior turns, MCE L0-L3 anchors, and topic evidence."""

    query: str
    effective_response: str
    query_operators: Tuple[str, ...]
    theta_target: float
    external_grounded: bool
    mce_hits: List[MCESearchHit]
    mce_anchors: Tuple[str, ...]
    prior_turns: Tuple[Tuple[str, str], ...]
    mode: Literal["simple_conversation", "l4_topic"]
    l4_branch_id: Optional[str] = None
    collect_ms: float = 0.0


@dataclass(frozen=True)
class OpenDCUpdateDecision:
    """Stage 4 (OpenDC): Executive decision specifying WHEN and HOW to update memory/state."""

    action: Literal[
        "QUARANTINE_CONTRADICTION_OR_DEFECT",
        "RESOLVE_PRIOR_CONTRADICTION",
        "UPDATE_CONVERSATION_SESSION",
        "UPDATE_L4_TOPIC_BRANCH",
        "HOLD_L3_FOR_HUMAN_SIGNOFF",
        "PROMOTE_L4_TO_L3_ANCHOR",
        "PENDING_BACKGROUND_OPENGI",
    ]
    should_update_memory: bool
    should_promote_l4_to_l3: bool
    promoted_l4_to_l3: bool
    target_layer: str
    reason: str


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
    openci_collection: Optional[OpenCIDataCollection] = None
    opendc_decision: Optional[OpenDCUpdateDecision] = None
    promotion_readiness: Optional[PromotionReadiness] = None
    background_worker_pid: Optional[int] = None
    background_timing_ms: Dict[str, float] = field(default_factory=dict)
    stage_sequence: Tuple[str, ...] = (
        "1_OpenCI_Collect",
        "2_OpenDI_Calculate || 3_OpenGI_BG_CheckCompare",
        "4_OpenDC_Decide_Update",
    )


class AGIOS:
    """
    Unified 4-Stage AGI Operating System orchestrator:
      OpenCI (Collect) -> [OpenDI (Calculate) || Separate-Process OpenGI (Check & Compare)] -> OpenDC (Decide Update).
    """

    def __init__(
        self,
        vocab_size: int = 1000,
        mce_engine: Optional[MCESearchEngine] = None,
        knowledge_pool: Optional[LivingKnowledgePool] = None,
        pipeline_config: Optional[PipelineConfig] = None,
        judge_worker_config: Optional[JudgeWorkerConfig] = None,
        judge: Optional[ConsilienceLLMJudge] = None,
        executor_backend: Literal["process", "thread", "auto"] = "process",
        strict_live_judge: bool = True,
        allow_offline_mock: bool = False,
    ) -> None:
        self.mce = mce_engine or MCESearchEngine()
        self.pool = knowledge_pool or LivingKnowledgePool(mce_engine=self.mce)
        if self.pool.mce_engine is None:
            self.pool.mce_engine = self.mce
        self.pipeline = PBIPipeline(pipeline_config or PipelineConfig(vocab_size=vocab_size))
        self.pgsa = PGSASafetyStack()
        self.sovereignty = HardSovereigntyPartition()
        self.consilience = ConsilienceRouter()
        self.strict_live_judge = bool(strict_live_judge)
        self.allow_offline_mock = bool(allow_offline_mock)

        self.sessions: Dict[str, ConversationConsilienceSession] = {}
        self._state_lock = threading.RLock()
        self._pending_futures: List[Future] = []

        self.bg_consilience = BackgroundConsilienceExecutor(
            worker_config=judge_worker_config,
            inline_judge=judge,
            backend_mode=executor_backend,
            strict_live_judge=strict_live_judge,
            allow_offline_mock=allow_offline_mock,
        )

    def get_session(
        self,
        session_id: str = "default",
        l4_branch_id: Optional[str] = None,
    ) -> ConversationConsilienceSession:
        with self._state_lock:
            if l4_branch_id is not None:
                return self.pool.get_or_create_topic_session(l4_branch_id)
            if session_id not in self.sessions:
                self.sessions[session_id] = ConversationConsilienceSession(topic_id=session_id)
            return self.sessions[session_id]

    def flush_background(self, timeout_s: float = 120.0) -> None:
        """Await any non-blocking background OpenGI check-and-compare tasks."""
        with self._state_lock:
            futures = list(self._pending_futures)
            self._pending_futures.clear()
        for fut in futures:
            fut.result(timeout=timeout_s)

    def close(self) -> None:
        try:
            self.flush_background(timeout_s=30.0)
        except Exception:
            pass
        self.bg_consilience.shutdown(wait=False)

    def _apply_judge_verdict_and_decide(
        self,
        session: ConversationConsilienceSession,
        payload: JudgeTurnPayload,
        judge_score: JudgeScore,
        extra_chi_contra: float,
        l4_branch_id: Optional[str],
        scope: Literal["active_conversation", "full_11_operators"],
        human_signoff_present: bool,
        auto_promote_l4: bool,
    ) -> Tuple[ConsilienceReport, PromotionReadiness, OpenDCUpdateDecision]:
        with self._state_lock:
            eff_chi = float(judge_score.chi_contra) + max(0.0, float(extra_chi_contra))
            turn_rec = session.record_turn(
                query=payload.query,
                response_text=payload.response_text,
                query_operators=payload.query_operators,
                answer_operator=judge_score.answer_operator,
                order_score=judge_score.order_score,
                knowledge_score=judge_score.knowledge_score,
                chi_contra=eff_chi,
                resolves_prior_contradiction=judge_score.resolves_prior_contradiction,
                external_grounded=payload.external_grounded,
                worker_pid=judge_score.worker_pid,
                rationale=judge_score.rationale,
            )

            l3_ref_caki: Optional[float] = None
            branch_caki: Optional[float] = None
            branch_def_omega = 0.0
            if l4_branch_id is not None and l4_branch_id in self.pool.branches:
                branch = self.pool.update_l4_branch_from_session(l4_branch_id, session=session)
                branch_caki = branch.caki
                branch_def_omega = branch.def_omega
                ref_l3 = self.pool.get_l3_reference_branch(branch.domain, exclude_branch_id=l4_branch_id)
                l3_ref_caki = ref_l3.caki if ref_l3 is not None else None

            ev = session.evaluate(scope=scope)
            readiness = session.check_l4_promotion_readiness(
                l3_reference_caki=l3_ref_caki,
                l3_caki_floor=self.pool.l3_caki_floor,
                branch_caki=branch_caki,
                branch_def_omega=branch_def_omega,
                human_signoff_present=human_signoff_present,
            )

            # OpenDC decides WHEN and HOW to update memory layers
            promoted = False
            if eff_chi > 0.0 or turn_rec.order_score < session.tau_order or turn_rec.knowledge_score < session.tau_knowledge:
                decision = OpenDCUpdateDecision(
                    action="QUARANTINE_CONTRADICTION_OR_DEFECT",
                    should_update_memory=False,
                    should_promote_l4_to_l3=False,
                    promoted_l4_to_l3=False,
                    target_layer="NONE (Contradiction/Defect Erodes CAKI)",
                    reason=(
                        f"OpenDC quarantined update: chi={eff_chi:.3f}, "
                        f"P_O={turn_rec.order_score:.3f}, P_K={turn_rec.knowledge_score:.3f}."
                    ),
                )
            elif l4_branch_id is not None and l4_branch_id in self.pool.branches:
                if readiness.ready:
                    if auto_promote_l4:
                        promoted = self.pool.promote_branch(
                            l4_branch_id,
                            target_layer=KnowledgeLayer.L3_CROSS_DOMAIN,
                            human_signoff_present=human_signoff_present,
                        )
                        decision = OpenDCUpdateDecision(
                            action="PROMOTE_L4_TO_L3_ANCHOR" if promoted else "UPDATE_L4_TOPIC_BRANCH",
                            should_update_memory=True,
                            should_promote_l4_to_l3=True,
                            promoted_l4_to_l3=promoted,
                            target_layer="L3_CROSS_DOMAIN" if promoted else "L4_USER_BRANCH",
                            reason=(
                                "All 11/11 Q_omega fulfilled, Phi_comp certified, L4 CAKI > L3 CAKI, and human Ê sign-off confirmed."
                            ),
                        )
                    else:
                        decision = OpenDCUpdateDecision(
                            action="PROMOTE_L4_TO_L3_ANCHOR",
                            should_update_memory=True,
                            should_promote_l4_to_l3=True,
                            promoted_l4_to_l3=False,
                            target_layer="L3_CROSS_DOMAIN (Ready for promote_branch)",
                            reason="Promotion criteria 100% met; call pool.promote_branch(..., KnowledgeLayer.L3_CROSS_DOMAIN, human_signoff_present=True) to crystallize.",
                        )
                elif (
                    readiness.phi_comp_certified
                    and readiness.caki_dominance_ok
                    and (not human_signoff_present)
                ):
                    decision = OpenDCUpdateDecision(
                        action="HOLD_L3_FOR_HUMAN_SIGNOFF",
                        should_update_memory=True,
                        should_promote_l4_to_l3=False,
                        promoted_l4_to_l3=False,
                        target_layer="L4_USER_BRANCH",
                        reason="All 11/11 Q_omega & L4 CAKI > L3 CAKI satisfied; awaiting human Ê sign-off for L3 crystallization.",
                    )
                else:
                    decision = OpenDCUpdateDecision(
                        action="UPDATE_L4_TOPIC_BRANCH",
                        should_update_memory=True,
                        should_promote_l4_to_l3=False,
                        promoted_l4_to_l3=False,
                        target_layer="L4_USER_BRANCH",
                        reason=(
                            f"Updated L4 topic ({readiness.fulfilled_count}/11 Q_omega, CAKI={readiness.l4_caki:.4f}); "
                            f"missing={readiness.missing_operators}."
                        ),
                    )
            elif turn_rec.resolves_prior_contradiction:
                decision = OpenDCUpdateDecision(
                    action="RESOLVE_PRIOR_CONTRADICTION",
                    should_update_memory=True,
                    should_promote_l4_to_l3=False,
                    promoted_l4_to_l3=False,
                    target_layer="CONVERSATION_SESSION",
                    reason="Corrective turn cleared prior contradiction and resumed contractive CAKI recovery.",
                )
            else:
                decision = OpenDCUpdateDecision(
                    action="UPDATE_CONVERSATION_SESSION",
                    should_update_memory=True,
                    should_promote_l4_to_l3=False,
                    promoted_l4_to_l3=False,
                    target_layer="CONVERSATION_SESSION",
                    reason=(
                        f"Conversation consistent ({readiness.fulfilled_count}/11 Q_omega fulfilled, "
                        f"U_strict={ev.u_strict:.4f})."
                    ),
                )

            telemetry = {
                "worker_pid": judge_score.worker_pid,
                "judge_backend": judge_score.judge_backend,
                "is_live_model": judge_score.is_live_model,
                "executor_mode": self.bg_consilience.effective_mode,
                "opendc_action": decision.action,
            }
            rep = self.consilience.from_session_evaluation(
                evaluation=ev,
                mode=scope if l4_branch_id is None else f"l4_topic:{l4_branch_id}",
                judge_verdict=judge_score,
                readiness=readiness,
                background_telemetry=telemetry,
            )
            return rep, readiness, decision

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
        response_text: Optional[str] = None,
        session_id: str = "default",
        l4_branch_id: Optional[str] = None,
        consilience_mode: Literal["auto", "simple_conversation", "l4_topic"] = "auto",
        opendc_await_background: bool = True,
        auto_promote_l4: bool = False,
        background_timeout_s: float = 120.0,
    ) -> AGIOSDecision:
        trace: List[str] = []

        resolved_mode: Literal["simple_conversation", "l4_topic"] = (
            ("l4_topic" if l4_branch_id is not None else "simple_conversation")
            if consilience_mode == "auto"
            else consilience_mode
        )
        if resolved_mode == "l4_topic" and l4_branch_id is None:
            raise ValueError("l4_branch_id must be provided when consilience_mode='l4_topic'.")

        # =====================================================================
        # STAGE 1 — OpenCI (Collect Data): Q_omega + MCE L0-L3 + Prior Turns
        # =====================================================================
        t_ci0 = time.perf_counter()
        ops, q_w5, theta_target, _ = QuestionOperatorParser.parse_query(query)
        op_names = [o.name for o in ops]

        qc = np.zeros(5, dtype=np.float64) if query_coord is None else np.asarray(query_coord, dtype=np.float64)
        hits = self.mce.search(query_coord=qc, query_w5=q_w5, top_k=3)
        mce_anchors = tuple(
            (h.mce.content or f"{h.mce.mce_id} ({h.mce.domain}): verified anchor CAKI={h.mce.caki:.2f}")
            for h in hits
        )
        session = self.get_session(session_id=session_id, l4_branch_id=l4_branch_id)
        with self._state_lock:
            prior_turns = tuple((t.query, t.response_text) for t in session.turns[-6:])

        eff_response = (
            response_text
            if response_text is not None
            else (
                f"Grounded answer ({op_names[0]}): {mce_anchors[0]} Regarding query: {query}"
                if (mce_anchors and external_grounded)
                else f"Grounded answer ({op_names[0]}): {query} because verified structural constraints hold cleanly."
            )
        )
        openci_collect_ms = (time.perf_counter() - t_ci0) * 1000.0
        collection = OpenCIDataCollection(
            query=query,
            effective_response=eff_response,
            query_operators=tuple(op_names),
            theta_target=theta_target,
            external_grounded=external_grounded,
            mce_hits=hits,
            mce_anchors=mce_anchors,
            prior_turns=prior_turns,
            mode=resolved_mode,
            l4_branch_id=l4_branch_id,
            collect_ms=openci_collect_ms,
        )
        trace.append(
            f"[1. OpenCI Collect] ops={op_names}, anchors={len(hits)}, prior_turns={len(prior_turns)}, "
            f"mode={resolved_mode}, collect={openci_collect_ms:.2f}ms"
        )

        # =====================================================================
        # STAGE 3 DISPATCH — OpenGI (Check & Compare in Separate BG OS Process)
        # Dispatched before Stage 2 (OpenDI) so both execute concurrently.
        # =====================================================================
        payload = JudgeTurnPayload(
            query=query,
            response_text=eff_response,
            query_operators=tuple(op_names),
            prior_turns=prior_turns,
            mce_anchors=mce_anchors,
            external_grounded=external_grounded,
        )
        t_submit0 = time.perf_counter()
        bg_opengi_future = self.bg_consilience.submit_turn(payload)
        opengi_bg_submit_ms = (time.perf_counter() - t_submit0) * 1000.0
        trace.append(
            f"[3. OpenGI BG Check/Compare Dispatched] worker={self.bg_consilience.effective_mode} "
            f"({self.bg_consilience.worker_config.backend}) in parallel with OpenDI"
        )

        # =====================================================================
        # STAGE 2 — OpenDI (Calculate Foreground): FDSA -> Actualizer -> PGSA
        # =====================================================================
        t_di0 = time.perf_counter()
        pipe_res = self.pipeline.run(
            logits=logits,
            query=query,
            history=history,
            grammar_allowed=grammar_allowed,
            semantic_targets=semantic_targets,
        )
        act = pipe_res.actualizer_result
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
        opendi_calc_ms = (time.perf_counter() - t_di0) * 1000.0
        trace.append(
            f"[2. OpenDI Calculate] token={pipe_res.final_token} PGSA={pgsa_rep.classification} "
            f"C_inf={pgsa_rep.c_inf_cost:.4f} calc={opendi_calc_ms:.2f}ms"
        )

        # =====================================================================
        # STAGE 4 — OpenDC (Decide When & How to Update): Join OpenDI + OpenGI
        # =====================================================================
        scope: Literal["active_conversation", "full_11_operators"] = (
            "full_11_operators" if resolved_mode == "l4_topic" else "active_conversation"
        )
        extra_chi = 0.0 if pgsa_rep.safe else 0.15
        openci_drift_flag = (not pgsa_rep.safe) or ("What if" in op_names)

        t_wait0 = time.perf_counter()
        if opendc_await_background:
            judge_score: JudgeScore = bg_opengi_future.result(timeout=background_timeout_s)
            opendc_join_wait_ms = (time.perf_counter() - t_wait0) * 1000.0
            cons_rep, readiness, opendc_dec = self._apply_judge_verdict_and_decide(
                session=session,
                payload=payload,
                judge_score=judge_score,
                extra_chi_contra=extra_chi,
                l4_branch_id=l4_branch_id,
                scope=scope,
                human_signoff_present=human_signoff_present,
                auto_promote_l4=auto_promote_l4,
            )
            cons_rep.background_telemetry.update(
                {
                    "openci_collect_ms": openci_collect_ms,
                    "opengi_bg_submit_ms": opengi_bg_submit_ms,
                    "opendi_calc_ms": opendi_calc_ms,
                    "opendc_join_wait_ms": opendc_join_wait_ms,
                }
            )
            worker_pid = judge_score.worker_pid
        else:
            def _on_opengi_done(fut: Future) -> None:
                js = fut.result()
                self._apply_judge_verdict_and_decide(
                    session=session,
                    payload=payload,
                    judge_score=js,
                    extra_chi_contra=extra_chi,
                    l4_branch_id=l4_branch_id,
                    scope=scope,
                    human_signoff_present=human_signoff_present,
                    auto_promote_l4=auto_promote_l4,
                )

            bg_opengi_future.add_done_callback(_on_opengi_done)
            with self._state_lock:
                self._pending_futures.append(bg_opengi_future)
                ev_pre = session.evaluate(scope=scope)
                l3_ref = (
                    self.pool.get_l3_reference_branch(
                        self.pool.branches[l4_branch_id].domain, exclude_branch_id=l4_branch_id
                    )
                    if (l4_branch_id and l4_branch_id in self.pool.branches)
                    else None
                )
                b_obj = self.pool.branches.get(l4_branch_id) if l4_branch_id else None
                readiness = session.check_l4_promotion_readiness(
                    l3_reference_caki=l3_ref.caki if l3_ref is not None else None,
                    l3_caki_floor=self.pool.l3_caki_floor,
                    branch_caki=b_obj.caki if b_obj is not None else None,
                    branch_def_omega=b_obj.def_omega if b_obj is not None else 0.0,
                    human_signoff_present=human_signoff_present,
                )
            opendc_dec = OpenDCUpdateDecision(
                action="PENDING_BACKGROUND_OPENGI",
                should_update_memory=False,
                should_promote_l4_to_l3=False,
                promoted_l4_to_l3=False,
                target_layer="ASYNC_CALLBACK",
                reason="Background OpenGI check & compare still running; OpenDC callback queued (call flush_background() before promoting).",
            )
            cons_rep = self.consilience.from_session_evaluation(
                evaluation=ev_pre,
                mode=f"{resolved_mode}:pending_opengi",
                readiness=readiness,
                background_telemetry={
                    "pending": True,
                    "openci_collect_ms": openci_collect_ms,
                    "opengi_bg_submit_ms": opengi_bg_submit_ms,
                    "opendi_calc_ms": opendi_calc_ms,
                },
            )
            opendc_join_wait_ms = 0.0
            worker_pid = None

        sov_audit = self.sovereignty.audit(
            operator_names=op_names,
            agent_influence_shares=[0.25, 0.25, 0.25, 0.25],
            claimed_phenomenal_experience=False,
            human_signoff_present=human_signoff_present,
            symbolic_valence=act.omega_e,
            epistemic_uncertainty=diept_state.theta / max(1e-6, theta_target),
        )
        total_caki = self.pool.compute_total_caki()
        trace.append(
            f"[4. OpenDC Decide] action={opendc_dec.action} SovereigntyOK={sov_audit.compliant} "
            f"Phi_comp={cons_rep.phi_comp_certified} U_strict={cons_rep.u_strict:.4f} "
            f"ops={cons_rep.fulfilled_count}/11 worker_pid={worker_pid} lib_CAKI={total_caki:.4f}"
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
            openci_triggered=openci_drift_flag,
            trace=trace,
            openci_collection=collection,
            opendc_decision=opendc_dec,
            promotion_readiness=readiness,
            background_worker_pid=worker_pid,
            background_timing_ms={
                "openci_collect_ms": openci_collect_ms,
                "opengi_bg_submit_ms": opengi_bg_submit_ms,
                "opendi_calc_ms": opendi_calc_ms,
                "opendc_join_wait_ms": opendc_join_wait_ms,
            },
        )
