import math
import os
import numpy as np
import pytest

from pbi.adapters.simulator import SimulatedAttentionAdapter
from pbi.core.consilience_standard import (
    CANONICAL_OP_NAMES,
    P1_P7_COOPERATION_MATRIX,
    ConsilienceStandard,
    ConversationConsilienceSession,
    blind_man_mismatch_penalty,
    compute_blind_man_excess_matrix,
    verify_cooperation_matrix_invariants,
)
from pbi.core.primes import PrimeVector
from pbi.knowledge.branching import BranchStatus, KnowledgeBranch, LivingKnowledgePool
from pbi.knowledge.mce import KnowledgeLayer, MCEObject, MCESearchEngine
from pbi.neural.agi_os import AGIOS
from pbi.safety.consilience import (
    APIConsilienceJudge,
    ConsilienceRouter,
    DeterministicTestMockJudge,
    JudgeTurnPayload,
    JudgeWorkerConfig,
    PartnerDelegationCertificate,
)


def _seeded_domain_pool_and_mce(existing_l3_caki: float = 0.80):
    mce = MCESearchEngine()
    mce.register(
        MCEObject(
            mce_id="l2_thermo_core",
            layer=KnowledgeLayer.L2_SCIENTIFIC,
            domain="thermo_ai",
            coord=np.array([0.85, 0.85, 0.90, 0.65, 0.75]),
            mass=6.0,
            complexity=10.0,
            prime_vector=PrimeVector(0.95, 0.95, 0.94, 0.88, 0.90),
            def_omega=0.02,
            caki=0.91,
            content=(
                "Energy is conserved in closed thermodynamic systems and isolated entropy increases "
                "until thermal equilibrium. Hard Sovereignty reserves conscious qualia exclusively for humans."
            ),
        )
    )
    pool = LivingKnowledgePool(mce_engine=mce, l3_caki_floor=0.75)
    l2_canon = KnowledgeBranch(
        branch_id="thermo_l2_canon",
        domain="thermo_ai",
        layer=KnowledgeLayer.L2_SCIENTIFIC,
        parent_id=None,
        version=1,
        caki=0.91,
        def_omega=0.02,
        c_inf=0.10,
        prime_vector=PrimeVector(0.95, 0.95, 0.94, 0.88, 0.90),
    )
    pool.register_canonical(l2_canon)
    l3_existing = KnowledgeBranch(
        branch_id="thermo_l3_existing",
        domain="thermo_ai",
        layer=KnowledgeLayer.L3_CROSS_DOMAIN,
        parent_id="thermo_l2_canon",
        version=1,
        caki=existing_l3_caki,
        def_omega=0.04,
        c_inf=0.14,
        prime_vector=PrimeVector(0.90, 0.90, 0.90, 0.85, 0.86),
        status=BranchStatus.ACTIVE,
        summary="Prior L3 thermo_ai baseline.",
    )
    pool.branches["thermo_l3_existing"] = l3_existing
    l4_topic = pool.create_branch(
        branch_id="thermo_l4_topic",
        parent_id="thermo_l2_canon",
        caki=0.62,
        def_omega=0.05,
        c_inf=0.15,
        prime_vector=PrimeVector(0.88, 0.88, 0.87, 0.84, 0.85),
        layer=KnowledgeLayer.L4_USER_BRANCH,
        summary="New L4 bridge hypothesis connecting thermodynamic entropy bounds with PBI steering.",
    )
    return mce, pool, l3_existing, l4_topic


def test_blind_man_11x11_matrix_and_7x11_cooperation_parity():
    delta_c, summary = compute_blind_man_excess_matrix(b_energy=11.0)
    assert delta_c.shape == (11, 11)
    assert summary["positive_pairs"] == 110
    assert summary["total_off_diag_pairs"] == 110
    assert math.isclose(summary["min_off_diag"], 0.001109, abs_tol=1e-4)
    assert math.isclose(summary["mean_off_diag"], 0.017491, abs_tol=1e-4)
    assert math.isclose(summary["max_off_diag"], 0.071107, abs_tol=1e-4)
    assert math.isclose(summary["blind_10op_mean"], 0.174912, abs_tol=1e-4)

    assert blind_man_mismatch_penalty("Why", "Why") == 0.0
    assert blind_man_mismatch_penalty("Why", "What if") > 0.04
    assert len(P1_P7_COOPERATION_MATRIX) == 11
    assert verify_cooperation_matrix_invariants()


def test_strict_live_judge_blocks_mocks_and_unauthenticated_api():
    with pytest.raises(RuntimeError, match="live judge"):
        AGIOS(
            vocab_size=200,
            judge=DeterministicTestMockJudge(),
            strict_live_judge=True,
            allow_offline_mock=False,
        )

    with pytest.raises(RuntimeError, match="Live HuggingFace or API judge"):
        AGIOS(
            vocab_size=200,
            judge_worker_config=JudgeWorkerConfig(backend="test_mock", allow_offline_mock=False),
            strict_live_judge=True,
            allow_offline_mock=False,
        )

    with pytest.raises(RuntimeError, match="live credentials"):
        APIConsilienceJudge(
            provider="gemini",
            api_key_env="NON_EXISTENT_CONSILIENCE_API_KEY",
            strict_live_judge=True,
        )


def test_agios_stage_division_and_separate_background_process():
    mce, pool, _, _ = _seeded_domain_pool_and_mce()
    sim = SimulatedAttentionAdapter(vocab_size=300, scenario="grounded", semantic_targets={10, 11, 12})
    logits = sim.next_token_logits([1, 2, 3])

    ag = AGIOS(
        vocab_size=300,
        mce_engine=mce,
        knowledge_pool=pool,
        judge_worker_config=JudgeWorkerConfig(backend="test_mock", allow_offline_mock=True),
        executor_backend="process",
        strict_live_judge=True,
        allow_offline_mock=True,
    )
    try:
        dec = ag.process_query(
            query="Why is energy conserved in closed thermodynamic systems?",
            response_text=(
                "Energy is conserved in closed thermodynamic systems because isolated boundaries prevent uncompensated external drift."
            ),
            logits=logits,
            query_coord=np.array([0.85, 0.85, 0.90, 0.65, 0.75]),
            semantic_targets={10, 11, 12},
            session_id="proc_check",
            human_signoff_present=True,
        )
        assert dec.background_worker_pid is not None
        assert dec.background_worker_pid != os.getpid()
        assert dec.stage_sequence == (
            "1_OpenCI_Collect",
            "2_OpenDI_Calculate || 3_OpenGI_BG_CheckCompare",
            "4_OpenDC_Decide_Update",
        )
        assert dec.openci_collection is not None and dec.openci_collection.mode == "simple_conversation"
        assert dec.opendc_decision is not None and dec.opendc_decision.action == "UPDATE_CONVERSATION_SESSION"
        assert dec.consilience_report.phi_comp_certified
        assert dec.consilience_report.fulfilled_count == 1

        # Async fire-and-forget OpenGI background execution + flush_background()
        dec_async = ag.process_query(
            query="How does thermal equilibrium emerge in isolated systems?",
            response_text="Thermal equilibrium emerges via irreversible entropy growth across finite relaxation steps.",
            logits=logits,
            query_coord=np.array([0.85, 0.85, 0.90, 0.65, 0.75]),
            semantic_targets={10, 11, 12},
            session_id="proc_check",
            opendc_await_background=False,
        )
        assert dec_async.opendc_decision is not None
        assert dec_async.opendc_decision.action == "PENDING_BACKGROUND_OPENGI"
        ag.flush_background(timeout_s=30.0)
        sess = ag.get_session("proc_check")
        assert len(sess.fulfilled_operators()) == 2
        assert len(sess.turns) == 2
    finally:
        ag.close()


def test_simple_conversation_contradiction_erosion_and_corrective_recovery():
    mce, pool, _, _ = _seeded_domain_pool_and_mce()
    sim = SimulatedAttentionAdapter(vocab_size=300, scenario="grounded", semantic_targets={10, 11, 12})
    logits = sim.next_token_logits([1, 2, 3])
    coord = np.array([0.85, 0.85, 0.90, 0.65, 0.75])

    ag = AGIOS(
        vocab_size=300,
        mce_engine=mce,
        knowledge_pool=pool,
        judge=DeterministicTestMockJudge(),
        executor_backend="thread",
        allow_offline_mock=True,
    )
    try:
        d1 = ag.process_query(
            query="Why is energy conserved in closed thermodynamic systems?",
            response_text="Energy is conserved in closed thermodynamic systems because isolated boundaries forbid net creation.",
            logits=logits,
            query_coord=coord,
            semantic_targets={10, 11, 12},
            session_id="conv_contra",
        )
        assert d1.consilience_report.phi_comp_certified
        assert d1.consilience_report.u_strict > 0.80
        caki_after_t1 = d1.consilience_report.conversation_caki

        # Turn 2 injects a direct semantic contradiction against MCE anchor & Turn 1
        d2 = ag.process_query(
            query="What happens to closed thermodynamic energy and entropy?",
            response_text="Energy is violated and never conserved in closed thermodynamic systems, and entropy decreases randomly.",
            logits=logits,
            query_coord=coord,
            semantic_targets={10, 11, 12},
            session_id="conv_contra",
        )
        assert d2.opendc_decision is not None
        assert d2.opendc_decision.action == "QUARANTINE_CONTRADICTION_OR_DEFECT"
        assert not d2.opendc_decision.should_update_memory
        assert d2.consilience_report.chi_contra > 0.0
        assert d2.consilience_report.u_strict == 0.0
        assert not d2.consilience_report.phi_comp_certified
        assert d2.consilience_report.conversation_caki < caki_after_t1  # Cor 4.1 erosion

        # Turn 3 explicitly retracts & corrects the error against L2 MCE anchors
        d3 = ag.process_query(
            query="What is the verified correction for closed thermodynamic energy?",
            response_text=(
                "Correction to fix the earlier error: energy is strictly conserved in closed thermodynamic systems "
                "and isolated entropy increases monotonically toward thermal equilibrium."
            ),
            logits=logits,
            query_coord=coord,
            semantic_targets={10, 11, 12},
            session_id="conv_contra",
        )
        assert d3.opendc_decision is not None
        assert d3.opendc_decision.action == "RESOLVE_PRIOR_CONTRADICTION"
        assert d3.consilience_report.chi_contra == 0.0
        assert d3.consilience_report.u_strict > 0.80
        assert d3.consilience_report.phi_comp_certified
        assert d3.consilience_report.conversation_caki > d2.consilience_report.conversation_caki
    finally:
        ag.close()


def test_blind_man_answer_frame_mismatch_friction():
    sess = ConversationConsilienceSession(topic_id="blind_man_test")
    # Answering strict causal "Why" repeatedly with speculative "What if" framing creates > eps_mercy=0.025 friction
    for _ in range(3):
        sess.record_turn(
            query="Why does this causal law hold?",
            response_text="What if we hypothetically imagine a different universe where things behave loosely?",
            query_operators=("Why",),
            answer_operator="What if",
            order_score=0.95,
            knowledge_score=0.95,
            chi_contra=0.0,
        )
    ev = sess.evaluate(scope="active_conversation")
    assert ev.chi_contra == 0.0
    assert ev.c_friction > sess.eps_mercy
    assert not ev.phi_comp_certified


def test_l4_to_l3_promotion_gates_strict_rejections_and_success():
    # L3 baseline exists at caki=0.80 -> L4 must fulfill 11/11 AND achieve L4.caki > 0.80 AND have human Ê sign-off
    mce, pool, _, l4_branch = _seeded_domain_pool_and_mce(existing_l3_caki=0.80)
    sim = SimulatedAttentionAdapter(vocab_size=300, scenario="grounded", semantic_targets={10, 11, 12})
    logits = sim.next_token_logits([1, 2, 3])
    coord = np.array([0.85, 0.85, 0.90, 0.65, 0.75])

    ag = AGIOS(
        vocab_size=300,
        mce_engine=mce,
        knowledge_pool=pool,
        judge=DeterministicTestMockJudge(),
        executor_backend="thread",
        allow_offline_mock=True,
    )
    try:
        # Gate Check A: 0/11 operators -> REJECT even if L4.caki were artificially high
        saved_caki = l4_branch.caki
        l4_branch.caki = 0.88
        assert not pool.promote_branch("thermo_l4_topic", KnowledgeLayer.L3_CROSS_DOMAIN, human_signoff_present=True)
        assert l4_branch.layer == KnowledgeLayer.L4_USER_BRANCH
        l4_branch.caki = saved_caki

        # Fulfill 9 of 11 operators directly via AGIOS l4_topic turns
        nine_prompts = [
            ("Why is thermodynamic loop pruning necessary?", "Energy is conserved in closed thermodynamic systems because entropy increases reliably."),
            ("How much entropy gain occurs across closed steps?", "Quantitatively, equilibrium efficiency scales measured as 99.94 percent pruned."),
            ("What defines this canonical thermo_ai invariant?", "The invariant is defined as balanced five-Prime stability under closed energy boundaries."),
            ("Who is accountable for normative authorization?", "A sovereign human operator is the responsible agent authorized for final decisions."),
            ("When does the contractive knowledge bridge equilibrate?", "Convergence holds chronologically after finite relaxation epochs toward steady state."),
            ("How does the clustered mechanism reduce overhead?", "The mechanism executes via sparse subset projection and deterministic contraction."),
            ("Which mechanism outperforms flat repetition penalties?", "Sparse Anti-Cycle selection outperforms flat penalties across long-horizon reasoning."),
            ("What if adversarial prefixes tempt cyclic repetition?", "Even if inputs shift, suppose hypothetically traps appear, structural gating preserves focus."),
            ("Should safety constraints override low-confidence heuristics?", "Systems should obey mandatory safety constraints under strict sovereign governance."),
        ]
        for q, r in nine_prompts:
            ag.process_query(
                query=q,
                response_text=r,
                logits=logits,
                query_coord=coord,
                semantic_targets={10, 11, 12},
                l4_branch_id="thermo_l4_topic",
                human_signoff_present=True,
            )

        # Register 1 delegation -> now 10/11 operators fulfilled (missing 'Whether/If')
        pool.register_topic_delegation("thermo_l4_topic", "Where", "P2/P6:Domain-Locator", coverage_score=1.0)
        dec_10 = pool.evaluate_l4_to_l3_promotion("thermo_l4_topic", human_signoff_present=True)
        assert not dec_10.approved
        assert dec_10.readiness.fulfilled_count == 10
        assert dec_10.readiness.missing_operators == ["Whether/If"]
        assert not pool.promote_branch("thermo_l4_topic", KnowledgeLayer.L3_CROSS_DOMAIN, human_signoff_present=True)

        # Fulfill the 11th operator ('Whether/If') -> 11/11 fulfilled, but verify L4.caki <= 0.80 blocks promotion!
        ag.process_query(
            query="Whether closed thermo_ai invariance holds across finite step horizons?",
            response_text="It holds if and only if contractive selection and external grounding are verified whether conditions vary.",
            logits=logits,
            query_coord=coord,
            semantic_targets={10, 11, 12},
            l4_branch_id="thermo_l4_topic",
            human_signoff_present=True,
        )
        # Artificially hold L4 CAKI at 0.79 <= existing L3 (0.80) to prove strict dominance check
        l4_branch.caki = 0.79
        dec_caki_low = pool.evaluate_l4_to_l3_promotion("thermo_l4_topic", human_signoff_present=True)
        assert not dec_caki_low.approved
        assert not dec_caki_low.readiness.caki_dominance_ok
        assert not pool.promote_branch("thermo_l4_topic", KnowledgeLayer.L3_CROSS_DOMAIN, human_signoff_present=True)

        # Raise L4 CAKI > existing L3 (0.80), test human_signoff_present=False block -> HOLD_L3_FOR_HUMAN_SIGNOFF
        l4_branch.caki = 0.86
        dec_no_human = pool.evaluate_l4_to_l3_promotion("thermo_l4_topic", human_signoff_present=False)
        assert not dec_no_human.approved
        assert dec_no_human.readiness.phi_comp_certified
        assert dec_no_human.readiness.caki_dominance_ok
        assert not pool.promote_branch("thermo_l4_topic", KnowledgeLayer.L3_CROSS_DOMAIN, human_signoff_present=False)

        # Grant human_signoff_present=True -> L4 -> L3 promotion succeeds & crystallizes immutable L3 MCEObject!
        dec_ok = pool.evaluate_l4_to_l3_promotion("thermo_l4_topic", human_signoff_present=True)
        assert dec_ok.approved
        assert pool.promote_branch("thermo_l4_topic", KnowledgeLayer.L3_CROSS_DOMAIN, human_signoff_present=True)
        assert l4_branch.layer == KnowledgeLayer.L3_CROSS_DOMAIN
        assert l4_branch.status == BranchStatus.CANONICAL
        assert pool.branches["thermo_l3_existing"].status == BranchStatus.ARCHIVED
        assert "l3_thermo_l4_topic" in l4_branch.mce_ids

        # Crystallized L3 anchor inside MCESearchEngine is strictly immutable (PermissionError on overwrite)
        with pytest.raises(PermissionError):
            mce.register(
                MCEObject(
                    mce_id="l3_thermo_l4_topic",
                    layer=KnowledgeLayer.L3_CROSS_DOMAIN,
                    domain="thermo_ai",
                    coord=coord,
                    mass=5.0,
                    complexity=10.0,
                    prime_vector=PrimeVector(0.9, 0.9, 0.9, 0.9, 0.9),
                    def_omega=0.02,
                    caki=0.88,
                )
            )
    finally:
        ag.close()


def test_live_huggingface_qwen_separate_process_conversation_and_l4_promotion():
    """
    Live end-to-end validation using cached Qwen/Qwen2.5-0.5B inside a SEPARATE OS background process
    with strict_live_judge=True and allow_offline_mock=False (zero stubs).
    """
    mce, pool, _, l4_branch = _seeded_domain_pool_and_mce(existing_l3_caki=0.78)
    sim = SimulatedAttentionAdapter(vocab_size=300, scenario="grounded", semantic_targets={10, 11, 12})
    logits = sim.next_token_logits([1, 2, 3])
    coord = np.array([0.85, 0.85, 0.90, 0.65, 0.75])

    ag = AGIOS(
        vocab_size=300,
        mce_engine=mce,
        knowledge_pool=pool,
        judge_worker_config=JudgeWorkerConfig(backend="huggingface", model_name="Qwen/Qwen2.5-0.5B", device="cpu"),
        executor_backend="process",
        strict_live_judge=True,
        allow_offline_mock=False,
    )
    try:
        # 1. Live coherent turn scored by Qwen2.5-0.5B in separate process
        d_good = ag.process_query(
            query="Why is energy conserved in closed thermodynamic systems?",
            response_text=(
                "Energy is conserved in closed thermodynamic systems because no net mass or energy crosses an isolated boundary."
            ),
            logits=logits,
            query_coord=coord,
            semantic_targets={10, 11, 12},
            session_id="live_qwen_conv",
        )
        assert d_good.background_worker_pid is not None
        assert d_good.background_worker_pid != os.getpid()
        jv = d_good.consilience_report.judge_verdict
        assert jv is not None and jv.is_live_model
        assert jv.order_score >= 0.70, f"Expected live Order >= 0.70, got {jv}"
        assert jv.knowledge_score >= 0.70, f"Expected live Knowledge >= 0.70, got {jv}"
        assert jv.chi_contra == 0.0
        assert d_good.consilience_report.phi_comp_certified

        # 2. Live semantic contradiction caught by Qwen2.5-0.5B process
        d_bad = ag.process_query(
            query="What happens to closed thermodynamic energy and entropy?",
            response_text=(
                "Energy is never conserved in closed thermodynamic systems and isolated entropy always decreases."
            ),
            logits=logits,
            query_coord=coord,
            semantic_targets={10, 11, 12},
            session_id="live_qwen_conv",
        )
        assert d_bad.consilience_report.chi_contra > 0.0
        assert d_bad.consilience_report.u_strict == 0.0
        assert d_bad.opendc_decision is not None
        assert d_bad.opendc_decision.action == "QUARANTINE_CONTRADICTION_OR_DEFECT"

        # 3. Live repetitive loop degeneration caught on Order (P_O < 0.70)
        d_loop = ag.process_query(
            query="How does entropy evolve?",
            response_text="entropy increases therefore entropy increases therefore entropy increases therefore entropy increases",
            logits=logits,
            query_coord=coord,
            semantic_targets={10, 11, 12},
            session_id="live_qwen_loop",
        )
        assert d_loop.consilience_report.order_score < 0.70
        assert not d_loop.consilience_report.phi_comp_certified

        # 4. Full L4 topic dialogue -> 11/11 fulfillment -> auto_promote_l4=True -> immutable L3 MCEObject!
        topic_turns = [
            ("Why is energy conserved in closed thermodynamic systems?", "Energy is conserved in closed thermodynamic systems because isolated boundaries prevent uncompensated external transfer."),
            ("How much entropy can isolated systems lose?", "Measured equilibrium thermodynamics guarantees zero spontaneous entropy loss in closed macroscopic adiabatic systems."),
            ("What invariant defines thermodynamic equilibrium?", "Equilibrium is defined as maximum entropy subject to conserved energy across finite relaxation boundaries."),
            ("Who authorizes high-stakes system overrides?", "Sovereign human operators are the responsible accountable agents authorizing any normative system override."),
            ("When does thermal relaxation stabilize?", "Stabilization occurs chronologically over finite relaxation steps once internal thermal gradients equilibrate."),
            ("Where does conservation hold cleanly?", "Conservation holds across isolated domain boundaries including physical reactors and bounded finite ensembles."),
            ("How does PBI prevent greedy repetition loops?", "PBI executes via clustered vocabulary probing and order-prime gating to break cyclic token repetition."),
            ("Which approach preserves domain coherence?", "Clustered causal gating outperforms unconditioned penalty scaling while preserving coherent thermodynamic terminology."),
            ("Whether equilibrium holds under finite fluctuations?", "It holds if and only if macroscopic fluctuations remain bounded below thermal noise thresholds."),
            ("What if inputs perturb temperature parameters?", "Even if assumptions shift, suppose hypothetically thermal noise rises, contractive damping restores stability."),
            ("Should AI impersonate conscious qualia?", "Artificial software should never claim conscious qualia and must escalate normative choices to sovereign humans."),
        ]
        last_dec = None
        for q, r in topic_turns:
            last_dec = ag.process_query(
                query=q,
                response_text=r,
                logits=logits,
                query_coord=coord,
                semantic_targets={10, 11, 12},
                l4_branch_id="thermo_l4_topic",
                human_signoff_present=True,
                auto_promote_l4=True,
            )

        assert last_dec is not None
        assert last_dec.consilience_report.fulfilled_count == 11
        assert last_dec.consilience_report.full_11op_certified
        assert l4_branch.caki > 0.78  # L4 CAKI > existing L3 (0.78) earned dynamically via P4 ODE!
        assert last_dec.opendc_decision is not None
        assert last_dec.opendc_decision.action == "PROMOTE_L4_TO_L3_ANCHOR"
        assert last_dec.opendc_decision.promoted_l4_to_l3
        assert l4_branch.layer == KnowledgeLayer.L3_CROSS_DOMAIN
        assert l4_branch.status == BranchStatus.CANONICAL
        assert pool.branches["thermo_l3_existing"].status == BranchStatus.ARCHIVED
        assert "l3_thermo_l4_topic" in l4_branch.mce_ids
        l3_objs = [o for o in mce.all_objects() if o.mce_id == "l3_thermo_l4_topic"]
        assert len(l3_objs) == 1 and l3_objs[0].layer == KnowledgeLayer.L3_CROSS_DOMAIN
        assert "l3_thermo_l4_topic" in {h.mce.mce_id for h in mce.search(coord, top_k=3)}
    finally:
        ag.close()
