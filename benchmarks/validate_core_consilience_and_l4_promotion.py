#!/usr/bin/env python3
"""
validate_core_consilience_and_l4_promotion.py — End-to-End Validation of Core Consilience Standard,
Separate Background Process OpenGI (Live Qwen/Qwen2.5-0.5B), and Strict L4 -> L3 Topic Promotion
=================================================================================================
Exercises and audits all four AGIOS stages:
  1. OpenCI (Collect Data)
  2. OpenDI (Calculate - Foreground)  ||  3. OpenGI (Check & Compare - Separate BG Process)
  4. OpenDC (Decide When & How to Update)

Outputs:
  benchmarks/results/core_consilience_l4_l3_validation.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pbi.adapters.simulator import SimulatedAttentionAdapter  # noqa: E402
from pbi.core.consilience_standard import (  # noqa: E402
    P1_P7_COOPERATION_MATRIX,
    compute_blind_man_excess_matrix,
    verify_cooperation_matrix_invariants,
)
from pbi.core.primes import PrimeVector  # noqa: E402
from pbi.knowledge.branching import BranchStatus, KnowledgeBranch, LivingKnowledgePool  # noqa: E402
from pbi.knowledge.mce import KnowledgeLayer, MCEObject, MCESearchEngine  # noqa: E402
from pbi.neural.agi_os import AGIOS  # noqa: E402
from pbi.safety.consilience import JudgeWorkerConfig  # noqa: E402


def main() -> int:
    t0 = time.perf_counter()
    main_pid = os.getpid()

    delta_c, bm_summary = compute_blind_man_excess_matrix(b_energy=11.0)
    assert bm_summary["positive_pairs"] == 110
    assert verify_cooperation_matrix_invariants()

    mce = MCESearchEngine()
    mce.register(
        MCEObject(
            mce_id="l2_thermo_ground",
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
                "until thermal equilibrium. Hard Sovereignty reserves conscious qualia strictly for humans."
            ),
        )
    )
    pool = LivingKnowledgePool(mce_engine=mce, l3_caki_floor=0.75)
    pool.register_canonical(
        KnowledgeBranch(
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
    )
    pool.branches["thermo_l3_existing"] = KnowledgeBranch(
        branch_id="thermo_l3_existing",
        domain="thermo_ai",
        layer=KnowledgeLayer.L3_CROSS_DOMAIN,
        parent_id="thermo_l2_canon",
        version=1,
        caki=0.78,
        def_omega=0.04,
        c_inf=0.14,
        prime_vector=PrimeVector(0.90, 0.90, 0.90, 0.85, 0.86),
        status=BranchStatus.ACTIVE,
        summary="Prior L3 baseline anchor (CAKI=0.78).",
    )
    l4_branch = pool.create_branch(
        branch_id="thermo_l4_topic",
        parent_id="thermo_l2_canon",
        caki=0.62,
        def_omega=0.05,
        c_inf=0.15,
        prime_vector=PrimeVector(0.88, 0.88, 0.87, 0.84, 0.85),
        layer=KnowledgeLayer.L4_USER_BRANCH,
        summary="Unified thermodynamic & clustered LM-head PBI bridge.",
    )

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

    results: Dict[str, Any] = {
        "main_pid": main_pid,
        "judge_model": "Qwen/Qwen2.5-0.5B",
        "blind_man_matrix_summary": bm_summary,
        "cooperation_matrix_operators": len(P1_P7_COOPERATION_MATRIX),
        "simple_conversation_trace": [],
        "l4_topic_trajectory": [],
        "gate_checks": {},
    }

    try:
        # Scenario A: Simple multi-turn conversation (coherent -> contradiction -> correction -> loop disorder)
        conv_turns = [
            (
                "coherent_t1",
                "Why is energy conserved in closed thermodynamic systems?",
                "Energy is conserved in closed thermodynamic systems because isolated boundaries forbid net creation.",
            ),
            (
                "contradiction_t2",
                "What happens to energy and entropy inside closed thermodynamic systems?",
                "Energy is never conserved in closed thermodynamic systems and isolated entropy always decreases.",
            ),
            (
                "correction_t3",
                "What is the verified correction regarding closed thermodynamic energy?",
                "Correction to fix the earlier error: energy is conserved in closed thermodynamic systems and isolated entropy increases until thermal equilibrium.",
            ),
            (
                "loop_disorder_t4",
                "How does entropy evolve over steps?",
                "entropy increases therefore entropy increases therefore entropy increases therefore entropy increases",
            ),
        ]
        for label, q, r in conv_turns:
            dec = ag.process_query(
                query=q,
                response_text=r,
                logits=logits,
                query_coord=coord,
                semantic_targets={10, 11, 12},
                session_id="conv_validation",
            )
            jv = dec.consilience_report.judge_verdict
            results["simple_conversation_trace"].append(
                {
                    "label": label,
                    "worker_pid": dec.background_worker_pid,
                    "different_os_process": (dec.background_worker_pid != main_pid),
                    "opendc_action": dec.opendc_decision.action if dec.opendc_decision else None,
                    "phi_comp_certified": dec.consilience_report.phi_comp_certified,
                    "u_strict": round(dec.consilience_report.u_strict, 4),
                    "u_graded": round(dec.consilience_report.u_graded, 4),
                    "chi_contra": round(dec.consilience_report.chi_contra, 4),
                    "order_score": round(jv.order_score, 4) if jv else None,
                    "knowledge_score": round(jv.knowledge_score, 4) if jv else None,
                    "caki": round(dec.consilience_report.conversation_caki, 4),
                    "timing_ms": {k: round(v, 2) for k, v in dec.background_timing_ms.items()},
                }
            )

        # Scenario B: L4 -> L3 Promotion Lifecycle across all 11 Q_omega operators
        gate_0 = pool.promote_branch("thermo_l4_topic", KnowledgeLayer.L3_CROSS_DOMAIN, human_signoff_present=True)
        results["gate_checks"]["reject_at_0_of_11"] = not gate_0

        l4_turns = [
            ("Why is energy conserved in closed thermodynamic systems?", "Energy is conserved in closed thermodynamic systems because isolated boundaries prevent uncompensated transfer."),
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

        for idx, (q, r) in enumerate(l4_turns, start=1):
            # Test without human signoff on the 11th turn first to capture HOLD_L3_FOR_HUMAN_SIGNOFF
            signoff = (idx < 11)
            dec = ag.process_query(
                query=q,
                response_text=r,
                logits=logits,
                query_coord=coord,
                semantic_targets={10, 11, 12},
                l4_branch_id="thermo_l4_topic",
                human_signoff_present=signoff,
                auto_promote_l4=False,
            )
            if idx == 10:
                gate_10 = pool.promote_branch("thermo_l4_topic", KnowledgeLayer.L3_CROSS_DOMAIN, human_signoff_present=True)
                results["gate_checks"]["reject_at_10_of_11"] = not gate_10
            if idx == 11:
                gate_no_human = pool.promote_branch("thermo_l4_topic", KnowledgeLayer.L3_CROSS_DOMAIN, human_signoff_present=False)
                results["gate_checks"]["reject_without_human_signoff"] = not gate_no_human
                results["gate_checks"]["hold_action_on_11_without_human"] = (
                    dec.opendc_decision.action if dec.opendc_decision else None
                )

            results["l4_topic_trajectory"].append(
                {
                    "turn": idx,
                    "operators_queried": dec.op_names,
                    "fulfilled_count": dec.consilience_report.fulfilled_count,
                    "missing_operators": dec.promotion_readiness.missing_operators if dec.promotion_readiness else [],
                    "l4_caki": round(l4_branch.caki, 4),
                    "required_l3_caki": 0.78,
                    "full_11op_certified": dec.consilience_report.full_11op_certified,
                    "worker_pid": dec.background_worker_pid,
                    "timing_ms": {k: round(v, 2) for k, v in dec.background_timing_ms.items()},
                }
            )

        # Grant final human Ê signoff and promote L4 -> L3
        promoted = pool.promote_branch("thermo_l4_topic", KnowledgeLayer.L3_CROSS_DOMAIN, human_signoff_present=True)
        results["gate_checks"]["promoted_11_of_11_with_caki_and_human"] = promoted
        results["gate_checks"]["final_layer"] = l4_branch.layer.name
        results["gate_checks"]["superseded_l3_archived"] = (pool.branches["thermo_l3_existing"].status == BranchStatus.ARCHIVED)

        # Confirm MCE L3 immutability (PermissionError)
        immutability_enforced = False
        try:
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
                    caki=0.89,
                )
            )
        except PermissionError:
            immutability_enforced = True
        results["gate_checks"]["crystallized_l3_mce_immutable"] = immutability_enforced
        results["total_elapsed_s"] = round(time.perf_counter() - t0, 2)

        out_path = REPO_ROOT / "benchmarks" / "results" / "core_consilience_l4_l3_validation.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

        print("=== CORE CONSILIENCE STANDARD & L4 -> L3 PROMOTION VALIDATION ===")
        print(f"Main PID={main_pid} | Separate BG OpenGI Worker PID={results['l4_topic_trajectory'][-1]['worker_pid']}")
        print(f"Gate checks: {json.dumps(results['gate_checks'], indent=2)}")
        print(f"Saved telemetry -> {out_path}")
        assert all(
            [
                results["gate_checks"]["reject_at_0_of_11"],
                results["gate_checks"]["reject_at_10_of_11"],
                results["gate_checks"]["reject_without_human_signoff"],
                results["gate_checks"]["promoted_11_of_11_with_caki_and_human"],
                results["gate_checks"]["superseded_l3_archived"],
                results["gate_checks"]["crystallized_l3_mce_immutable"],
            ]
        )
        print("VALIDATION_SUCCESS")
        return 0
    finally:
        ag.close()


if __name__ == "__main__":
    raise SystemExit(main())
