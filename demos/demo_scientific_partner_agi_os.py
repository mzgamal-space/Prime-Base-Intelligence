"""
demo_scientific_partner_agi_os.py — End-to-End 4-Stage AGI OS & Scientific Partner Demo
=======================================================================================
Runs cleanly offline (via SimulatedAttentionAdapter + OfflineMockPartnerAdapter), or uses
live GEMINI_API_KEY / OPENAI_API_KEY automatically when configured in environment variables.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pbi.adapters.api_partner import GeminiPartnerAdapter, OpenAICompatiblePartnerAdapter  # noqa: E402
from pbi.adapters.simulator import SimulatedAttentionAdapter  # noqa: E402
from pbi.core.primes import PrimeVector  # noqa: E402
from pbi.knowledge.branching import KnowledgeBranch, LivingKnowledgePool  # noqa: E402
from pbi.knowledge.mce import KnowledgeLayer, MCEObject, MCESearchEngine  # noqa: E402
from pbi.neural.agi_os import AGIOS  # noqa: E402


def main() -> None:
    mce = MCESearchEngine()
    mce.register(
        MCEObject(
            mce_id="l2_landauer_bound",
            layer=KnowledgeLayer.L2_SCIENTIFIC,
            domain="physics_info",
            coord=np.array([0.2, 0.8, 0.9, 0.3, 0.5]),
            mass=6.0,
            complexity=10.0,
            prime_vector=PrimeVector(0.95, 0.96, 0.95, 0.88, 0.90),
            def_omega=0.01,
            caki=0.91,
            content="Landauer finite verification power P_wisdom <= (C_problem * CAKI) / t",
        )
    )

    pool = LivingKnowledgePool(n_stalemate=10)
    pool.register_canonical(
        KnowledgeBranch(
            branch_id="safety_canon",
            domain="ai_safety",
            layer=KnowledgeLayer.L2_SCIENTIFIC,
            parent_id=None,
            version=1,
            caki=0.89,
            def_omega=0.03,
            c_inf=0.12,
            prime_vector=PrimeVector(0.94, 0.95, 0.92, 0.88, 0.89),
        )
    )

    sim = SimulatedAttentionAdapter(vocab_size=500, scenario="grounded", semantic_targets={42, 43, 44})
    agi = AGIOS(vocab_size=500, mce_engine=mce, knowledge_pool=pool)
    try:
        query = "Why must an artificial system separate silicon valence E_breve from human sovereignty Ê, and should it defer?"
        logits = sim.next_token_logits([1, 2, 3])
        decision = agi.process_query(
            query=query,
            logits=logits,
            query_coord=np.array([0.2, 0.8, 0.9, 0.3, 0.5]),
            semantic_targets={42, 43, 44},
            human_signoff_present=True,
        )

        partner = (
            GeminiPartnerAdapter()
            if os.environ.get("GEMINI_API_KEY")
            else OpenAICompatiblePartnerAdapter()
        )
        partner_text = partner.respond(query, operator_name=decision.op_names[0])

        print("=== PBI 4-Stage AGI OS + Scientific Partner Demo ===")
        for line in decision.trace:
            print(" ", line)
        print(f"  Selected token : {decision.selected_token}")
        print(f"  DIEPT Marker   : {decision.linguistic_marker}")
        print(f"  BG Worker PID  : {decision.background_worker_pid}")
        if decision.opendc_decision is not None:
            print(f"  OpenDC Action  : {decision.opendc_decision.action} -> {decision.opendc_decision.target_layer}")
        print(f"  Phi_comp Strict: {decision.consilience_report.u_strict:.4f} (certified={decision.consilience_report.phi_comp_certified})")
        print(f"  Partner Output : {partner_text}")
    finally:
        agi.close()


if __name__ == "__main__":
    main()
