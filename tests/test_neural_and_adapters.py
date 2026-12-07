import numpy as np

from pbi.adapters.api_partner import GeminiPartnerAdapter, OpenAICompatiblePartnerAdapter
from pbi.adapters.simulator import OfflineMockPartnerAdapter, SimulatedAttentionAdapter
from pbi.core.primes import PrimeVector
from pbi.knowledge.branching import KnowledgeBranch, LivingKnowledgePool
from pbi.knowledge.mce import KnowledgeLayer, MCEObject, MCESearchEngine
from pbi.neural.agi_os import AGIOS
from pbi.neural.kan_lut import EnoughThinkingController, run_kan_lut_benchmark
from pbi.neural.oo_llm_nn import run_oo_llm_nn_scaling_benchmark


def test_oo_llm_nn_and_kan_lut():
    oo = run_oo_llm_nn_scaling_benchmark(dim=24, n_clusters=5)
    assert oo["oo_params"] < oo["dense_params"]
    assert oo["oo_final_mse"] < 1e-3

    kan = run_kan_lut_benchmark(n_queries=10000)
    assert kan["lut_mse"] < 1e-3
    assert kan["speedup_x"] > 1.0

    eth = EnoughThinkingController(eps_caki=0.01, min_caki=0.60, target_n_term=3)
    halted_seen = False
    for step, I_nc in enumerate([80.0, 220.0, 420.0, 421.0, 421.2], start=1):
        st = eth.step(step, I_nc=I_nc)
        if st.halted:
            halted_seen = True
    assert halted_seen


def test_agi_os_end_to_end_and_adapters():
    mce = MCESearchEngine()
    mce.register(
        MCEObject(
            mce_id="l2_logic",
            layer=KnowledgeLayer.L2_SCIENTIFIC,
            domain="logic",
            coord=np.array([0.1, 0.2, 0.0, 0.0, 0.0]),
            mass=4.0,
            complexity=8.0,
            prime_vector=PrimeVector(0.95, 0.96, 0.92, 0.88, 0.90),
            def_omega=0.02,
            caki=0.89,
        )
    )
    pool = LivingKnowledgePool()
    pool.register_canonical(
        KnowledgeBranch(
            branch_id="logic_root",
            domain="logic",
            layer=KnowledgeLayer.L2_SCIENTIFIC,
            parent_id=None,
            version=1,
            caki=0.89,
            def_omega=0.02,
            c_inf=0.10,
            prime_vector=PrimeVector(0.95, 0.96, 0.92, 0.88, 0.90),
        )
    )

    sim = SimulatedAttentionAdapter(vocab_size=300, scenario="grounded", semantic_targets={10, 11, 12})
    logits = sim.next_token_logits([1, 2, 3])
    os_eng = AGIOS(vocab_size=300, mce_engine=mce, knowledge_pool=pool)
    dec = os_eng.process_query(
        query="Why does deductive closure hold?",
        logits=logits,
        query_coord=np.array([0.1, 0.2, 0.0, 0.0, 0.0]),
        semantic_targets={10, 11, 12},
        human_signoff_present=True,
    )
    assert dec.selected_token in {10, 11, 12}
    assert dec.pgsa_report.safe
    assert dec.sovereignty_audit.compliant
    assert dec.consilience_report.phi_comp_certified

    # Offline fallback on API adapters when env key is absent
    p_stub = OfflineMockPartnerAdapter("TestPartner", "Logic")
    assert "Verified structured response" in p_stub.respond("Why?")
    g_ad = GeminiPartnerAdapter(api_key_env="NON_EXISTENT_PBI_TEST_KEY")
    o_ad = OpenAICompatiblePartnerAdapter(api_key_env="NON_EXISTENT_PBI_TEST_KEY")
    assert "OfflineFallback" in g_ad.respond("What?")
    assert "OfflineFallback" in o_ad.respond("How?")
