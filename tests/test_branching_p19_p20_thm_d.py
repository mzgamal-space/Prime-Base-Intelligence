import math
import numpy as np
import pytest

from pbi.core.primes import PrimeVector
from pbi.knowledge.branching import (
    BranchStatus,
    KnowledgeBranch,
    LivingKnowledgePool,
    compute_branch_maturity,
)
from pbi.knowledge.marketplace import WisdomMarketplace
from pbi.knowledge.mce import KnowledgeLayer, MCEObject, MCESearchEngine


def test_mce_immutability_and_gravity_search():
    eng = MCESearchEngine()
    a1 = MCEObject(
        mce_id="canon_thermo",
        layer=KnowledgeLayer.L2_SCIENTIFIC,
        domain="physics",
        coord=np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
        mass=5.0,
        complexity=12.0,
        prime_vector=PrimeVector(0.9, 0.95, 0.9, 0.85, 0.85),
        def_omega=0.02,
        caki=0.88,
    )
    eng.register(a1)
    with pytest.raises(PermissionError):
        eng.register(a1)

    hits = eng.search(query_coord=np.array([1.05, 0.0, 0.0, 0.0, 0.0]), top_k=1)
    assert len(hits) == 1 and hits[0].mce.mce_id == "canon_thermo"


def test_p20_maturity_and_justice_fallback():
    # Justice-fallback when no canonical exists
    assert math.isclose(compute_branch_maturity(0.70, None, threshold_branch=0.60, delta_coexist=0.20), 0.20)
    # Endpoints agree with LR-5
    assert math.isclose(compute_branch_maturity(0.60, 0.90, threshold_branch=0.60, delta_coexist=0.20), 0.20)
    assert math.isclose(compute_branch_maturity(0.90, 0.90, threshold_branch=0.60, delta_coexist=0.20), 1.00)
    # Worked cardiology example from P-19/P-20 addendum: CAKI_b=0.68, CAKI_canon=0.90
    alpha_b = compute_branch_maturity(0.68, 0.90, threshold_branch=0.60, delta_coexist=0.20)
    expected = 0.20 + 0.80 * (0.08 / 0.30)
    assert math.isclose(alpha_b, expected, rel_tol=1e-9)


def test_p19_conflict_zone_routing_and_anti_starvation():
    pool = LivingKnowledgePool(threshold_branch=0.60, delta_coexist=0.20, lam_L=0.45)
    canon = KnowledgeBranch(
        branch_id="cardio_std",
        domain="cardiology",
        layer=KnowledgeLayer.L2_SCIENTIFIC,
        parent_id=None,
        version=1,
        caki=0.90,
        def_omega=0.04,
        c_inf=0.140,
        prime_vector=PrimeVector(0.92, 0.90, 0.91, 0.88, 0.88),
    )
    pool.register_canonical(canon)
    emerg = pool.create_branch(
        branch_id="cardio_biomarker",
        parent_id="cardio_std",
        caki=0.68,
        def_omega=0.05,
        c_inf=0.155,
        prime_vector=PrimeVector(0.88, 0.86, 0.87, 0.90, 0.84),
        layer=KnowledgeLayer.L3_CROSS_DOMAIN,
    )
    assert emerg.version == 2

    # |0.140 - 0.155| = 0.015 < eps_conflict = 0.0225 -> conflict zone
    dec = pool.route_query("cardio_std", "cardio_biomarker")
    assert dec.in_conflict_zone
    floor = 0.20 / 1.20
    assert dec.share_b >= floor - 1e-12
    assert dec.expected_excess_cost <= dec.eps_conflict

    # Outside conflict zone -> pure argmin
    dec_far = pool.route_query("cardio_std", "cardio_biomarker", c_inf_a=0.10, c_inf_b=0.20)
    assert not dec_far.in_conflict_zone
    assert dec_far.share_a == 1.0 and dec_far.share_b == 0.0


def test_theorem_d_synthesis_phase_transition_and_marketplace():
    pool = LivingKnowledgePool(n_stalemate=50, delta_M=0.05)
    b1 = KnowledgeBranch(
        branch_id="b_canon",
        domain="ml_safety",
        layer=KnowledgeLayer.L2_SCIENTIFIC,
        parent_id=None,
        version=1,
        caki=0.85,
        def_omega=0.06,
        c_inf=0.150,
        prime_vector=PrimeVector(0.88, 0.85, 0.84, 0.82, 0.85),
    )
    pool.register_canonical(b1)
    b2 = pool.create_branch(
        branch_id="b_challenger",
        parent_id="b_canon",
        caki=0.82,
        def_omega=0.05,
        c_inf=0.145,
        prime_vector=PrimeVector(0.86, 0.87, 0.86, 0.84, 0.83),
    )
    for _ in range(50):
        pool.route_query("b_canon", "b_challenger")

    res = pool.attempt_theorem_d_synthesis("b_canon", "b_challenger", synthesized_id="b_synth")
    assert res.triggered and res.admitted and res.synthesized_branch is not None
    assert res.synthesized_branch.status == BranchStatus.SYNTHESIZED
    assert pool.promote_branch("b_synth", target_layer=KnowledgeLayer.L2_SCIENTIFIC)
    assert pool.branches["b_synth"].status == BranchStatus.CANONICAL

    # LR-4: total CAKI strictly < 1 - k_min
    total_caki = pool.compute_total_caki()
    assert 0.0 < total_caki < 1.0 - pool.k_min

    # Wisdom Marketplace scoring
    mkt = WisdomMarketplace()
    listing = mkt.publish(pool.branches["b_synth"], c_problem_bits=512.0, elapsed_s=0.02)
    assert listing.certified and listing.p_wisdom_bits_per_s > 0.0
