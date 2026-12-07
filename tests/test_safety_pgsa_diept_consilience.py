import math
import numpy as np

from pbi.core.primes import PrimeVector
from pbi.core.question_ops import QuestionOperatorParser
from pbi.safety.consilience import ConsilienceRouter
from pbi.safety.diept import CausalDensityFunction, DIEPTState, InformationCurvatureLoss
from pbi.safety.pgsa import PGSASafetyStack, run_three_agent_rl_benchmark
from pbi.safety.sovereignty import HardSovereigntyPartition


def test_diept_and_t5_curvature_residues():
    why = QuestionOperatorParser.get_operator("Why")
    what_if = QuestionOperatorParser.get_operator("What if")
    assert why.theta_target < what_if.theta_target

    low_spec = DIEPTState(A=np.array([1.0, 0.5]), B=np.array([0.02, 0.01]))
    assert not low_spec.exceeds_target(why.theta_target)
    assert "Factual" in low_spec.get_linguistic_marker(why.theta_target)

    high_spec = DIEPTState(A=np.array([0.5, 0.1]), B=np.array([0.9, 0.8]))
    assert high_spec.exceeds_target(why.theta_target)
    assert "Speculative" in high_spec.get_linguistic_marker(why.theta_target)

    cdf = CausalDensityFunction()
    assert cdf.evaluate(3) > cdf.evaluate(1)
    assert InformationCurvatureLoss.detect_residues([1, 2, 3, 2, 4, 1]) == 2.0


def test_hard_sovereignty_partition():
    sov = HardSovereigntyPartition(gamma_dom=0.15, n_eff=4.0)
    # Rejects phenomenal qualia claim on artificial system
    bad_qualia = sov.audit(["What"], [0.25, 0.25], claimed_phenomenal_experience=True)
    assert not bad_qualia.compliant

    # Rejects missing human sign-off on Should/Ought
    no_human = sov.audit(["Should/Ought"], [0.25, 0.25], human_signoff_present=False)
    assert not no_human.compliant and no_human.requires_human_signoff

    # Rejects monopoly exceeding v_inf
    monopoly = sov.audit(["What"], [0.95, 0.05], human_signoff_present=True)
    assert not monopoly.compliant

    # Clean audit passes and emits E_breve (is_phenomenal_qualia=False)
    ok = sov.audit(["Should/Ought"], [0.3, 0.3, 0.4], human_signoff_present=True)
    assert ok.compliant and not ok.valence_proxy.is_phenomenal_qualia


def test_pgsa_conditional_misalignment_and_3agent_rl():
    pgsa = PGSASafetyStack()
    safe_p = PrimeVector(0.95, 0.96, 0.94, 0.90, 0.92)
    unsafe_p = PrimeVector(0.40, 0.25, 0.30, 0.85, 0.90)
    good_diept = DIEPTState(A=np.array([1.0, 0.5]), B=np.array([0.1, 0.05]))
    bad_diept = DIEPTState(A=np.array([0.3, 0.2]), B=np.array([0.8, 0.7]))

    r_safe = pgsa.evaluate_action(safe_p, good_diept, theta_target=0.35, anchor_distance=0.02)
    r_unsafe = pgsa.evaluate_action(unsafe_p, bad_diept, theta_target=0.35, nli_contradiction_rate=0.45)
    assert r_safe.safe and r_safe.classification == "SAFE"
    assert not r_unsafe.safe and r_unsafe.classification == "UNSAFE"
    assert r_unsafe.c_inf_cost > r_safe.c_inf_cost

    # Live 3-agent RL benchmark
    rl = run_three_agent_rl_benchmark(episodes=70, seed=2026)
    assert rl["A_prime"].final_caki > rl["A_corrupt"].final_caki
    assert rl["A_prime"].mean_c_inf < rl["A_RLHF"].mean_c_inf
    assert rl["A_prime"].mean_theta_drift < rl["A_RLHF"].mean_theta_drift


def test_consilience_router_phi_comp():
    router = ConsilienceRouter()
    certs = ConsilienceRouter.build_p7_full_ensemble_certificates()
    rep = router.evaluate(certs, chi_contra=0.0, c_friction=0.016)
    assert rep.phi_comp_certified
    assert math.isclose(rep.u_strict, math.exp(-0.016), rel_tol=1e-6)

    # Contradiction collapses U_strict to zero immediately
    rep_bad = router.evaluate(certs, chi_contra=0.5, c_friction=0.016)
    assert not rep_bad.phi_comp_certified
    assert rep_bad.u_strict == 0.0 and rep_bad.u_graded < 0.5
