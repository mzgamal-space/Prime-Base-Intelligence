import math
import numpy as np

from pbi.core.caki import compute_k_min, compute_v_inf, evaluate_caki, step_stock_ode, wisdom_power_bits_per_s
from pbi.core.cost_functional import (
    C_inf,
    C_train,
    adapt_lambda_contractive,
    is_jdc_compliant,
    proj_jdc_simplex,
    tie_weights_3_to_5,
)
from pbi.core.primes import (
    EQUILIBRIUM_ALPHA,
    PRIME_ORDER,
    D_canon,
    H_canon,
    PrimeVector,
    check_dual_condition_bifurcation,
    pullback_b_cost,
    taylor_violation_tensor,
)
from pbi.core.question_ops import (
    CANONICAL_QUESTION_OPS,
    QuestionOperatorParser,
    compute_pareto_excess_matrix,
)


def test_canonical_prime_order_and_cardinal_values():
    assert PRIME_ORDER == ("O", "J", "K", "M", "P")
    pv = PrimeVector(order=0.90, justice=0.80, knowledge=0.70, mercy=0.60, power=0.50)
    arr = pv.to_array()
    assert list(arr) == [0.90, 0.80, 0.70, 0.60, 0.50]
    assert math.isclose(pv.leontief_compliance(), 0.50)
    assert math.isclose(pv.wisdom(), 0.50)
    assert math.isclose(pv.peace(), 0.60 * 0.80)
    assert math.isclose(pv.creativity_gamma(), 0.70 * 0.60)
    assert math.isclose(pv.evolving_order(), 0.70 * 0.60 * 0.80)
    assert pv.moral_metric() > 0.0


def test_p3_hessian_pitchfork_wall_and_dual_bifurcation():
    a_star = np.full(5, EQUILIBRIUM_ALPHA)
    assert abs(H_canon(a_star)) < 1e-24
    D_star = D_canon(a_star)
    eigs = np.sort(np.linalg.eigvalsh(D_star))
    assert np.allclose(eigs, [0.4, 0.4, 0.4, 0.4, 8.0], atol=1e-12)
    assert abs(np.trace(D_star) - 9.6) < 1e-12

    W_D = np.diag([1.25, 1.00, 0.75, 1.25, 0.75])
    a_D_star = np.linalg.solve(np.sqrt(W_D), a_star)

    # At exact pitchfork boundary alpha^T W_D alpha = 0.90, lambda_min == 0 -> NOT crystallized
    a_crit = math.sqrt(0.90) * a_D_star
    bif_crit = check_dual_condition_bifurcation(a_crit, W_D, tau_bif=0.05)
    assert abs(bif_crit.lambda_min) < 1e-12
    assert not bif_crit.crystallized

    # Mirror negative orthant -a_D_star must be rejected
    bif_neg = check_dual_condition_bifurcation(-a_D_star, W_D, tau_bif=0.05)
    assert not bif_neg.in_orthant
    assert not bif_neg.crystallized

    # Inside crystallization basin
    bif_ok = check_dual_condition_bifurcation(a_D_star, W_D, tau_bif=0.05)
    assert bif_ok.crystallized and bif_ok.pitchfork_safe and bif_ok.drift_safe

    # Pullback B_cost^(D) SPD check & outer-product G_uv
    J_D = np.eye(5, 3)
    B_cost = pullback_b_cost(10.0, J_D, np.sqrt(W_D) @ D_star @ np.sqrt(W_D))
    assert np.all(np.linalg.eigvalsh(B_cost) > 0.0)
    G = taylor_violation_tensor(np.array([0.1, -0.2, 0.0, 0.1, 0.0]))
    assert G.shape == (5, 5)


def test_prop1_1_log_barrier_equivalence_and_jdc():
    rng = np.random.default_rng(123)
    for _ in range(50):
        p = rng.uniform(0.1, 0.99, size=5)
        pv = PrimeVector.from_array(p)
        lam3 = proj_jdc_simplex(rng.uniform(0.0, 1.0, size=3), margin=0.05)
        assert is_jdc_compliant(lam3, margin=0.05)
        lam5 = tie_weights_3_to_5(lam3)
        for mode in ("log_barrier", "linear_surrogate"):
            ct = C_train(pv, lam5, mode=mode)
            ci = C_inf(pv, lam3, mode=mode)
            assert abs(ct - ci) < 1e-12
        ct_log = C_train(pv, lam5, mode="log_barrier")
        assert abs(math.exp(-ct_log) - float(np.prod(p ** lam5))) < 1e-12

    # Contractive simplex adaptation (P3 Thm 6.1)
    w_cur = np.array([0.25, 0.55, 0.20])
    w_tgt = np.array([0.15, 0.65, 0.20])
    for _ in range(25):
        w_cur = adapt_lambda_contractive(w_cur, w_tgt, eta=0.4)
    assert np.linalg.norm(w_cur - w_tgt) < 1e-5


def test_contractive_caki_bounds_and_stock_ode():
    k_min = compute_k_min(delta_act=1.0, I_cap=1000.0, P_budget=6.0, dt_min=1.0)
    for I_nc in [0.0, 50.0, 400.0, 1000.0]:
        st = evaluate_caki(I_nc=I_nc, I_scale=100.0, k_D=0.42, k_min=k_min, rho_nc=0.95, sigma=0.03)
        assert 0.0 <= st.caki < 1.0 - k_min + 1e-15 < 1.0
    assert compute_v_inf(0.2, 4.0) == 1.0 / 1.8

    # High contradiction decays I_nc (Cor 4.1)
    I_curr = 400.0
    for _ in range(20):
        I_curr = step_stock_ode(I_curr, 1000.0, I_dot_valid=5.0, chi_contra=1.4)
    assert I_curr < 100.0
    assert wisdom_power_bits_per_s(256.0, 0.8, 0.5) > 0.0


def test_stage_a0_eleven_question_ops_and_pareto_excess():
    assert len(CANONICAL_QUESTION_OPS) == 11
    alphas = [op.alpha_deg for op in CANONICAL_QUESTION_OPS[:10]]
    assert all(a < b for a, b in zip(alphas[:-1], alphas[1:]))
    for op in CANONICAL_QUESTION_OPS:
        assert op.jdc_margin >= 0.05 - 1e-12

    delta_c = compute_pareto_excess_matrix()
    assert delta_c.shape == (11, 11)
    off_diag = delta_c[~np.eye(11, dtype=bool)]
    assert np.all(off_diag > 0.0)

    ops, w5, theta_t, lens = QuestionOperatorParser.parse_query("Why did this happen and what if we change it?")
    assert len(ops) >= 2
    assert abs(float(np.sum(w5)) - 1.0) < 1e-9
    assert theta_t > 0.0 and lens == "Causal_Law"
