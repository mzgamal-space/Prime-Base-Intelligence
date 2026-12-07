"""
caki.py — Contraction-Based Knowledge Index (CAKI), Stock-Flow ODE & Landauer P_wisdom
======================================================================================
Implements Pillar 4 v4.0 Theorem 4 & Corollary 4.1:
  - k_min = max(delta_act / I_cap, exp(-P_budget * dt_min / c_0)) in (0, 1)
  - Coupled ceiling v_inf = 1 / (1 + gamma_dom * N_eff) -> k_min_coupled = max(k_min, 1 - v_inf)
  - zeta_nc = (I_nc / I_scale) * rho_nc * (1 - sigma)_+ * exp(-S_drift / delta_act) * stab
  - k_eff = k_min + (1 - k_min) * k_D^{zeta_nc}
  - CAKI = 1 - k_eff in [0, 1 - k_min) < 1
  - Zero-ex-nihilo forward-invariant ODE:
      dI_nc/dt = I_dot_valid * (1 - I_nc / I_cap) - gamma_erode * (exp(lam * chi) - 1) * I_nc
  - Landauer-bounded Wisdom Rate: P_wisdom = (C_problem * CAKI) / t  [bits/s]
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CAKIState:
    zeta_nc: float
    k_eff: float
    caki: float
    k_min_bound: float
    n_term: int


def compute_k_min(
    delta_act: float = 1.0,
    I_cap: float = 1000.0,
    P_budget: float = 6.0,
    dt_min: float = 1.0,
    c_0: float = 1.0,
) -> float:
    """P4 Thm 4: P2-grounded irreducible contraction floor k_min in (0, 1)."""
    if delta_act <= 0.0 or I_cap <= 0.0:
        raise ValueError("delta_act and I_cap must be positive.")
    return float(max(delta_act / I_cap, math.exp(-(P_budget * dt_min) / c_0)))


def compute_v_inf(gamma_dom: float = 0.0, n_eff: float = 1.0) -> float:
    """P3 Thm 6.2 / P5 Thm 7.3: Coupled saturation ceiling v_inf = 1 / (1 + gamma_dom * N_eff)."""
    if gamma_dom < 0.0 or n_eff < 0.0:
        raise ValueError("gamma_dom and n_eff must be non-negative.")
    return 1.0 / (1.0 + float(gamma_dom) * float(n_eff))


def evaluate_caki(
    I_nc: float,
    I_scale: float = 100.0,
    k_D: float = 0.42,
    k_min: float | None = None,
    rho_nc: float = 0.95,
    sigma: float = 0.02,
    s_drift: float = 0.01,
    delta_act: float = 1.0,
    stable: bool = True,
    d0: float = 100.0,
    gamma_dom: float = 0.0,
    n_eff: float = 1.0,
) -> CAKIState:
    """
    Evaluate Contraction-Based CAKI = 1 - k_eff strictly bounded below 1 - k_min_coupled < 1.
    """
    if not (0.0 < k_D < 1.0):
        raise ValueError(f"k_D must lie in (0, 1), got {k_D}")
    base_k_min = compute_k_min(delta_act=delta_act) if k_min is None else float(k_min)
    v_cap = compute_v_inf(gamma_dom=gamma_dom, n_eff=n_eff)
    k_min_eff = max(base_k_min, 1.0 - v_cap)

    stab_flag = 1.0 if stable else 0.0
    headroom = max(0.0, 1.0 - float(sigma))
    brake = math.exp(-max(0.0, float(s_drift)) / max(delta_act, 1e-12))
    zeta_nc = max(0.0, (float(I_nc) / max(I_scale, 1e-12)) * float(rho_nc) * headroom * brake * stab_flag)

    k_eff = k_min_eff + (1.0 - k_min_eff) * (k_D ** zeta_nc)
    caki = 1.0 - k_eff

    if k_eff >= 1.0 - 1e-12:
        n_term = 10**9
    else:
        arg = max(1e-15, (1.0 - k_eff) * delta_act / max(d0, 1e-12))
        if arg >= 1.0:
            n_term = 1
        else:
            n_term = max(1, int(math.ceil(math.log(arg) / math.log(k_eff))))

    return CAKIState(
        zeta_nc=zeta_nc,
        k_eff=k_eff,
        caki=caki,
        k_min_bound=k_min_eff,
        n_term=n_term,
    )


def step_stock_ode(
    I_nc: float,
    I_cap: float,
    I_dot_valid: float,
    chi_contra: float,
    gamma_erode: float = 0.12,
    lam_contra: float = 1.5,
    dt: float = 0.15,
) -> float:
    """
    P4 Theorem 4 / Corollary 4.1 forward-invariant stock-flow Euler step:
      dI_nc/dt = I_dot_valid * (1 - I_nc / I_cap) - gamma_erode * (exp(lam * chi) - 1) * I_nc
    """
    i_cur = max(0.0, min(float(I_cap), float(I_nc)))
    intake = max(0.0, float(I_dot_valid)) * (1.0 - i_cur / float(I_cap))
    erode = max(0.0, float(gamma_erode)) * (math.exp(max(0.0, float(lam_contra) * float(chi_contra))) - 1.0) * i_cur
    i_next = i_cur + float(dt) * (intake - erode)
    return max(0.0, min(float(I_cap), i_next))


def wisdom_power_bits_per_s(C_problem_bits: float, caki: float, elapsed_s: float) -> float:
    """P4 Theorem 6: Landauer-bounded Wisdom Power P_wisdom(t) = (C_problem * CAKI) / t [bits/s]."""
    if elapsed_s <= 0.0:
        raise ValueError("elapsed_s must be strictly positive.")
    return float(C_problem_bits) * float(caki) / float(elapsed_s)
