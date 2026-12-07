"""
legacy_v5_ablation.py — Isolated Legacy V5 vs. Canonical P7 Ablation Benchmark
===============================================================================
Demonstrates why Pillar 3 v6.0 and Pillar 4 v4.0 fixes are mandatory:
  1. Legacy V5 unconstrained H(R) = Var(a) + (sum(a^2) - 1)^2 admits the mirror
     global minimum -|R*> in R^5, whereas P7 enforces the H_P^+ non-negative orthant.
  2. Legacy V5 single-trace gate Tr(D_mu_nu) <= 5.0 passes states inside the
     non-convex pitchfork zone (alpha^T W_D alpha < 0.90, including the collapsed origin
     alpha = 0 where H(0) = 1.0 <= 5.0!), whereas P7 Dual-Condition Bifurcation
     rejects 100% of non-convex states.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from pbi.core.primes import EQUILIBRIUM_ALPHA, H_canon, check_dual_condition_bifurcation


def run_legacy_v5_ablation(n_samples: int = 200, seed: int = 2026) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    W_D = np.eye(5, dtype=np.float64)
    a_star = np.full(5, EQUILIBRIUM_ALPHA)

    # 1. Mirror minimum -|R*> check
    mirror = -a_star
    legacy_h_mirror = H_canon(mirror)  # 0.0 in legacy unconstrained R^5!
    p7_mirror = check_dual_condition_bifurcation(mirror, W_D, tau_bif=0.05)

    # 2. Collapsed / sub-0.90 pitchfork states where legacy Tr <= 5.0 falsely passes
    sub_wall_false_passes = 0
    p7_false_passes = 0
    for _ in range(n_samples):
        # Sample inside alpha^T W_D alpha < 0.85 (non-convex collapsed region)
        raw = rng.uniform(0.0, 1.0, size=5)
        raw = raw / (np.linalg.norm(raw) + 1e-12) * float(rng.uniform(0.0, math_sqrt_085 := 0.92))
        if float(raw @ W_D @ raw) >= 0.90:
            continue
        # Legacy single-trace proxy Tr(D) = 5 * H(alpha) <= 5.0
        legacy_tr_proxy = 5.0 * H_canon(raw)
        if legacy_tr_proxy <= 5.0:
            sub_wall_false_passes += 1
        bif = check_dual_condition_bifurcation(raw, W_D, tau_bif=0.05)
        if bif.crystallized:
            p7_false_passes += 1

    return {
        "legacy_mirror_H": float(legacy_h_mirror),
        "p7_mirror_rejected": float(not p7_mirror.crystallized),
        "legacy_sub090_false_passes": float(sub_wall_false_passes),
        "p7_sub090_false_passes": float(p7_false_passes),
        "samples_tested": float(n_samples),
    }
