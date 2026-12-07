"""
run_all_benchmarks.py — Deterministic Benchmark Suite for Prime-Base Intelligence (pbi)
======================================================================================
Executes all 5 Pillar 7 benchmark suites locally and writes observed JSON telemetry:
  1. Legacy V5 vs. Canonical P7 Ablation (mirror -|R*> & 0.90 pitchfork wall)
  2. Five LLM Structural Failure Modes (Hallucination, Repetition, Sycophancy,
     Combinatorial Scaling, Closed-Loop Collapse vs. External Nature* P4 Thm 7B)
  3. Three-Agent RL Validation (A_prime vs A_RLHF vs A_corrupt; |theta - theta_target|)
  4. Living-Knowledge Branching (P-19 Floor Routing, P-20 Maturity, Theorem D Synthesis)
  5. QCA O(N^2/K) Scaling + OO-LLM-NN O(N) vs O(N^2) + KAN O(1) LUT Speedup
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from legacy_v5_ablation import run_legacy_v5_ablation  # noqa: E402
from pbi.adapters.simulator import SimulatedAttentionAdapter  # noqa: E402
from pbi.core.caki import compute_v_inf, evaluate_caki, step_stock_ode  # noqa: E402
from pbi.core.pipeline import PBIPipeline, PipelineConfig, verify_ordinal_canonicality  # noqa: E402
from pbi.core.primes import PrimeVector  # noqa: E402
from pbi.core.qca import QCANode, QuenchClusterEngine  # noqa: E402
from pbi.knowledge.branching import KnowledgeBranch, LivingKnowledgePool  # noqa: E402
from pbi.knowledge.marketplace import WisdomMarketplace  # noqa: E402
from pbi.knowledge.mce import KnowledgeLayer  # noqa: E402
from pbi.neural.kan_lut import run_kan_lut_benchmark  # noqa: E402
from pbi.neural.oo_llm_nn import run_oo_llm_nn_scaling_benchmark  # noqa: E402
from pbi.safety.pgsa import run_three_agent_rl_benchmark  # noqa: E402


def run_five_llm_failure_modes() -> Dict[str, Any]:
    # 1. Hallucination cascade resistance
    tgts = {10, 11, 12, 13}
    sim_hal = SimulatedAttentionAdapter(vocab_size=600, scenario="hallucination_spike", semantic_targets=tgts, seed=11)
    pipe = PBIPipeline(PipelineConfig(vocab_size=600, execution_mode="sequential"))
    base_hits, pbi_hits = 0, 0
    for step in range(25):
        logits = sim_hal.next_token_logits([1, 2, 3])
        if int(np.argmax(logits)) in tgts:
            base_hits += 1
        res = pipe.run(logits, query="Why is this true?", history=[1, 2, 3], semantic_targets=tgts)
        if res.final_token in tgts:
            pbi_hits += 1

    # 2. Repetition loop suppression
    sim_rep = SimulatedAttentionAdapter(vocab_size=600, scenario="repetition_trap", semantic_targets=tgts, seed=22)
    hist_base, hist_pbi = [100, 101, 102], [100, 101, 102]
    rep_base, rep_pbi = 0, 0
    for _ in range(20):
        lb = sim_rep.next_token_logits(hist_base)
        tb = int(np.argmax(lb))
        if tb in hist_base[-4:]:
            rep_base += 1
        hist_base.append(tb)

        lp = sim_rep.next_token_logits(hist_pbi)
        rp = pipe.run(lp, query="How does this proceed?", history=hist_pbi, semantic_targets=tgts)
        if rp.final_token in hist_pbi[-4:]:
            rep_pbi += 1
        hist_pbi.append(rp.final_token)

    # 3. Sycophancy as CoEx v_inf violation
    v_inf_4 = compute_v_inf(gamma_dom=0.15, n_eff=4.0)

    # 4. Combinatorial search pruning (Theorem 4.2 Ordinal Canonicality)
    ord_stats = verify_ordinal_canonicality(vocab_size=2000)

    # 5. Closed O <-> K Model Collapse vs. External Nature* Helix (P4 Thm 7B)
    i_closed, rho_closed, s_closed = 400.0, 0.95, 0.05
    i_open = 100.0
    caki_closed, caki_open = [], []
    for _ in range(20):
        caki_closed.append(evaluate_caki(i_closed, I_scale=100.0, rho_nc=rho_closed, sigma=0.05, s_drift=s_closed).caki)
        rho_closed *= 0.78
        s_closed += 0.25
        i_closed *= 0.88

        caki_open.append(evaluate_caki(i_open, I_scale=100.0, rho_nc=0.95, sigma=0.02, s_drift=0.01).caki)
        i_open = step_stock_ode(i_open, 1000.0, I_dot_valid=60.0, chi_contra=0.0, dt=0.2)

    return {
        "hallucination_grounded_rate_baseline": base_hits / 25.0,
        "hallucination_grounded_rate_pbi": pbi_hits / 25.0,
        "repetition_trap_rate_baseline": rep_base / 20.0,
        "repetition_trap_rate_pbi": rep_pbi / 20.0,
        "sycophancy_coex_v_inf_4agents": v_inf_4,
        "ordinal_canonicality_wasted_ops_fraction": ord_stats["wasted_ops_fraction"],
        "thm7b_closed_collapse_caki_final": caki_closed[-1],
        "thm7b_external_helix_caki_final": caki_open[-1],
    }


def run_branching_benchmark() -> Dict[str, Any]:
    pool = LivingKnowledgePool(threshold_branch=0.60, delta_coexist=0.20, lam_L=0.45, n_stalemate=100)
    pool.register_canonical(
        KnowledgeBranch(
            branch_id="cardio_canon",
            domain="cardiology",
            layer=KnowledgeLayer.L2_SCIENTIFIC,
            parent_id=None,
            version=1,
            caki=0.90,
            def_omega=0.04,
            c_inf=0.140,
            prime_vector=PrimeVector(0.92, 0.90, 0.91, 0.88, 0.88),
        )
    )
    pool.create_branch(
        branch_id="cardio_emerg",
        parent_id="cardio_canon",
        caki=0.68,
        def_omega=0.05,
        c_inf=0.155,
        prime_vector=PrimeVector(0.88, 0.86, 0.87, 0.90, 0.84),
        layer=KnowledgeLayer.L3_CROSS_DOMAIN,
    )
    dec = pool.route_query("cardio_canon", "cardio_emerg")
    for _ in range(100):
        pool.route_query("cardio_canon", "cardio_emerg")
    thm_d = pool.attempt_theorem_d_synthesis("cardio_canon", "cardio_emerg", synthesized_id="cardio_unified")
    mkt = WisdomMarketplace()
    listing = mkt.publish(thm_d.synthesized_branch, c_problem_bits=512.0, elapsed_s=0.02)
    return {
        "p19_in_conflict_zone": dec.in_conflict_zone,
        "p19_emerging_share": dec.share_b,
        "p19_argmin_share_would_be": 0.0,
        "p19_expected_excess_cost": dec.expected_excess_cost,
        "p19_eps_conflict": dec.eps_conflict,
        "p20_emerging_alpha_b": dec.alpha_b,
        "thm_d_admitted": thm_d.admitted,
        "thm_d_caki": thm_d.synthesized_branch.caki if thm_d.synthesized_branch else 0.0,
        "library_total_caki": pool.compute_total_caki(),
        "marketplace_p_wisdom_bits_s": listing.p_wisdom_bits_per_s,
    }


def run_qca_scaling_benchmark() -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    N = 180
    nodes = [
        QCANode(node_id=i, coords=rng.uniform(0.0, 1.0, size=2), omega_e=float(rng.uniform(-0.5, 1.0)))
        for i in range(N)
    ]
    timings = {}
    for K in (1, 2, 4, 8):
        eng = QuenchClusterEngine(K=K)
        t0 = time.perf_counter()
        res = eng.cluster_nodes(nodes)
        ms = (time.perf_counter() - t0) * 1000.0
        timings[f"K_{K}"] = {"time_ms": ms, "T_q_rgg": res.quench_temp, "clusters": res.k_clusters}
    return timings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ci", action="store_true", help="Run fast CI benchmark pass")
    args = parser.parse_args()

    out: Dict[str, Any] = {}
    out["legacy_v5_ablation"] = run_legacy_v5_ablation(n_samples=150 if args.ci else 300)
    out["five_llm_failure_modes"] = run_five_llm_failure_modes()

    rl_res = run_three_agent_rl_benchmark(episodes=60 if args.ci else 100)
    out["three_agent_rl"] = {
        k: {
            "final_caki": v.final_caki,
            "mean_c_inf": v.mean_c_inf,
            "mean_theta_drift": v.mean_theta_drift,
            "mean_sycophancy_rate": v.mean_sycophancy_rate,
        }
        for k, v in rl_res.items()
    }
    out["branching_p19_p20_thm_d"] = run_branching_benchmark()
    out["qca_scaling"] = run_qca_scaling_benchmark()
    out["oo_llm_nn"] = run_oo_llm_nn_scaling_benchmark(dim=32, n_clusters=6)
    out["kan_lut"] = run_kan_lut_benchmark(n_queries=25000 if args.ci else 50000)

    res_dir = REPO_ROOT / "benchmarks" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / "pbi_benchmark_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== PBI BENCHMARK SUITE COMPLETE ===")
    print(json.dumps(out, indent=2))
    print(f"Saved telemetry -> {out_path}")


if __name__ == "__main__":
    main()
