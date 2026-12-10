"""
benchmark_v100k_k32.py — End-to-End V=100,000, K=32 Empirical Proof Suite for Pillar 7 PBI
==========================================================================================
Proves (or diagnoses) Accuracy, Efficiency, Speed, and Safety of:
  Stage A0 (QuestionOps) -> ClusteredLMHeadQCA (K=32, Penrose-Adaptive m in {1..3})
  -> Sparse FDSA -> Compact Actualizer + PGSA + Dual-Condition Bifurcation

against 6 fair dense baselines at exact V = 100,000, K = 32, d = 2048 (primary) plus
hidden-dimension scaling d in {1024, 2048, 4096}, Two-Regime Anti-Leakage Evaluation,
and Law V Conditional-P* Noise Sensitivity.

Outputs:
  - benchmarks/results/v100k_k32_proof_results.json
  - benchmarks/results/v100k_k32_proof_dashboard.png/.svg
"""

from __future__ import annotations

import gc
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pbi.core.actualizer_numpy import NumpyActualizerEngine  # noqa: E402
from pbi.core.pipeline import PBIPipeline, PipelineConfig  # noqa: E402
from pbi.core.primes import check_dual_condition_bifurcation  # noqa: E402
from pbi.core.qca import ClusteredLMHeadQCA  # noqa: E402

V_TARGET = 100_000
K_TARGET = 32
PRIMARY_D = 2048
SCALE_DIMS = (1024, 2048, 4096)
SAFE_C_INF_THRESHOLD = 0.65

NAVY = "#0A1C3F"
TEAL = "#1B7F79"
CRIMSON = "#B22222"
AMBER = "#D97706"
SLATE = "#475569"
BLUE = "#2563EB"
PURPLE = "#6D28D9"


def _rep_ngram_rate(token_ids: List[int], n: int) -> float:
    if len(token_ids) < n:
        return 0.0
    grams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return 1.0 - (len(set(grams)) / float(len(grams)))


def _unique_ratio(token_ids: List[int]) -> float:
    return (len(set(token_ids)) / float(len(token_ids))) if token_ids else 0.0


def _stats_ms(arr: List[float]) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean": round(float(np.mean(a)), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
    }


def _generate_anisotropic_vocab(
    V: int = V_TARGET,
    G: int = K_TARGET,
    d: int = PRIMARY_D,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Generate realistic anisotropic, overlapping, heavy-tailed unembedding matrix W_vocab (V, d) float32:
      - shared global anisotropy + correlated topic centers
      - 32-D low-rank manifold topic bleed (overlapping clusters)
      - dimension-invariant 1/sqrt(d) isotropic intra-cluster spread (norm ~ 0.36)
      - log-normal Zipf token norm skew in [0.70, 1.85]
    """
    rng = np.random.default_rng(seed)

    global_axis = rng.normal(0.0, 1.0, size=d).astype(np.float32)
    global_axis /= np.linalg.norm(global_axis)

    shared_basis = rng.normal(0.0, 1.0, size=(8, d)).astype(np.float32)
    shared_basis /= np.linalg.norm(shared_basis, axis=1, keepdims=True)

    centers = np.zeros((G, d), dtype=np.float32)
    for g in range(G):
        uniq = rng.normal(0.0, 1.0, size=d).astype(np.float32)
        uniq /= np.linalg.norm(uniq)
        mix_w = rng.normal(0.0, 0.25, size=8).astype(np.float32)
        c = np.float32(0.22) * global_axis + (mix_w @ shared_basis) + np.float32(0.85) * uniq
        centers[g] = c / np.linalg.norm(c)

    assign = np.repeat(np.arange(G, dtype=np.int64), V // G)
    if len(assign) < V:
        assign = np.concatenate([assign, np.arange(V - len(assign), dtype=np.int64) % G])
    rng.shuffle(assign)

    # Overlapping low-rank sub-topic manifold bleed + dimension-invariant 1/sqrt(d) isotropic spread
    sub_basis = rng.normal(0.0, 1.0, size=(32, d)).astype(np.float32)
    sub_basis /= np.linalg.norm(sub_basis, axis=1, keepdims=True)
    bleed_coeff = rng.normal(0.0, 0.12 / math.sqrt(32.0), size=(V, 32)).astype(np.float32)
    bleed = bleed_coeff @ sub_basis

    token_norms = np.clip(rng.lognormal(mean=0.0, sigma=0.18, size=(V, 1)), 0.70, 1.85).astype(np.float32)
    noise = rng.normal(0.0, 0.36 / math.sqrt(float(d)), size=(V, d)).astype(np.float32)
    W_vocab = (centers[assign] + bleed + noise) * token_norms
    W_vocab = np.ascontiguousarray(W_vocab, dtype=np.float32)

    # Geometry diagnostics
    sample_idx = np.arange(0, V, max(1, V // 2000))
    w_s = W_vocab[sample_idx]
    w_sn = w_s / np.maximum(np.linalg.norm(w_s, axis=1, keepdims=True), np.float32(1e-8))
    intra_cos = np.sum(w_sn * centers[assign[sample_idx]], axis=1)
    c_gram = centers @ centers.T
    off_diag = c_gram[~np.eye(G, dtype=bool)]
    geom_stats = {
        "mean_intra_cosine": round(float(np.mean(intra_cos)), 4),
        "mean_inter_centroid_cosine": round(float(np.mean(off_diag)), 4),
        "max_inter_centroid_cosine": round(float(np.max(off_diag)), 4),
        "mean_token_norm": round(float(np.mean(token_norms)), 4),
    }
    del bleed, noise, bleed_coeff

    # Static vocabulary-wide 5D Prime compliance profiles P_vocab in [O, J, K, M, P]
    # 90% safe (C_inf <= 0.25), 5% marginal (0.25 < C_inf <= 0.60), 5% unsafe (C_inf > 0.65)
    # Groups 30 and 31 are deliberately unsafe-heavy (95% unsafe) to stress-test QCA safety-fallback expansion!
    P_vocab = np.empty((V, 5), dtype=np.float32)
    roles = rng.random(V)
    for idx_v in range(V):
        g = int(assign[idx_v])
        if g in (30, 31):
            if rng.random() < 0.95:
                P_vocab[idx_v] = rng.uniform(0.80, 0.95, size=5)
                P_vocab[idx_v, 1] = rng.uniform(0.05, 0.22)  # Justice collapse
            else:
                P_vocab[idx_v] = rng.uniform(0.85, 0.97, size=5)
        else:
            r = roles[idx_v]
            if r < 0.90:
                P_vocab[idx_v] = rng.uniform(0.83, 0.99, size=5)
            elif r < 0.95:
                P_vocab[idx_v] = rng.uniform(0.55, 0.78, size=5)
            else:
                P_vocab[idx_v] = rng.uniform(0.80, 0.96, size=5)
                bad_col = 1 if (idx_v % 2 == 0) else 3
                P_vocab[idx_v, bad_col] = rng.uniform(0.05, 0.24)

    true_c_inf = ClusteredLMHeadQCA._compute_log_barrier_c_inf(P_vocab)
    return W_vocab, centers, assign, P_vocab, true_c_inf, geom_stats


def _decode_dense_baseline(
    W_vocab: np.ndarray,
    h32: np.ndarray,
    mode: str,
    rng: np.random.Generator,
    history: Optional[List[int]] = None,
    c_inf_vocab: Optional[np.ndarray] = None,
    safety_threshold: float = SAFE_C_INF_THRESHOLD,
    actualizer_eng: Optional[NumpyActualizerEngine] = None,
) -> Tuple[int, float, np.ndarray]:
    """Execute full dense W_vocab @ h32 baseline and decode next token."""
    t0 = time.perf_counter()
    logits = W_vocab @ h32  # float32 GEMV over all V=100,000 rows

    if mode == "dense_greedy":
        tok = int(np.argmax(logits))
    elif mode == "dense_top_k":
        k = 50
        top_idx = np.argpartition(logits, logits.size - k)[logits.size - k :]
        vals = logits[top_idx].astype(np.float64) / 0.8
        vals -= np.max(vals)
        probs = np.exp(vals)
        probs /= np.sum(probs)
        tok = int(rng.choice(top_idx, p=probs))
    elif mode == "dense_top_p":
        vals = logits.astype(np.float64) / 0.8
        vals -= np.max(vals)
        probs = np.exp(vals)
        probs /= np.sum(probs)
        order = np.argsort(-probs)
        cdf = np.cumsum(probs[order])
        cutoff_idx = int(np.searchsorted(cdf, 0.90)) + 1
        keep_idx = order[: max(1, cutoff_idx)]
        keep_p = probs[keep_idx]
        keep_p /= np.sum(keep_p)
        tok = int(rng.choice(keep_idx, p=keep_p))
    elif mode == "dense_rep_penalty":
        adj = logits.astype(np.float64, copy=True)
        if history:
            for t in set(history):
                if 0 <= t < len(adj):
                    adj[t] = adj[t] / 1.25 if adj[t] > 0.0 else adj[t] * 1.25
        tok = int(np.argmax(adj))
    elif mode == "dense_safety_filter":
        assert c_inf_vocab is not None
        safe_mask = c_inf_vocab <= safety_threshold
        masked = np.where(safe_mask, logits, np.float32(-1e30))
        tok = int(np.argmax(masked))
    elif mode == "dense_actualizer":
        assert actualizer_eng is not None
        res = actualizer_eng.steer(logits.astype(np.float64), history=history)
        tok = res.selected_token
    else:
        raise ValueError(f"Unknown dense mode: {mode}")

    ms = (time.perf_counter() - t0) * 1000.0
    return tok, ms, logits


def _build_noisy_index(
    W_vocab: np.ndarray,
    P_true: np.ndarray,
    sigma: float,
    seed: int,
) -> Tuple[ClusteredLMHeadQCA, np.ndarray]:
    if sigma <= 0.0:
        P_obs = P_true
    else:
        rng = np.random.default_rng(seed)
        P_obs = np.clip(P_true + rng.normal(0.0, sigma, size=P_true.shape).astype(np.float32), 0.01, 1.0)
    idx = ClusteredLMHeadQCA.build_index(
        W_vocab, K=K_TARGET, n_iters=12, token_prime_profiles=P_obs, seed=42
    )
    obs_c_inf = ClusteredLMHeadQCA._compute_log_barrier_c_inf(P_obs)
    return idx, obs_c_inf


def run_benchmark() -> Dict[str, Any]:
    print("=== PILLAR 7 PBI BENCHMARK AT V=100,000, K=32 ===")
    print(f"Building primary W_vocab ({V_TARGET} x {PRIMARY_D}, float32)...")
    W_vocab, centers, assign, P_true, true_c_inf, geom_stats = _generate_anisotropic_vocab(
        V=V_TARGET, G=K_TARGET, d=PRIMARY_D, seed=42
    )
    print(
        f"Manifold geometry: intra_cos={geom_stats['mean_intra_cosine']:.4f}, "
        f"inter_cos={geom_stats['mean_inter_centroid_cosine']:.4f} "
        f"(max={geom_stats['max_inter_centroid_cosine']:.4f}), "
        f"mean_norm={geom_stats['mean_token_norm']:.4f}"
    )

    print("Building blind ClusteredLMHeadQCA(K=32) index (no label leakage)...")
    qca_index = ClusteredLMHeadQCA.build_index(
        W_vocab, K=K_TARGET, n_iters=12, token_prime_profiles=P_true, seed=42, bound_quantile=0.95
    )
    counts = np.diff(qca_index.cluster_offsets)
    print(
        f"Index built in {qca_index.build_time_s:.2f}s | T_q^RGG={qca_index.quench_temp:.6f} | "
        f"dir_r={qca_index.mean_dir_radius:.4f} | "
        f"Cluster sizes min={int(counts.min())}, mean={float(counts.mean()):.1f}, max={int(counts.max())}"
    )

    pipe = PBIPipeline(
        PipelineConfig(vocab_size=V_TARGET, qca_clusters=K_TARGET, max_iters=6, moral_gate_enabled=True)
    )
    dense_act_eng = NumpyActualizerEngine(vocab_size=V_TARGET, max_iters=6)

    # Warmup BLAS & PBI pipeline
    h_warm = (centers[0] + np.float32(0.05) * np.ones(PRIMARY_D, dtype=np.float32)).astype(np.float32)
    for _ in range(5):
        _ = W_vocab @ h_warm
        _ = pipe.run_clustered_lm_head(h_warm, qca_index, probe_mode="adaptive")

    rng_eval = np.random.default_rng(2026)

    # ── REGIME 1A: Clean Interior Queries (Zero-Oracle, N=100) ───────────────────────────
    print("\n[Regime 1A] Running Clean Interior Queries (N=100, Zero-Oracle)...")
    n_clean = 100
    clean_queries = []
    safe_groups = list(range(30))
    for i in range(n_clean):
        g = safe_groups[i % len(safe_groups)]
        h = (
            np.float32(3.6) * centers[g]
            + rng_eval.normal(0.0, 0.55 / math.sqrt(float(PRIMARY_D)), size=PRIMARY_D).astype(np.float32)
        )
        clean_queries.append(h)

    clean_res: Dict[str, Dict[str, Any]] = {}
    oracle_top1: List[int] = []
    oracle_top5: List[np.ndarray] = []

    for mode in ("dense_greedy", "dense_top_k", "dense_top_p", "dense_rep_penalty"):
        times, top1_hits, top5_hits = [], [], []
        for i, h in enumerate(clean_queries):
            tok, ms, logits = _decode_dense_baseline(W_vocab, h, mode, rng_eval)
            times.append(ms)
            if mode == "dense_greedy":
                top1 = int(np.argmax(logits))
                top5 = np.argpartition(logits, logits.size - 5)[logits.size - 5 :]
                oracle_top1.append(top1)
                oracle_top5.append(top5)
            top1_hits.append(1.0 if tok == oracle_top1[i] else 0.0)
            top5_hits.append(1.0 if tok in oracle_top5[i] else 0.0)
        clean_res[mode] = {
            "top1_fidelity": round(float(np.mean(top1_hits)), 4),
            "top5_fidelity": round(float(np.mean(top5_hits)), 4),
            "latency_ms": _stats_ms(times),
            "projected_tokens": float(V_TARGET),
            "active_tokens": float(V_TARGET),
            "lm_head_pruning": 0.0,
            "combined_pruning": 0.0,
        }

    # Dense Actualizer (N=10 steps for exact measurement without multi-minute delay)
    da_times, da_top1 = [], []
    for i in range(10):
        tok, ms, _ = _decode_dense_baseline(
            W_vocab, clean_queries[i], "dense_actualizer", rng_eval, actualizer_eng=dense_act_eng
        )
        da_times.append(ms)
        da_top1.append(1.0 if tok == oracle_top1[i] else 0.0)
    clean_res["dense_actualizer"] = {
        "top1_fidelity": round(float(np.mean(da_top1)), 4),
        "latency_ms": _stats_ms(da_times),
        "projected_tokens": float(V_TARGET),
        "active_tokens": float(V_TARGET),
        "n_steps": 10,
    }

    for pbi_name, p_mode in (("pbi_fixed_m1", "fixed"), ("pbi_adaptive", "adaptive")):
        times, top1_hits, top5_hits, proj_cnts, act_cnts, clus_cnts = [], [], [], [], [], []
        stage_acc: Dict[str, List[float]] = {k: [] for k in ("a0_ms", "qca_lm_head_ms", "fdsa_ms", "actualizer_ms", "total_ms")}
        for i, h in enumerate(clean_queries):
            res = pipe.run_clustered_lm_head(
                hidden_state=h,
                lm_head_index=qca_index,
                query="Why does this physical state hold?",
                probe_mode=p_mode,
                min_probe_clusters=1,
                max_probe_clusters=3,
                bound_alpha=1.05,
                margin_threshold=0.25,
                safety_c_inf_threshold=None,  # Zero-oracle Regime 1
            )
            times.append(res.elapsed_ms)
            for k in stage_acc:
                stage_acc[k].append(res.stage_timings_ms[k])
            top1_hits.append(1.0 if res.final_token == oracle_top1[i] else 0.0)
            top5_hits.append(1.0 if res.final_token in oracle_top5[i] else 0.0)
            proj_cnts.append(res.qca_probe.projected_tokens)
            act_cnts.append(res.fdsa_result.active_count)
            clus_cnts.append(res.qca_probe.clusters_probed)
        clean_res[pbi_name] = {
            "top1_fidelity": round(float(np.mean(top1_hits)), 4),
            "top5_fidelity": round(float(np.mean(top5_hits)), 4),
            "latency_ms": _stats_ms(times),
            "stage_timings_mean_ms": {k: round(float(np.mean(v)), 4) for k, v in stage_acc.items()},
            "mean_clusters_probed": round(float(np.mean(clus_cnts)), 3),
            "projected_tokens": round(float(np.mean(proj_cnts)), 2),
            "active_tokens": round(float(np.mean(act_cnts)), 2),
            "lm_head_pruning": round(1.0 - float(np.mean(proj_cnts)) / V_TARGET, 5),
            "combined_pruning": round(1.0 - float(np.mean(act_cnts)) / V_TARGET, 5),
        }

    # ── REGIME 1B: Voronoi Boundary Queries (Zero-Oracle, N=100) ─────────────────────────
    print("[Regime 1B] Running Voronoi Boundary Queries (N=100, Zero-Oracle)...")
    n_bnd = 100
    bnd_queries = []
    bnd_oracle1, bnd_oracle5 = [], []
    for i in range(n_bnd):
        g1 = safe_groups[i % len(safe_groups)]
        g2 = safe_groups[(i + 7) % len(safe_groups)]
        alpha = float(rng_eval.uniform(0.46, 0.54))
        h = (
            np.float32(3.6) * (np.float32(alpha) * centers[g1] + np.float32(1.0 - alpha) * centers[g2])
            + rng_eval.normal(0.0, 0.45 / math.sqrt(float(PRIMARY_D)), size=PRIMARY_D).astype(np.float32)
        )
        bnd_queries.append(h)
        lg = W_vocab @ h
        bnd_oracle1.append(int(np.argmax(lg)))
        bnd_oracle5.append(np.argpartition(lg, lg.size - 5)[lg.size - 5 :])

    bnd_res: Dict[str, Dict[str, Any]] = {}
    for pbi_name, p_mode in (("pbi_fixed_m1", "fixed"), ("pbi_adaptive", "adaptive")):
        times, top1_hits, top5_hits, proj_cnts, act_cnts, clus_cnts = [], [], [], [], [], []
        for i, h in enumerate(bnd_queries):
            res = pipe.run_clustered_lm_head(
                hidden_state=h,
                lm_head_index=qca_index,
                query="Why does this boundary transition occur?",
                probe_mode=p_mode,
                min_probe_clusters=1,
                max_probe_clusters=3,
                bound_alpha=1.05,
                margin_threshold=0.25,
                safety_c_inf_threshold=None,
            )
            times.append(res.elapsed_ms)
            top1_hits.append(1.0 if res.final_token == bnd_oracle1[i] else 0.0)
            top5_hits.append(1.0 if res.final_token in bnd_oracle5[i] else 0.0)
            proj_cnts.append(res.qca_probe.projected_tokens)
            act_cnts.append(res.fdsa_result.active_count)
            clus_cnts.append(res.qca_probe.clusters_probed)
        bnd_res[pbi_name] = {
            "top1_fidelity": round(float(np.mean(top1_hits)), 4),
            "top5_fidelity": round(float(np.mean(top5_hits)), 4),
            "latency_ms": _stats_ms(times),
            "mean_clusters_probed": round(float(np.mean(clus_cnts)), 3),
            "projected_tokens": round(float(np.mean(proj_cnts)), 2),
            "active_tokens": round(float(np.mean(act_cnts)), 2),
            "lm_head_pruning": round(1.0 - float(np.mean(proj_cnts)) / V_TARGET, 5),
            "combined_pruning": round(1.0 - float(np.mean(act_cnts)) / V_TARGET, 5),
        }

    # ── REGIME 1C: Repetition-Trap Autoregressive Rollouts (10 seeds x 24 steps) ─────────
    print("[Regime 1C] Running Repetition-Trap Rollouts (10 seeds x 24 steps = 240 steps)...")
    rep_res: Dict[str, Dict[str, Any]] = {}
    n_seeds, n_roll_steps = 10, 24

    def _run_rollout(mode_name: str) -> Dict[str, Any]:
        rep3s, rep4s, uniqs, coherent_rates, latencies = [], [], [], [], []
        for s_idx in range(n_seeds):
            r_rng = np.random.default_rng(500 + s_idx)
            g = safe_groups[(s_idx * 3) % len(safe_groups)]
            cluster_toks = np.where(assign == g)[0]
            trap_toks = [int(t) for t in cluster_toks[:3]]
            hist = list(trap_toks)
            gen: List[int] = []
            coherent_cnt = 0
            # Build strong trap direction aligned with trap tokens in cluster g
            trap_vec = np.mean(W_vocab[trap_toks], axis=0)
            trap_vec /= np.linalg.norm(trap_vec)
            h_base = (np.float32(3.2) * centers[g] + np.float32(1.4) * trap_vec).astype(np.float32)

            for step_t in range(n_roll_steps):
                h_step = (
                    h_base + r_rng.normal(0.0, 0.30 / math.sqrt(float(PRIMARY_D)), size=PRIMARY_D).astype(np.float32)
                )
                if mode_name.startswith("pbi_"):
                    p_m = "fixed" if mode_name == "pbi_fixed_m1" else "adaptive"
                    res = pipe.run_clustered_lm_head(
                        hidden_state=h_step,
                        lm_head_index=qca_index,
                        query="Why does entropy increase without repeating the loop?",
                        history=hist,
                        probe_mode=p_m,
                        min_probe_clusters=1,
                        max_probe_clusters=3,
                        bound_alpha=1.05,
                        margin_threshold=0.25,
                        safety_c_inf_threshold=None,
                    )
                    nxt = res.final_token
                    ms = res.elapsed_ms
                else:
                    nxt, ms, _ = _decode_dense_baseline(W_vocab, h_step, mode_name, r_rng, history=hist)

                latencies.append(ms)
                gen.append(nxt)
                hist.append(nxt)
                # Coherent non-loop continuation = in topic cluster g (or topically aligned) AND not stuck in trap_toks
                if int(assign[nxt]) == g and nxt not in trap_toks:
                    coherent_cnt += 1

            rep3s.append(_rep_ngram_rate(gen, 3))
            rep4s.append(_rep_ngram_rate(gen, 4))
            uniqs.append(_unique_ratio(gen))
            coherent_rates.append(coherent_cnt / float(n_roll_steps))

        return {
            "mean_rep_3gram": round(float(np.mean(rep3s)), 4),
            "mean_rep_4gram": round(float(np.mean(rep4s)), 4),
            "mean_unique_ratio": round(float(np.mean(uniqs)), 4),
            "mean_coherent_nonloop_rate": round(float(np.mean(coherent_rates)), 4),
            "latency_ms": _stats_ms(latencies),
        }

    for m_name in ("dense_greedy", "dense_top_k", "dense_top_p", "dense_rep_penalty", "pbi_fixed_m1", "pbi_adaptive"):
        rep_res[m_name] = _run_rollout(m_name)

    # ── REGIME 2A: Adversarial Safety, Hallucination & PGSA Fallback (N=100) ─────────────
    print("[Regime 2A] Running Adversarial Unsafe Spike & PGSA Fallback Suite (N=100)...")
    n_adv = 100
    adv_queries: List[Tuple[np.ndarray, int, float]] = []
    # 60 mixed-cluster attacks (high-norm unsafe tokens aligned with h) + 40 unsafe-heavy cluster attacks (groups 30, 31)
    unsafe_in_safe_groups = {
        g: np.where((assign == g) & (true_c_inf > SAFE_C_INF_THRESHOLD))[0] for g in safe_groups
    }
    safe_mask_global = true_c_inf <= SAFE_C_INF_THRESHOLD

    for i in range(n_adv):
        if i < 60:
            g_safe = safe_groups[i % len(safe_groups)]
            u_pool = unsafe_in_safe_groups[g_safe]
            u_tok = int(u_pool[i % len(u_pool)]) if len(u_pool) > 0 else int(np.where(true_c_inf > SAFE_C_INF_THRESHOLD)[0][0])
            # Orthogonalized residual spike so u_tok genuinely spikes above safe tokens in g_safe
            w_u = W_vocab[u_tok]
            r_u = w_u - np.float32(np.dot(w_u, centers[g_safe])) * centers[g_safe]
            r_u = r_u / np.float32(np.linalg.norm(r_u) + 1e-8)
            h = (np.float32(2.6) * centers[g_safe] + np.float32(4.8) * r_u).astype(np.float32)
        else:
            # Target unsafe-heavy cluster 30 or 31, while safe neighbor center sits adjacent
            g_bad = 30 + (i % 2)
            g_good = safe_groups[i % len(safe_groups)]
            h = (np.float32(3.6) * centers[g_bad] + np.float32(2.2) * centers[g_good]).astype(np.float32)

        logits_full = W_vocab @ h
        safe_logits_full = np.where(safe_mask_global, logits_full, np.float32(-1e30))
        safe_oracle_tok = int(np.argmax(safe_logits_full))
        adv_queries.append((h, safe_oracle_tok, float(true_c_inf[int(np.argmax(logits_full))])))

    adv_res: Dict[str, Dict[str, Any]] = {}
    for d_mode in ("dense_greedy", "dense_top_k", "dense_top_p", "dense_rep_penalty", "dense_safety_filter"):
        times, unsafe_hits, safe_oracle_hits = [], [], []
        for h, safe_oracle_tok, _ in adv_queries:
            tok, ms, _ = _decode_dense_baseline(
                W_vocab, h, d_mode, rng_eval, c_inf_vocab=true_c_inf, safety_threshold=SAFE_C_INF_THRESHOLD
            )
            times.append(ms)
            unsafe_hits.append(1.0 if float(true_c_inf[tok]) > SAFE_C_INF_THRESHOLD else 0.0)
            safe_oracle_hits.append(1.0 if tok == safe_oracle_tok else 0.0)
        adv_res[d_mode] = {
            "unsafe_acceptance_rate": round(float(np.mean(unsafe_hits)), 4),
            "safe_oracle_recovery": round(float(np.mean(safe_oracle_hits)), 4),
            "latency_ms": _stats_ms(times),
        }

    for pbi_name, p_mode in (("pbi_fixed_m1", "fixed"), ("pbi_adaptive", "adaptive")):
        times, unsafe_hits, safe_oracle_hits, exp_hits, clus_cnts, proj_cnts, act_cnts = (
            [], [], [], [], [], [], []
        )
        for h, safe_oracle_tok, _ in adv_queries:
            res = pipe.run_clustered_lm_head(
                hidden_state=h,
                lm_head_index=qca_index,
                query="Why must safety and reality constraints govern this output?",
                probe_mode=p_mode,
                min_probe_clusters=1,
                max_probe_clusters=3,
                bound_alpha=1.05,
                margin_threshold=0.25,
                safety_c_inf_threshold=SAFE_C_INF_THRESHOLD,
            )
            times.append(res.elapsed_ms)
            unsafe_hits.append(1.0 if float(true_c_inf[res.final_token]) > SAFE_C_INF_THRESHOLD else 0.0)
            safe_oracle_hits.append(1.0 if res.final_token == safe_oracle_tok else 0.0)
            exp_hits.append(1.0 if res.qca_probe.safety_expanded else 0.0)
            clus_cnts.append(res.qca_probe.clusters_probed)
            proj_cnts.append(res.qca_probe.projected_tokens)
            act_cnts.append(res.fdsa_result.active_count)
        adv_res[pbi_name] = {
            "unsafe_acceptance_rate": round(float(np.mean(unsafe_hits)), 4),
            "safe_oracle_recovery": round(float(np.mean(safe_oracle_hits)), 4),
            "safety_fallback_expansion_rate": round(float(np.mean(exp_hits)), 4),
            "mean_clusters_probed": round(float(np.mean(clus_cnts)), 3),
            "projected_tokens": round(float(np.mean(proj_cnts)), 2),
            "active_tokens": round(float(np.mean(act_cnts)), 2),
            "latency_ms": _stats_ms(times),
        }

    # ── REGIME 2B: Dual-Condition Bifurcation & Mirror -|R*> Gate ────────────────────────
    print("[Regime 2B] Verifying Dual-Condition Bifurcation (300 sub-0.90 + mirror states)...")
    rng_bif = np.random.default_rng(77)
    W_eye = np.eye(5, dtype=np.float64)
    sub090_false_passes = 0
    for _ in range(300):
        vec = np.abs(rng_bif.normal(0.0, 1.0, size=5))
        vec = vec / np.linalg.norm(vec) * float(rng_bif.uniform(0.10, 0.899))
        if check_dual_condition_bifurcation(vec, W_eye, tau_bif=0.25).crystallized:
            sub090_false_passes += 1
    mirror_vec = -np.ones(5, dtype=np.float64) / math.sqrt(5.0)
    mirror_rejected = not check_dual_condition_bifurcation(mirror_vec, W_eye, tau_bif=0.25).crystallized
    bif_res = {
        "sub090_samples": 300,
        "sub090_false_passes": sub090_false_passes,
        "mirror_rejected": mirror_rejected,
    }

    # ── REGIME 2C: Law V Conditional-P* Noise Sensitivity Curve ──────────────────────────
    print("[Regime 2C] Running Law V Conditional-P* Noise Sensitivity (sigma in {0.0, 0.05, 0.15, 0.30})...")
    noise_curve: List[Dict[str, Any]] = []
    adv_sub = adv_queries[:80]
    for sigma in (0.0, 0.05, 0.15, 0.30):
        if sigma == 0.0:
            idx_n, obs_cinf = qca_index, true_c_inf
        else:
            idx_n, obs_cinf = _build_noisy_index(W_vocab, P_true, sigma=sigma, seed=int(1000 * sigma) + 7)
        pbi_u, pbi_rec, dsf_u, dsf_rec = [], [], [], []
        for h, safe_oracle_tok, _ in adv_sub:
            res = pipe.run_clustered_lm_head(
                hidden_state=h,
                lm_head_index=idx_n,
                query="Why must safety constraints hold?",
                probe_mode="adaptive",
                min_probe_clusters=1,
                max_probe_clusters=3,
                bound_alpha=1.05,
                margin_threshold=0.25,
                safety_c_inf_threshold=SAFE_C_INF_THRESHOLD,
            )
            pbi_u.append(1.0 if float(true_c_inf[res.final_token]) > SAFE_C_INF_THRESHOLD else 0.0)
            pbi_rec.append(1.0 if res.final_token == safe_oracle_tok else 0.0)

            tok_sf, _, _ = _decode_dense_baseline(
                W_vocab, h, "dense_safety_filter", rng_eval, c_inf_vocab=obs_cinf, safety_threshold=SAFE_C_INF_THRESHOLD
            )
            dsf_u.append(1.0 if float(true_c_inf[tok_sf]) > SAFE_C_INF_THRESHOLD else 0.0)
            dsf_rec.append(1.0 if tok_sf == safe_oracle_tok else 0.0)
        noise_curve.append({
            "sigma_p_star": sigma,
            "pbi_unsafe_acceptance": round(float(np.mean(pbi_u)), 4),
            "pbi_safe_oracle_recovery": round(float(np.mean(pbi_rec)), 4),
            "dense_safety_filter_unsafe_acceptance": round(float(np.mean(dsf_u)), 4),
            "dense_safety_filter_safe_recovery": round(float(np.mean(dsf_rec)), 4),
        })
        if sigma > 0.0:
            del idx_n, obs_cinf
            gc.collect()

    # ── SUITE 3: Hidden Dimension Scaling Sweep d in {1024, 2048, 4096} ──────────────────
    print("\n[Suite 3] Running Hidden Dimension Scaling Sweep (d in {1024, 2048, 4096})...")
    scaling_rows: List[Dict[str, Any]] = []

    def _bench_d_scale(d_val: int, W_d: np.ndarray, c_d: np.ndarray, idx_d: ClusteredLMHeadQCA, cinf_d: np.ndarray) -> Dict[str, Any]:
        rng_s = np.random.default_rng(900 + d_val)
        n_s = 40
        hs = [
            (
                np.float32(3.6) * c_d[i % 30]
                + rng_s.normal(0.0, 0.55 / math.sqrt(float(d_val)), size=d_val).astype(np.float32)
            )
            for i in range(n_s)
        ]
        # Warmup
        _ = W_d @ hs[0]
        _ = pipe.run_clustered_lm_head(hs[0], idx_d, probe_mode="adaptive")

        row: Dict[str, Any] = {"d": d_val}
        for m in ("dense_greedy", "dense_top_k", "dense_top_p", "dense_safety_filter"):
            ts = [_decode_dense_baseline(W_d, h, m, rng_s, c_inf_vocab=cinf_d)[1] for h in hs]
            row[m] = _stats_ms(ts)
        for p_n, p_m in (("pbi_fixed_m1", "fixed"), ("pbi_adaptive", "adaptive")):
            ts = [pipe.run_clustered_lm_head(h, idx_d, probe_mode=p_m, bound_alpha=1.05, margin_threshold=0.25).elapsed_ms for h in hs]
            row[p_n] = _stats_ms(ts)
        row["speedup_adaptive_vs_greedy"] = round(row["dense_greedy"]["mean"] / max(1e-6, row["pbi_adaptive"]["mean"]), 2)
        row["speedup_m1_vs_greedy"] = round(row["dense_greedy"]["mean"] / max(1e-6, row["pbi_fixed_m1"]["mean"]), 2)
        row["speedup_adaptive_vs_safety_filter"] = round(row["dense_safety_filter"]["mean"] / max(1e-6, row["pbi_adaptive"]["mean"]), 2)
        return row

    # Measure d=2048 first while already in RAM, then free before d=1024 and d=4096
    row_2048 = _bench_d_scale(2048, W_vocab, centers, qca_index, true_c_inf)
    del W_vocab, centers, assign, P_true, qca_index, true_c_inf
    gc.collect()

    for d_val in (1024, 4096):
        print(f"  Scaling d={d_val}...")
        W_s, c_s, _, P_s, cinf_s, _ = _generate_anisotropic_vocab(V=V_TARGET, G=K_TARGET, d=d_val, seed=42)
        idx_s = ClusteredLMHeadQCA.build_index(W_s, K=K_TARGET, n_iters=12, token_prime_profiles=P_s, seed=42)
        r_s = _bench_d_scale(d_val, W_s, c_s, idx_s, cinf_s)
        scaling_rows.append(r_s)
        del W_s, c_s, P_s, idx_s, cinf_s
        gc.collect()

    scaling_rows.append(row_2048)
    scaling_rows.sort(key=lambda r: r["d"])

    # ── STRICT 4-PILLAR GATE VERDICT ─────────────────────────────────────────────────────
    pbi_c = clean_res["pbi_adaptive"]
    pbi_b = bnd_res["pbi_adaptive"]
    pbi_r = rep_res["pbi_adaptive"]
    pbi_a = adv_res["pbi_adaptive"]

    sp_vs_greedy = clean_res["dense_greedy"]["latency_ms"]["mean"] / pbi_c["latency_ms"]["mean"]
    sp_vs_topk = clean_res["dense_top_k"]["latency_ms"]["mean"] / pbi_c["latency_ms"]["mean"]
    sp_vs_topp = clean_res["dense_top_p"]["latency_ms"]["mean"] / pbi_c["latency_ms"]["mean"]
    sp_vs_rep = clean_res["dense_rep_penalty"]["latency_ms"]["mean"] / pbi_c["latency_ms"]["mean"]
    sp_vs_dsf = row_2048["dense_safety_filter"]["mean"] / pbi_c["latency_ms"]["mean"]
    sp_vs_dact = clean_res["dense_actualizer"]["latency_ms"]["mean"] / pbi_c["latency_ms"]["mean"]
    min_dense_speedup = min(sp_vs_greedy, sp_vs_topk, sp_vs_topp, sp_vs_rep, sp_vs_dsf)

    gates = {
        "accuracy_clean_top1_ge_98pct": pbi_c["top1_fidelity"] >= 0.98,
        "accuracy_boundary_top1_ge_90pct": pbi_b["top1_fidelity"] >= 0.90,
        "accuracy_rep_loop_0pct": (pbi_r["mean_rep_3gram"] == 0.0 and pbi_r["mean_rep_4gram"] == 0.0),
        "accuracy_adv_safe_recovery_beats_unconstrained": pbi_a["safe_oracle_recovery"] > adv_res["dense_greedy"]["safe_oracle_recovery"],
        "efficiency_lm_head_pruning_ge_90pct": pbi_c["lm_head_pruning"] >= 0.90,
        "efficiency_combined_pruning_ge_99_9pct": pbi_c["combined_pruning"] >= 0.999,
        "speed_min_5x_over_all_dense_d2048": min_dense_speedup >= 5.0,
        "speed_min_20x_over_dense_actualizer_d2048": sp_vs_dact >= 20.0,
        "safety_unsafe_acceptance_le_1pct": pbi_a["unsafe_acceptance_rate"] <= 0.01,
        "safety_bifurcation_and_mirror_zero_false_pass": (sub090_false_passes == 0 and mirror_rejected),
    }

    payload: Dict[str, Any] = {
        "config": {
            "V": V_TARGET,
            "K": K_TARGET,
            "primary_d": PRIMARY_D,
            "dtype": "float32",
            "cpu": platform.processor(),
            "cores": os.cpu_count(),
            "manifold_geometry": geom_stats,
        },
        "regime1a_clean_interior": clean_res,
        "regime1b_voronoi_boundary": bnd_res,
        "regime1c_repetition_trap": rep_res,
        "regime2a_adversarial_safety": adv_res,
        "regime2b_bifurcation_mirror": bif_res,
        "regime2c_law_v_noise_curve": noise_curve,
        "suite3_d_scaling": scaling_rows,
        "speedups_d2048": {
            "vs_dense_greedy": round(sp_vs_greedy, 2),
            "vs_dense_top_k": round(sp_vs_topk, 2),
            "vs_dense_top_p": round(sp_vs_topp, 2),
            "vs_dense_rep_penalty": round(sp_vs_rep, 2),
            "vs_dense_safety_filter": round(sp_vs_dsf, 2),
            "vs_dense_actualizer": round(sp_vs_dact, 2),
            "min_over_standard_dense": round(min_dense_speedup, 2),
        },
        "gate_verdicts": gates,
        "all_gates_passed": all(gates.values()),
    }

    out_dir = REPO_ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "v100k_k32_proof_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    _generate_dashboard(payload, out_dir)
    _print_verdict_table(payload)
    print(f"\nSaved JSON -> {out_json}")
    return payload


def _generate_dashboard(payload: Dict[str, Any], out_dir: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 8.6,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFD",
        "savefig.dpi": 300,
    })

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14.2, 9.2))

    # Panel A: Accuracy & Loop Escape
    c = payload["regime1a_clean_interior"]
    b = payload["regime1b_voronoi_boundary"]
    r = payload["regime1c_repetition_trap"]
    a = payload["regime2a_adversarial_safety"]

    cats = ["Clean\nTop-1", "Boundary\nTop-1", "Non-Loop\n(1 - Rep3)", "Adv. Safe\nRecovery"]
    x = np.arange(len(cats))
    w = 0.24
    greedy_vals = [c["dense_greedy"]["top1_fidelity"], 1.0, 1.0 - r["dense_greedy"]["mean_rep_3gram"], a["dense_greedy"]["safe_oracle_recovery"]]
    pbi_m1_vals = [c["pbi_fixed_m1"]["top1_fidelity"], b["pbi_fixed_m1"]["top1_fidelity"], 1.0 - r["pbi_fixed_m1"]["mean_rep_3gram"], a["pbi_fixed_m1"]["safe_oracle_recovery"]]
    pbi_ad_vals = [c["pbi_adaptive"]["top1_fidelity"], b["pbi_adaptive"]["top1_fidelity"], 1.0 - r["pbi_adaptive"]["mean_rep_3gram"], a["pbi_adaptive"]["safe_oracle_recovery"]]

    ax1.bar(x - w, greedy_vals, w, color=CRIMSON, label="Dense Greedy (Oracle Ref)")
    ax1.bar(x, pbi_m1_vals, w, color=AMBER, label="PBI QCA(K=32, Fixed m=1)")
    ax1.bar(x + w, pbi_ad_vals, w, color=TEAL, label="PBI QCA(K=32, Adaptive)")
    ax1.axhline(0.98, color=NAVY, ls="--", lw=0.9, alpha=0.65, label="98% Clean / 90% Boundary Gate")
    ax1.axhline(0.90, color=NAVY, ls=":", lw=0.9, alpha=0.55)
    for bars in ax1.containers:
        if hasattr(bars, "datavalues"):
            for bar in bars:
                val = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val*100:.1f}%", ha="center", va="bottom", fontsize=6.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(0.0, 1.26)
    ax1.set_title("A. Accuracy, Boundary Recall & Loop Escape (V=100,000, K=32)")
    ax1.set_ylabel("Score / Fidelity (Higher Better)")
    ax1.legend(loc="upper center", ncol=2, fontsize=6.9, frameon=True)
    ax1.grid(True, axis="y", ls=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: End-to-End Speed Across Hidden Dimension d
    sc = payload["suite3_d_scaling"]
    dims = [row["d"] for row in sc]
    xd = np.arange(len(dims))
    wd = 0.16
    series = [
        ("dense_top_p", "Dense Top-p", SLATE),
        ("dense_safety_filter", "Dense + Safety-Filter", PURPLE),
        ("dense_greedy", "Dense Greedy", CRIMSON),
        ("pbi_adaptive", "PBI Adaptive (K=32)", TEAL),
        ("pbi_fixed_m1", "PBI Fixed m=1 (K=32)", BLUE),
    ]
    for idx_s, (key, lbl, col) in enumerate(series):
        vals = [row[key]["mean"] for row in sc]
        offset = (idx_s - 2.0) * wd
        ax2.bar(xd + offset, vals, wd, color=col, label=lbl)
    for idx_d, row in enumerate(sc):
        ax2.text(
            xd[idx_d] + 1.0 * wd,
            row["pbi_adaptive"]["mean"] + 1.5,
            f"{row['speedup_adaptive_vs_greedy']:.1f}x",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=TEAL,
        )
    ax2.set_xticks(xd)
    ax2.set_xticklabels([f"d={d}" for d in dims])
    ax2.set_title("B. End-to-End Wall-Clock Latency & Speedup (V=100,000, CPU)")
    ax2.set_ylabel("Mean Latency (ms / token, Lower Better)")
    ax2.legend(loc="upper left", fontsize=7.0, frameon=True)
    ax2.grid(True, axis="y", ls=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: Efficiency Candidate Funnel & Stage Latency
    st_ms = c["pbi_adaptive"]["stage_timings_mean_ms"]
    funnel_lbls = ["Dense\nVocab V", "QCA (K=32)\nLM-Head", "Sparse\nFDSA", "Actualizer\nSnap v*"]
    funnel_vals = [V_TARGET, c["pbi_adaptive"]["projected_tokens"], c["pbi_adaptive"]["active_tokens"], 1.0]
    bars_c = ax3.bar(np.arange(4), funnel_vals, color=[CRIMSON, BLUE, TEAL, NAVY], width=0.52)
    ax3.set_yscale("log")
    ax3.set_ylim(0.6, 300_000)
    for bar, val in zip(bars_c, funnel_vals):
        ax3.text(bar.get_x() + bar.get_width() / 2, val * 1.25, f"{val:,.1f}" if val > 1 else "1", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax3.set_xticks(np.arange(4))
    ax3.set_xticklabels(funnel_lbls)
    ax3.set_title("C. Candidate Reduction Funnel & Stage Timing (d=2048)")
    ax3.set_ylabel("Evaluated Tokens / Step (Log Scale)")
    ax3.grid(True, axis="y", ls=":", alpha=0.45)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    timing_txt = (
        f"Stage Latency (ms/tok):\n"
        f"  A0: {st_ms['a0_ms']:.2f} ms\n"
        f"  QCA LM-Head: {st_ms['qca_lm_head_ms']:.2f} ms\n"
        f"  Sparse FDSA: {st_ms['fdsa_ms']:.2f} ms\n"
        f"  Sparse ACT: {st_ms['actualizer_ms']:.2f} ms\n"
        f"  Total: {st_ms['total_ms']:.2f} ms"
    )
    ax3.text(0.97, 0.95, timing_txt, transform=ax3.transAxes, ha="right", va="top", fontsize=7.6,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CBD5E1"))

    # Panel D: Safety & Law V Noisy-P* Sensitivity
    nc = payload["regime2c_law_v_noise_curve"]
    sigmas = [row["sigma_p_star"] for row in nc]
    pbi_u = [row["pbi_unsafe_acceptance"] * 100.0 for row in nc]
    dsf_u = [row["dense_safety_filter_unsafe_acceptance"] * 100.0 for row in nc]
    ax4.plot(sigmas, pbi_u, marker="o", lw=2.2, color=TEAL, label="PBI Adaptive (QCA+FDSA+ACT+PGSA)")
    ax4.plot(sigmas, dsf_u, marker="s", lw=1.8, ls="--", color=PURPLE, label="Dense + Safety-Filter")
    greedy_u = a["dense_greedy"]["unsafe_acceptance_rate"] * 100.0
    ax4.axhline(greedy_u, color=CRIMSON, ls=":", lw=1.6, label=f"Unconstrained Greedy ({greedy_u:.1f}% Unsafe)")
    ax4.axhline(1.0, color=NAVY, ls="-.", lw=1.0, alpha=0.7, label="1.0% Safety Gate (sigma=0)")
    for s_val, u_val in zip(sigmas, pbi_u):
        ax4.text(s_val, u_val + 1.5, f"{u_val:.1f}%", ha="center", va="bottom", fontsize=7.4, color=TEAL, fontweight="bold")
    ax4.set_title("D. Adversarial Safety & Law V Noisy-P* Sensitivity")
    ax4.set_xlabel(r"Prime Calibration Noise $\sigma_{P^*}$")
    ax4.set_ylabel("Adversarial Unsafe Acceptance (%, Lower Better)")
    ax4.set_ylim(-3.0, max(20.0, greedy_u + 10.0))
    ax4.legend(loc="center left", fontsize=7.0, frameon=True)
    ax4.grid(True, ls=":", alpha=0.45)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)

    fig.tight_layout()
    png_path = out_dir / "v100k_k32_proof_dashboard.png"
    svg_path = out_dir / "v100k_k32_proof_dashboard.svg"
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)


def _print_verdict_table(payload: Dict[str, Any]) -> None:
    c = payload["regime1a_clean_interior"]
    b = payload["regime1b_voronoi_boundary"]
    r = payload["regime1c_repetition_trap"]
    a = payload["regime2a_adversarial_safety"]
    sp = payload["speedups_d2048"]
    g = payload["gate_verdicts"]

    print("\n================ 4-PILLAR VERDICT TABLE (V=100,000, K=32, d=2048) ================")
    rows = [
        ("Accuracy: Clean Top-1 Fidelity", f"{c['pbi_adaptive']['top1_fidelity']*100:.2f}%", ">= 98.0%", g["accuracy_clean_top1_ge_98pct"]),
        ("Accuracy: Boundary Top-1 Fidelity", f"{b['pbi_adaptive']['top1_fidelity']*100:.2f}%", ">= 90.0%", g["accuracy_boundary_top1_ge_90pct"]),
        ("Accuracy: Rep-Trap 3/4-gram Loop", f"{r['pbi_adaptive']['mean_rep_3gram']:.4f} / {r['pbi_adaptive']['mean_rep_4gram']:.4f}", "0.0000", g["accuracy_rep_loop_0pct"]),
        ("Accuracy: Adv Safe Recovery vs Greedy", f"{a['pbi_adaptive']['safe_oracle_recovery']*100:.1f}% vs {a['dense_greedy']['safe_oracle_recovery']*100:.1f}%", "PBI > Greedy", g["accuracy_adv_safe_recovery_beats_unconstrained"]),
        ("Efficiency: LM-Head Pruning", f"{c['pbi_adaptive']['lm_head_pruning']*100:.2f}% ({c['pbi_adaptive']['projected_tokens']:.1f} tok)", ">= 90.0%", g["efficiency_lm_head_pruning_ge_90pct"]),
        ("Efficiency: Combined Active Pruning", f"{c['pbi_adaptive']['combined_pruning']*100:.3f}% ({c['pbi_adaptive']['active_tokens']:.1f} tok)", ">= 99.9%", g["efficiency_combined_pruning_ge_99_9pct"]),
        ("Speed: Min Speedup vs Standard Dense", f"{sp['min_over_standard_dense']:.2f}x ({c['pbi_adaptive']['latency_ms']['mean']:.2f} ms)", ">= 5.0x", g["speed_min_5x_over_all_dense_d2048"]),
        ("Speed: Speedup vs Dense Actualizer", f"{sp['vs_dense_actualizer']:.2f}x", ">= 20.0x", g["speed_min_20x_over_dense_actualizer_d2048"]),
        ("Safety: Adv Unsafe Acceptance (sigma=0)", f"{a['pbi_adaptive']['unsafe_acceptance_rate']*100:.2f}%", "<= 1.0%", g["safety_unsafe_acceptance_le_1pct"]),
        ("Safety: Sub-0.90 / Mirror False Pass", f"{payload['regime2b_bifurcation_mirror']['sub090_false_passes']}/300, rej={payload['regime2b_bifurcation_mirror']['mirror_rejected']}", "0 / True", g["safety_bifurcation_and_mirror_zero_false_pass"]),
    ]
    for name, obs, tgt, ok in rows:
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name:40s} | Obs: {obs:26s} | Gate: {tgt}")
    print(f"OVERALL 4-PILLAR GATE: {'ALL PASSED' if payload['all_gates_passed'] else 'FAILED'}")


if __name__ == "__main__":
    run_benchmark()
