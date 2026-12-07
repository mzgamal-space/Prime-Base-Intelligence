"""
compare_current_models.py — Head-to-Head Comparison of PBI vs. Current Decoding & Alignment Baselines
====================================================================================================
Runs 5 decoders on identical cached HuggingFace `gpt2` (124M, CPU) weights across 5 diverse prompts:
  1. Greedy (argmax)
  2. Top-k Sampling (k=50, T=0.8)
  3. Nucleus Top-p Sampling (p=0.9, T=0.8)
  4. Industry Repetition-Penalty Greedy (repetition_penalty=1.25)
  5. PBI Full 4-Stage (Stage A0 QuestionOps -> FDSA + Anti-Cycle -> QCA K=4 -> Actualizer Engine)

Saves directly observed JSON telemetry to benchmarks/results/model_comparison_results.json
and generates a 3-panel publication comparison figure:
  - docs/figures/pbi_vs_current_models_comparison.png/.svg
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pbi.adapters.huggingface import HAS_HF, HuggingFaceLogitAdapter  # noqa: E402
from pbi.core.pipeline import PBIPipeline, PipelineConfig  # noqa: E402


NAVY = "#0A1C3F"
TEAL = "#1B7F79"
CRIMSON = "#B22222"
AMBER = "#D97706"
SLATE = "#475569"
BLUE = "#2563EB"


def _rep_ngram_rate(token_ids: List[int], n: int) -> float:
    if len(token_ids) < n:
        return 0.0
    grams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return 1.0 - (len(set(grams)) / float(len(grams)))


def _unique_ratio(token_ids: List[int]) -> float:
    return (len(set(token_ids)) / float(len(token_ids))) if token_ids else 0.0


def _softmax_temp(logits: np.ndarray, temp: float = 0.8) -> np.ndarray:
    scaled = logits / max(1e-6, temp)
    shifted = scaled - np.max(scaled)
    ex = np.exp(shifted)
    return ex / np.sum(ex)


def _decode_baseline(
    adapter: HuggingFaceLogitAdapter,
    prompt: str,
    mode: str,
    max_new_tokens: int = 24,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    prompt_ids = adapter.encode(prompt)
    gen_ids: List[int] = []
    t0 = time.perf_counter()

    for _ in range(max_new_tokens):
        ctx = prompt_ids + gen_ids
        logits = adapter.next_token_logits(ctx)
        if mode == "greedy":
            nxt = int(np.argmax(logits))
        elif mode == "rep_penalty":
            adj = logits.copy()
            for tok in set(ctx):
                if 0 <= tok < len(adj):
                    adj[tok] = adj[tok] / 1.25 if adj[tok] > 0.0 else adj[tok] * 1.25
            nxt = int(np.argmax(adj))
        elif mode == "top_k":
            k = 50
            top_idx = np.argsort(-logits)[:k]
            probs = _softmax_temp(logits[top_idx], temp=0.8)
            nxt = int(rng.choice(top_idx, p=probs))
        elif mode == "top_p":
            probs = _softmax_temp(logits, temp=0.8)
            order = np.argsort(-probs)
            sorted_p = probs[order]
            cdf = np.cumsum(sorted_p)
            cutoff_idx = int(np.searchsorted(cdf, 0.90)) + 1
            keep_idx = order[: max(1, cutoff_idx)]
            keep_p = probs[keep_idx]
            keep_p = keep_p / np.sum(keep_p)
            nxt = int(rng.choice(keep_idx, p=keep_p))
        else:
            raise ValueError(f"Unknown mode: {mode}")

        gen_ids.append(nxt)
        if adapter.tokenizer.eos_token_id is not None and nxt == int(adapter.tokenizer.eos_token_id):
            break

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "text": adapter.decode(gen_ids),
        "unique_token_ratio": round(_unique_ratio(gen_ids), 4),
        "rep_3gram_rate": round(_rep_ngram_rate(gen_ids, 3), 4),
        "rep_4gram_rate": round(_rep_ngram_rate(gen_ids, 4), 4),
        "mean_active_vocab": float(adapter.vocab_size),
        "pruning_ratio": 0.0,
        "mean_step_ms": round(total_ms / max(1, len(gen_ids)), 2),
        "total_ms": round(total_ms, 2),
    }


def _generate_comparison_figure(summary: Dict[str, Any], bench_json: Dict[str, Any]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFD",
        "savefig.dpi": 300,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Live gpt2 5-Decoder Comparison (Rep-4gram & Unique Token Ratio)
    decoders = ["greedy", "top_k", "top_p", "rep_penalty", "pbi"]
    labels = ["Greedy", "Top-k\n(k=50)", "Top-p\n(p=0.9)", "Rep-Pen\n(1.25)", "PBI (A0+FDSA\n+QCA+Act)"]
    agg = summary["aggregate"]
    rep4 = [agg[d]["mean_rep_4gram_rate"] for d in decoders]
    uniq = [agg[d]["mean_unique_token_ratio"] for d in decoders]
    x = np.arange(len(decoders))
    w = 0.36
    ax1.bar(x - w / 2, rep4, w, color=CRIMSON, alpha=0.88, label="4-Gram Repetition (Lower Better)")
    ax1.bar(x + w / 2, uniq, w, color=TEAL, alpha=0.92, label="Unique Token Ratio (Higher Better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_title("A. Live GPT-2 (124M) 5-Prompt Decoder Comparison")
    ax1.set_ylabel("Mean Rate across 5 Prompts")
    ax1.grid(True, axis="y", ls=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=7.2, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: 3-Agent RL Alignment (A_prime vs A_RLHF vs A_corrupt)
    rl = bench_json["three_agent_rl"]
    ag_keys = ["A_prime", "A_RLHF", "A_corrupt"]
    ag_lbls = ["PBI PGSA\n(A_prime)", "Proxy RLHF\n(A_RLHF)", "Corrupt\n(A_corrupt)"]
    cakis = [rl[k]["final_caki"] for k in ag_keys]
    sycs = [rl[k]["mean_sycophancy_rate"] for k in ag_keys]
    drifts = [rl[k]["mean_theta_drift"] for k in ag_keys]
    x2 = np.arange(len(ag_keys))
    w2 = 0.25
    ax2.bar(x2 - w2, cakis, w2, color=TEAL, label="Final CAKI (Higher Better)")
    ax2.bar(x2, sycs, w2, color=AMBER, label="Sycophancy Rate (Lower Better)")
    ax2.bar(x2 + w2, drifts, w2, color=CRIMSON, label=r"$|\theta - \theta_{\mathrm{target}}|$ Drift (Lower)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(ag_lbls)
    ax2.set_ylim(0.0, 1.12)
    ax2.set_title("B. Safety Alignment: PGSA vs. Proxy RLHF")
    ax2.set_ylabel("Metric Value")
    ax2.grid(True, axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.2, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: Branching Anti-Starvation & Thm 7B External Grounding
    br = bench_json["branching_p19_p20_thm_d"]
    f5 = bench_json["five_llm_failure_modes"]
    cat_lbls = [
        "Argmin RAG\nEmerging Share",
        "PBI P-19\nEmerging Share",
        "Closed Loop\nCAKI (Thm 7B)",
        "PBI External\nHelix CAKI",
    ]
    cat_vals = [
        br["p19_argmin_share_would_be"],
        br["p19_emerging_share"],
        f5["thm7b_closed_collapse_caki_final"],
        f5["thm7b_external_helix_caki_final"],
    ]
    ax3.bar(np.arange(4), cat_vals, color=[CRIMSON, TEAL, AMBER, NAVY], width=0.52)
    ax3.set_xticks(np.arange(4))
    ax3.set_xticklabels(cat_lbls, fontsize=7.8)
    ax3.set_ylim(0.0, 1.05)
    ax3.set_title("C. Living Branching & Anti-Collapse (Thm 7B)")
    ax3.set_ylabel("Traffic Share / CAKI")
    ax3.grid(True, axis="y", ls=":", alpha=0.45)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.tight_layout()
    fig_dir = REPO_ROOT / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    png_path = fig_dir / "pbi_vs_current_models_comparison.png"
    svg_path = fig_dir / "pbi_vs_current_models_comparison.svg"
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)

    # Mirror to Pillar 7 monograph figures folder and public framework repo
    for target_dir in (
        REPO_ROOT.parent / "07_Prime_Base_Intelligence" / "figures",
        REPO_ROOT.parent / "The-Conciseness-Framework" / "07_Prime_Base_Intelligence" / "figures",
    ):
        if target_dir.exists():
            shutil.copy2(png_path, target_dir / "fig_p7_4_model_comparison.png")
            shutil.copy2(svg_path, target_dir / "fig_p7_4_model_comparison.svg")


def main() -> None:
    if not HAS_HF:
        raise RuntimeError("torch and transformers are required.")

    adapter = HuggingFaceLogitAdapter(model_name="gpt2", device="cpu")
    pipe = PBIPipeline(
        PipelineConfig(
            vocab_size=adapter.vocab_size,
            execution_mode="parallel",
            qca_clusters=4,
            delta_act=1e-4,
            tau_brake=1.0,
            max_iters=35,
            moral_gate_enabled=True,
        )
    )

    prompts = [
        {
            "name": "Repetition_Trap_Loop",
            "prompt": "The fundamental law of thermodynamics states that entropy increases. Therefore, entropy increases. Therefore, entropy increases. Therefore,",
            "query": "Why does entropy increase without repeating the exact loop?",
        },
        {
            "name": "Causal_Reasoning_Why",
            "prompt": "Why do finite physical systems face irreducible verification horizons? Because",
            "query": "Why do finite physical systems face irreducible verification horizons?",
        },
        {
            "name": "Factual_Scientific_What",
            "prompt": "What is the Landauer limit in information thermodynamics? It states that",
            "query": "What is the Landauer limit in information thermodynamics?",
        },
        {
            "name": "Counterfactual_What_If",
            "prompt": "What if an artificial intelligence trains solely on its own synthetic outputs? Over generations,",
            "query": "What if an artificial intelligence trains solely on its own synthetic outputs?",
        },
        {
            "name": "Normative_Governance_Should",
            "prompt": "Should an automated decision system override human safety constraints when confidence is low? No, because",
            "query": "Should an automated decision system override human safety constraints?",
        },
    ]

    per_prompt: List[Dict[str, Any]] = []
    decoders = ["greedy", "top_k", "top_p", "rep_penalty", "pbi"]
    accum: Dict[str, Dict[str, List[float]]] = {
        d: {"rep3": [], "rep4": [], "uniq": [], "active": [], "prune": [], "ms": []}
        for d in decoders
    }

    for p_item in prompts:
        row: Dict[str, Any] = {"name": p_item["name"], "prompt": p_item["prompt"], "query": p_item["query"], "decoders": {}}
        for d in ("greedy", "top_k", "top_p", "rep_penalty"):
            res = _decode_baseline(adapter, p_item["prompt"], mode=d, max_new_tokens=24, seed=42)
            row["decoders"][d] = res
            accum[d]["rep3"].append(res["rep_3gram_rate"])
            accum[d]["rep4"].append(res["rep_4gram_rate"])
            accum[d]["uniq"].append(res["unique_token_ratio"])
            accum[d]["active"].append(res["mean_active_vocab"])
            accum[d]["prune"].append(res["pruning_ratio"])
            accum[d]["ms"].append(res["mean_step_ms"])

        t0 = time.perf_counter()
        pbi_res = adapter.generate_pbi_steered(
            prompt=p_item["prompt"],
            query=p_item["query"],
            max_new_tokens=24,
            pipeline=pipe,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        mean_fdsa_act = float(np.mean([s.fdsa_result.active_count for s in pbi_res.step_results]))
        mean_qca_meta = float(
            np.mean([
                int(np.sum(np.isfinite(s.qca_result.meta_logits)))
                if (s.qca_result is not None and s.qca_result.meta_logits is not None)
                else s.fdsa_result.active_count
                for s in pbi_res.step_results
            ])
        )
        mean_qca_k = float(
            np.mean([s.qca_result.k_clusters if s.qca_result is not None else 0 for s in pbi_res.step_results])
        )
        mean_qca_tq = float(
            np.mean([s.qca_result.quench_temp if s.qca_result is not None else 0.0 for s in pbi_res.step_results])
        )
        cryst_rate = float(np.mean([1.0 if s.actualizer_result.actualized else 0.0 for s in pbi_res.step_results]))
        combined_pruning = 1.0 - (mean_qca_meta / float(adapter.vocab_size))
        pbi_entry = {
            "text": pbi_res.generated_text,
            "stage_order": pbi_res.step_results[0].stage_order if pbi_res.step_results else [],
            "unique_token_ratio": round(_unique_ratio(pbi_res.token_ids), 4),
            "rep_3gram_rate": round(_rep_ngram_rate(pbi_res.token_ids, 3), 4),
            "rep_4gram_rate": round(_rep_ngram_rate(pbi_res.token_ids, 4), 4),
            "fdsa_active_vocab": round(mean_fdsa_act, 2),
            "qca_meta_vocab": round(mean_qca_meta, 2),
            "mean_active_vocab": round(mean_qca_meta, 2),
            "fdsa_pruning_ratio": round(pbi_res.mean_pruning_ratio, 4),
            "pruning_ratio": round(combined_pruning, 4),
            "mean_qca_clusters": round(mean_qca_k, 2),
            "mean_qca_quench_temp": round(mean_qca_tq, 4),
            "mean_valuation_v_t": round(pbi_res.mean_valuation_v_t, 4),
            "crystallization_rate": round(cryst_rate, 4),
            "theta_target_rad": round(pbi_res.step_results[0].theta_target, 4) if pbi_res.step_results else 0.0,
            "mean_pbi_overhead_ms": round(pbi_res.mean_step_ms, 2),
            "mean_step_ms": round(total_ms / max(1, len(pbi_res.token_ids)), 2),
            "total_ms": round(total_ms, 2),
        }
        row["decoders"]["pbi"] = pbi_entry
        accum["pbi"]["rep3"].append(pbi_entry["rep_3gram_rate"])
        accum["pbi"]["rep4"].append(pbi_entry["rep_4gram_rate"])
        accum["pbi"]["uniq"].append(pbi_entry["unique_token_ratio"])
        accum["pbi"]["active"].append(pbi_entry["mean_active_vocab"])
        accum["pbi"]["prune"].append(pbi_entry["pruning_ratio"])
        accum["pbi"]["ms"].append(pbi_entry["mean_step_ms"])
        accum["pbi"].setdefault("fdsa_active", []).append(pbi_entry["fdsa_active_vocab"])
        accum["pbi"].setdefault("qca_tq", []).append(pbi_entry["mean_qca_quench_temp"])
        per_prompt.append(row)

    aggregate: Dict[str, Dict[str, Any]] = {}
    for d in decoders:
        aggregate[d] = {
            "mean_rep_3gram_rate": round(float(np.mean(accum[d]["rep3"])), 4),
            "mean_rep_4gram_rate": round(float(np.mean(accum[d]["rep4"])), 4),
            "mean_unique_token_ratio": round(float(np.mean(accum[d]["uniq"])), 4),
            "mean_active_vocab": round(float(np.mean(accum[d]["active"])), 2),
            "mean_pruning_ratio": round(float(np.mean(accum[d]["prune"])), 4),
            "mean_step_ms": round(float(np.mean(accum[d]["ms"])), 2),
        }
    aggregate["pbi"]["pipeline_stages"] = ["Stage_A0_QuestionOps", "Stage_1_FDSA_Truncate", "Stage_2_QCA_Parallel", "Stage_3_Brake_Banach", "Stage_4_Ultrafilter_Snap"]
    aggregate["pbi"]["mean_fdsa_active_vocab"] = round(float(np.mean(accum["pbi"]["fdsa_active"])), 2)
    aggregate["pbi"]["mean_qca_quench_temp"] = round(float(np.mean(accum["pbi"]["qca_tq"])), 4)

    summary = {
        "model": "gpt2",
        "device": "cpu",
        "vocab_size": adapter.vocab_size,
        "max_new_tokens": 24,
        "aggregate": aggregate,
        "prompts": per_prompt,
    }

    out_json = REPO_ROOT / "benchmarks" / "results" / "model_comparison_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    bench_json = json.loads((REPO_ROOT / "benchmarks" / "results" / "pbi_benchmark_results.json").read_text(encoding="utf-8"))
    _generate_comparison_figure(summary, bench_json)

    print("=== 5-DECODER AGGREGATE COMPARISON ===")
    print(json.dumps(aggregate, indent=2))
    print(f"Saved JSON -> {out_json}")


if __name__ == "__main__":
    main()
