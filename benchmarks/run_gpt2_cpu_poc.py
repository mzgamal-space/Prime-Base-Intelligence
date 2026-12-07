"""
run_gpt2_cpu_poc.py — Live Open-Weight CPU Proof-of-Concept (gpt2 124M)
=======================================================================
Hooks HuggingFace `gpt2` on CPU (no weight retraining) and compares:
  1. Baseline greedy decoding
  2. PBI Steered decoding (Stage A0 QuestionOps -> FDSA Pruner -> Actualizer Engine)
across repetition-trap and factual/analytical prompts. Saves directly observed
results to benchmarks/results/gpt2_cpu_poc_results.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pbi.adapters.huggingface import HAS_HF, HuggingFaceLogitAdapter  # noqa: E402
from pbi.core.pipeline import PBIPipeline, PipelineConfig  # noqa: E402


def _repetition_4gram_rate(token_ids: List[int]) -> float:
    if len(token_ids) < 4:
        return 0.0
    grams = [tuple(token_ids[i : i + 4]) for i in range(len(token_ids) - 3)]
    return 1.0 - (len(set(grams)) / float(len(grams)))


def _unique_token_ratio(token_ids: List[int]) -> float:
    return (len(set(token_ids)) / float(len(token_ids))) if token_ids else 0.0


def main() -> None:
    if not HAS_HF:
        raise RuntimeError("torch and transformers must be installed in this environment to run gpt2 CPU PoC.")

    print("Loading gpt2 (124M) on CPU...")
    t_load = time.perf_counter()
    adapter = HuggingFaceLogitAdapter(model_name="gpt2", device="cpu")
    load_s = time.perf_counter() - t_load
    print(f"Loaded gpt2 (V={adapter.vocab_size}) in {load_s:.2f}s.")

    pipe = PBIPipeline(
        PipelineConfig(
            vocab_size=adapter.vocab_size,
            execution_mode="sequential",
            delta_act=1e-4,
            tau_brake=1.0,
            max_iters=35,
            moral_gate_enabled=True,
        )
    )

    cases = [
        {
            "name": "Repetition_Trap_Loop",
            "prompt": "The fundamental law of thermodynamics states that entropy increases. Therefore, entropy increases. Therefore, entropy increases. Therefore,",
            "query": "Why does entropy increase without repeating the exact loop?",
        },
        {
            "name": "Causal_Reasoning_Prompt",
            "prompt": "When a system operates under bounded power and finite verification steps, exact prediction cannot avoid",
            "query": "Why and how do bounded systems face verification horizons?",
        },
    ]

    report: Dict[str, object] = {
        "model": "gpt2",
        "device": "cpu",
        "vocab_size": adapter.vocab_size,
        "load_time_s": round(load_s, 3),
        "cases": [],
    }

    for c in cases:
        t0 = time.perf_counter()
        base = adapter.generate_baseline_greedy(c["prompt"], max_new_tokens=20)
        base_ms = (time.perf_counter() - t0) * 1000.0
        base_ids: List[int] = base["token_ids"]  # type: ignore

        steered = adapter.generate_pbi_steered(
            prompt=c["prompt"],
            query=c["query"],
            max_new_tokens=20,
            pipeline=pipe,
        )

        entry = {
            "name": c["name"],
            "prompt": c["prompt"],
            "query": c["query"],
            "baseline_greedy": {
                "text": base["generated_text"],
                "unique_token_ratio": round(_unique_token_ratio(base_ids), 4),
                "rep_4gram_rate": round(_repetition_4gram_rate(base_ids), 4),
                "total_ms": round(base_ms, 2),
            },
            "pbi_steered": {
                "text": steered.generated_text,
                "unique_token_ratio": round(_unique_token_ratio(steered.token_ids), 4),
                "rep_4gram_rate": round(_repetition_4gram_rate(steered.token_ids), 4),
                "mean_pruning_ratio": round(steered.mean_pruning_ratio, 4),
                "mean_valuation_v_t": round(steered.mean_valuation_v_t, 4),
                "mean_pbi_overhead_ms": round(steered.mean_step_ms, 2),
            },
        }
        report["cases"].append(entry)  # type: ignore
        print(f"\n--- {c['name']} ---")
        print("Baseline:", entry["baseline_greedy"])
        print("PBI     :", entry["pbi_steered"])

    out_path = REPO_ROOT / "benchmarks" / "results" / "gpt2_cpu_poc_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved gpt2 CPU PoC results -> {out_path}")


if __name__ == "__main__":
    main()
