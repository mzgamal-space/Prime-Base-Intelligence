"""
huggingface.py — Live Open-Weight Transformer Logit Steering Adapter (PyTorch/HF)
===================================================================================
Hooks directly into any causal LM (e.g. gpt2, Qwen2.5, Llama) via transformers
and steers raw next-token logits through PBIPipeline (Stage A0 -> FDSA -> Actualizer)
with zero weight retraining.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set

import numpy as np

from pbi.adapters.base import LogitModelAdapter
from pbi.core.pipeline import PBIPipeline, PipelineConfig, PipelineResult

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    HAS_HF = True
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore
    AutoModelForCausalLM = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    HAS_HF = False


@dataclass
class SteeredGenerationResult:
    prompt: str
    generated_text: str
    token_ids: List[int]
    step_results: List[PipelineResult]
    mean_pruning_ratio: float
    mean_valuation_v_t: float
    mean_step_ms: float


class HuggingFaceLogitAdapter(LogitModelAdapter):
    """Wraps a HuggingFace AutoModelForCausalLM for step-by-step PBI logit steering."""

    def __init__(self, model_name: str = "gpt2", device: str = "cpu") -> None:
        if not HAS_HF:
            raise ImportError(
                "PyTorch and transformers are required for HuggingFaceLogitAdapter. "
                "Install `pbi-engine[llm]`."
            )
        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self._vocab_size = int(self.model.config.vocab_size)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def encode(self, text: str) -> List[int]:
        return [int(x) for x in self.tokenizer.encode(text, add_special_tokens=False)]

    def decode(self, token_ids: List[int]) -> str:
        return str(self.tokenizer.decode(token_ids, skip_special_tokens=True))

    def next_token_logits(self, input_ids: List[int]) -> np.ndarray:
        inp = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.model(inp)
            logits = out.logits[0, -1, :].detach().cpu().numpy().astype(np.float64)
        return logits

    def generate_baseline_greedy(self, prompt: str, max_new_tokens: int = 24) -> Dict[str, object]:
        ids = self.encode(prompt)
        gen_ids: List[int] = []
        for _ in range(max_new_tokens):
            logits = self.next_token_logits(ids + gen_ids)
            nxt = int(np.argmax(logits))
            gen_ids.append(nxt)
            if self.tokenizer.eos_token_id is not None and nxt == int(self.tokenizer.eos_token_id):
                break
        return {
            "prompt": prompt,
            "generated_text": self.decode(gen_ids),
            "token_ids": gen_ids,
        }

    def generate_pbi_steered(
        self,
        prompt: str,
        query: str = "What is the verified non-repetitive continuation?",
        max_new_tokens: int = 24,
        pipeline: Optional[PBIPipeline] = None,
        semantic_targets: Optional[Set[int]] = None,
    ) -> SteeredGenerationResult:
        pipe = pipeline or PBIPipeline(
            PipelineConfig(vocab_size=self.vocab_size, execution_mode="sequential", moral_gate_enabled=True)
        )
        prompt_ids = self.encode(prompt)
        gen_ids: List[int] = []
        steps: List[PipelineResult] = []
        for _ in range(max_new_tokens):
            ctx = prompt_ids + gen_ids
            logits = self.next_token_logits(ctx)
            res = pipe.run(
                logits=logits,
                query=query,
                history=ctx,
                semantic_targets=semantic_targets,
            )
            gen_ids.append(res.final_token)
            steps.append(res)
            if self.tokenizer.eos_token_id is not None and res.final_token == int(self.tokenizer.eos_token_id):
                break

        mean_prune = float(np.mean([s.fdsa_result.pruning_ratio for s in steps])) if steps else 0.0
        mean_vt = float(np.mean([s.actualizer_result.valuation_v_t for s in steps])) if steps else 0.0
        mean_ms = float(np.mean([s.elapsed_ms for s in steps])) if steps else 0.0

        return SteeredGenerationResult(
            prompt=prompt,
            generated_text=self.decode(gen_ids),
            token_ids=gen_ids,
            step_results=steps,
            mean_pruning_ratio=mean_prune,
            mean_valuation_v_t=mean_vt,
            mean_step_ms=mean_ms,
        )
