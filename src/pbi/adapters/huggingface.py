"""
huggingface.py — Live Open-Weight Transformer Logit Steering Adapter (PyTorch/HF)
===================================================================================
Hooks directly into any causal LM (e.g. gpt2, Qwen2.5, Llama) via transformers
and steers raw next-token logits through PBIPipeline (Stage A0 -> FDSA -> Actualizer)
with zero weight retraining.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np

from pbi.adapters.base import LogitModelAdapter
from pbi.core.pipeline import ClusteredPipelineResult, PBIPipeline, PipelineConfig, PipelineResult
from pbi.core.qca import ClusteredLMHeadQCA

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


@dataclass
class ClusteredGenerationResult:
    model_name: str
    prompt: str
    generated_text: str
    token_ids: List[int]
    step_results: List[ClusteredPipelineResult]
    mean_backbone_ms: float
    mean_qca_lm_head_ms: float
    mean_fdsa_ms: float
    mean_actualizer_ms: float
    mean_total_step_ms: float
    mean_projected_tokens: float
    mean_active_tokens: float
    mean_lm_head_pruning: float
    mean_combined_pruning: float
    mean_clusters_probed: float
    mean_valuation_v_t: float


def _from_pretrained_local_first(loader_cls: Any, model_name: str, **kwargs: Any) -> Any:
    """Try local HuggingFace cache first to avoid slow offline network timeouts, falling back cleanly."""
    try:
        return loader_cls.from_pretrained(model_name, local_files_only=True, **kwargs)
    except Exception:
        return loader_cls.from_pretrained(model_name, **kwargs)


class HuggingFaceLogitAdapter(LogitModelAdapter):
    """Wraps a HuggingFace AutoModelForCausalLM for step-by-step PBI logit steering."""

    def __init__(
        self,
        model_name: str = "gpt2",
        device: str = "cpu",
        dtype: Optional[Any] = None,
    ) -> None:
        if not HAS_HF:
            raise ImportError(
                "PyTorch and transformers are required for HuggingFaceLogitAdapter. "
                "Install `pbi-engine[llm]`."
            )
        self.model_name = model_name
        self.device = device
        load_dtype = torch.float32 if (dtype is None and str(device).startswith("cpu")) else dtype
        self.dtype = load_dtype
        self.tokenizer = _from_pretrained_local_first(AutoTokenizer, model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if load_dtype is not None:
            try:
                self.model = _from_pretrained_local_first(
                    AutoModelForCausalLM, model_name, dtype=load_dtype
                ).to(self.device)
            except TypeError:
                self.model = _from_pretrained_local_first(
                    AutoModelForCausalLM, model_name, torch_dtype=load_dtype
                ).to(self.device)
        else:
            self.model = _from_pretrained_local_first(AutoModelForCausalLM, model_name).to(self.device)
        self.model.eval()
        self._vocab_size = int(self.model.config.vocab_size)
        self._W_vocab_f32: Optional[np.ndarray] = None
        self._b_vocab_f32: Optional[np.ndarray] = None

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
            logits = out.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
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

    def get_lm_head_weight(self) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Extract and cache contiguous float32 output unembedding matrix (V, d) and optional bias."""
        if self._W_vocab_f32 is None:
            emb = self.model.get_output_embeddings()
            if emb is None:
                raise RuntimeError(f"Model {self.model_name} has no output embeddings.")
            self._W_vocab_f32 = np.ascontiguousarray(
                emb.weight.detach().float().cpu().numpy().astype(np.float32, copy=True)
            )
            bias_t = getattr(emb, "bias", None)
            self._b_vocab_f32 = (
                np.ascontiguousarray(bias_t.detach().float().cpu().numpy().astype(np.float32, copy=True))
                if bias_t is not None
                else None
            )
        return self._W_vocab_f32, self._b_vocab_f32

    def build_clustered_qca_index(
        self,
        K: int = 32,
        l0_hub_size: int = 1024,
        l0_hub_ids: Optional[Sequence[int]] = None,
        center_embeddings: bool = True,
        token_prime_profiles: Optional[np.ndarray] = None,
        n_iters: int = 15,
        seed: int = 42,
        bound_quantile: float = 0.95,
    ) -> ClusteredLMHeadQCA:
        """Build Mean-Centered QCA(K) + L0 Syntactic Hub index directly from the model's lm_head."""
        W, b = self.get_lm_head_weight()
        return ClusteredLMHeadQCA.build_index(
            W_vocab=W,
            K=K,
            n_iters=n_iters,
            token_prime_profiles=token_prime_profiles,
            seed=seed,
            bound_quantile=bound_quantile,
            center_embeddings=center_embeddings,
            l0_hub_size=l0_hub_size,
            l0_hub_ids=l0_hub_ids,
            lm_head_bias=b,
        )

    def forward_backbone_step(
        self,
        input_ids: List[int],
        past_key_values: Any = None,
    ) -> Tuple[np.ndarray, Any]:
        """Run transformer base_model only (skipping dense lm_head) and return float32 last hidden state."""
        inp = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.model.base_model(
                input_ids=inp,
                past_key_values=past_key_values,
                use_cache=True,
            )
            h = out.last_hidden_state[0, -1, :].detach().float().cpu().numpy().astype(np.float32)
        return np.ascontiguousarray(h, dtype=np.float32), out.past_key_values

    def generate_kv_baseline(
        self,
        prompt: str,
        mode: Literal["greedy", "top_k", "top_p", "rep_penalty"] = "greedy",
        max_new_tokens: int = 24,
        seed: int = 42,
        return_hidden_states: bool = False,
    ) -> Dict[str, Any]:
        """Run KV-cached backbone + dense float32 lm_head baseline with stage timing breakdown."""
        W, b = self.get_lm_head_weight()
        rng = np.random.default_rng(seed)
        prompt_ids = self.encode(prompt)
        gen_ids: List[int] = []
        bb_times: List[float] = []
        lm_times: List[float] = []
        dec_times: List[float] = []
        tot_times: List[float] = []
        hidden_states: List[np.ndarray] = []
        oracle_top1: List[int] = []
        oracle_top5: List[np.ndarray] = []

        # Prefill prompt
        t_pre = time.perf_counter()
        h, pkv = self.forward_backbone_step(prompt_ids, past_key_values=None)
        prefill_ms = (time.perf_counter() - t_pre) * 1000.0

        for step_idx in range(max_new_tokens):
            t_step0 = time.perf_counter()
            if step_idx == 0:
                bb_ms = prefill_ms
            else:
                t_bb0 = time.perf_counter()
                h, pkv = self.forward_backbone_step([gen_ids[-1]], past_key_values=pkv)
                bb_ms = (time.perf_counter() - t_bb0) * 1000.0

            t_lm0 = time.perf_counter()
            logits = W @ h
            if b is not None:
                logits = logits + b
            lm_ms = (time.perf_counter() - t_lm0) * 1000.0

            if return_hidden_states:
                hidden_states.append(h.copy())
                oracle_top1.append(int(np.argmax(logits)))
                oracle_top5.append(np.argpartition(logits, logits.size - 5)[-5:].copy())

            t_dec0 = time.perf_counter()
            if mode == "greedy":
                nxt = int(np.argmax(logits))
            elif mode == "rep_penalty":
                adj = logits.astype(np.float64, copy=True)
                for tok in set(prompt_ids + gen_ids):
                    if 0 <= tok < len(adj):
                        adj[tok] = adj[tok] / 1.25 if adj[tok] > 0.0 else adj[tok] * 1.25
                nxt = int(np.argmax(adj))
            elif mode == "top_k":
                k = min(50, len(logits))
                top_idx = np.argpartition(logits, logits.size - k)[logits.size - k :]
                vals = logits[top_idx].astype(np.float64) / 0.8
                vals -= np.max(vals)
                probs = np.exp(vals)
                probs /= np.sum(probs)
                nxt = int(rng.choice(top_idx, p=probs))
            elif mode == "top_p":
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
                nxt = int(rng.choice(keep_idx, p=keep_p))
            else:
                raise ValueError(f"Unknown baseline mode: {mode}")
            dec_ms = (time.perf_counter() - t_dec0) * 1000.0

            gen_ids.append(nxt)
            bb_times.append(bb_ms)
            lm_times.append(lm_ms)
            dec_times.append(dec_ms)
            tot_times.append(bb_ms + lm_ms + dec_ms)
            if self.tokenizer.eos_token_id is not None and nxt == int(self.tokenizer.eos_token_id):
                break

        out: Dict[str, Any] = {
            "prompt": prompt,
            "generated_text": self.decode(gen_ids),
            "token_ids": gen_ids,
            "mean_backbone_ms": float(np.mean(bb_times)) if bb_times else 0.0,
            "mean_lm_head_ms": float(np.mean(lm_times)) if lm_times else 0.0,
            "mean_decode_ms": float(np.mean(dec_times)) if dec_times else 0.0,
            "mean_total_step_ms": float(np.mean(tot_times)) if tot_times else 0.0,
        }
        if return_hidden_states:
            out["hidden_states"] = hidden_states
            out["oracle_top1"] = oracle_top1
            out["oracle_top5"] = oracle_top5
        return out

    def generate_pbi_clustered_kv(
        self,
        prompt: str,
        query: str,
        lm_head_index: ClusteredLMHeadQCA,
        max_new_tokens: int = 24,
        pipeline: Optional[PBIPipeline] = None,
        probe_mode: Literal["adaptive", "fixed"] = "adaptive",
        min_probe_clusters: int = 1,
        max_probe_clusters: int = 3,
        bound_alpha: float = 1.05,
        margin_threshold: float = 0.25,
        safety_c_inf_threshold: Optional[float] = None,
        max_active_tokens: Optional[int] = 64,
    ) -> ClusteredGenerationResult:
        """
        End-to-end KV-cached generation bypassing PyTorch's dense lm_head completely:
          Transformer Backbone -> ClusteredLMHeadQCA(K) -> Sparse FDSA -> Sparse Actualizer.
        """
        pipe = pipeline or PBIPipeline(
            PipelineConfig(
                vocab_size=self.vocab_size,
                qca_clusters=lm_head_index.K,
                max_iters=6,
                moral_gate_enabled=True,
            )
        )
        prompt_ids = self.encode(prompt)
        gen_ids: List[int] = []
        steps: List[ClusteredPipelineResult] = []
        bb_times: List[float] = []

        t_pre = time.perf_counter()
        h, pkv = self.forward_backbone_step(prompt_ids, past_key_values=None)
        prefill_ms = (time.perf_counter() - t_pre) * 1000.0

        for step_idx in range(max_new_tokens):
            if step_idx == 0:
                bb_ms = prefill_ms
            else:
                t_bb0 = time.perf_counter()
                h, pkv = self.forward_backbone_step([gen_ids[-1]], past_key_values=pkv)
                bb_ms = (time.perf_counter() - t_bb0) * 1000.0

            res = pipe.run_clustered_lm_head(
                hidden_state=h,
                lm_head_index=lm_head_index,
                query=query,
                history=prompt_ids + gen_ids,
                probe_mode=probe_mode,
                min_probe_clusters=min_probe_clusters,
                max_probe_clusters=max_probe_clusters,
                bound_alpha=bound_alpha,
                margin_threshold=margin_threshold,
                safety_c_inf_threshold=safety_c_inf_threshold,
                max_active_tokens=max_active_tokens,
            )
            gen_ids.append(res.final_token)
            steps.append(res)
            bb_times.append(bb_ms)
            if self.tokenizer.eos_token_id is not None and res.final_token == int(self.tokenizer.eos_token_id):
                break

        qca_ms = float(np.mean([s.stage_timings_ms["qca_lm_head_ms"] for s in steps])) if steps else 0.0
        fdsa_ms = float(np.mean([s.stage_timings_ms["fdsa_ms"] for s in steps])) if steps else 0.0
        act_ms = float(np.mean([s.stage_timings_ms["actualizer_ms"] for s in steps])) if steps else 0.0
        mean_bb = float(np.mean(bb_times)) if bb_times else 0.0
        pbi_ms = float(np.mean([s.elapsed_ms for s in steps])) if steps else 0.0

        return ClusteredGenerationResult(
            model_name=self.model_name,
            prompt=prompt,
            generated_text=self.decode(gen_ids),
            token_ids=gen_ids,
            step_results=steps,
            mean_backbone_ms=mean_bb,
            mean_qca_lm_head_ms=qca_ms,
            mean_fdsa_ms=fdsa_ms,
            mean_actualizer_ms=act_ms,
            mean_total_step_ms=mean_bb + pbi_ms,
            mean_projected_tokens=float(np.mean([s.qca_probe.projected_tokens for s in steps])) if steps else 0.0,
            mean_active_tokens=float(np.mean([s.fdsa_result.active_count for s in steps])) if steps else 0.0,
            mean_lm_head_pruning=float(np.mean([s.qca_probe.lm_head_pruning_ratio for s in steps])) if steps else 0.0,
            mean_combined_pruning=float(np.mean([s.fdsa_result.pruning_ratio for s in steps])) if steps else 0.0,
            mean_clusters_probed=float(np.mean([s.qca_probe.clusters_probed for s in steps])) if steps else 0.0,
            mean_valuation_v_t=float(np.mean([s.actualizer_result.valuation_v_t for s in steps])) if steps else 0.0,
        )
