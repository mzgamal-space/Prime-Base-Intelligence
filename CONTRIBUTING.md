# Contributing to Prime-Base Intelligence (`pbi`)

Thank you for your interest in contributing to **Prime-Base Intelligence (`pbi`)**! Whether you are optimizing CUDA/Triton kernels, adding open-weight LLM benchmark configs, improving documentation, or proposing new evaluation suites, this guide outlines how to get set up and keep the mathematical invariants intact.

---

## 1. Development Setup

```bash
git clone https://github.com/mzgamal-space/Prime-Base-Intelligence.git
cd Prime-Base-Intelligence
pip install -e ".[dev,llm,viz]"
pytest tests -v
```

All **27 unit and integration tests** (`pytest tests -v`) must pass before opening a pull request.

To also run the offline deterministic ablations and synthetic $V=100{,}000$ 10-gate proof:
```bash
python benchmarks/run_all_benchmarks.py --ci
python benchmarks/benchmark_v100k_k32.py
```

---

## 2. Non-Negotiable Code & Mathematical Invariants

1. **Canonical Five-Prime Vector Order (`[O, J, K, M, P]`):** Every 5D array across `src/pbi/` must strictly index `0: Order`, `1: Justice`, `2: Knowledge`, `3: Mercy`, `4: Power`. Never reorder indices.
2. **Non-Compensatory Log-Barrier Cost (`Proposition 1`):** Do not replace `log_barrier` cost evaluations with unconstrained linear weighted sums in safety or steering paths.
3. **Dual-Condition Bifurcation Gate:** Any modification to `ActualizerEngine` must continue to reject both sign-inverted mirror states (`-a*`) and sub-`0.90` collapsed states (`0/300` false passes).
4. **Cross-Backend Parity (`NumPy` ↔ `JAX`):** Changes to `src/pbi/core/actualizer_numpy.py` must be mirrored in `src/pbi/core/actualizer_jax.py` so `test_numpy_jax_actualizer_equivalence` passes within `< 1e-5`.
5. **Reproducible Benchmarks Only:** Never commit unverified or synthetic claims as live LLM measurements; include reproduction scripts or JSON logs for new benchmark entries.

---

## 3. Good First Issues & High-Impact Roadmap

If you want to contribute right away, these five tasks are scoped for clean standalone pull requests:

1. **Fused Triton / CUDA Gather-GEMV Kernel (`good first issue`, High Impact):** Replace the Python loop over `torch.mv(W_cl_gpu[s:e], h)` in `notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb` and `src/pbi/adapters/huggingface.py` with a single fused Triton or PyTorch C++ gather-GEMV kernel for clustered slices + $L_0$ hub.
2. **Safety-Weighted Cluster Reranking (`good first issue`):** Use `ClusteredLMHeadQCA.cluster_safe_fraction` to softly bias runner-up cluster probes during adversarial safety triggers, lifting `Qwen2.5-0.5B` safe Top-1 recovery above `37.5%` without sacrificing `0.0%` unsafe acceptance.
3. **Additional Open-Weight LLM Benchmark Configs (`good first issue`):** Add and benchmark `Llama-3.2-1B/3B-Instruct`, `Qwen2.5-7B-Instruct`, and `Gemma-2-2B` profiles in `benchmarks/benchmark_live_llm_clustered_lmhead.py` and `notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb`.
4. **Batched & Speculative Clustered Decoding (`enhancement`):** Extend `ClusteredLMHeadQCA.probe()` from single-query batch size `1` to batched cluster union probing (`B > 1`) for multi-request inference servers.
5. **Interactive Gradio / Hugging Face Space Demo (`good first issue`):** Build a minimal `app.py` Gradio interface comparing Greedy vs. Rep-Penalty vs. PBI Clustered side-by-side with live active-token and repetition telemetry.

---

## 4. Submitting a Pull Request

1. Fork the repository and create a descriptive branch (`feat/triton-gather-gemv`, `fix/safety-rerank`, `docs/llama3-benchmark`).
2. Add or update unit tests in `tests/` covering your change.
3. Confirm `pytest tests -v` passes (`27/27+`) and update relevant docs if public APIs or benchmark numbers changed.
4. Open a pull request describing *what* changed, *why*, and the exact commands you ran to verify it.
