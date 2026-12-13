# Prime-Base Intelligence (`pbi v1.0`) — GitHub, Hugging Face & Community Launch Kit

This document operationalizes the launch checklist from `Launching an AI model.docx` for `Prime-Base-Intelligence`, containing ready-to-paste repository metadata, GitHub Release `v1.0.0` notes, a Hugging Face Hub Model/Engine Card, and platform-tailored announcement drafts.

---

## 1. GitHub Repository Settings (About, Website & Topics)

- **Repository Description (About):**
  `Sub-linear clustered LM-head decoding & non-compensatory log-barrier steering for LLMs — 2.07x faster T4 generation, 47.1x CUDA HBM speedup, 0.0000 repetition loops, 0.0% adversarial unsafe acceptance.`
- **Website URL:**
  `https://colab.research.google.com/github/mzgamal-space/Prime-Base-Intelligence/blob/main/notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb`
- **Recommended GitHub Topics:**
  `llm-inference`, `large-language-models`, `decoding`, `ai-safety`, `model-acceleration`, `cuda`, `pytorch`, `huggingface`, `quantization-alternative`, `inference-optimization`, `numpy`, `jax`

---

## 2. GitHub Release `v1.0.0` Notes (Ready to Publish)

**Tag:** `v1.0.0`  
**Title:** `Prime-Base Intelligence (pbi) v1.0.0 — Sub-Linear Clustered LM-Head Decoding & Log-Barrier Steering`

### Release Summary
First public release of **Prime-Base Intelligence (`pbi`)**, a zero-retraining inference wrapper that replaces full-vocabulary softmax evaluation ($O(Vd)$) with mean-centered spherical cluster probing (`ClusteredLMHeadQCA` + disjoint $L_0$ syntactic hub), metric-pullback pruning with $n$-gram anti-cycle gating (`Sparse FDSA`), and non-compensatory log-barrier optimization (`Sparse Actualizer` + `PGSA`).

### Headline Verified Benchmarks
- **Tesla T4 GPU (`Qwen/Qwen2.5-3B-Instruct`, $V=151{,}936, d=2{,}048, K=64$, `bfloat16`):**
  - **`2.07x` end-to-end KV-cached step speedup** (`85.23 ms` vs. `176.73 ms` Greedy; `12.02x` post-backbone `7.85 vs. 94.34 ms`).
  - **`27.83x–47.10x` native CUDA HBM LM-head speedup** (`20.00–53.85 MB` per-token reads vs. `593.50 MB` dense).
  - **`99.981%` token pruning** (`28.8` active tokens), **`0.0000` 3-/4-gram repetition**, **`0.0%` adversarial unsafe acceptance** (`67.5%` Top-1 / `90.0%` Top-5 safe recovery).
- **Live CPU KV-Cached (`gpt2` `124M` & `Qwen/Qwen2.5-0.5B`, $K=32$):** `90.8%–95.8%` Top-1 / `100.0%` Top-5 live hidden-state recall, `1.97x–6.69x` LM-head speedup, `0.0000` repetition.
- **Synthetic `V=100,000, K=32` Proof:** `10/10` Strict Gates passed (`6.87x` min speedup vs. dense baselines, `37.80x` vs. dense actualizer).
- **Unit & Integration Suite:** `27/27` `pytest` tests passing; `NumPy`/`JAX` parity `<= 9.55e-8`.

### Included Documentation & Papers
- Practitioner GitHub White Paper: `docs/WHITE_PAPER.pdf`
- Academic Preprint (LaTeX + PDF): `papers/academic_paper/pbi_academic_paper.pdf`
- Full-Stack Technical Reference: `docs/TECHNICAL_PAPER.pdf`
- Interactive Colab T4 GPU Notebook: `notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb`

---

## 3. Hugging Face Hub Model/Engine Card (`README.md` for HF Repo)

```yaml
---
language:
  - en
license: mit
library_name: transformers
tags:
  - llm-inference
  - decoding
  - clustered-lm-head
  - ai-safety
  - qwen2
  - gpt2
---
```

**Model / Engine Card Summary:**
- **Title:** Prime-Base Intelligence (`pbi`): Clustered LM-Head & Non-Compensatory Inference Wrapper
- **Base Models Tested:** `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-0.5B`, `openai-community/gpt2` (no weights modified; offline `ClusteredLMHeadQCA` index built directly from host `lm_head.weight`).
- **Intended Use:** Accelerating single-batch KV-cached decoding on large-vocabulary LLMs ($V \ge 50\text{k}$–$152\text{k}$), breaking deterministic $n$-gram loops without off-topic repetition-penalty derailment, and enforcing token-level log-barrier safety gates.
- **Key Metrics:** `2.07x` end-to-end T4 speedup (`85.23` vs `176.73 ms/tok`), `27.83x–47.10x` CUDA HBM LM-head speedup, `0.0000` repetition, `0.0%` unsafe acceptance under `N=40` hidden-state spikes.
- **Limitations:** Conditional safety relies on upstream token safety scores $P^*$; `K=64` with `m_max=3` trades `70.42%` Top-1 (`96.67%` Top-5) greedy match for maximum HBM speedup (use `K=32` for `>90%` Top-1 parity).
- **Links:** GitHub (`https://github.com/mzgamal-space/Prime-Base-Intelligence`) · Colab Demo (`notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb`).

---

## 4. Platform-Tailored Distribution Drafts

### A. Hacker News (`Show HN`)
- **Title:** `Show HN: Prime-Base Intelligence – 2.07x faster Qwen2.5-3B decoding via clustered LM-head pruning`
- **URL:** `https://github.com/mzgamal-space/Prime-Base-Intelligence`
- **Creator Comment (First Post):**
  > Hi HN — I built `pbi`, a zero-retraining inference wrapper for open-weight LLMs that tackles two things at once: the $O(Vd)$ HBM bandwidth wall on large vocabularies ($V=151{,}936$ on Qwen2.5) and the trade-off between greedy repetition loops and repetition-penalty topic derailment.
  >
  > **How it works:** Instead of multiplying the hidden state against all $151{,}936$ rows of `lm_head` every token (`593.5 MB` in `bfloat16`), `ClusteredLMHeadQCA` splits out a small $L_0$ syntactic hub (`2,048` tokens) and partitions the rest into $K$ mean-centered spherical clusters (mean-centering fixes the narrow embedding cone in real transformers). At inference, it scores $K$ centroids, probes $m \in \{1..3\}$ clusters (`20–54 MB` read), runs sparse $n$-gram cycle suppression (`Sparse FDSA`), and optimizes over the surviving `~30` tokens with a non-compensatory log-barrier cost (`-sum lam_i ln P_i`).
  >
  > **What we measured on a Colab Tesla T4 (`Qwen/Qwen2.5-3B-Instruct`, `K=64`):** `2.07x` faster end-to-end KV-cached generation (`85.23 ms` vs `176.73 ms` Greedy), `27.8x–47.1x` isolated CUDA `torch.mv` LM-head speedup, `0.0000` 3-/4-gram repetition, and `0.0%` unsafe token acceptance on adversarial hidden-state spikes.
  >
  > **Honest tradeoffs:** At `K=64, m<=3`, Top-1 exact greedy match is `70.4%` (`96.7%` Top-5) vs. `90.8%` Top-1 at `K=32`, and the GPU path currently loops `torch.mv` slices in Python rather than a fused Triton gather-GEMV kernel (PRs very welcome!). You can verify everything in 1 click via the Colab notebook at the top of the README. Happy to answer any math or systems questions.

### B. Reddit (`r/LocalLLaMA` & `r/MachineLearning` `[P]`)
- **Title (`r/LocalLLaMA`):** `[P] Bypassing the 152k-vocab LM-head bottleneck: 2.07x faster end-to-end Qwen2.5-3B generation on a T4 GPU (0.0000 repetition, zero retraining)`
- **Body Highlights:** Attach `docs/figures/colab_gpu_scaling_Qwen_Qwen2.5-3B-Instruct.png`, paste the 4-row Tesla T4 comparison table (`85.23 ms` vs `176.73 ms`), share the side-by-side thermodynamics loop escape transcript (Greedy loop vs. `rep_penalty=1.25` multiple-choice quiz derailment vs. PBI coherent heat-death continuation), link the 1-click Colab notebook + White Paper PDF, and state the `K=32` vs `K=64` recall trade-off upfront.

### C. X (Twitter) & LinkedIn Thread
- **Post 1 (Hook + Chart):**
  `Qwen2.5-3B spends >53% of each Tesla T4 decoding step just streaming its 151,936-token LM head (593 MB/token in bf16).`
  `We open-sourced Prime-Base Intelligence (pbi) — a zero-retraining clustered LM-head + log-barrier decoder that cuts Qwen2.5-3B KV-cached step latency 2.07x (176.7 -> 85.2 ms/tok) and eliminates repetition loops (0.0000).` `[Attach colab_gpu_scaling PNG + Colab/GitHub link]`
- **Post 2 (Mechanism):** Explain `L0` syntactic hub + mean-centered spherical clusters + `Sparse FDSA` (`151,936 -> ~29 active tokens`, `99.98%` pruned) + `27.8x–47.1x` CUDA HBM speedup.
- **Post 3 (Qualitative + Safety + Honest Tradeoffs):** Side-by-side loop escape + `0.0%` adversarial unsafe acceptance (`N=40`), plus link to White Paper (`docs/WHITE_PAPER.pdf`) and Academic Preprint (`pbi_academic_paper.pdf`).

### D. AI Newsletter Two-Sentence Pitch (*TLDR AI*, *Import AI*, *The Batch*)
> **Prime-Base Intelligence (`pbi`)** is an open-source, zero-retraining inference wrapper that bypasses the $O(Vd)$ LM-head bottleneck by probing mean-centered spherical token clusters (`+ L0 syntactic hub`) followed by sparse $n$-gram anti-cycle pruning and non-compensatory log-barrier safety filtering. On a Tesla T4 GPU running `Qwen/Qwen2.5-3B-Instruct` ($V=151{,}936$), `pbi` delivers a `2.07x` end-to-end KV-cached speedup (`85.23` vs `176.73 ms/tok`), `27.8x–47.1x` CUDA HBM LM-head acceleration, and `0.0000` repetition loops — reproducible in one click via the [Colab T4 Notebook](https://colab.research.google.com/github/mzgamal-space/Prime-Base-Intelligence/blob/main/notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb).
