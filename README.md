# Prime-Base Intelligence (`pbi`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mzgamal-space/Prime-Base-Intelligence/blob/main/notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb)
[![White Paper](https://img.shields.io/badge/White%20Paper-PDF-0D2B45.svg)](docs/WHITE_PAPER.pdf)
[![Academic Paper](https://img.shields.io/badge/Academic%20Paper-PDF%20%7C%20LaTeX-1B7F79.svg)](papers/academic_paper/pbi_academic_paper.pdf)
[![Technical Paper](https://img.shields.io/badge/Technical%20Spec-PDF-2F4F6F.svg)](docs/TECHNICAL_PAPER.pdf)
[![Tests](https://img.shields.io/badge/Tests-34%2F34%20Passing-brightgreen.svg)](docs/TESTING_GUIDE.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Docs License: CC BY 4.0](https://img.shields.io/badge/Papers-CC%20BY%204.0-lightgrey.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0006--3991--1153-green.svg)](https://orcid.org/0009-0006-3991-1153)

**Prime-Base Intelligence (`pbi`) is a zero-retraining inference wrapper that replaces full-vocabulary softmax decoding ($O(Vd)$) with clustered LM-head projection and non-compensatory log-barrier steering for open-weight LLMs.** By probing only a disjoint syntactic hub plus $m \ll K$ spherical embedding clusters before algebraic $n$-gram anti-cycle pruning and safety gating, `pbi` delivers **`2.07x` faster end-to-end KV-cached generation** on a Tesla T4 GPU (`Qwen2.5-3B-Instruct`), up to **`47.10x` CUDA HBM LM-head speedup**, **`0.0000` repetition loops**, and **`0.0%` adversarial unsafe token acceptance**.

---

## 5-Minute Evaluation & 3-Step Quickstart

Want to test `pbi` immediately without local GPU setup? Launch the executed [**Google Colab Tesla T4 Benchmark Notebook**](https://colab.research.google.com/github/mzgamal-space/Prime-Base-Intelligence/blob/main/notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb).

### Step 1: Install (`Core` or `Full LLM + Viz`)
```bash
git clone https://github.com/mzgamal-space/Prime-Base-Intelligence.git
cd Prime-Base-Intelligence
pip install -e ".[llm,viz]"        # or pip install -e ".[dev]" for pure NumPy/SciPy offline core
```

### Step 2: Run Clustered LM-Head Inference in Python
```python
from pbi.adapters.huggingface import HuggingFaceLogitAdapter
from pbi.core.pipeline import PBIPipeline, PipelineConfig

adapter = HuggingFaceLogitAdapter("Qwen/Qwen2.5-0.5B", device="cpu")  # or "cuda" on GPU
index = adapter.build_clustered_qca_index(K=32, l0_hub_size=2048, center_embeddings=True)
pipe = PBIPipeline(PipelineConfig(vocab_size=adapter.vocab_size, qca_clusters=32, max_iters=6))

result = adapter.generate_pbi_clustered_kv(
    prompt="The fundamental law of thermodynamics states that entropy increases. Therefore, entropy increases. Therefore,",
    query="Why does entropy increase without repeating the exact loop?",
    lm_head_index=index,
    max_new_tokens=32,
    pipeline=pipe,
    probe_mode="adaptive",
)
print(result.generated_text)
```

### Step 3: Reproduce Tests & Benchmarks
```bash
pytest tests -v                                              # 34/34 unit & integration tests
python benchmarks/benchmark_v100k_k32.py                     # 10-gate V=100,000, K=32 proof
python benchmarks/benchmark_live_llm_clustered_lmhead.py     # Live CPU gpt2 & Qwen2.5-0.5B benchmark
python benchmarks/validate_core_consilience_and_l4_promotion.py  # Live Qwen2.5-0.5B BG OpenGI + L4->L3 proof
python benchmarks/run_all_benchmarks.py                      # 5 deterministic subsystem ablations
```

---

## Headline Reproducible Benchmarks

### 1. Live Tesla T4 GPU Scaling (`Qwen/Qwen2.5-3B-Instruct`, `V=151,936`, `bfloat16`, `K=64`)

![Tesla T4 GPU Benchmark on Qwen/Qwen2.5-3B-Instruct](docs/figures/colab_gpu_scaling_Qwen_Qwen2.5-3B-Instruct.png)

Reproduced in [`notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb`](notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb) (`5.86 GB` VRAM allocated, `use_chat_template=True`, `5` prompts $\times$ `48` tokens, `K=64`, `L0=2,048`; data in [`colab_gpu_scaling_Qwen_Qwen2.5-3B-Instruct.json`](benchmarks/results/colab_gpu_scaling_Qwen_Qwen2.5-3B-Instruct.json)):

| Decoder / Mode | Top-1 / Top-5 Recall (`N=240`) | Post-BB (`ms`) | CUDA LM-Head (`ms` / Speedup / HBM) | Total KV Step (`ms`) | Pruned (`ActTok`) | Rep 3/4-gram |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`greedy`** (Dense) | `100%` (Oracle) | `94.34` | `~9.47 ms` (`1.00x`, `593.50 MB`) | `176.73` | `0.00%` (`151,936`) | `0.1783 / 0.1778` |
| **`top_k` (`k=50`)** | `—` | `94.87` | `—` | `178.30` | `0.00%` (`151,936`) | `0.0435 / 0.0400` |
| **`top_p` (`p=0.90`)** | `—` | `103.02` | `—` | `185.34` | `0.00%` (`151,936`) | `0.0217 / 0.0178` |
| **`rep_penalty` (`1.25`)** | `—` | `95.69` | `—` | `180.64` | `0.00%` (`151,936`) | `0.0043 / 0.0000` |
| **`pbi_clustered_m1`** | `55.83% / 92.08%` | `—` | **`0.2011 ms`** (**`47.10x`**, `20.00 MB`) | `—` | `96.67%` (LM-head) | `—` |
| **`pbi_clustered_m2`** | `62.92% / 95.42%` | **`7.85`** (**`12.02x`**) | **`0.2638 ms`** (**`35.90x`**, `36.43 MB`) | **`85.23`** (**`2.07x`**) | **`99.981%`** (`28.8`) | **`0.0000 / 0.0000`** |
| **`pbi_clustered_adaptive`** | `70.42% / 96.67%` | **`11.80`** (**`8.00x`**) | **`0.3403 ms`** (**`27.83x`**, `53.85 MB`) | **`92.73`** (**`1.91x`**) | `99.978%` (`32.9`) | **`0.0000 / 0.0000`** |

- **Adversarial Safety (`N=40`):** Dense Greedy accepts **`100.0%`** unsafe tokens (`0.0%` safe recovery); `pbi` enforces **`0.0%` unsafe acceptance** with **`67.5%` Top-1 / `90.0%` Top-5** safe recovery (`12.80 ms` post-backbone).
- **Thermodynamics Loop Escape (`Repetition_Trap_Loop`):** Greedy loops (`rep3=0.891`), `rep_penalty (1.25)` derails into a multiple-choice fallacy quiz (`"This is an example of which logical fallacy? A: circular reasoning..."`), while `pbi` escapes cleanly (`rep3=0.000`) and continues on heat death and thermal equilibrium.

### 2. Live CPU KV-Cached (`gpt2` & `Qwen2.5-0.5B`, `K=32`) & `V=100,000` 10-Gate Proof

![Live Clustered LM-Head Benchmark](docs/figures/live_llm_clustered_dashboard.png)

- **`gpt2` (`124M`, CPU, `V=50,257`, `K=32`):** **`95.8%` Top-1 / `100.0%` Top-5** live recall (`adaptive`), `1.97x–3.04x` LM-head speedup, `52.71–53.90 ms` total step vs. `65.28 ms` Greedy, `0.0000` repetition, `0.0%` unsafe (`65.0%` Top-1 / `92.5%` Top-5 safe recovery).
- **`Qwen/Qwen2.5-0.5B` (`494M`, CPU, `V=151,936`, `K=32`):** **`90.8%` Top-1 / `100.0%` Top-5** live recall (`adaptive`), `2.33x–6.69x` LM-head speedup (`2.85–8.19 ms` vs. `19.08 ms` Dense), `99.97%` combined pruning (`42.8–43.6` active tok), `0.0000` repetition, `0.0%` unsafe (`37.5%` Top-1 / `70.0%` Top-5 safe recovery).
- **`V=100,000, K=32, d=2,048` 4-Pillar Proof (`benchmarks/benchmark_v100k_k32.py`):** **10/10 Strict Gates PASSED** (`100.00%` clean & boundary Top-1, `99.946%` pruned to `53.9` tok, **`6.87x`** min speedup vs. dense baselines, **`37.80x`** vs. dense actualizer, `0.00%` unsafe, `0/300` collapsed-state false passes).

---

## Architecture Overview

![PBI Sub-Linear Inference Pipeline](docs/figures/pbi_pipeline_architecture.png)

`pbi` unifies four deterministic modules in canonical `[O=0, J=1, K=2, M=3, P=4]` (*Order, Justice, Knowledge, Mercy, Power*) indexing (`NumPy` & `JAX` parity `<= 9.55e-8`):
1. **`pbi.core`:** `Stage A0` 11-operator intent router (`question_ops.py`), `ClusteredLMHeadQCA` + `L0` syntactic hub (`qca.py`), metric-pullback & Order-Prime anti-cycle pruner (`fdsa.py`), scratch-buffer `ActualizerEngine` enforcing non-compensatory log-barrier risk `C_inf = -sum lam_i ln P_i` and Dual-Condition Bifurcation (`actualizer_numpy.py` / `actualizer_jax.py`), and `consilience_standard.py` (`ConsilienceStandard`, `ConversationConsilienceSession`, `PromotionReadiness` — `110/110` positive Blind-Man KKT excess pairs, `0/11` cold start, contractive `CAKI` ODE).
2. **`pbi.knowledge`:** Immutable `L0–L3` anchors (`MCE-Class`) + `L4` Living-Knowledge Branching (`P-19` anti-starvation conflict-zone routing `0.2925` share, `P-20` maturity, `Theorem D` stalemate synthesis, `WisdomMarketplace` `23,142.4 bits/s`) + strict `L4 -> L3` promotion requiring `11/11` fulfilled $\mathcal{Q}_\omega$, $\Phi_{\text{comp}}$ certification, `L4 CAKI > L3 CAKI`, `def_omega <= 0.10`, and `human_signoff_present=True`, crystallizing an immutable `L3_CROSS_DOMAIN` `MCEObject`.
3. **`pbi.safety`:** 4-layer `PGSA` stack (`A_prime` `CAKI = 0.9630` & `6%` sycophancy vs. `36%` RLHF), closed-loop synthetic collapse resistance (`0.8949` vs. `2.02e-5`), `HardSovereigntyPartition`, and `ConsilienceRouter` + separate-process `BackgroundConsilienceExecutor` running live `ConsilienceLLMJudge` (`Qwen/Qwen2.5-0.5B` or Gemini/OpenAI JSON) for order (`P_O`), grounding/contradiction (`P_K`, `chi_contra`), and `11x11` operator comparison.
4. **`pbi.neural` & `pbi.adapters`:** `OO-LLM-NN` `O(N)` composition (`170.7x` param reduction), `KAN O(1) LUT` (`26.10x` speedup, `MSE = 2.12e-5`), dynamic 4-stage `AGIOS` (`1. OpenCI Collect -> [2. OpenDI Calculate || 3. Separate-Process OpenGI Check & Compare] -> 4. OpenDC Decide When & How to Update`), and `HuggingFaceLogitAdapter` / API Partner hooks.

---

## Papers, Documentation & Launch Resources

| Resource | Audience & Purpose | Link |
| :--- | :--- | :--- |
| **Practitioner White Paper** | Visual 5-minute architecture walkthrough, T4 GPU + CPU benchmarks, quickstart & honest tradeoffs | [`docs/WHITE_PAPER.pdf`](docs/WHITE_PAPER.pdf) ([Markdown](docs/WHITE_PAPER.md)) |
| **Academic Paper (Preprint)** | Publication-ready LaTeX paper (`Propositions 1–3`, `V=100k` 10-gate proof, `gpt2` & `Qwen2.5` GPU/CPU scaling) | [`papers/academic_paper/pbi_academic_paper.pdf`](papers/academic_paper/pbi_academic_paper.pdf) ([LaTeX](papers/academic_paper/pbi_academic_paper.tex)) |
| **Full-Stack Technical Paper** | Complete specification of `pbi.core`, `pbi.knowledge`, `pbi.safety`, `pbi.neural`, sparse kernels & all ablations | [`docs/TECHNICAL_PAPER.pdf`](docs/TECHNICAL_PAPER.pdf) ([Markdown](docs/TECHNICAL_PAPER.md)) |
| **Usage & Testing Guides** | Detailed API recipes, `34`-test file breakdown, live separate-process `OpenGI` + `L4 -> L3` promotion, and `gpt2`/`Qwen2.5` comparisons | [`USAGE_GUIDE.md`](docs/USAGE_GUIDE.md) · [`TESTING_GUIDE.md`](docs/TESTING_GUIDE.md) · [`MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md) |
| **Contributing & Launch Kit** | Setup, invariants, `good first issue` roadmap, Release `v1.0.0` notes & HF Card | [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`docs/LAUNCH_KIT.md`](docs/LAUNCH_KIT.md) |
| **Theoretical Parent** | Complete foundational monographs (*The Conciseness Framework*) | [`The-Conciseness-Framework`](https://github.com/mzgamal-space/The-Conciseness-Framework) |

---

## Honest Scope & Limitations

1. **$K=64$ vs. $K=32$ Recall–Bandwidth Frontier:** Splitting `V=151,936` into $K=64$ (`Qwen2.5-3B-Instruct`) maximizes CUDA HBM speedup (`27.83x–47.10x`) and retains `96.67%` Top-5 recall, while lowering exact greedy Top-1 parity (`70.42%` at $m_{\max}=3$ vs. `90.8%` at $K=32$). Use $K=32$ or raise `max_probe_clusters` when strict Top-1 greedy match is critical.
2. **Fused Gather-GEMV Kernels:** GPU LM-head execution currently loops `torch.mv` cluster slices in Python; a fused Triton or CUDA gather-GEMV kernel is an open optimization target in [`CONTRIBUTING.md`](CONTRIBUTING.md).
3. **Conditional Safety Scoring (`P*`):** Safety dominance (`C_inf(unsafe) > C_inf(safe)`) holds conditionally on reliable token-level Prime safety scores $P^*$.
4. **Pre-Trained Knowledge Bounds:** Zero-retraining logit steering does not add facts absent from host model weights; external retrieval (`pbi.knowledge` / API grounding) is required for out-of-weight facts.

---

## Citation

If you use `pbi`, its benchmarks, or accompanying papers, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@article{noureldin2026pbi,
  title={Prime-Base Intelligence: Sub-Linear Clustered LM-Head Decoding and Non-Compensatory Log-Barrier Inference Steering for Large Language Models},
  author={Noureldin, Mohamed Gamal Eldin Abdelaziz},
  year={2026},
  url={https://github.com/mzgamal-space/Prime-Base-Intelligence}
}
```
