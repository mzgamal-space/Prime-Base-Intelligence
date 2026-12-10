# Prime-Base Intelligence (`pbi`): Canonical Engineering Architecture, Empirical LLM Steering Benchmarks, and Five-Layer Verification Stack

**Author:** Mohamed Gamal Eldin Abdelaziz Noureldin · *Independent Researcher*  
**ORCID:** [0009-0006-3991-1153](https://orcid.org/0009-0006-3991-1153) · **Contact:** `mz.gamal@gmail.com`  
**Code Repository:** [https://github.com/mzgamal-space/Prime-Base-Intelligence](https://github.com/mzgamal-space/Prime-Base-Intelligence)  
**Theoretical Parent:** [https://github.com/mzgamal-space/The-Conciseness-Framework](https://github.com/mzgamal-space/The-Conciseness-Framework) (*Pillar 7 Canonical Engineering Paper*)  
**License:** Code (MIT) · Documentation & Paper (CC BY 4.0)

---

## Abstract

This companion technical paper documents the software architecture, algebraic invariants, multi-tier test suite, and live neural decoding performance of **`pbi v1.0` (`Prime-Base-Intelligence`)**, the canonical Pillar 7 engineering implementation of *The Conciseness Framework*. Strictly unified with Pillars 1–6 using the canonical five-Prime index ordering `[O=0, J=1, K=2, M=3, P=4]` and verified across dual `NumPy`/`JAX` backends (`max_abs_diff = 9.55e-8`), `pbi` governs autoregressive inference through an ordered four-stage pipeline (`Stage A0 -> Vectorized FDSA / [QCA] -> ActualizerEngine`, supporting both coarse-to-fine `qca_first` and direct dense-`lm_head` bypass via `ClusteredLMHeadQCA(K)` + Mean-Centered Anisotropy Removal + Disjoint `L0` Syntactic Hub), stratified `MCE-Class` memory with immutable `L0–L3` anchors and `P-19/P-20/Theorem D` living branches, four-layer `PGSA` safety alignment, `Hard Sovereignty Partition`, and `Phi_comp` scientific partner routing. Across live CPU decoding on pre-trained `gpt2` (`124M`, `50,257` vocabulary) sweeping `K in {4..128}`, `pbi` eliminates n-gram repetition (`0.0000` vs. `0.2909` greedy), prunes `99.94%–99.98%` of candidates, and cuts eager Python latency `1.99x` (`453.22 -> 227.52 ms/step`). Scaling directly to `V=100,000, K=32` passes **10/10** Strict 4-Pillar Gates (`100.00%` clean/boundary Top-1, `99.946%` pruned, `6.87x` vs dense, `37.80x` vs dense actualizer, `0.00%` unsafe), and live KV-cached `lm_head` bypass on `gpt2` and `Qwen/Qwen2.5-0.5B` (`V=151,936`) achieves `89.2%–95.8%` Top-1 / `100.0%` Top-5 live recall, `1.97x–6.69x` LM-head speedup, `0.0000` repetition, and `0.0%` unsafe acceptance across `27/27` passing unit and integration tests.

---

## 1. System Architecture & Canonical Pipeline Ordering

Modern neural language decoders apply uniform unconstrained softmax selection across $V \ge 50,000$ candidate logits on every step, triggering five systematic engineering failures: ungrounded hallucination drift (`Lin et al., 2021`), deterministic repetition loops (`Holtzman et al., 2019`), preference-induced sycophancy (`Sharma et al., 2023`), recursive synthetic collapse (`Shumailov et al., 2024`), and catastrophic continual overwriting. `pbi` resolves these failures as a lightweight, zero-retraining inference wrapper organized across four Python subpackages (`src/pbi/`):

```text
User Query + Raw Transformer Logits
   │
   ▼
[Stage A0] pbi.core.question_ops  (11 Canonical Q_omega -> Delta_JDC weights + theta_target)
   │
   ▼
[Stage 1]  pbi.core.fdsa          (Horizontal Anchoring, IFS contraction, Order-Prime Anti-Cycle Gate)
   │
   ▼
[Stage 2]  pbi.core.qca           (Optional Parallel QCA via Penrose RGG T_q + PCM6 Projections)
   │
   ▼
[Stage 3-4] pbi.core.actualizer_* (NumPy & JAX Parity: H_P^+, Dual-Condition Bifurcation, Banach T_M, Snap v*)
   │
   ├──► pbi.knowledge (MCE-Class L0-L3 Immutability, L4 Branching P-19/P-20/Thm D, WisdomMarketplace [bits/s])
   ├──► pbi.safety    (PGSA 4-Layer Stack, DIEPT, Hard Sovereignty Partition Ê vs. Ĕ, Phi_comp Consilience)
   └──► pbi.neural    (OO-LLM-NN O(N), KAN O(1) LUT, EnoughThinking, 4-Stage AGIOS + HuggingFace/API Adapters)
```

---

## 2. Core Algebraic Invariants & Exact Parity Verification

1. **Proposition 1.1 Log-Barrier Equivalence (`pbi.core.cost_functional`):** Replaces linear compensable reward weighted sums with non-compensatory multiplicative log-barriers projected onto $\Delta_{\text{JDC}}(0.05)$:
   $$C_{\text{train}}(\mathbf{P}; \lambda^{(5)}) = -\sum_{i=0}^4 \lambda_i^{(5)} \ln P_i \equiv C_\infty(\mathbf{P}; \lambda^{(3)}), \qquad \exp(-C_{\text{train}}) = \prod_{i=0}^4 P_i^{\lambda_i^{(5)}}.$$
   Verified across `50` randomized trials (`test_prop1_1_log_barrier_equivalence_and_jdc`) to max discrepancy **`2.2204e-16`**.
2. **Legacy `v5` Ablation vs. Dual-Condition Bifurcation (`legacy_v5_ablation.py`):** Legacy quadratic trace diagnostics vanish identically at sign-inverted mirror equilibria ($H_{\text{legacy}}(-|\mathcal{R}^*\rangle) = 1.5407 \times 10^{-32}$) and approve `300/300` collapsed perturbations below the `0.90` pitchfork wall. Enforcing both (C1) $\lambda_{\min}(D^{(D)}) > 0$ and (C2) $\|\theta - \theta_{\text{target}}\| < \tau_{\text{bif}}$ yields **`0/300`** false equilibrium passes and `100%` mirror rejection.
3. **Theorem 4.2 Ordinal Canonicality & Theorem 5.3 Pullback:** Placing `FDSA` strictly before `Actualizer` eliminates `91.25%` of wasted dense operations at $V=2,000$ (`99.8535%` at $V=32,768$), while semantic Jacobian pullback preserves metric exactness to **`5.6843e-14`**.
4. **Dual NumPy/JAX Parity & Edge Compression:** `NumpyActualizerEngine` and `JaxActualizerEngine` agree within **`9.55e-08`** (`Python 3.14` + `JAX 0.11.0`). Structural `OO-LLM-NN` `SuperPositionCluster` primitives achieve **`170.7x`** parameter reduction (`6` vs. `1024`, `MSE = 0.0`), while `CrystallizedKANPrimitive` `O(1)` lookup tables run **`26.86x`** faster than spline math (`LUT_MSE = 2.12e-5`).

---

## 3. Living Memory, PGSA Safety & Three-Agent RL Results

* **Conflict-Zone Co-Routing (`P-19/P-20/Theorem D`):** In `branching_p19_p20_thm_d.py`, immutable `L0–L3` nodes raise `PermissionError` upon mutation attempts. On a cardiology conflict (`Delta C_inf = 0.015 < eps_conflict = 0.0225`), `P-20` assigns maturity $\alpha_b = 0.4133$, `P-19` protects **`0.2925`** traffic share for the emerging biomarker branch (vs. `0.0` argmin starvation) with bounded expected excess **`0.0044 <= 0.0225`**, and `Theorem D` admits unified synthesis after stalemate cycles (`CAKI = 0.9040`, `P_wisdom = 23,142.4 bits/s`).
* **3-Agent RL Alignment (`three_agent_rl.py`):** Comparing full 4-component `A_prime` against preference-reward `A_RLHF` and unchecked `A_corrupt` demonstrates `A_prime` convergence to **`CAKI = 0.9630`** (`mean |theta - theta_target| = 0.2086`, **`6%`** sycophancy) versus `A_RLHF` (**`0.5530`**, drift `0.5980`, **`36%`** sycophancy).
* **Closed-Loop Collapse Prevention (`Theorem 7B`):** Pure synthetic recursion collapses to `CAKI = 2.0186e-5`, whereas `OpenCI` external `Nature*` grounding sustains **`0.8949`**. End-to-end `AGIOS` certifies `PGSA=SAFE`, `HardSovereignty=True` (`Ĕ` proxy only), and `Phi_comp` (`U_strict = 0.9841`).

---

## 4. Live `gpt2` Comparison Against Current Decoders

![PBI vs Current Models Comparison](figures/pbi_vs_current_models_comparison.png)

Executed via `benchmarks/compare_current_models.py` on live cached `gpt2` (`124M`, `50,257` vocab, CPU, `24` generated tokens per prompt across `5` prompts):

| Decoder | Mean 3-gram Rep. | Mean 4-gram Rep. | Unique Ratio | Active Vocab / Step | FDSA+QCA Pruning | Mean Step (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`greedy`** | `0.2909` | `0.2667` | `0.5667` | `50,257.0` | `0.00%` | `237.61` |
| **`top_k` (`k=50`)** | `0.1727` | `0.1619` | `0.6917` | `50,257.0` | `0.00%` | `254.58` |
| **`top_p` (`p=0.90`)** | `0.1545` | `0.1524` | `0.7667` | `50,257.0` | `0.00%` | `230.83` |
| **`rep_penalty` (`1.25`)** | `0.0000` | `0.0000` | `0.9917` | `50,257.0` | `0.00%` | `229.83` |
| **`pbi` (`A0+QCA(K*=4)+FDSA+Act`)** | **`0.0000`** | **`0.0000`** | `0.7917` | **`28.49`** (`12,565.0` QCA) | **`99.94%`** | **`227.52`** |

Across the coarse-to-fine `qca_first` sweep (`K in {4, 8, 16, 32, 64, 128}`), all six configurations hold exact `0.0000` repetition and `0.7917` unique token ratio while shrinking active tokens from `28.49` (`K=4`, `99.94%` pruned, `35.15 ms` PBI overhead) down to `10.19` (`K=128`, `99.98%` pruned, `39.95 ms` PBI overhead). On `Repetition_Trap_Loop`, `greedy`, `top_k`, and `top_p` all lock into verbatim looping (`0.7727` 3-gram repetition), while `rep_penalty` derails off-topic (`"the universe is a simulation..."`). `pbi` eliminates repetition (`0.0000`), prunes **`99.97%`** combined (`12,565.0` QCA $\to$ **`16.08`** FDSA active tokens), and continues coherently on thermodynamics.

### 4.2 Clustered LM-Head Bypass: `V=100,000, K=32` 4-Pillar Proof & Live `Qwen2.5-0.5B` (`V=151,936`)

![V=100,000 K=32 4-Pillar Proof Dashboard](figures/v100k_k32_proof_dashboard.png)

To eliminate dense $O(V d)$ unembedding overhead on large vocabularies, `ClusteredLMHeadQCA(K=32)` partitions `(V, d)` offline into a disjoint `L0` syntactic hub plus `K` spherical clusters (`center_embeddings=True` removes global cone anisotropy) paired with `Sparse FDSA` and scratch-buffer `Sparse Actualizer`:
- **`V=100,000, K=32, d=2,048` Strict 4-Pillar Gates (`benchmark_v100k_k32.py`):** Passes **10/10** gates (`100.00%` clean & boundary Top-1 oracle fidelity, `0.0000/0.0000` rep-trap, `92.0% vs 59.0%` safe recovery, `96.88%` LM-head pruning / `99.946%` combined pruning down to `53.9` active tokens, **`6.87x`** (`5.30 ms/tok`) minimum speedup vs dense baselines, **`37.80x`** vs dense actualizer, `0.00%` unsafe acceptance, `0/300` & `rej=True` on sub-`0.90` mirror traps).

![Live Clustered LM-Head Benchmark on gpt2 and Qwen2.5-0.5B](figures/live_llm_clustered_dashboard.png)

- **Live KV-Cached Open-Weight Validation (`benchmark_live_llm_clustered_lmhead.py`):** Ranking runner-ups by `c_scores` prevents diffuse outlier clusters in heteroscedastic real LLM embeddings from hijacking probes (`N=120` states):
  - **`gpt2` (`124M`, `V=50,257`, `Hub=1,024`, parity `9.155e-05`):** `89.2%` (`m=2`) / `95.8%` (`adaptive`) Top-1 and `100.0%` Top-5 live recall; `1.97x–3.04x` LM-head speedup; `52.71–53.90 ms` total KV step vs Greedy `65.28 ms`; `0.0000` repetition vs Greedy `0.2909`; `0.0%` unsafe acceptance (`65.0%` Top-1 / `92.5%` Top-5 safe recovery).
  - **`Qwen/Qwen2.5-0.5B` (`494M`, `V=151,936`, `Hub=2,048`, parity `1.335e-05`):** `89.2%` (`m=2`) / `90.8%` (`adaptive`) Top-1 and `100.0%` Top-5 live recall; `3.42x–6.69x` LM-head speedup (`5.58 ms` vs Dense `19.08 ms`); `99.97%` combined pruning (`42.8–43.6` active tok); `10.85–14.36 ms` post-backbone decode vs Greedy `19.58 ms` dense `lm_head`; `0.0000` repetition vs Greedy `0.2364`; `0.0%` unsafe acceptance (`37.5%` Top-1 / `70.0%` Top-5 safe recovery).

---

## 5. Multi-Tier Testing Architecture & Honest Limitations

All verification workflows are documented in `docs/TESTING_GUIDE.md` and `docs/USAGE_GUIDE.md`:
- `pytest tests -v`: **`27/27 PASSED`** across core algebra, pipeline modes, clustered LM-head sparse kernels + HF backbone parity, NumPy/JAX equivalence, branching, PGSA, Hard Sovereignty, `OO-LLM-NN`/`KAN`, and `AGIOS`.
- `python benchmarks/benchmark_v100k_k32.py` & `python benchmarks/benchmark_live_llm_clustered_lmhead.py`: Reproduces the `10/10` `V=100,000, K=32` gates and live `gpt2` / `Qwen2.5-0.5B` clustered LM-head benchmarks (`notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb` extends this to T4/L4/A100 GPUs).
- `python benchmarks/run_all_benchmarks.py`: Regenerates all 5 deterministic ablation suites in `benchmarks/results/pbi_benchmark_results.json`.
- `python ../07_Prime_Base_Intelligence/validate_pillar7_pbi.py`: Independent pure-NumPy verifier (`Tests 1–9 PASS`).

**Honest Scope & Limitations:**
1. **CPU Backbone Jitter & CUDA HBM Target:** Clustered `QCA+FDSA+Actualizer` decode runs in `10.85–14.36 ms/tok` on `Qwen2.5-0.5B` CPU (`1.36x–1.80x` faster post-backbone than Greedy's `19.58 ms` dense `lm_head`), while end-to-end CPU wall clock (`200–212 ms` vs `175 ms`) reflects transformer backbone variance; native CUDA benchmarking targets GPU HBM bandwidth via `notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb`.
2. **Real-LLM Adaptive Early Stopping & Safe Recovery (`37.5%` / `70.0%` on Qwen2.5):** Adaptive probing currently hits `mean_m = 3.00`, and while PGSA enforces `0.0%` unsafe tokens under `0.85 * ||h||` adversarial spikes, safety-weighted cluster reranking remains open to boost Qwen Top-1 safe-oracle recovery above `37.5%`.
3. **Base-Weight Prior Inheritance & Conditional `PGSA`:** Logit steering optimizes selection over base logits without altering pre-trained weights, so external `MCE` or API grounding (`OpenCI`) is needed for out-of-capacity facts. Safety dominance (`C_inf(U) > C_inf(S)`) remains conditional on reliable upstream Prime scores `P*`, and `InformationCurvatureLoss` carries explicit `[T5-HEURISTIC]` status.
