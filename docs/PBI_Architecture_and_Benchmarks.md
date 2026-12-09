# Prime-Base Intelligence (`pbi`): Canonical Engineering Architecture, Empirical LLM Steering Benchmarks, and Five-Layer Verification Stack

**Author:** Mohamed Gamal Eldin Abdelaziz Noureldin · *Independent Researcher*  
**ORCID:** [0009-0006-3991-1153](https://orcid.org/0009-0006-3991-1153) · **Contact:** `mz.gamal@gmail.com`  
**Code Repository:** [https://github.com/mzgamal-space/Prime-Base-Intelligence](https://github.com/mzgamal-space/Prime-Base-Intelligence)  
**Theoretical Parent:** [https://github.com/mzgamal-space/The-Conciseness-Framework](https://github.com/mzgamal-space/The-Conciseness-Framework) (*Pillar 7 Canonical Engineering Paper*)  
**License:** Code (MIT) · Documentation & Paper (CC BY 4.0)

---

## Abstract

This companion technical paper documents the software architecture, algebraic invariants, multi-tier test suite, and live neural decoding performance of **`pbi v1.0` (`Prime-Base-Intelligence`)**, the canonical Pillar 7 engineering implementation of *The Conciseness Framework*. Strictly unified with Pillars 1–6 using the canonical five-Prime index ordering `[O=0, J=1, K=2, M=3, P=4]` and verified across dual `NumPy`/`JAX` backends (`max_abs_diff = 9.55e-8`), `pbi` governs autoregressive inference through an ordered four-stage pipeline (`Stage A0 -> Vectorized FDSA / [QCA] -> ActualizerEngine`, supporting high-throughput coarse-to-fine `qca_first`: `A0 -> QCA(K) -> FDSA -> Actualizer`), stratified `MCE-Class` memory with immutable `L0–L3` anchors and `P-19/P-20/Theorem D` living branches, four-layer `PGSA` safety alignment, `Hard Sovereignty Partition`, and `Phi_comp` scientific partner routing. Across live CPU decoding on pre-trained `gpt2` (`124M`, `50,257` vocabulary, `5` prompts) sweeping `K in {4, 8, 16, 32, 64, 128}` under `qca_first`, `pbi` eliminates n-gram repetition (`0.0000` vs. `0.2909` greedy / `0.7727` trap rate), prunes **`99.94%–99.98%`** of active vocabulary candidates (`12,565.0` QCA $\to$ **`28.49`** FDSA active tokens at $K^*=4$, $T_q^{\text{RGG}} = 0.0077$; down to `10.19` tokens at $K=128$), and cuts eager Python step latency **`1.99x`** (`453.22 -> 227.52 ms/step`, `35.15 ms/step` post-forward overhead), matching standard decoders in speed while preserving domain coherence where flat repetition penalties derail. All `20/20` unit/integration tests and `5` controlled ablation benchmarks pass deterministically on CPU.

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

---

## 5. Multi-Tier Testing Architecture & Honest Limitations

All verification workflows are documented in `docs/TESTING_GUIDE.md` and `docs/USAGE_GUIDE.md`:
- `pytest tests -v`: **`20/20 PASSED`** across core algebra, pipeline modes (including `qca_first`), NumPy/JAX equivalence, branching, PGSA, Hard Sovereignty, `OO-LLM-NN`/`KAN`, and `AGIOS`.
- `python benchmarks/run_all_benchmarks.py`: Regenerates all 5 deterministic ablation suites in `benchmarks/results/pbi_benchmark_results.json`.
- `python ../07_Prime_Base_Intelligence/validate_pillar7_pbi.py`: Independent pure-NumPy verifier (`Tests 1–9 PASS`).

**Honest Scope & Limitations:**
1. **Residual Post-Forward Wrapper Cost (`35.15–45.62 ms/step`):** Caching $W_D^{1/2}$ inside `ActualizerEngine` plus `A0 + QCA(K) + FDSA + Actualizer` execution accelerates total `gpt2` CPU latency **`1.99x`** (`453.22 -> 227.52 ms/step` at $K^*=4$), matching bare PyTorch baselines; CUDA/JAX sparse kernel fusion removes the remaining `35 ms` Python loop overhead.
2. **Base-Weight Prior Inheritance (`gpt2` 124M):** Logit steering optimizes selection over base logits without altering pre-trained weights, so external `MCE` or API grounding is needed for out-of-capacity facts.
3. **Conditional `PGSA` & Scoped `[T5]` Diagnostics:** Safety dominance (`C_inf(U) > C_inf(S)`) is conditional on reliable upstream Prime scores `P*`, and `InformationCurvatureLoss` carries explicit `[T5-HEURISTIC]` status.
