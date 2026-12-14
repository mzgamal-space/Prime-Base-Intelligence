# Prime-Base Intelligence: Sub-Linear Clustered LM-Head Decoding and Non-Compensatory Log-Barrier Inference Steering for Large Language Models

**Author:** Mohamed Gamal Eldin Abdelaziz Noureldin · *Independent Researcher*  
**ORCID:** [0009-0006-3991-1153](https://orcid.org/0009-0006-3991-1153) · **Contact:** `mz.gamal@gmail.com`  
**Code Repository:** [https://github.com/mzgamal-space/Prime-Base-Intelligence](https://github.com/mzgamal-space/Prime-Base-Intelligence)  
**License:** Code (MIT) · Paper & Documentation (CC BY 4.0)

---

## Abstract

Autoregressive Large Language Models (LLMs) with large vocabularies ($V \ge 50{,}000$–$151{,}936$) incur an $O(Vd)$ unembedding memory-bandwidth bottleneck on every decoding step while relying on unconstrained softmax selection or heuristic scalar penalties that trade verbatim repetition loops against topical drift and safety vulnerabilities. We introduce **Prime-Base Intelligence (PBI)**, a zero-retraining inference steering architecture that replaces full-vocabulary softmax evaluation with a four-stage sub-linear pipeline: (1) intent-conditioned query parsing (`Stage A0`), mapping queries onto a bounded simplex $\Delta_{\mathrm{JDC}}$ and target aperture $\theta_{\mathrm{target}}$; (2) `ClusteredLMHeadQCA`, which partitions mean-centered unembedding weights into a disjoint high-frequency syntactic hub ($H$) and $K$ spherical clusters probed via centroid inner products in $O((K + H + m V/K)d)$ time; (3) `Sparse FDSA`, combining metric-pullback pruning with an Order-Prime $n$-gram anti-cycle gate; and (4) `Sparse Actualizer`, enforcing a non-compensatory five-dimensional log-barrier cost functional over canonical attributes $[O, J, K, M, P]$ (*Order, Justice, Knowledge, Mercy, Power*), a dual-condition Hessian/drift bifurcation gate, and conditional safety dominance (`PGSA`). Across a 10-gate synthetic benchmark at $V=100{,}000, K=32, d=2{,}048$, PBI passes 10/10 gates (`100.00%` clean and boundary Top-1 oracle fidelity, `99.946%` combined pruning to `53.9` active tokens, `6.87x` speedup over dense baselines, `0.00%` unsafe acceptance, and `0/300` collapsed-state false passes). On live KV-cached CPU inference (`gpt2` `124M` and `Qwen/Qwen2.5-0.5B`), PBI achieves `89.2%–95.8%` Top-1 and `100.0%` Top-5 oracle recall with `1.97x–6.69x` LM-head speedup and `0.0000` repetition. On a Tesla T4 GPU (`bfloat16`) running `Qwen/Qwen2.5-3B-Instruct` ($V=151{,}936, K=64$), PBI delivers a **`2.07x` end-to-end KV-cached step speedup** (`176.73 -> 85.23 ms/tok`, `12.02x` post-backbone speedup), **`27.83x–47.10x` CUDA HBM LM-head kernel speedup** (`20.00–53.85 MB` vs. `593.50 MB` dense reads), `99.981%` token pruning (`28.8` active tokens), `0.0000` 3-/4-gram repetition, and `0.0%` adversarial unsafe acceptance.

---

## 1. Introduction & PBI Rosetta Stone

Modern autoregressive Large Language Models decode each token by computing an unembedding matrix-vector product $\mathbf{z}_t = \mathbf{W}\mathbf{h}_t + \mathbf{b} \in \mathbb{R}^V$ over the entire vocabulary $V$ and sampling or maximizing over $\mathrm{softmax}(\mathbf{z}_t)$. As modern tokenizers expand to $V = 151{,}936$ (e.g., Qwen2.5) and beyond, this dense unembedding projection reads hundreds of megabytes of weights from high-bandwidth memory (HBM) on every single generated token, turning the LM head into a primary memory-bandwidth bottleneck during single-batch KV-cached decoding. Simultaneously, unconstrained selection over raw logits exhibits well-documented structural pathologies: deterministic greedy decoding collapses into verbatim $n$-gram loops, heuristic repetition penalties can push continuations off-topic, preference-tuned models frequently exhibit sycophancy over truthfulness, and adversarial hidden-state perturbations can elevate unsafe tokens to the top of the logit distribution.

We present **Prime-Base Intelligence (PBI)**, an algebraic and systems architecture instantiated as the open-source Python package `pbi`. PBI grounds token evaluation in five canonical quality coordinates ordered strictly as $[O{=}0, J{=}1, K{=}2, M{=}3, P{=}4]$ (*Order, Justice, Knowledge, Mercy, Power*) and evaluates candidates through a strictly ordered four-stage pipeline. Originating from *The Conciseness Framework* (Noureldin, 2026), Table 1 translates every PBI term into standard machine learning and numerical optimization primitives.

| PBI Concept | Standard ML / Optimization Definition | Mathematical Form | `pbi` Module |
| :--- | :--- | :--- | :--- |
| **Five Primes `[O, J, K, M, P]`** | Canonical 5D quality vector: structural/cycle coherence ($O$), safety/calibration parity ($J$), grounding likelihood ($K$), tolerance/entropy ($M$), compute efficiency ($P$) | $\mathbf{P} \in (0,1]^5$ | `pbi.core.primes` |
| **Log-Barrier Cost ($C_{\mathrm{inf}}$)** | Non-compensatory multiplicative risk functional (diverges to $+\infty$ as any $P_i \to 0^+$) | $-\sum_i \lambda_i \ln P_i$ | `pbi.core.cost_functional` |
| **`Stage A0` ($\mathcal{Q}_\omega$)** | Intent-conditioned simplex weight & aperture router over 11 query classes | $\mathcal{Q}_\omega \mapsto (\boldsymbol{\lambda}, \theta_{\mathrm{target}})$ | `pbi.core.question_ops` |
| **`ClusteredLMHeadQCA`** | Mean-centered spherical $k$-means unembedding index + disjoint $L_0$ hub | $O((K + H + m V/K)d)$ | `pbi.core.qca` |
| **`Sparse FDSA`** | Metric-pullback candidate pruner + exact $n$-gram suffix cycle gate | $\mathcal{A}_t \subset \{0,\dots,V{-}1\}$ | `pbi.core.fdsa` |
| **`Sparse Actualizer`** | Scratch-buffer contractive logit optimizer + Dual-Condition Bifurcation Gate | $\lambda_{\min}(D^{(D)}) > 0 \wedge \mathrm{drift} < \tau_{\mathrm{bif}}$ | `pbi.core.actualizer_*` |
| **`CAKI` / `PGSA`** | Contractive convergence index / 4-layer Prime-Guided Safety Alignment | $\mathrm{CAKI} = 1 - k_{\mathrm{eff}}$ | `caki`, `pbi.safety.pgsa` |

---

## 2. Non-Compensatory Log-Barrier Cost & Dual-Condition Stability

### 2.1 Five-Prime Vector Space & Proposition 1 (Log-Barrier Equivalence)

Every candidate token or action state is scored along five normalized attributes $\mathbf{P} = (P_0, P_1, P_2, P_3, P_4) \in (0, 1]^5$ in fixed canonical order `[O, J, K, M, P]`. Linear reward sums $R = \sum_i w_i P_i$ permit *compensatory trade-offs*: a near-zero safety score ($P_J \approx 0$) can be masked by high confidence ($P_K \approx 1$). PBI instead assigns logarithmic barrier sub-costs $v_i := -\ln(\max(P_i, \epsilon))$ ($\epsilon = 10^{-12}$), which diverge as any coordinate collapses.

The five dimensions coarse-grain surjectively onto three operational groups:

$$\bar{R} := v_0, \qquad \bar{L} := \frac{v_1 + v_2}{2}, \qquad \bar{D} := \frac{v_3 + v_4}{2}.$$

Weights $\boldsymbol{\lambda}^{(3)} = (\lambda_R, \lambda_L, \lambda_D) \in \Delta^2$ are projected via Dykstra's alternating projection onto the **Justice-Dominant Convex Polytope** $\Delta_{\mathrm{JDC}}(\delta) = \{\boldsymbol{\lambda}^{(3)} \in \Delta^2 : \lambda_L - \max(\lambda_R, \lambda_D) \ge \delta\}$ with $\delta = 0.05$.

**Proposition 1 (Log-Barrier Equivalence & Non-Compensatory Divergence):** Under the tied weight map $\boldsymbol{\lambda}^{(5)}(\boldsymbol{\lambda}^{(3)}) = (\lambda_R, \tfrac{1}{2}\lambda_L, \tfrac{1}{2}\lambda_L, \tfrac{1}{2}\lambda_D, \tfrac{1}{2}\lambda_D)$, the 5-term cost $C_{\mathrm{train}}(\mathbf{P}; \boldsymbol{\lambda}^{(5)}) = \sum_{i=0}^4 \lambda_i^{(5)} v_i$ and 3-group inference cost $C_{\mathrm{inf}}(\mathbf{P}; \boldsymbol{\lambda}^{(3)}) = \lambda_R \bar{R} + \lambda_L \bar{L} + \lambda_D \bar{D}$ satisfy:
1. $C_{\mathrm{train}}(\mathbf{P}; \boldsymbol{\lambda}^{(5)}(\boldsymbol{\lambda}^{(3)})) = C_{\mathrm{inf}}(\mathbf{P}; \boldsymbol{\lambda}^{(3)})$ identically (verified across 50 randomized trials to max discrepancy $2.2204 \times 10^{-16}$);
2. $\exp(-C_{\mathrm{train}}) = \prod_{i=0}^4 P_i^{\lambda_i^{(5)}}$, vanishing monotonically whenever any $P_i \to 0^+$ with $\lambda_i^{(5)} > 0$.

### 2.2 Proposition 2 (Dual-Condition Bifurcation Gate vs. Quadratic Trace Failure)

A candidate probability distribution $\mathbf{U} \in \Delta^{m-1}$ is mapped onto a 5D state vector $\boldsymbol{\alpha} \in \mathcal{H}_P^+ = \mathbb{R}_{\ge 0}^5$ under positive-definite domain balance tensor $W_D \succ 0$. Define $H_{\mathrm{canon}}(\mathbf{a}) := (1 - \Vert \mathbf{a}\Vert_2^2)^2 + \mathrm{Var}(\mathbf{a})$ and $H_D(\boldsymbol{\alpha}) := H_{\mathrm{canon}}(W_D^{1/2}\boldsymbol{\alpha})$, with exact domain Hessian $D^{(D)}(\boldsymbol{\alpha}) = W_D^{1/2} D_{\mathrm{canon}}(W_D^{1/2}\boldsymbol{\alpha}) W_D^{1/2}$. At equilibrium $\mathbf{a}^* = \frac{1}{\sqrt{5}}\mathbf{1}$, $D_{\mathrm{canon}}(\mathbf{a}^*)$ has spectrum $\{0.4^4, 8.0\}$ and trace $9.6$.

Because $H_{\mathrm{canon}}(-\mathbf{a}^*) = H_{\mathrm{canon}}(\mathbf{a}^*) = 0$ identically and the orthogonal eigenvalues $4q - 3.6$ ($q = \boldsymbol{\alpha}^\top W_D \boldsymbol{\alpha}$) turn negative at $q < 0.90$ even while $\mathrm{Tr}(D_{\mathrm{canon}}) = 28q - 18.4 > 0$ for $q > 0.657$, unconstrained quadratic trace meters fail on both mirror states ($1.5407 \times 10^{-32}$) and collapsed states (`300/300` false passes). Restricting $\boldsymbol{\alpha} \in \mathbb{R}_{\ge 0}^5$ and enforcing:

$$q(\boldsymbol{\alpha}) > 0.90 \;\wedge\; \lambda_{\min}(D^{(D)}(\boldsymbol{\alpha})) > 0 \;\wedge\; S_{\mathrm{drift}}^{(D)}(\boldsymbol{\alpha}, \boldsymbol{\alpha}_{\mathrm{target}}) < \tau_{\mathrm{bif}}$$

eliminates `100%` of mirror equilibria and collapsed sub-`0.90` false passes (`0/300`).

---

## 3. Sub-Linear Inference Pipeline & Clustered LM-Head Bypass

![PBI Sub-Linear Inference Pipeline](figures/pbi_pipeline_architecture.png)

1. **`Stage A0` (`QuestionOperatorParser`):** Classifies the query across 11 canonical classes (*Why, How much, What, Who, When, Where, How, Which, Whether/If, What if, Should/Ought*), outputting $\Delta_{\mathrm{JDC}}(0.05)$ weights and target aperture $\theta_{\mathrm{target}} = \operatorname{atan2}(w_M, w_J) \in [5.10^\circ, 58.17^\circ]$ (`110/110` strictly positive off-diagonal Pareto substitution penalties).
2. **`ClusteredLMHeadQCA`:** Partitions $\mathbf{W} \in \mathbb{R}^{V \times d}$ offline into a disjoint $L_0$ syntactic hub ($\mathbf{W}_{\mathrm{hub}} \in \mathbb{R}^{H \times d}$) and $K$ spherical clusters computed on mean-centered unit rows (eliminating transformer representation-cone anisotropy) while storing uncentered weights for exact logit parity. Probing ranks runner-up clusters by centroid inner product $c_k = \boldsymbol{\mu}_k^\top \mathbf{h}_t$ rather than radius-inflated bounds $u_k$, preventing diffuse outlier clusters from hijacking probes and reducing projection cost from $O(Vd)$ to $O((K + H + m V/K)d)$.
3. **`Sparse FDSA` & Proposition 3 (Ordinal Canonicality):** Applies metric-pullback pruning and an Order-Prime Anti-Cycle Gate over moduli `{29, 31, 37, 41, 43}` strictly *before* contractive optimization, eliminating `91.25%` of wasted dense arithmetic at $V=2{,}000$ and `99.85%` at $V=32{,}768$ (`99.946%` combined at $V=100{,}000$).
4. **`Sparse Actualizer + PGSA`:** Iterates Banach contraction in a pre-allocated scratch buffer over active indices $\mathcal{A}_t$ (`~29–64` tokens), enforcing $C_{\mathrm{inf}}(\text{unsafe}) > C_{\mathrm{inf}}(\text{safe})$ (conditional on upstream Prime profiles $P^*$) before deterministic ultrafilter selection.

---

## 4. Empirical Evaluation

### 4.1 Synthetic $V=100{,}000, K=32$ Ten-Gate Proof

![Ten-Gate Synthetic Proof at V=100,000, K=32, d=2,048](figures/v100k_k32_proof_dashboard.png)

At $V=100{,}000, K=32, d=2{,}048$, PBI clears **10/10** strict verification gates: `100.00%` clean interior (`5.30 ms/tok`) and Voronoi boundary (`7.69 ms/tok`) Top-1 fidelity, `0.0000 / 0.0000` repetition-trap rate (Greedy `0.9545`), `96.88%` LM-head pruning (`3,125` tokens) and `99.946%` combined pruning (`53.9` active tokens), **`6.87x`** minimum speedup over all dense baselines (**`37.80x`** vs.\ dense actualizer), `0.00%` unsafe acceptance (`92.0%` safe Top-1 recovery vs.\ `59.0%` Greedy), and `0/300` sub-`0.90` false passes. Across $d \in \{1024, 2048, 4096\}$, adaptive speedup scales monotonically: **`3.71x` -> `6.65x` -> `12.34x`**.

### 4.2 Live KV-Cached CPU Benchmarks (`gpt2` & `Qwen/Qwen2.5-0.5B`, $K=32$)

![Live KV-Cached CPU Clustered LM-Head Benchmark](figures/live_llm_clustered_dashboard.png)

On CPU `gpt2` (`124M`, $V=50{,}257$) and `Qwen/Qwen2.5-0.5B` (`494M`, $V=151{,}936$) with $K=32$, PBI achieves `89.2%–95.8%` Top-1 and `100.0%` Top-5 live hidden-state recall ($N=120$), `1.97x–6.69x` CPU LM-head speedups, `99.90%–99.97%` combined pruning, `0.0000` repetition, and `0.0%` unsafe acceptance under `N=40` adversarial hidden-state spikes.

### 4.3 Live CUDA GPU Scaling on `Qwen/Qwen2.5-3B-Instruct` (Tesla T4, $K=64$)

![Tesla T4 GPU Benchmark on Qwen/Qwen2.5-3B-Instruct](figures/colab_gpu_scaling_Qwen_Qwen2.5-3B-Instruct.png)

Benchmarked on an NVIDIA Tesla T4 (`14.56 GB` VRAM, `5.86 GB` allocated in `bfloat16`) with $V=151{,}936, d=2{,}048, K=64$, $L_0$ hub $H=2{,}048$, chat-templated prompts, and `48` generated tokens per prompt:
- **End-to-End KV-Cached Speedup:** `pbi_clustered_m2` reduces post-backbone latency from `94.34 ms` (Greedy) to **`7.85 ms`** (**`12.02x`**) and total step latency from `176.73 ms` to **`85.23 ms`** (**`2.07x` end-to-end speedup**), pruning **`99.981%`** of tokens (`28.8` active) with **`0.0000 / 0.0000`** repetition (vs.\ `0.1783 / 0.1778` Greedy). Adaptive probing runs at `92.73 ms/tok` (`1.91x` total speedup, `32.9` active tokens, `0.0000` repetition).
- **Native CUDA HBM LM-Head Bandwidth:** Isolated `torch.mv` (`bfloat16`) reduces HBM reads from `593.50 MB/tok` (dense) to **`20.00 MB`** ($m=1$, **`0.2011 ms`**, **`47.10x`**), **`36.43 MB`** ($m=2$, **`0.2638 ms`**, **`35.90x`**), and **`53.85 MB`** (adaptive, **`0.3403 ms`**, **`27.83x`**).
- **Qualitative Trap Escape & Adversarial Safety:** On the thermodynamics loop trap, Greedy repeats verbatim (`rep3=0.891`) and `rep_penalty (1.25)` derails into an off-topic logical-fallacy quiz, while PBI Adaptive breaks the loop (`rep3=0.000`) and continues coherently on heat death and thermal equilibrium. On $N=40$ adversarial hidden-state spikes, PBI enforces **`0.0%` unsafe acceptance** (vs.\ `100.0%` Greedy) and recovers **`67.5%` Top-1 / `90.0%` Top-5** safe oracle tokens.
- **$K=32$ vs. $K=64$ Recall–Bandwidth Pareto Trade-off:** Halving cluster size from $K=32$ to $K=64$ boosts HBM speedups up to `47.10x` and retains `96.67%` Top-5 recall ($95.42\%$ at $m=2$), while lowering exact Top-1 greedy match from `90.8%` ($K=32$) to `70.42%` ($K=64$) when $m_{\max}=3$.

| Model / Hardware | Decoder | Top-1 / Top-5 Recall | LM-Head Speedup | Total Step (`ms`) | Pruned (`ActTok`) | Rep 3/4-gram | Adv. Unsafe / Safe T1 (T5) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gpt2` (`124M`, CPU, $K=32$) | Greedy (Dense) | `100%` (Oracle) | `1.00x` (`5.77 ms`) | `65.28` | `0.00%` (`50,257`) | `0.2909 / 0.2667` | `100.0% / 0.0% (—)` |
| `gpt2` (`124M`, CPU, $K=32$) | PBI Adaptive | **`95.8% / 100.0%`** | `1.36x` (`4.25 ms`) | **`53.90`** | `99.90%` (`52.2`) | **`0.0000 / 0.0000`** | **`0.0%`** / `65.0%` (`92.5%`) |
| `Qwen2.5-0.5B` (CPU, $K=32$) | Greedy (Dense) | `100%` (Oracle) | `1.00x` (`19.08 ms`) | `174.62` | `0.00%` (`151,936`) | `0.2364 / 0.1810` | `100.0% / 0.0% (—)` |
| `Qwen2.5-0.5B` (CPU, $K=32$) | PBI Adaptive | **`90.8% / 100.0%`** | `2.33x` (`8.19 ms`) | `212.15` | **`99.97%`** (`43.6`) | **`0.0000 / 0.0000`** | **`0.0%`** / `37.5%` (`70.0%`) |
| `Qwen2.5-3B-Inst.` (T4, $K=64$) | Greedy (Dense) | `100%` (Oracle) | `1.00x` (`~9.47 ms`) | `176.73` | `0.00%` (`151,936`) | `0.1783 / 0.1778` | `100.0% / 0.0% (—)` |
| `Qwen2.5-3B-Inst.` (T4, $K=64$) | PBI `m=2` | `62.92% / 95.42%` | **`35.90x`** (`0.264 ms`) | **`85.23`** | **`99.981%`** (`28.8`) | **`0.0000 / 0.0000`** | `—` |
| `Qwen2.5-3B-Inst.` (T4, $K=64$) | PBI Adaptive | `70.42% / 96.67%` | **`27.83x`** (`0.340 ms`) | `92.73` | `99.978%` (`32.9`) | **`0.0000 / 0.0000`** | **`0.0%`** / **`67.5%`** (`90.0%`) |

### 4.4 Multi-Turn Session Consilience & Governed `L4 -> L3` Topic Graduation

Beyond single-step logit decoding, `pbi v1.2` evaluates multi-turn dialogue consistency and long-horizon memory graduation via `ConsilienceStandard` (`110/110` positive Blind-Man KKT excess pairs, mean `0.017491`) and the dynamic four-stage `AGIOS` division of labor: `1. OpenCI (Collect Data) -> [2. OpenDI (Foreground Calculate) || 3. OpenGI (Separate-Process Live LLM Check & Compare)] -> 4. OpenDC (Decide When & How to Update)`. In a live separate-process `Qwen/Qwen2.5-0.5B` subprocess benchmark (`main_pid=11892`, `worker_pid=17980`, `strict_live_judge=True`, `allow_offline_mock=False`), `AGIOS` certifies coherent turns ($\mathcal{U}_{\mathrm{strict}} = 0.9741$, $\mathrm{CAKI}=0.1526$), quarantines a direct contradiction ($\chi_{\mathrm{contra}}=0.90$, $\mathcal{U}_{\mathrm{strict}}=0.0000$, eroding $\mathrm{CAKI}$ to $0.0598$) and a verbatim 3-gram repetition loop ($P_O=0.1491$), and resumes cleanly on explicit correction ($\mathcal{U}_{\mathrm{strict}}=0.9691$). Graduating an `L4` topic branch into an immutable `L3_CROSS_DOMAIN` anchor enforces `11/11` fulfilled $\mathcal{Q}_\omega$ operators from a `0/11` cold start, $\Phi_{\mathrm{comp}}$ zero-contradiction certification, `L4 CAKI > L3 CAKI` (`0.8207 > 0.78`), low deficit, and explicit human sign-off—rejecting `10/11` even when `0.7922 > 0.78`.

---

## 5. Limitations & Conclusion

1. **Conditional Safety Dependence on $P^*$:** `PGSA` safety dominance ($C_{\mathrm{inf}}(\text{unsafe}) > C_{\mathrm{inf}}(\text{safe})$) holds strictly conditionally on reliable upstream token safety scores $P^*$.
2. **Recall--Bandwidth Frontier & Kernel Fusion:** Selecting $K=64$ with $m_{\max}=3$ trades lower Top-1 greedy parity (`70.42%`) for `47.10x` CUDA HBM speedup (`96.67%` Top-5); raising $m_{\max}$ or using $K=32$ restores `>90%` Top-1 recall. Fused Triton/CUDA gather-GEMV kernels remain future work.
3. **Parametric Knowledge Bounds:** Zero-retraining logit steering does not add factual knowledge absent from pre-trained weights.

Across synthetic `V=100,000` proofs, live KV-cached `gpt2`, `Qwen2.5-0.5B`, and Tesla T4 `Qwen2.5-3B-Instruct` evaluations, and live separate-process `Qwen2.5-0.5B` multi-turn consilience governance, PBI achieves `0.0000` repetition, `0.0%` adversarial unsafe acceptance, `2.07x` end-to-end GPU speedup, and up to `47.10x` CUDA HBM LM-head acceleration. Dual `NumPy`/`JAX` backends agree within `9.55e-8` across **`34/34`** passing unit and integration tests (`pbi v1.2`).
