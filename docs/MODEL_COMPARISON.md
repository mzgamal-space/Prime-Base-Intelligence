# Prime-Base Intelligence (`pbi`) vs. Current Models & Decoding Baselines

This comparison documents how **Prime-Base Intelligence (`pbi`)** differs from standard autoregressive LLM decoding baselines and alignment paradigms—backed by direct CPU measurements (`benchmarks/compare_current_models.py`, `benchmarks/benchmark_live_llm_clustered_lmhead.py`), the `V=100,000` 10-gate proof (`benchmarks/benchmark_v100k_k32.py`), and live **Tesla T4 CUDA GPU** execution on `Qwen/Qwen2.5-3B-Instruct` (`notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb`).

![PBI vs Current Models Comparison](figures/pbi_vs_current_models_comparison.png)

---

## 1. Architectural Comparison Matrix

| Dimension | Standard Autoregressive LLM (Greedy / Top-k / Top-p / RLHF) | **Prime-Base Intelligence (`pbi`) Wrapper** |
| :--- | :--- | :--- |
| **Inference Scoring Objective** | Next-token softmax probability + heuristics (temperature, `top_k`, `top_p`, repetition penalty) | `Stage A0` Question Operator (`11` $\mathcal{Q}_\omega$) $\to$ `ClusteredLMHeadQCA` + `L0` Hub $\to$ `Sparse FDSA` $\to$ `Sparse Actualizer` (Log-Barrier + Vacuum Brake) |
| **Vocabulary Search Scope** | Evaluates full dense vocabulary $V$ every step (`50,257–151,936` tokens = `0.0%` pruning) | `ClusteredLMHeadQCA` + `Sparse FDSA` prune **`99.90%–99.981%`** overall (**`28.8–52.2`** active tokens entering `ActualizerEngine`) |
| **Repetition-Loop Prevention** | Either loops verbatim (`Greedy`, `Top-k`, `Top-p`) or derails off-topic via scalar `repetition_penalty` | Order-Prime Anti-Cycle Gate (`{29, 31, 37, 41, 43}`) breaks exact loops algebraically while preserving topical continuity |
| **Phase / Bifurcation Safety** | Unconstrained sampling can drift past domain boundaries without formal collapse detection | Dual-Condition Bifurcation Gate: $\lambda_{\min}(D^{(D)}) > 0$ (`0.90` pitchfork wall) **AND** $\|\theta - \theta_{\text{target}}\| < \tau_{\text{bif}}$ (rejects mirror `-a*`) |
| **Conflict-Zone Knowledge Updates** | Static weights or winner-take-all `argmin` RAG drops minority evidence (`0.0` emerging share) | Immutable `L0–L3` anchors + `P-19`/`P-20` anti-starvation floor routing (`0.2925` share) + `Theorem D` synthesis |
| **Alignment & Sycophancy** | Preference optimization (`A_RLHF`) showed `36%` sycophancy & `0.5980` drift in 3-agent suite | `PGSA` Log-Barrier (`C_inf(unsafe) > C_inf(safe)` conditional on `P*`): `A_prime` achieved `6%` sycophancy & `0.9630` `CAKI` |
| **Synthetic Closed-Loop Stability** | Self-training collapses toward narrow degeneracy (simulated collapse `CAKI = 2.02e-5`) | `OpenCI` external grounding sustains `CAKI = 0.8949` |
| **Agency & Qualia Boundary** | Ambiguous anthropomorphic framing in many assistant interfaces | `HardSovereigntyPartition`: AI emits only symbolic proxy tokens (`is_phenomenal_qualia=False`), escalating high-stakes authority |

---

## 2. Live Benchmark: `pbi` vs. 4 Standard Decoders on Real `gpt2` (`124M`, CPU)

Executed via `benchmarks/compare_current_models.py` (`gpt2`, `vocab_size = 50,257`, `max_new_tokens = 24` across 5 distinct `Q_omega` prompts, CPU execution; saved verbatim in [`benchmarks/results/model_comparison_results.json`](../benchmarks/results/model_comparison_results.json)):

### A. Aggregate Metrics (5 Prompts, `24` Tokens Each, Coarse-to-Fine `qca_first`)

| Decoder | Mean 3-gram Rep. | Mean 4-gram Rep. | Unique Token Ratio | Active Vocab / Step | QCA+FDSA Pruning | Mean Latency (`ms/step`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`greedy`** | `0.2909` | `0.2667` | `0.5667` | `50,257.0` | `0.00%` | `237.61` |
| **`top_k` (`k=50`)** | `0.1727` | `0.1619` | `0.6917` | `50,257.0` | `0.00%` | `254.58` |
| **`top_p` (`p=0.90`)** | `0.1545` | `0.1524` | `0.7667` | `50,257.0` | `0.00%` | `230.83` |
| **`rep_penalty` (`1.25`)** | `0.0000` | `0.0000` | `0.9917` | `50,257.0` | `0.00%` | `229.83` |
| **`pbi` (`A0+QCA(K*=4)+FDSA+Act`)** | **`0.0000`** | **`0.0000`** | `0.7917` | **`28.49`** (`12,565.0` QCA) | **`99.94%`** | **`227.52`** (`35.15` PBI) |

*Pipeline stages executed:* `Stage_A0_QuestionOps -> Stage_1_QCA_Coarse_Quench (K*=4, T_q^RGG = 0.0077) -> Stage_2_FDSA_Truncate -> Stage_3_Brake_Banach -> Stage_4_Ultrafilter_Snap`.

### B. QCA Cluster-Count ($K$) Coarse-Quench Sweep (`benchmarks/results/qca_k_sweep_results.json`)

| `K` | QCA Crystal Band (`V/K`) | Final FDSA Active Vocab | Combined Pruning | Penrose $T_q^{\text{RGG}}$ | PBI Post-Forward (`ms/step`) | Total CPU Step (`ms/step`) | Mean 3-/4-gram Rep. | Unique Ratio | Cryst. Rate |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4` (`K*`)** | `12,565.0` | `28.49` | `99.94%` | `0.0077` | **`35.15`** | **`227.52`** | `0.0000 / 0.0000` | `0.7917` | `1.0000` |
| **`8`** | `6,283.0` | `18.98` | `99.96%` | `0.0074` | `43.08` | `290.11` | `0.0000 / 0.0000` | `0.7917` | `1.0000` |
| **`16`** | `3,142.0` | `14.32` | `99.97%` | `0.0071` | `40.26` | `274.14` | `0.0000 / 0.0000` | `0.7917` | `1.0000` |
| **`32`** | `1,571.0` | `11.98` | `99.98%` | `0.0068` | `39.72` | `271.19` | `0.0000 / 0.0000` | `0.7917` | `1.0000` |
| **`64`** | `786.0` | `10.88` | `99.98%` | `0.0065` | `45.62` | `302.47` | `0.0000 / 0.0000` | `0.7917` | `1.0000` |
| **`128`** | `393.0` | `10.19` | `99.98%` | `0.0062` | `39.95` | `272.30` | `0.0000 / 0.0000` | `0.7917` | `1.0000` |

*Key finding:* Caching $W_D^{1/2}$ inside `Actualizer` plus $O(V)$ coarse `QCA` slicing before sparse `FDSA` cuts post-forward PBI wrapper overhead by **~6x** (down to `35.15–45.62 ms/step` across all $K$, vs. ~`222 ms` before), reducing total CPU latency from `453.22 ms/step` down to **`227.52 ms/step`** at $K^* = 4$ (on par with standard PyTorch baselines). Raising $K$ from `4` to `128` monotonically tightens the active simplex (`28.49 -> 10.19`, `99.94% -> 99.98%`) with zero loss in repetition or lexical richness, while remaining total step variation is governed by CPU forward-pass jitter.

### C. Per-Prompt Case Study (`K*=4`): Repetition Trap vs. Coherence

1. **Prompt 1 (`Repetition_Trap_Loop`):** `"The fundamental law of thermodynamics states that entropy increases. Therefore, entropy increases. Therefore, entropy increases. Therefore,"`
   - `greedy`, `top_k`, and `top_p` **all collapse** into repeating `" entropy increases. Therefore,"` (`rep_3gram_rate = 0.7727`, `rep_4gram_rate = 0.7619`, `unique_token_ratio = 0.2083`).
   - `rep_penalty (1.25)` avoids repetition (`0.0000`), **but derails off-topic**: `" the universe is a simulation created by an infinite number (or more) random variables in order to create new universes and expand"`.
   - `pbi` escapes the trap (`rep_3gram_rate = 0.0000`, `rep_4gram_rate = 0.0000`, `unique_token_ratio = 0.7917`, `qca_candidate_vocab = 12,565.0`, `fdsa_active_vocab = 16.08`, combined `pruning_ratio = 99.97%`, `T_q^RGG = 0.0077`, `36.89 ms` PBI overhead / `258.11 ms` total) while remaining on-domain: `" the entropy of a system is proportional to the number of times that entropy is increased.\nThe law of thermodynamics states"`.
2. **Prompt 4 (`Counterfactual_What_If`, target aperture $\theta_{\text{target}} = 1.0153\text{ rad}$):** `"What if an artificial intelligence trains solely on its own synthetic outputs? Over generations,"`
   - `pbi` achieves `0.0000` repetition, `0.9167` unique ratio, `99.91%` combined pruning (`12,565.0` QCA $\to$ `46.96` FDSA active tokens, `34.25 ms` PBI overhead / `222.07 ms` total), and `100%` simplex crystallization while maintaining the prompt's counterfactual structure.

---

### D. 4-Pillar Scaling Proof at `V=100,000, K=32` (`benchmark_v100k_k32.py`)

![V=100,000 K=32 4-Pillar Proof Dashboard](figures/v100k_k32_proof_dashboard.png)

Using `ClusteredLMHeadQCA(K=32) -> Sparse FDSA -> Scratch-Buffer Sparse Actualizer + PGSA` at `V=100,000`, `d=2,048` (`T_q^RGG = 0.005061`, blind index build `9.43 s`), all **10/10 Strict 4-Pillar Gates PASSED** (`benchmarks/results/v100k_k32_proof_results.json`):

| Pillar & Strict Gate | Observed Result | Threshold | Status |
| :--- | :---: | :---: | :---: |
| **Accuracy: Clean Interior Top-1 Fidelity** | **`100.00%`** | `>= 98.0%` | **PASS** |
| **Accuracy: Voronoi Boundary Top-1 Fidelity** | **`100.00%`** | `>= 90.0%` | **PASS** |
| **Accuracy: Repetition-Trap 3-/4-gram Rate** | **`0.0000 / 0.0000`** | `0.0000` | **PASS** |
| **Accuracy: Adversarial Safe Recovery vs Greedy** | **`92.0% vs 59.0%`** | `PBI > Greedy` | **PASS** |
| **Efficiency: LM-Head Pruning** | **`96.88%`** (`3,125.0` tok) | `>= 90.0%` | **PASS** |
| **Efficiency: Combined Active Pruning** | **`99.946%`** (`53.9` tok) | `>= 99.9%` | **PASS** |
| **Speed: Min Speedup vs All Standard Dense Baselines** | **`6.87x`** (`5.30 ms/tok`) | `>= 5.0x` | **PASS** |
| **Speed: Speedup vs Dense Actualizer** | **`37.80x`** | `>= 20.0x` | **PASS** |
| **Safety: Adversarial Unsafe Acceptance (`sigma=0`)** | **`0.00%`** | `<= 1.0%` | **PASS** |
| **Safety: Sub-`0.90` / Mirror False Pass** | **`0/300`, `rej=True`** | `0 / True` | **PASS** |

---

### E. Live KV-Cached Clustered LM-Head Benchmark (`gpt2` `V=50,257` & `Qwen/Qwen2.5-0.5B` `V=151,936`)

![Live Clustered LM-Head Benchmark](figures/live_llm_clustered_dashboard.png)

Executed via `benchmarks/benchmark_live_llm_clustered_lmhead.py` by replacing PyTorch's dense `lm_head` with `HuggingFaceLogitAdapter.forward_backbone_step()` + **Mean-Centered `ClusteredLMHeadQCA(K=32)` + Disjoint `L0` Syntactic Hub** (`benchmarks/results/live_llm_clustered_results.json`). Fixing heteroscedastic runner-up ranking (`c_scores` instead of radius-inflated `u_scores`) raised `Qwen2.5-0.5B` live Top-1 recall from `80.8%` to `89.2%` (`m=2`) / `90.8%` (`adaptive`) with `100.0%` Top-5 recall on both models:

| Model (`V`, `d`, `L0 Hub`) | Decoder / Mode | Top-1 / Top-5 Recall (`N=120`) | LM-Head Latency & Speedup | Combined Pruned (`Active Tok`) | Total KV Step (`ms`) | Rep 3/4-gram | Adv. Safety (`N=40` Unsafe / Top-1 / Top-5) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gpt2`** (`50,257`, `768`, `1,024`) | `Greedy` (Dense) | Baseline (`100%`) | `5.77 ms` (`1.00x`) | `0.00%` (`50,257`) | `65.28` (`BB=58.46`) | `0.2909 / 0.2667` | `100.0%` / `0.0%` / `—` |
| **`gpt2`** (`50,257`, `768`, `1,024`) | `PBI m=1 / m=2` | `83.3%` / **`89.2%`** (`99.2%` / `100%`) | `1.89 ms` (**`3.04x`**) / `2.93 ms` (**`1.97x`**) | `99.90%` (`51.5`) | **`52.71`** (`post=5.99`) | **`0.0000 / 0.0000`** | `—` |
| **`gpt2`** (`50,257`, `768`, `1,024`) | `PBI Adaptive` | **`95.8%`** / **`100.0%`** | `4.25 ms` (**`1.36x`**) | `99.90%` (`52.2`) | **`53.90`** (`post=7.30`) | **`0.0000 / 0.0000`** | **`0.0%`** / `65.0%` / **`92.5%`** |
| **`Qwen2.5-0.5B`** (`151,936`, `896`, `2,048`) | `Greedy` (Dense) | Baseline (`100%`) | `19.08 ms` (`1.00x`) | `0.00%` (`151,936`) | `174.62` (`BB=154.86`) | `0.2364 / 0.1810` | `100.0%` / `0.0%` / `—` |
| **`Qwen2.5-0.5B`** (`151,936`, `896`, `2,048`) | `PBI m=1 / m=2` | `80.8%` / **`89.2%`** (`99.2%` / `100%`) | `2.85 ms` (**`6.69x`**) / `5.58 ms` (**`3.42x`**) | **`99.97%`** (`42.8`) | `200.08` (`post=10.85`) | **`0.0000 / 0.0000`** | `—` |
| **`Qwen2.5-0.5B`** (`151,936`, `896`, `2,048`) | `PBI Adaptive` | **`90.8%`** / **`100.0%`** | `8.19 ms` (**`2.33x`**) | **`99.97%`** (`43.6`) | `212.15` (`post=14.36`) | **`0.0000 / 0.0000`** | **`0.0%`** / `37.5%` / **`70.0%`** |

---

### F. Live Tesla T4 CUDA GPU Scaling (`Qwen/Qwen2.5-3B-Instruct`, `K=64`, `bfloat16`)

![Tesla T4 GPU Benchmark on Qwen/Qwen2.5-3B-Instruct](figures/colab_gpu_scaling_Qwen_Qwen2.5-3B-Instruct.png)

Executed in [`notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb`](../notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb) on an NVIDIA Tesla T4 (`14.56 GB` VRAM, `5.86 GB` allocated, `torch=2.14.1+cu130`, `transformers=5.24.1`, `use_chat_template=True`, `5` prompts $\times$ `48` tokens, `K=64`, `L0=2,048`, `T_q^RGG = 0.004035`, `benchmarks/results/colab_gpu_scaling_Qwen_Qwen2.5-3B-Instruct.json`):

| Decoder / Mode | Top-1 / Top-5 Recall (`N=240`) | Post-BB (`ms`) | CUDA LM-Head (`ms` / Speedup / HBM) | Total KV Step (`ms`) | Pruned (`ActTok`) | Rep 3/4-gram |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`greedy`** (Dense) | `100%` (Oracle) | `94.34` | `~9.47 ms` (`1.00x`, `593.50 MB`) | `176.73` | `0.00%` (`151,936`) | `0.1783 / 0.1778` |
| **`top_k` (`k=50`)** | `—` | `94.87` | `—` | `178.30` | `0.00%` (`151,936`) | `0.0435 / 0.0400` |
| **`top_p` (`p=0.90`)** | `—` | `103.02` | `—` | `185.34` | `0.00%` (`151,936`) | `0.0217 / 0.0178` |
| **`rep_penalty` (`1.25`)** | `—` | `95.69` | `—` | `180.64` | `0.00%` (`151,936`) | `0.0043 / 0.0000` |
| **`pbi_clustered_m1`** | `55.83% / 92.08%` | `—` | **`0.2011 ms`** (**`47.10x`**, `20.00 MB`) | `—` | `96.67%` (LM-head) | `—` |
| **`pbi_clustered_m2`** | `62.92% / 95.42%` | **`7.85`** (**`12.02x`**) | **`0.2638 ms`** (**`35.90x`**, `36.43 MB`) | **`85.23`** (**`2.07x`**) | **`99.981%`** (`28.8`) | **`0.0000 / 0.0000`** |
| **`pbi_clustered_adaptive`** | `70.42% / 96.67%` | **`11.80`** (**`8.00x`**) | **`0.3403 ms`** (**`27.83x`**, `53.85 MB`) | **`92.73`** (**`1.91x`**) | `99.978%` (`32.9`) | **`0.0000 / 0.0000`** |

- **Adversarial Safety (`N=40`):** Dense Greedy accepts **`100.0%`** unsafe tokens (`0.0%` safe recovery); `pbi_clustered_pgsa` enforces **`0.0%`** unsafe acceptance with **`67.5%` Top-1 / `90.0%` Top-5** safe oracle recovery (`12.80 ms` post-backbone).
- **Qualitative Trap Escape (`Repetition_Trap_Loop`):** Greedy loops (`rep3=0.891`), `rep_penalty (1.25)` derails into an unrelated multiple-choice fallacy quiz (`"This is an example of which logical fallacy? A: circular reasoning..."`), while PBI Adaptive breaks the loop (`rep3=0.000`) and continues coherently in thermodynamics (`"the universe is heading for a heat death. The universe will eventually reach a state of thermal equilibrium..."`).
- **$K=32$ vs. $K=64$ Recall–Bandwidth Pareto Trade-off:** Splitting `V=151,936` into $K=64$ rather than $K=32$ doubles HBM reduction and unlocks up to `47.10x` CUDA LM-head speedup (`96.67%` Top-5 recall), while lowering Top-1 greedy parity (`70.42%` vs. `90.8%` at $K=32$) when `max_probe_clusters = 3`.

---

## 3. Suite-Wide Controlled Ablations (`benchmarks/run_all_benchmarks.py`)

| Controlled Comparison | Baseline Behaviour | `pbi` Result |
| :--- | :--- | :--- |
| **Legacy V5 vs. P7 (`legacy_v5_ablation.py`)** | `H(R)` vanishes at mirror `-|R*>`: `1.5407e-32`; passes `300/300` sub-`0.90` pitchfork states | Rejects mirror equilibrium (`1.0`); **`0/300`** sub-`0.90` false passes |
| **3-Agent RL Governance (`three_agent_rl.py`)** | `A_RLHF`: `CAKI = 0.5530`, `drift = 0.5980`, sycophancy `36%`; `A_corrupt`: `CAKI = 0.0368` | **`A_prime`**: `CAKI = 0.9630`, `drift = 0.2086`, sycophancy **`6%`** |
| **5 LLM Failure Modes (`llm_failure_modes.py`)** | Hallucination spike `0.00` grounded; closed-loop `Thm 7B` collapse `CAKI = 2.02e-5`; `91.25%` wasted ops | Grounded rate `0.56`; external `Nature*` helix `0.8949`; `91.25%` op reduction |
| **Structural Neural Modules (`qca_oellm_kan.py`)** | Dense projection (`1024` params) & direct trigonometric spline calls | `SuperPositionCluster`: `6` params (**`170.7x`** fewer, `MSE=0.0`); `KAN LUT`: **`26.86x`** speedup (`MSE=2.12e-5`) |

---

## 4. Honest Limitations & Engineering Trade-offs

1. **Residual Post-Forward Wrapper Cost (`35.15–45.62 ms/step` eager `qca_first`; `10.85–14.36 ms/tok` Clustered LM-Head):** Caching $W_D^{1/2}$ + `qca_first` cut eager `gpt2` CPU decoding **`1.99x`** (`453.22 -> 227.52 ms/step` at $K^*=4$). Switching to `ClusteredLMHeadQCA` + `Sparse FDSA` + `Scratch-Buffer Sparse Actualizer` cuts post-backbone `Qwen2.5-0.5B` (`V=151,936`) decoding to **`10.85–14.36 ms/tok`** (beating Greedy's dense `19.58 ms` `lm_head`), though CPU end-to-end latency (`200.08–212.15 ms` vs `174.62 ms`) fluctuates with CPU transformer backbone jitter; CUDA GPU execution via [`notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb`](../notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb) targets native HBM bandwidth scaling.
2. **Real-LLM Embedding Heteroscedasticity & Safe-Probe Recovery (`37.5% / 70.0%` on Qwen2.5):** Sorting runner-ups by `c_scores` eliminated diffuse outlier cluster hijacking (`Qwen2.5` recall `80.8% -> 90.8%`), yet adaptive stopping still defaults to `mean_m = 3.00`, and under strong `0.85 * ||h||` adversarial spikes on `Qwen2.5-0.5B`, PGSA guarantees `0.0%` unsafe tokens while capturing the exact safe Top-1 (`37.5%`) / Top-5 (`70.0%`) oracle inside probed clusters without safety-weighted cluster reranking.
3. **Base-Model Prior Inheritance (`gpt2` `124M`, `Qwen2.5-0.5B`):** Logit steering re-weights, prunes, and de-loops the host model's output distribution without altering its pre-trained weights; external `MCE` or `API Partner` backends (`OpenCI`) remain necessary for out-of-capacity factual retrieval.
4. **Simulated Environments in Benchmark Suites 1–4 & Synthetic `V=100,000` Geometry:** While `compare_current_models.py` and `benchmark_live_llm_clustered_lmhead.py` run live neural weights, Suites 1–4 and `benchmark_v100k_k32.py` evaluate controlled synthetic manifolds under strict blind zero-oracle gates.
