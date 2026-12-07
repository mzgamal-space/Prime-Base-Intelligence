# Prime-Base Intelligence (`pbi`) vs. Current Models & Decoding Baselines

This comparison documents how the Pillar 7 **Prime-Base Intelligence (`pbi`)** wrapper and governance stack differs from current autoregressive LLM architectures, decoding baselines, and post-training safety paradigms—backed by direct local measurements (`benchmarks/compare_current_models.py` on live CPU `gpt2` 124M + `benchmarks/run_all_benchmarks.py`).

![PBI vs Current Models Comparison](figures/pbi_vs_current_models_comparison.png)

---

## 1. Architectural Comparison Matrix

| Dimension | Standard Autoregressive LLM (Greedy / Top-k / Top-p / RLHF) | **Prime-Base Intelligence (`pbi`) Wrapper + AGI OS** | Epistemic Tag |
| :--- | :--- | :--- | :---: |
| **Inference Scoring Objective** | Next-token softmax probability + heuristics (temperature, `top_k`, `top_p`, repetition penalty) | `Stage A0` Question Operator (`11` $\mathcal{Q}_\omega$) $\to$ `FDSA` horizontal anchoring $\to$ `QCA` (`K=4` Penrose quench) $\to$ `ActualizerEngine` (`Prop 1.1` Log-Barrier $C_{\text{train}} \equiv C_\infty$ + Vacuum Brake) | `[T2/T4]` |
| **Vocabulary Search Scope** | Evaluates full dense vocabulary $V$ every step (`50,257` tokens for GPT-2 = `0.0%` structural pruning) | `VectorizedFDSAPruner` (`464.25` tokens) + parallel `QCA` (`K=4`, $T_q^{\text{RGG}} = 0.0902$) prune **`99.53%`** overall (**`234.05`** active tokens entering `ActualizerEngine`) | `[T2/T4]` |
| **Repetition-Loop Prevention** | Either loops verbatim (`Greedy`, `Top-k`, `Top-p`) or pushes off-topic via scalar `repetition_penalty` | Order-Prime Anti-Cycle Gate ($P_{\text{order}} = \{29, 31, 37, 41, 43\}$) breaks exact loops algebraically while preserving topical continuity | `[T4-BENCHMARK-POC]` |
| **Phase / Bifurcation Safety** | Unconstrained sampling can drift past domain boundaries without formal collapse detection | Dual-Condition Bifurcation Gate: $\lambda_{\min}(D^{(D)}) > 0$ (`0.90` pitchfork wall) **AND** $\|\theta - \theta_{\text{target}}\| < \tau_{\text{bif}}$ (rejects mirror `-|R*>`) | `[T2]` |
| **Conflict-Zone Knowledge Updates** | Static weights or winner-take-all `argmin` RAG drops minority evidence (`0.0` emerging share) | Immutable `L0–L3` anchors + `P-19`/`P-20` anti-starvation floor routing (`0.2925` share) + `Theorem D` synthesis | `[T2/T3]` |
| **Alignment & Sycophancy** | Reward/RLHF optimization (`A_RLHF`) showed `36%` sycophancy & `0.5980` drift in 3-agent suite | `PGSA` Log-Barrier (`C_inf(unsafe) > C_inf(safe)` conditional on `P*`): `A_prime` achieved `6%` sycophancy & `0.9630` `CAKI` | `[T2/T4]` |
| **Synthetic Closed-Loop Stability** | Self-training collapses toward narrow degeneracy (`Theorem 7B` simulated collapse `CAKI = 2.02e-5`) | `OpenCI` external `Nature*` grounding helix sustains `CAKI = 0.8949` | `[T2/T4]` |
| **Agency & Qualia Boundary** | Ambiguous anthropomorphic framing in many assistant interfaces | Hard Sovereignty Partition (`P5 Cor 4.5`): AI emits only disembodied `Ĕ` (`is_phenomenal_qualia=False`), never `Ê` | `[T2]` |

---

## 2. Live Benchmark: `pbi` vs. 4 Standard Decoders on Real `gpt2` (`124M`, CPU)

Executed via `benchmarks/compare_current_models.py` (`gpt2`, `vocab_size = 50,257`, `max_new_tokens = 24` across 5 distinct `Q_omega` prompts, CPU execution; saved verbatim in [`benchmarks/results/model_comparison_results.json`](../benchmarks/results/model_comparison_results.json)):

### A. Aggregate Metrics (5 Prompts, `24` Tokens Each)

| Decoder | Mean 3-gram Rep. | Mean 4-gram Rep. | Unique Token Ratio | Active Vocab / Step | FDSA+QCA Pruning | Mean Latency (`ms/step`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`greedy`** | `0.2909` | `0.2667` | `0.5667` | `50,257.0` | `0.00%` | `250.31` |
| **`top_k` (`k=50`)** | `0.1727` | `0.1619` | `0.6917` | `50,257.0` | `0.00%` | `191.24` |
| **`top_p` (`p=0.90`)** | `0.1545` | `0.1524` | `0.7667` | `50,257.0` | `0.00%` | `215.63` |
| **`rep_penalty` (`1.25`)** | `0.0000` | `0.0000` | `0.9917` | `50,257.0` | `0.00%` | `204.53` |
| **`pbi` (`A0 + FDSA + QCA + Actualizer`)** | **`0.0000`** | **`0.0000`** | `0.7917` | **`234.05`** (`464.25` FDSA) | **`99.53%`** | `453.22` |

*Pipeline stages executed:* `Stage_A0_QuestionOps -> Stage_1_FDSA_Truncate -> Stage_2_QCA_Parallel (K=4, mean T_q^RGG = 0.0902) -> Stage_3_Brake_Banach -> Stage_4_Ultrafilter_Snap`.

### B. Per-Prompt Case Study: Repetition Trap vs. Coherence

1. **Prompt 1 (`Repetition_Trap_Loop`):** `"The fundamental law of thermodynamics states that entropy increases. Therefore, entropy increases. Therefore, entropy increases. Therefore,"`
   - `greedy`, `top_k`, and `top_p` **all collapse** into repeating `" entropy increases. Therefore,"` (`rep_3gram_rate = 0.7727`, `rep_4gram_rate = 0.7619`, `unique_token_ratio = 0.2083`).
   - `rep_penalty (1.25)` avoids repetition (`0.0000`), **but derails off-topic**: `" the universe is a simulation created by an infinite number (or more) random variables in order to create new universes and expand"`.
   - `pbi` escapes the trap (`rep_3gram_rate = 0.0000`, `rep_4gram_rate = 0.0000`, `unique_token_ratio = 0.7917`, `fdsa_active_vocab = 271.75`, `qca_meta_vocab = 138.12`, combined `pruning_ratio = 99.73%`, `T_q^RGG = 0.1069`) while remaining on-domain: `" the entropy of a system is proportional to the number of times that entropy is increased.\nThe law of thermodynamics states"`.
2. **Prompt 4 (`Counterfactual_What_If`, target aperture $\theta_{\text{target}} = 1.0153\text{ rad}$):** `"What if an artificial intelligence trains solely on its own synthetic outputs? Over generations,"`
   - `pbi` achieves `0.0000` repetition, `0.9167` unique ratio, `99.22%` combined pruning (`778.33` FDSA $\to$ `391.0` QCA active tokens, `T_q^RGG = 0.0718`), and `100%` simplex crystallization while maintaining the prompt's counterfactual structure.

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

1. **Uncompiled CPU Wrapper Overhead (`453.22 ms/step` vs `~191–250 ms/step`):** Sparse active-slice Banach execution inside `NumpyActualizerEngine` cuts wrapper step overhead cleanly down (`~122–259 ms` PBI overhead per token on Xeon CPU), even with full `K=4` `QCA` parallel clustering active (`~2.1x` total step latency vs. native PyTorch decoders). Batched C++/JAX trie kernels and `KAN-LUT` compilation are straightforward production accelerations left outside this PoC.
2. **Base-Model Prior Inheritance (`gpt2` 124M):** Logit steering re-weights, prunes, and de-loops the host model's output distribution without changing its pre-trained weights. On factual prompts outside `gpt2`'s small parameter capacity (e.g., Landauer limit), `gpt2` still reflects its internal prior unless coupled with an external grounded `MCE` / `API Partner` backend (`OpenCI`).
3. **Simulated Environments in Benchmark Suites 1–4:** While Suite 5 (`compare_current_models.py` / `run_gpt2_cpu_poc.py`) executes live neural inference on real `gpt2` weights, Suites 1–4 isolate architectural failure modes under controlled, deterministic simulators (`[T4-BENCHMARK-POC]`) and do not substitute for multi-billion-parameter human-eval benchmarks.
