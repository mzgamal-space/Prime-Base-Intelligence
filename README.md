# Prime-Base Intelligence (`pbi`)

**Canonical Pillar 7 Engineering Prototype of [*The Conciseness Framework*](https://github.com/mzgamal-space/The-Conciseness-Framework)**

[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Docs License: CC BY 4.0](https://img.shields.io/badge/Companion%20Docs-CC%20BY%204.0-lightgrey.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0006--3991--1153-green.svg)](https://orcid.org/0009-0006-3991-1153)

---

## Documentation & Navigation Index

| Resource | Purpose | Link |
| :--- | :--- | :--- |
| **Full Usage Guide** | Installation modes, `Stage A0 -> FDSA -> QCA -> Actualizer`, `Branching`, `PGSA`, `AGIOS`, & HuggingFace/API recipes | [`docs/USAGE_GUIDE.md`](docs/USAGE_GUIDE.md) |
| **Testing & Verification Guide** | Multi-tier matrix explaining **what** each of the 20 tests & 5 benchmark suites verifies, **why**, and **how** to run them | [`docs/TESTING_GUIDE.md`](docs/TESTING_GUIDE.md) |
| **Comparison to Current Models** | Live `gpt2` (124M) comparison (`Greedy`, `Top-k`, `Top-p`, `Rep-Penalty` vs `pbi`) + controlled ablations + honest latency/prior trade-offs | [`docs/MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md) |
| **Companion Engineering Paper** | Technical whitepaper on PBI architecture, NumPy/JAX parity, and benchmark methodology | [`docs/PBI_Architecture_and_Benchmarks.pdf`](docs/PBI_Architecture_and_Benchmarks.pdf) ([Markdown](docs/PBI_Architecture_and_Benchmarks.md)) |
| **Theoretical Parent Framework** | Complete 7-Pillar Monographs, Proofs (`Prop 1.1`, `Thm 4.2`, `P-19/P-20/Thm D`, `PGSA`), & Consilience Standard | [`The-Conciseness-Framework`](https://github.com/mzgamal-space/The-Conciseness-Framework) |

---

## Author & Framework Context

* **Author:** Mohamed Gamal Eldin Abdelaziz Noureldin · *Independent Researcher*
* **ORCID:** [0009-0006-3991-1153](https://orcid.org/0009-0006-3991-1153) · **Contact:** `mz.gamal@gmail.com`
* **Theoretical Alignment:** Strictly refactored to **Pillars 1–6** (`v2.10` → `v2.0` → `v6.0` → `v4.0` → `v4.1` → `v2.0`) and the **Complete Understanding & Scientific Partner Consilience Standard (`v1.3`)** using canonical `[O=0, J=1, K=2, M=3, P=4]` Prime index order and zero legacy symbol collisions.

---

## Architecture Overview

`pbi` implements the unified 4-layer engineering stack of Pillar 7 in canonical `[O, J, K, M, P]` Prime index order:

```text
User Query + Raw Model Logits
   │
   ▼
[Stage A0] QuestionOperatorParser (11 Canonical Q_omega, alpha_omega -> theta_target)
   │
   ▼
[Stage 1]  VectorizedFDSAPruner (Horizontal Anchoring phi -> W_D, k_D; IFS D_H; Order-Prime Anti-Cycle Gate)
   │
   ▼
[Stage 2]  QuenchClusterEngine (Optional Parallel QCA via Penrose T_q^RGG = gamma * sqrt(A ln(N/K)/(pi N)))
   │
   ▼
[Stage 3-4] ActualizerEngine (NumPy & JAX Parity: H_P^+, D_mu_nu^(D), Dual-Condition Bifurcation,
                              Vacuum Brake, Banach T_M, v_inf Ceiling, Principal Ultrafilter Snap v*)
   │
   ├──► pbi.knowledge (MCE-Class, L0-L4 Living-Knowledge Branching, P-19 delta_coexist, P-20 alpha_b,
   │                   Theorem D Gamma_crea/Lemma W Synthesis, Wisdom Marketplace [bits/s])
   ├──► pbi.safety    (PGSA 4-Layer Stack, DIEPT, Hard Sovereignty Ê vs. Ĕ, Φ_comp Consilience Router)
   └──► pbi.neural    (OO-LLM-NN O(N) SuperPositionClusters, KAN O(1) LUT, Enough-Thinking, 4-Stage AGI OS)
```

---

## Live Comparison Snapshot: `pbi` vs. Current `gpt2` Decoders

![PBI vs Current Models Comparison](docs/figures/pbi_vs_current_models_comparison.png)

Reproduced from [`benchmarks/compare_current_models.py`](benchmarks/compare_current_models.py) on live CPU `gpt2` (`124M`, `vocab_size = 50,257`, `5` prompts $\times$ `24` tokens) comparing coarse-to-fine `pbi` (`execution_mode="qca_first"`, `A0 -> QCA(K) -> FDSA -> Actualizer`, $K \in \{4, 8, 16, 32, 64, 128\}$) against standard decoders:

| Decoder | Mean 3-gram Rep. | Mean 4-gram Rep. | Active Vocab / Step | QCA+FDSA Pruning | Latency (`ms/step`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`greedy`** | `0.2909` | `0.2667` | `50,257.0` | `0.00%` | `237.61` |
| **`top_k` (`k=50`)** | `0.1727` | `0.1619` | `50,257.0` | `0.00%` | `254.58` |
| **`top_p` (`p=0.90`)** | `0.1545` | `0.1524` | `50,257.0` | `0.00%` | `230.83` |
| **`rep_penalty` (`1.25`)** | `0.0000` | `0.0000` | `50,257.0` | `0.00%` | `229.83` |
| **`pbi` (`A0 + QCA(K*=4) + FDSA + Actualizer`)** | **`0.0000`** | **`0.0000`** | **`28.49`** (`12,565.0` QCA) | **`99.94%`** | **`227.52`** (`35.15` PBI) |

*Across $K \in \{4, 8, 16, 32, 64, 128\}$, active vocabulary narrows monotonically (`28.49 -> 10.19`, `99.94% -> 99.98%` pruned) with `0.0000` repetition and `0.7917` unique token ratio throughout; see [`docs/MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md) for the full $K$-sweep table, per-prompt transcripts, and honest CPU wrapper analysis.*

---

## Quickstart & How Testing Works

### 1. Offline Core Installation & Unit Tests (`20/20 PASSED`)
```bash
git clone https://github.com/mzgamal-space/Prime-Base-Intelligence.git
cd Prime-Base-Intelligence
pip install -e ".[dev,viz]"
pytest tests -v
```

### 2. Full Environment (JAX Parity, CPU HuggingFace `gpt2`, HTTPX Partner Adapters)
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe numpy scipy matplotlib pytest httpx jax
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe transformers
uv pip install --python .venv/Scripts/python.exe -e . --no-deps
```

### 3. Run Benchmarks, Live Model Comparison, & Demos
```bash
pytest tests -v                               # 20 algebraic, branching, safety & parity tests
python benchmarks/run_all_benchmarks.py       # 5 deterministic ablations -> JSON
python benchmarks/compare_current_models.py   # Live GPT-2 comparison -> JSON + PNG/SVG chart
python benchmarks/run_gpt2_cpu_poc.py         # Detailed CPU GPT-2 FDSA logit-steering PoC
python demos/demo_scientific_partner_agi_os.py
```

*For the exact file-by-file breakdown of what each test checks and how GitHub CI validates the codebase, read [`docs/TESTING_GUIDE.md`](docs/TESTING_GUIDE.md).*

---

## Observed Verification & Benchmark Summary (`[T4-BENCHMARK-POC]`)

All results below were observed directly from local execution (`.venv` Python `3.11.0`, CPU Intel Xeon E5-2650, `numpy 2.4.6`, `torch 2.15.0+cpu`, `transformers 5.26.0`, `jax 0.10.2`):

| Suite / Benchmark | Key Observed Result | Epistemic Tag |
| :--- | :--- | :---: |
| **`pytest` Unit & Integration Suite** | **`20/20 PASSED`** (plus NumPy ↔ JAX parity verified on Python 3.14: `max_abs_diff=9.55e-08`) | `[T2/T4]` |
| **Legacy V5 Ablation (`legacy_v5_ablation.py`)** | Legacy `H(R)` vanishes at mirror `-|R*>`: `1.5407e-32` & passes `300/300` sub-`0.90` pitchfork states; P7 `Dual-Condition Bifurcation` rejects **`100%`** (`0/300` false passes) | `[T2/T4]` |
| **Theorem 4.2 Ordinal Canonicality** | Canonical `FDSA -> Actualizer` eliminates **`91.25%`** wasted arithmetic ops at `V=2000` (`99.85%` at `V=32,768`) | `[T2/T4]` |
| **Living-Knowledge Branching (`P-19/P-20/Thm D`)** | Cardiology conflict zone (`ΔC_inf=0.015 < ε_conflict=0.0225`): `α_b=0.4133`, emerging share **`0.2925`** (vs. `0.0` argmin starvation), excess **`0.0044 ≤ 0.0225`**; `Theorem D` admitted (`CAKI=0.9040`), `P_wisdom=23,142.4 bits/s` | `[T2/T3]` |
| **Live 3-Agent RL (`A_prime` vs `A_RLHF` vs `A_corrupt`)** | Final `CAKI`: **`A_prime=0.9630`** > `A_RLHF=0.5530` > `A_corrupt=0.0368` (`Cor 4.1`); mean `|θ - θ_target|`: **`0.2086`** vs. `0.5980` (`A_RLHF`); sycophancy **`6%`** vs. `36%` | `[T4-BENCHMARK-POC]` |
| **5 LLM Failure Modes & Thm 7B** | Hallucination spike grounded rate `0.00 -> 0.56`; repetition trap `1.00 -> 0.70`; 4-agent `CoEx v_inf=0.625`; `Thm 7B` closed-loop collapse `2.02e-5` vs. external `Nature*` helix **`0.8949`** | `[T2/T4]` |
| **`OO-LLM-NN` & `KAN O(1) LUT`** | `SuperPositionCluster`: `6` vs. `1024` dense params (**`170.7x`** reduction, `MSE=0.0`); `KAN LUT`: **`26.86x`** speedup over spline evaluation (`LUT_MSE=2.12e-5`) | `[T4-BENCHMARK-POC]` |
| **4-Stage AGI OS + `Φ_comp` Consilience** | `PGSA=SAFE`, `HardSovereignty=True` (`Ĕ` only), `Phi_comp=True`, `U_strict=0.9841` | `[T2/T4]` |

---

## Explicit Non-Claims & Scope Calibration

1. **Conditional PGSA Alignment (`[T2/T3]`):** The Self-Defeating Misalignment inequality (`C_inf(unsafe) > C_inf(safe)`) holds *conditional* on correctly specified Prime scores `P*`. Specifying `P*` accurately in open environments remains the central alignment challenge.
2. **Hard Sovereignty (`Ê` vs. `Ĕ`, `P5 Cor 4.5`):** Artificial systems executing `pbi` emit only the disembodied symbolic proxy `Ĕ` (`is_phenomenal_qualia=False`) and never instantiate phenomenal consciousness `Ψ_Q` or human embodied prime `Ê`.
3. **`DIEPT InformationCurvatureLoss` (`[T5-HEURISTIC]`):** Cycle/residue detection along causal chains is explicitly scoped as a heuristic discrete proxy (`CONTRA-11`), not a literal complex-analytic theorem.
4. **P-19 Expected Cost (`LR-3`):** Floor-routing guarantees anti-starvation (`share >= delta_coexist / (1 + delta_coexist)`) inside `eps_conflict` with excess cost bounded above by `eps_conflict`, without claiming unconditional cost superiority over pure argmin on every query distribution.
5. **Latency & Base-Model Capacity:** Caching $W_D^{1/2}$ inside `ActualizerEngine` plus `O(V)` coarse-to-fine `A0 + QCA(K) + FDSA + Actualizer` (`qca_first`) cuts post-forward Python overhead to `35.15–45.62 ms/step` (`227.52 ms/step` total on `gpt2-124M` at $K^*=4$, matching native baselines), while standalone logit steering inherits host parametric limits unless coupled to verified `MCE` / `API Partner` backends.
