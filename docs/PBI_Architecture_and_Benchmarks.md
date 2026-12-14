# Prime-Base Intelligence (`pbi`): Architecture Summary & Benchmark Index

**Author:** Mohamed Gamal Eldin Abdelaziz Noureldin · *Independent Researcher*  
**ORCID:** [0009-0006-3991-1153](https://orcid.org/0009-0006-3991-1153) · **Contact:** `mz.gamal@gmail.com`  
**Code Repository:** [https://github.com/mzgamal-space/Prime-Base-Intelligence](https://github.com/mzgamal-space/Prime-Base-Intelligence)  
**Theoretical Parent:** [https://github.com/mzgamal-space/The-Conciseness-Framework](https://github.com/mzgamal-space/The-Conciseness-Framework)  
**License:** Code (MIT) · Documentation & Papers (CC BY 4.0)

---

> **Publication Suite Navigation:** This document serves as the concise architecture and benchmark index. For full treatments, see:
> 1. **Practitioner GitHub White Paper (5-Min Read + Quickstart):** [`docs/WHITE_PAPER.md`](WHITE_PAPER.md) ([PDF](WHITE_PAPER.pdf))
> 2. **Full-Stack Engineering Technical Paper (`pbi.core`, `knowledge`, `safety`, `neural`):** [`docs/TECHNICAL_PAPER.md`](TECHNICAL_PAPER.md) ([PDF](TECHNICAL_PAPER.pdf))
> 3. **Academic Paper for Publication (LaTeX / arXiv):** [`papers/academic_paper/pbi_academic_paper.pdf`](../papers/academic_paper/pbi_academic_paper.pdf) ([LaTeX Source](../papers/academic_paper/pbi_academic_paper.tex))

---

## 1. Pipeline Overview

`pbi v1.2` wraps unmodified autoregressive LLMs in a deterministic, sub-linear four-stage inference pipeline ordered strictly over the five canonical attributes `[O=0, J=1, K=2, M=3, P=4]` (*Order, Justice, Knowledge, Mercy, Power*), paired with runtime `ConsilienceStandard` evaluation and separate-process `AGIOS` governance (`OpenCI Collect -> [OpenDI Calculate || BG OpenGI Check/Compare] -> OpenDC Decide`):

![PBI Sub-Linear Inference Pipeline](figures/pbi_pipeline_architecture.png)

1. **`Stage A0` (`pbi.core.question_ops`):** Classifies query intent across 11 operators $\mathcal{Q}_\omega$, setting $\Delta_{\mathrm{JDC}}(0.05)$ simplex weights and target aperture $\theta_{\mathrm{target}}$.
2. **`ClusteredLMHeadQCA` (`pbi.core.qca`):** Replaces dense $O(Vd)$ projection with mean-centered spherical $k$-means clusters ($K \in \{32, 64\}$) + disjoint $L_0$ syntactic hub ($H$), ranking runner-up clusters by centroid inner product (`c_scores`).
3. **`Sparse FDSA` (`pbi.core.fdsa`):** Executes metric-pullback pruning and an Order-Prime $n$-gram suffix anti-cycle gate (`{29, 31, 37, 41, 43}`).
4. **`Sparse Actualizer` + `PGSA` (`pbi.core.actualizer_*`, `pbi.safety.pgsa`):** Runs scratch-buffer contractive updates under log-barrier risk $C_{\mathrm{inf}} = -\sum \lambda_i \ln P_i$, Dual-Condition Bifurcation gating ($\lambda_{\min}(D^{(D)}) > 0 \wedge S_{\mathrm{drift}} < \tau_{\mathrm{bif}}$), and conditional safety filtering (`NumPy`/`JAX` parity `9.55e-8`).

---

## 2. Verified Cross-Hardware Benchmark Summary

![Tesla T4 GPU Benchmark on Qwen/Qwen2.5-3B-Instruct](figures/colab_gpu_scaling_Qwen_Qwen2.5-3B-Instruct.png)

| Benchmark / Hardware | Key Observed Metrics |
| :--- | :--- |
| **`pytest tests -v`** | **`34/34 PASSED`** (core invariants, `ConsilienceStandard` & `L4 -> L3`, separate-process `Qwen2.5-0.5B` `OpenGI`, `ClusteredLMHeadQCA`, `P-19/P-20/Theorem D`, `PGSA`, `OO-LLM-NN`, `KAN LUT`, `AGIOS`) |
| **Live Separate-Process `OpenGI` & `L4 -> L3` Graduation (`Qwen/Qwen2.5-0.5B`)** | Separate OS worker (`main_pid=11892`, `worker_pid=17980`, `strict_live_judge=True`): `110/110` positive Blind-Man KKT excess pairs; coherent `U_strict=0.9741` vs. contradiction quarantine (`0.0000`, `chi=0.90`, `CAKI: 0.1526 -> 0.0598`), correction recovery (`0.9691`), and loop disorder rejection (`P_O=0.1491`); strict `11/11` `L4 -> L3` promotion (`0.1526 -> 0.8207 > 0.78`) crystallizing an immutable `L3` anchor |
| **`V=100,000, K=32, d=2,048` 10-Gate Proof** | **`10/10` Gates PASSED**: `100.00%` clean & boundary Top-1, `99.946%` combined pruning (`53.9` tok), **`6.87x`** minimum speedup vs. dense baselines (**`37.80x`** vs. dense actualizer), `0.00%` unsafe acceptance, `0/300` collapsed false passes |
| **Live CPU `gpt2` (`124M`, `V=50,257`, `K=32`)** | **`95.8%` Top-1 / `100.0%` Top-5** recall (`adaptive`), `1.97x–3.04x` LM-head speedup, `52.71–53.90 ms` KV step (vs. `65.28 ms` Greedy), `0.0000` repetition, `0.0%` unsafe (`65.0%` Top-1 / `92.5%` Top-5 safe recovery) |
| **Live CPU `Qwen/Qwen2.5-0.5B` (`V=151,936`, `K=32`)** | **`90.8%` Top-1 / `100.0%` Top-5** recall (`adaptive`), `2.33x–6.69x` LM-head speedup, `99.97%` combined pruning (`42.8–43.6` tok), `0.0000` repetition, `0.0%` unsafe (`37.5%` Top-1 / `70.0%` Top-5 safe recovery) |
| **Live Tesla T4 GPU `Qwen/Qwen2.5-3B-Instruct` (`V=151,936`, `K=64`, `bfloat16`)** | **`2.07x` end-to-end KV-cached speedup** (`85.23 ms` vs. `176.73 ms` Greedy; `12.02x` post-backbone `7.85 vs. 94.34 ms`), **`27.83x–47.10x` CUDA HBM LM-head speedup** (`20.00–53.85 MB` vs. `593.50 MB`), `99.981%` pruned (`28.8` tok), `0.0000` repetition, `0.0%` unsafe (`67.5%` Top-1 / `90.0%` Top-5 safe recovery) |
| **Full-Stack Subsystem Ablations** | `A_prime` RL `CAKI = 0.9630` (`6%` sycophancy vs. `36%` RLHF); `P-19/P-20` conflict share `0.2925` & `P_wisdom = 23,142.4 bits/s`; `SuperPositionCluster` `170.7x` fewer params (`MSE = 0.0`); `KAN O(1) LUT` `26.10x` speedup (`MSE = 2.12e-5`) |
