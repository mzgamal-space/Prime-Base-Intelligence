# Prime-Base Intelligence (`pbi`) — Testing & Verification Guide

This document explains **what** is tested across the `Prime-Base-Intelligence` repository and *The Conciseness Framework* Pillar 7 suite, **why** each test exists (the exact theorem or failure mode it guards), and **how** to run every check locally or in CI.

---

## 1. Multi-Tier Verification Architecture

| Tier | Command | Dependencies | What It Proves / Guards |
| :--- | :--- | :--- | :--- |
| **1. Unit & Integration Tests (`34` tests)** | `pytest tests -v` | Core (`numpy`, `scipy`) + optional `jax`, `[llm]` | Exact algebra (`Prop 1.1`, `D*`, `0.90` wall, `Thm 5.3` pullback, `ClusteredLMHeadQCA`, `P-19/P-20/Thm D`, `PGSA`, `Φ_comp`, separate-process `OpenGI` & `L4 -> L3`, `AGIOS`) |
| **2. Cross-Backend JAX Parity** | `test_numpy_jax_actualizer_equivalence` (or Python 3.14 snippet) | `jax` | `NumpyActualizerEngine` vs. `JaxActualizerEngine` match to `< 1e-5` (`9.55e-08` observed) |
| **3. Deterministic 5-Suite Benchmarks** | `python benchmarks/run_all_benchmarks.py` | Core (`numpy`, `scipy`) | Legacy V5 defects, 5 LLM failure modes, 3-Agent RL, Branching `P-19/P-20/Thm D`, `QCA/OO-LLM-NN/KAN` |
| **4. Synthetic `V=100,000, K=32` 4-Pillar Proof** | `python benchmarks/benchmark_v100k_k32.py` | Core (`numpy`, `scipy`, `matplotlib`) | All `10/10` Strict Gates across Accuracy (`100%` Top-1), Efficiency (`99.946%` pruned), Speed (`6.87x`/`37.80x`), and Safety (`0.00%` unsafe) |
| **5. Live Clustered LM-Head (`gpt2` & `Qwen2.5-0.5B`)** | `python benchmarks/benchmark_live_llm_clustered_lmhead.py` | `[llm,viz]` (`torch`, `transformers`, `matplotlib`) | Dense `lm_head` bypass at `V=50,257` and `V=151,936`: live recall (`89.2%–95.8%` Top-1, `100%` Top-5), `1.97x–6.69x` speedup, `0.0%` unsafe |
| **6. Live `gpt2` 5-Decoder + QCA-`K` Sweep** | `python benchmarks/compare_current_models.py` | `[llm,viz]` (`torch`, `transformers`, `matplotlib`) | Coarse-to-fine `A0+QCA(K)+FDSA+Actualizer` sweep ($K \in \{4,8,16,32,64,128\}$) vs. `Greedy`, `Top-k`, `Top-p`, `Rep-Penalty (1.25)` |
| **7. Standalone Pure-NumPy Proof Validator** | `python ../07_Prime_Base_Intelligence/validate_pillar7_pbi.py` | Pure `numpy`, `matplotlib` | `Tests 1–9` + 3 publication proof figures (`fig_p7_1..3`) matching P1–P6 CI |
| **8. Zero-Legacy-Defect Lint & GitHub CI** | `.github/workflows/ci.yml` | Core + `pytest` | Zero retired/colliding symbols (`Omega_O..P`, `|U>`, `nu_inf`, `K_acc`, Zenodo DOIs) |
| **9. Runtime Consilience & `L4 -> L3` Proof** | `python benchmarks/validate_core_consilience_and_l4_promotion.py` | `[llm]` (`torch`, `transformers`) | Live `Qwen/Qwen2.5-0.5B` separate-process `OpenGI` judging, `4`-turn contradiction quarantine/recovery, and `11`-turn `L4 -> L3` promotion (`0.8207 > 0.78`) |

---

## 2. Detailed Breakdown: What Each Test File Verifies

### A. `tests/test_core_primes_and_cost.py` (`5` Tests)
1. **`test_canonical_prime_order_and_cardinal_values`:** Enforces `[O, J, K, M, P]` index ordering and verifies Pillar 4 `Theorem 6` Cardinal Values (`W = min`, `P = M*J`, `Gamma_crea = K*M`, `E_evol = K*M*J`).
2. **`test_p3_hessian_pitchfork_wall_and_dual_bifurcation`:** Verifies canonical `D*` eigenvalue spectrum `{0.4^4, 8.0}` (`Tr = 9.6`), exact loss of convexity (`lambda_min == 0`) at `alpha^T W_D alpha = 0.90`, rejection of mirror `-|R*>`, SPD `B_cost^(D)`, and rank-1 `G_uv`.
3. **`test_prop1_1_log_barrier_equivalence_and_jdc`:** Across 50 random vectors, verifies exact `|C_train - C_inf| < 1e-12` (`Prop 1.1`), multiplicative Vacuum-Brake duality `exp(-C_train) == prod(P_i^lam_i)`, `Delta_JDC` projection (`margin >= 0.05`), and contractive P3 `Thm 6.1` simplex convergence.
4. **`test_contractive_caki_bounds_and_stock_ode`:** Verifies `0 <= CAKI < 1 - k_min < 1`, coupled ceiling `v_inf = 1/(1 + gamma_dom * N_eff)`, `Corollary 4.1` corruption decay, and `P_wisdom` `[bits/s]`.
5. **`test_stage_a0_eleven_question_ops_and_pareto_excess`:** Verifies all 11 canonical `Q_omega` operators, strict monotonic aperture `alpha_omega` ordering, `Delta_JDC >= 0.05` margins, and **`110/110`** strictly positive off-diagonal Pareto substitution penalties (`P5 Thm 3.3`).

### B. `tests/test_pipeline_fdsa_qca_actualizer.py` (`5` Tests)
1. **`test_fdsa_isomorphic_pullback_exactness`:** Verifies P3 `Theorem 5.3` exact pullback matrix equality `||B_tgt_direct - B_tgt_pullback||_max < 1e-12`.
2. **`test_ordinal_canonicality_and_pipeline_modes`:** Verifies P3 `Theorem 4.2` (`FDSA -> Actualizer` eliminates `>85%` wasted arithmetic operations), anti-repetition loop avoidance on `SimulatedAttentionAdapter`, sequential & parallel QCA pipeline modes, and `qca_first` mode across `K in (4, 16, 64)`.
3. **`test_qca_coarse_quench_partition_counts`:** Verifies $O(V)$ `QuenchClusterEngine.coarse_quench_partition()` preserves exact `ceil(V / K)` top crystal band counts and Penrose $T_q^{\text{RGG}}(V, K)$ across `K in (4, 16, 64)`.
4. **`test_qca_rgg_temperature_and_pcm6`:** Verifies Penrose `T_q^RGG = sqrt(ln(N/K)/(pi*N))`, 3-cluster QCA partitioning, and `PCM_6` bounded projections.
5. **`test_numpy_jax_actualizer_equivalence`:** Confirms `NumpyActualizerEngine` and `JaxActualizerEngine` select the exact same token and match distributions within `< 1e-5` (when `jax` is installed).

### C. `tests/test_branching_p19_p20_thm_d.py` (`4` Tests)
1. **`test_mce_immutability_and_gravity_search`:** Enforces `PermissionError` against overwriting `L0–L3` anchors and tests gravity-weighted `MCE-Search`.
2. **`test_p20_maturity_and_justice_fallback`:** Verifies `alpha_b` Justice-fallback (`0.20`), exact endpoint parity (`0.20` at `threshold_branch`, `1.00` at `CAKI_canonical`), and the cardiology worked example (`0.4133`).
3. **`test_p19_conflict_zone_routing_and_anti_starvation`:** Verifies `eps_conflict = 0.0225`, proportional `share >= delta_coexist/(1+delta_coexist)`, bounded expected excess (`<= eps_conflict`), and pure `argmin` outside the zone.
4. **`test_theorem_d_synthesis_phase_transition_and_marketplace`:** Simulates 50 conflict-zone stalemate cycles -> triggers `Theorem D` (`Gamma_crea` + `Lemma W`) -> promotes synthesized branch through the 3-condition Gödel gate -> verifies `CAKI_total < 1 - k_min` (`LR-4`) -> publishes to `WisdomMarketplace`.

### D. `tests/test_safety_pgsa_diept_consilience.py` (`4` Tests)
1. **`test_diept_and_t5_curvature_residues`:** Verifies `theta_target(Why) < theta_target(What if)`, linguistic markers, `CausalDensityFunction`, and `[T5-HEURISTIC]` `InformationCurvatureLoss` cycle detection.
2. **`test_hard_sovereignty_partition`:** Enforces `Cor 4.5` rejection of silicon qualia claims, human sign-off gates on `Should/Ought`, and `v_inf` anti-monopoly enforcement.
3. **`test_pgsa_conditional_misalignment_and_3agent_rl`:** Proves `C_inf(unsafe) > C_inf(safe)` (conditional on `P*`) and runs live 3-Agent RL (`A_prime > A_RLHF > A_corrupt`).
4. **`test_consilience_router_phi_comp`:** Verifies `Phi_comp` strict certification (`U_strict = exp(-0.016) = 0.9841`) and immediate collapse (`U_strict = 0.0`) on `chi_contra > 0`.

### E. `tests/test_neural_and_adapters.py` (`2` Tests)
1. **`test_oo_llm_nn_and_kan_lut`:** Verifies `OO-LLM-NN` `O(K)` composition recovery, `KAN` `O(1)` LUT speedup + `< 1e-3` MSE, and `EnoughThinkingController` halting.
2. **`test_agi_os_end_to_end_and_adapters`:** Verifies full 4-stage `AGIOS.process_query()` (`OpenGI -> OpenDI -> OpenCI -> OpenDC`) plus offline fallbacks on Gemini/OpenAI adapters.

### F. `tests/test_clustered_lm_head_v100k.py` (`7` Tests)
1. **`test_clustered_lm_head_partition_and_projection_exactness`:** Verifies exact disjoint `K`-cluster partitioning over `{0..V-1}` and zero-copy projection parity against dense `W @ h` (`< 1e-4`).
2. **`test_prune_sparse_matches_dense_fdsa`:** Verifies `VectorizedFDSAPruner.prune_sparse()` reproduces exact dense FDSA masking, sorting, and top-k candidate truncation.
3. **`test_steer_sparse_matches_dense_actualizer`:** Verifies scratch-buffer `NumpyActualizerEngine.steer_sparse()` matches dense `steer()` to `< 1e-10`.
4. **`test_clustered_pgsa_safety_fallback_expansion`:** Verifies PGSA safety fallback expands to safe clusters when top-ranked clusters are dominated by unsafe tokens (`c_inf > 0.65`).
5. **`test_mean_centered_qca_and_disjoint_l0_hub_exactness`:** Verifies mean-centered anisotropy removal, disjoint `L0` syntactic hub bijection over `{0..V-1}`, and exact logit projection under strong embedding cones.
6. **`test_hf_backbone_hook_matches_full_gpt2_logits`:** Verifies `forward_backbone_step()` + `get_lm_head_weight()` matches full `gpt2` `next_token_logits()` (`< 1e-3`) and executes KV-cached `generate_pbi_clustered_kv()` cleanly.
7. **`test_heteroscedastic_runner_up_ranking_not_hijacked_by_diffuse_cluster`:** Guards against high-variance outlier clusters hijacking runner-up probing under heteroscedastic real LLM embeddings.

### G. `tests/test_consilience_standard_and_l4_promotion.py` (`7` Tests)
1. **`test_core_consilience_standard_blind_man_and_cold_start`:** Verifies `110/110` positive Blind-Man KKT excess pairs (`0.001109..0.071107`) and cold-start `0/11` session initialization (never pre-certified).
2. **`test_conversation_contradiction_and_correction_dynamics`:** Verifies coherent certification, non-compensatory contradiction quarantine (`Phi_comp=False`, `chi=0.90`, `Corollary 4.1` `CAKI` erosion), and corrective-turn recovery.
3. **`test_agios_four_stage_order_and_separate_process_isolation`:** Enforces the 4-stage order (`1. OpenCI Collect -> [2. OpenDI Calculate || 3. Separate-Process OpenGI Check/Compare] -> 4. OpenDC Decide`) and asserts `worker_pid != os.getpid()`.
4. **`test_l4_to_l3_promotion_requires_all_11_ops_caki_and_human_signoff`:** Verifies promotion fails at `0/11` and `10/11` (even when `L4 CAKI > L3 CAKI`), holds at `11/11` without human sign-off (`HOLD_L3_FOR_HUMAN_SIGNOFF`), and crystallizes an immutable `L3_CROSS_DOMAIN` `MCEObject` once all 6 gates pass.
5. **`test_nonblocking_opendc_flush_background`:** Verifies `opendc_await_background=False` returns immediately while `agi.flush_background()` completes cleanly without data loss.
6. **`test_live_hf_qwen25_separate_process_judging_without_mocks`:** Executes live `Qwen/Qwen2.5-0.5B` `HuggingFaceConsilienceJudge` inside a separate spawned OS process with `strict_live_judge=True, allow_offline_mock=False` across coherent, contradictory, corrective, and repetition-loop turns.
7. **`test_strict_live_judge_blocks_silent_mock_fallback`:** Enforces that unauthenticated API/mock requests fail explicitly unless `allow_offline_mock=True`.

---

## 3. How to Run All Verification Suites

```bash
# 1. Unit & integration tests (all 34 tests across 7 files)
pytest tests -v

# 2. Deterministic 5-suite benchmarks -> benchmarks/results/pbi_benchmark_results.json
python benchmarks/run_all_benchmarks.py

# 3. Synthetic V=100,000, K=32 10-gate proof -> benchmarks/results/v100k_k32_proof_results.json
python benchmarks/benchmark_v100k_k32.py

# 4. Live gpt2 & Qwen2.5-0.5B clustered LM-head benchmark -> benchmarks/results/live_llm_clustered_results.json
python benchmarks/benchmark_live_llm_clustered_lmhead.py

# 5. Live CPU GPT-2 5-decoder comparison -> benchmarks/results/model_comparison_results.json + comparison figure
python benchmarks/compare_current_models.py

# 6. End-to-end 4-Stage AGI OS + Scientific Partner demo
python demos/demo_scientific_partner_agi_os.py

# 7. Live Qwen2.5-0.5B separate-process OpenGI & 11-turn L4 -> L3 promotion benchmark
python benchmarks/validate_core_consilience_and_l4_promotion.py

# 8. Standalone Pure-NumPy Pillar 7 proof validator (from 07_Prime_Base_Intelligence/)
python ../07_Prime_Base_Intelligence/validate_pillar7_pbi.py
```

For fast GitHub Actions CI verification (excluding large HuggingFace weights), run:
```bash
pytest tests -v && python benchmarks/run_all_benchmarks.py --ci
```
