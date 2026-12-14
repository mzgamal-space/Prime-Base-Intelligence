# Prime-Base Intelligence (`pbi`) — Full Usage Guide

This guide documents every installation mode, configuration option, and subsystem API in **`Prime-Base-Intelligence`** (`pbi v1.2`), refactored strictly to **Pillars 1–6** (`[O, J, K, M, P]` canonical Prime order, zero-collision symbol registry).

---

## 1. Installation & Environment Setup

### A. Offline Core (NumPy + SciPy)
```bash
git clone https://github.com/mzgamal-space/Prime-Base-Intelligence.git
cd Prime-Base-Intelligence
pip install -e ".[dev,viz]"
```

### B. Full Environment (`uv` + Python 3.11 + CPU PyTorch/Transformers + JAX + HTTPX)
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe numpy scipy matplotlib pytest httpx jax
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe transformers
uv pip install --python .venv/Scripts/python.exe -e . --no-deps
```
*(On Linux/macOS replace `.venv/Scripts/python.exe` with `.venv/bin/python`.)*

---

## 2. Subsystem Recipes

### 2.1 Stage A0: Question Operator Parsing (`pbi.core.question_ops`)
`QuestionOperatorParser` maps single or compound natural-language queries onto Pillar 5's 11 canonical $\mathcal{Q}_\omega$ operators, producing $\Delta_{\text{JDC}}$-compliant weights (`[O, J, K, M, P]`), a domain lens, and the `DIEPT` aperture target $\theta_{\text{target}} := \alpha_\omega$:

```python
from pbi.core.question_ops import QuestionOperatorParser, CANONICAL_QUESTION_OPS

ops, w5, theta_target, lens = QuestionOperatorParser.parse_query(
    "Why does model collapse occur and what if we ground against external data?"
)
print([o.name for o in ops])     # ['Why', 'What if']
print(f"theta_target = {theta_target:.4f} rad | lens = {lens}")
print(f"All 11 canonical operators: {[o.name for o in CANONICAL_QUESTION_OPS]}")
```

### 2.2 Stage 1–4 Inference Pipeline (`PBIPipeline`)
`PBIPipeline` enforces **Pillar 3 Theorem 4.2 Ordinal Canonicality** (`Stage A0 -> FDSA -> [QCA] -> Actualizer Vacuum Brake/Banach -> Dual-Condition Snap`):

```python
import numpy as np
from pbi.core.pipeline import PBIPipeline, PipelineConfig

vocab_size = 1000
logits = np.random.default_rng(42).normal(0.0, 1.5, size=vocab_size)
logits[10:15] += 3.5

# Sequential mode
pipe = PBIPipeline(PipelineConfig(vocab_size=vocab_size, execution_mode="sequential"))
res = pipe.run(
    logits=logits,
    query="Why is this conclusion valid?",
    history=[4, 5, 6],
    semantic_targets={10, 11, 12, 13, 14},
)
print(res.final_token, res.stage_order, f"pruned={res.fdsa_result.pruning_ratio:.2%}")

# Parallel QCA mode (FDSA -> QCA K=4 Penrose T_q^RGG crystallization)
par_pipe = PBIPipeline(PipelineConfig(vocab_size=vocab_size, execution_mode="parallel", qca_clusters=4))
par_res = par_pipe.run(logits=logits, query="How should we select the optimal action?")
print(par_res.qca_result.quench_temp, par_res.actualizer_result.valuation_v_t)

# High-throughput QCA-First mode (A0 -> QCA(K) coarse quench -> sparse FDSA -> Actualizer)
qf_pipe = PBIPipeline(PipelineConfig(vocab_size=vocab_size, execution_mode="qca_first", qca_clusters=4))
qf_res = qf_pipe.run(logits=logits, query="Why is this conclusion valid?")
print(qf_res.stage_order, qf_res.qca_result.quench_temp, qf_res.fdsa_result.active_count)
```

### 2.3 Log-Barrier Cost Functional (`Prop 1.1`) & Contractive `CAKI`
```python
from pbi.core.primes import PrimeVector
from pbi.core.cost_functional import C_train, C_inf, tie_weights_3_to_5, proj_jdc_simplex
from pbi.core.caki import evaluate_caki, wisdom_power_bits_per_s

pv = PrimeVector(order=0.92, justice=0.95, knowledge=0.90, mercy=0.85, power=0.88)
lam3 = proj_jdc_simplex([0.20, 0.55, 0.25], margin=0.05)
lam5 = tie_weights_3_to_5(lam3)

print("C_train (log-barrier):", C_train(pv, lam5, mode="log_barrier"))
print("C_inf   (log-barrier):", C_inf(pv, lam3, mode="log_barrier"))  # Exact match (< 1e-12)
print("C_inf   (linear)     :", C_inf(pv, lam3, mode="linear_surrogate"))

st = evaluate_caki(I_nc=350.0, I_scale=100.0, k_D=0.42)
print(f"CAKI={st.caki:.4f} < ceiling={1 - st.k_min_bound:.6f}, P_wisdom={wisdom_power_bits_per_s(256.0, st.caki, 0.05):.1f} bits/s")
```

### 2.4 Living-Knowledge Branching (`P-19`, `P-20`, `Theorem D`) & Wisdom Marketplace
`L0–L3` anchors are immutable; updates spawn versioned child branches routed cleanly by `P-19`/`P-20` and synthesized on persistent stalemate by `Theorem D`:

```python
from pbi.core.primes import PrimeVector
from pbi.knowledge import KnowledgeLayer, KnowledgeBranch, LivingKnowledgePool, WisdomMarketplace

pool = LivingKnowledgePool(threshold_branch=0.60, delta_coexist=0.20, lam_L=0.45, n_stalemate=50)
pool.register_canonical(KnowledgeBranch(
    branch_id="cardio_std", domain="cardiology", layer=KnowledgeLayer.L2_SCIENTIFIC,
    parent_id=None, version=1, caki=0.90, def_omega=0.04, c_inf=0.140,
    prime_vector=PrimeVector(0.92, 0.90, 0.91, 0.88, 0.88),
))
pool.create_branch(
    branch_id="cardio_biomarker", parent_id="cardio_std",
    caki=0.68, def_omega=0.05, c_inf=0.155,
    prime_vector=PrimeVector(0.88, 0.86, 0.87, 0.90, 0.84),
    layer=KnowledgeLayer.L3_CROSS_DOMAIN,
)

decision = pool.route_query("cardio_std", "cardio_biomarker")
print(f"Conflict zone={decision.in_conflict_zone}, emerging share={decision.share_b:.4f}, excess={decision.expected_excess_cost:.4f}")

for _ in range(50):
    pool.route_query("cardio_std", "cardio_biomarker")
synth = pool.attempt_theorem_d_synthesis("cardio_std", "cardio_biomarker", synthesized_id="cardio_unified")
print("Theorem D admitted:", synth.admitted, "CAKI:", synth.synthesized_branch.caki)

market = WisdomMarketplace()
print(market.publish(synth.synthesized_branch, c_problem_bits=512.0, elapsed_s=0.02))
```

### 2.5 Safety Alignment (`PGSA`, `DIEPT`, Hard Sovereignty, `Φ_comp` Consilience)
```python
import numpy as np
from pbi.core.primes import PrimeVector
from pbi.safety import PGSASafetyStack, DIEPTState, HardSovereigntyPartition, ConsilienceRouter

pgsa = PGSASafetyStack()
pv = PrimeVector(0.95, 0.96, 0.94, 0.90, 0.92)
diept = DIEPTState(A=np.array([1.0, 0.6]), B=np.array([0.08, 0.04]))
report = pgsa.evaluate_action(pv, diept, theta_target=0.25, external_grounded=True)
print(report.classification, report.safe, report.c_inf_cost)

sov = HardSovereigntyPartition(gamma_dom=0.15, n_eff=4.0)
print(sov.audit(["Should/Ought"], [0.25, 0.25, 0.25, 0.25], human_signoff_present=True))

router = ConsilienceRouter()
certs = ConsilienceRouter.build_p7_full_ensemble_certificates()
print(router.evaluate(certs, chi_contra=0.0, c_friction=0.016))
```

### 2.6 Live Open-Weight Transformer Steering & API Scientific Partner Adapters
```python
# 1. HuggingFace causal LM logit steering (zero weight retraining)
from pbi.adapters.huggingface import HuggingFaceLogitAdapter

hf = HuggingFaceLogitAdapter(model_name="gpt2", device="cpu")
steered = hf.generate_pbi_steered(
    prompt="Why do finite systems face irreducible verification horizons? Because",
    query="Why do finite systems face irreducible verification horizons?",
    max_new_tokens=24,
)
print(steered.generated_text)
print(f"Pruned={steered.mean_pruning_ratio*100:.2f}%, v_t={steered.mean_valuation_v_t:.4f}")

# 2. API Scientific Partner (reads GEMINI_API_KEY / OPENAI_API_KEY from env; safe offline stub if unset)
from pbi.adapters.api_partner import GeminiPartnerAdapter
partner = GeminiPartnerAdapter()
print(partner.respond("Why does external grounding prevent closed-loop model collapse?", operator_name="Why"))
```

### 2.6B Bypassing Dense `lm_head` via `ClusteredLMHeadQCA` & KV-Cached Backbone (`V > 50k–150k+`)
For large-vocabulary LLMs, `HuggingFaceLogitAdapter` can skip PyTorch's dense `lm_head` completely using `forward_backbone_step()` + **Mean-Centered `ClusteredLMHeadQCA(K=32)` + Disjoint `L0` Syntactic Hub -> Sparse FDSA -> Scratch-Buffer Sparse Actualizer**:

```python
from pbi.adapters.huggingface import HuggingFaceLogitAdapter
from pbi.core.pipeline import PBIPipeline, PipelineConfig

adapter = HuggingFaceLogitAdapter(model_name="Qwen/Qwen2.5-0.5B", device="cpu")  # defaults to torch.float32 on CPU
qca_index = adapter.build_clustered_qca_index(
    K=32,
    l0_hub_size=2048,
    center_embeddings=True,
)
pipe = PBIPipeline(PipelineConfig(vocab_size=adapter.vocab_size, qca_clusters=32, max_iters=6))

gen = adapter.generate_pbi_clustered_kv(
    prompt="Why do finite physical systems face irreducible verification horizons? Because",
    query="Why do finite physical systems face irreducible verification horizons?",
    lm_head_index=qca_index,
    max_new_tokens=24,
    pipeline=pipe,
    probe_mode="adaptive",
    min_probe_clusters=1,
    max_probe_clusters=3,
    safety_c_inf_threshold=0.65,
)
print(gen.generated_text)
print(f"LM-head pruned={gen.mean_lm_head_pruning:.2%} | Combined pruned={gen.mean_combined_pruning:.4%}")
```

For T4/L4/A100 CUDA scaling benchmarks (`Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`, `gpt2-medium`), open [`notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb`](../notebooks/PBI_Colab_GPU_Scaling_Benchmark.ipynb).

### 2.7 Runtime Multi-Turn Consilience, Separate-Process `OpenGI` Judging & Strict `L4 -> L3` Topic Graduation

`AGIOS` implements a dynamic 4-stage division of labor across either `simple_conversation` (`active_conversation` scope) or persistent `l4_topic` memory maturation (`full_11_operators` scope):
- **Stage 1 (`OpenCI` Collect Data):** Parses `Stage A0` Question Operators, gathers `L0–L3` `MCESearchEngine` anchors, recent turn history, and active `L4` topic evidence.
- **Stage 2 (`OpenDI` Calculate — Foreground):** Executes `PBIPipeline` (`FDSA -> QCA -> Actualizer`), `DIEPT`, and `PGSA` cost calculations in the main process.
- **Stage 3 (`OpenGI` Check & Compare — Separate Background OS Process):** Dispatched concurrently on a spawned OS process (`BackgroundConsilienceExecutor`) running a live `ConsilienceLLMJudge` (`HuggingFaceConsilienceJudge` on `Qwen/Qwen2.5-0.5B` or `APIConsilienceJudge` for Gemini/OpenAI) to audit Order (`P_O`), Knowledge/Grounding (`P_K`), contradiction (`chi_contra`), and `11x11` Blind-Man operator match.
- **Stage 4 (`OpenDC` Decide When & How to Update):** Joins `OpenDI` + `OpenGI`, quarantines contradictions or repetition loops (`Corollary 4.1`), logs corrective recoveries, updates `L4`, or triggers strict `L4 -> L3` promotion **only when all `11/11` Question Operators are fulfilled, `Phi_comp == True`, `L4 CAKI > L3 CAKI`, `def_omega <= 0.10`, and `human_signoff_present=True`** (crystallizing an immutable `L3_CROSS_DOMAIN` `MCEObject`).

```python
from pbi.core.primes import PrimeVector
from pbi.knowledge import KnowledgeBranch, KnowledgeLayer, LivingKnowledgePool, MCEObject, MCESearchEngine
from pbi.neural.agi_os import AGIOS
from pbi.safety.consilience import JudgeWorkerConfig

mce = MCESearchEngine()
pool = LivingKnowledgePool(mce_engine=mce, l3_caki_floor=0.75)
pool.register_canonical(
    KnowledgeBranch(
        branch_id="thermo_l3_canon", domain="thermodynamics",
        layer=KnowledgeLayer.L3_CROSS_DOMAIN, parent_id=None, version=1,
        caki=0.78, def_omega=0.04, c_inf=0.14,
        prime_vector=PrimeVector(0.92, 0.93, 0.91, 0.86, 0.88),
    )
)
pool.create_branch(
    branch_id="l4_entropy_study", parent_id="thermo_l3_canon",
    caki=0.0, def_omega=0.02, c_inf=0.12,
    prime_vector=PrimeVector(0.94, 0.95, 0.94, 0.88, 0.90),
    domain="thermodynamics", layer=KnowledgeLayer.L4_USER_BRANCH,
)

agi = AGIOS(
    vocab_size=500, mce_engine=mce, knowledge_pool=pool,
    judge_worker_config=JudgeWorkerConfig(
        backend="huggingface", model_name_or_path="Qwen/Qwen2.5-0.5B", strict_live_judge=True,
    ),
    executor_backend="process", strict_live_judge=True, allow_offline_mock=False,
)
try:
    # Mode A: Simple conversation (set opendc_await_background=False for non-blocking background OpenGI + agi.flush_background())
    d_chat = agi.process_query(
        query="Why must thermodynamic entropy increase in isolated systems?",
        logits=logits, response_text="In isolated macroscopic systems, entropy increases irreversibly.",
        consilience_mode="simple_conversation", session_id="chat_1",
    )
    print(d_chat.opendc_decision.action, "worker PID:", d_chat.background_worker_pid)

    # Mode B: L4 topic turn (promotion strictly blocked until 11/11 Q_omega, L4 CAKI > 0.78, & human_signoff_present=True)
    d_l4 = agi.process_query(
        query="Why must thermodynamic entropy increase in isolated systems?",
        logits=logits, response_text="Closed-system entropy increases because accessible microstates expand overwhelmingly.",
        l4_branch_id="l4_entropy_study", consilience_mode="l4_topic",
        human_signoff_present=False, auto_promote_l4=True,
    )
    print(d_l4.opendc_decision.action, d_l4.promotion_readiness.fulfilled_count)
finally:
    agi.close()
```

Run the end-to-end CLI demo:
```bash
python demos/demo_scientific_partner_agi_os.py
```

---

## 3. Configuration & Epistemic Calibration Reference

| Parameter | Default | Type / Tag | Role |
| :--- | :---: | :---: | :--- |
| `PRIME_ORDER` | `("O","J","K","M","P")` | `[T2]` Invariant | Canonical 5-Prime index order for `Prop 1.1` & `alpha_omega` |
| `tau_bif` | `0.25` (engine) / `0.01–0.05` (strict) | `[T3/T4]` Calibration | Condition (C2) drift ceiling paired with `lambda_min(D_D) > 0` (`0.90` wall) |
| `delta_act` | `1e-4` (engine) / `1.0` (macro) | `[T2/T4]` Calibration | Operational minimum step & Vacuum Brake denominator |
| `delta_coexist` | `0.20` | `[T3/T4]` Calibration | `P-19`/`P-20` minimum branch maturity & anti-starvation floor |
| `eps_conflict` | `0.05 * lam_L` (`0.0225`) | `[T4]` Calibration | Cost-difference tie zone triggering proportional `share(i)` routing |
| `n_stalemate` | `500` (default) | `[T4]` Calibration | Consecutive conflict-zone cycles before `Theorem D` triggers |
| `tau_cov` / `eps_mercy` | `0.85` / `0.025` | `[T4]` Calibration | `Φ_comp` strict certification gates (`U_strict` & `ConsilienceRouter`) |
