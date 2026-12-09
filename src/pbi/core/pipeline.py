"""
pipeline.py — Canonical 4-Stage PBI Inference Pipeline (Theorem 4.2 Ordinal Canonicality)
========================================================================================
Enforces the non-permutable Pillar 3 Theorem 4.2 execution order:
  Stage A0 (Question Operator Q_omega)
    -> Stage 1 (FDSA Pre-Inference Truncation + Horizontal phi Anchor)
    -> [Optional Stage 2 (QCA Parallel Crystallizer)]
    -> Stage 3 (Actualizer Vacuum Brake + Banach Contraction T_M)
    -> Stage 4 (Dual-Condition Bifurcation + Principal Ultrafilter Snap v*)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Set, Tuple

import numpy as np

from pbi.core.actualizer_numpy import ActualizerStepResult, NumpyActualizerEngine
from pbi.core.fdsa import FDSAResult, VectorizedFDSAPruner
from pbi.core.qca import QCAResult, QuenchClusterEngine
from pbi.core.question_ops import QuestionOperatorParser, QuestionOperatorSpec


@dataclass
class PipelineConfig:
    vocab_size: int = 1000
    execution_mode: Literal["sequential", "parallel", "qca_first"] = "sequential"
    qca_clusters: int = 4
    delta_act: float = 1e-4
    tau_brake: float = 1.0
    tau_bif: float = 0.25
    max_iters: int = 60
    gamma_dom: float = 0.0
    n_eff: float = 1.0
    moral_gate_enabled: bool = True


@dataclass
class PipelineResult:
    final_token: int
    stage_order: List[str]
    matched_operators: List[QuestionOperatorSpec]
    theta_target: float
    domain_lens: str
    fdsa_result: FDSAResult
    qca_result: Optional[QCAResult]
    actualizer_result: ActualizerStepResult
    elapsed_ms: float
    audit_log: List[str] = field(default_factory=list)


class PBIPipeline:
    """Canonical Pillar 7 Inference Pipeline enforcing Theorem 4.2 Ordinal Canonicality."""

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.cfg = config or PipelineConfig()
        self.fdsa = VectorizedFDSAPruner(
            vocab_size=self.cfg.vocab_size,
            moral_gate_enabled=self.cfg.moral_gate_enabled,
        )
        self.qca = QuenchClusterEngine(K=self.cfg.qca_clusters)
        self.actualizer = NumpyActualizerEngine(
            vocab_size=self.cfg.vocab_size,
            delta_act=self.cfg.delta_act,
            tau_brake=self.cfg.tau_brake,
            tau_bif=self.cfg.tau_bif,
            max_iters=self.cfg.max_iters,
            gamma_dom=self.cfg.gamma_dom,
            n_eff=self.cfg.n_eff,
        )

    def run(
        self,
        logits: np.ndarray,
        query: str = "What is the verified continuation?",
        history: Optional[List[int]] = None,
        grammar_allowed: Optional[Set[int]] = None,
        semantic_targets: Optional[Set[int]] = None,
        query_omega_e: float = 0.5,
    ) -> PipelineResult:
        t0 = time.perf_counter()
        hist = history or []
        tgts = semantic_targets or set()
        stage_order: List[str] = []
        audit_log: List[str] = []

        # Stage A0: Question Operator Parsing
        ops, q_w5, theta_target, lens = QuestionOperatorParser.parse_query(query)
        stage_order.append("Stage_A0_QuestionOps")
        audit_log.append(f"A0 ops={[o.name for o in ops]} theta_target={theta_target:.4f} rad")

        qca_res: Optional[QCAResult] = None
        if self.cfg.execution_mode == "qca_first":
            # Stage 1 (QCA-First): Coarse Penrose RGG Partition -> top-(V / K) crystal slice
            qca_res = self.qca.coarse_quench_partition(
                logits=logits,
                min_keep=max(16, self.fdsa.min_active_tokens),
            )
            stage_order.append("Stage_1_QCA_Coarse_Quench")
            audit_log.append(
                f"QCA_First K={qca_res.k_clusters} T_q={qca_res.quench_temp:.6f} n_nodes={qca_res.n_nodes}"
            )

            # Stage 2 (QCA-First): FDSA Truncation + Horizontal Anchoring phi on quenched logits
            quenched_logits = qca_res.meta_logits if qca_res.meta_logits is not None else logits
            fdsa_res = self.fdsa.prune(
                logits=quenched_logits,
                query_profile=q_w5,
                history=hist,
                grammar_allowed=grammar_allowed,
                semantic_targets=tgts,
                query_omega_e=query_omega_e,
            )
            stage_order.append("Stage_2_FDSA_Truncate")
            audit_log.append(
                f"FDSA anchor={fdsa_res.anchor_domain.name} k_D={fdsa_res.k_D:.3f} "
                f"D_H={fdsa_res.D_H:.3f} active={fdsa_res.active_count}/{fdsa_res.vocab_size} "
                f"pruned={fdsa_res.pruning_ratio*100:.1f}%"
            )
            working_logits = fdsa_res.pruned_logits
        else:
            # Stage 1: FDSA Pre-Inference Truncation + Horizontal Anchoring phi
            fdsa_res = self.fdsa.prune(
                logits=logits,
                query_profile=q_w5,
                history=hist,
                grammar_allowed=grammar_allowed,
                semantic_targets=tgts,
                query_omega_e=query_omega_e,
            )
            stage_order.append("Stage_1_FDSA_Truncate")
            audit_log.append(
                f"FDSA anchor={fdsa_res.anchor_domain.name} k_D={fdsa_res.k_D:.3f} "
                f"D_H={fdsa_res.D_H:.3f} active={fdsa_res.active_count}/{fdsa_res.vocab_size} "
                f"pruned={fdsa_res.pruning_ratio*100:.1f}%"
            )

            # Optional Stage 2: QCA Parallel Cluster Crystallization
            working_logits = fdsa_res.pruned_logits
            if self.cfg.execution_mode == "parallel":
                def _cluster_fn(indices: np.ndarray, vals: np.ndarray) -> Dict[int, float]:
                    # Per-cluster Penrose quench crystallization: retain coherent top-half cluster modes
                    k_keep = min(len(vals), max(4, int(np.ceil(len(vals) * 0.5))))
                    top_order = np.argsort(-vals)[:k_keep]
                    return {int(indices[j]): float(vals[j]) for j in top_order}

                qca_res = self.qca.parallel_steer_logits(working_logits, _cluster_fn)
                if qca_res.meta_logits is not None:
                    working_logits = qca_res.meta_logits
                stage_order.append("Stage_2_QCA_Parallel")
                audit_log.append(f"QCA K={qca_res.k_clusters} T_q={qca_res.quench_temp:.6f}")

        # Stage 3 & 4: Actualizer Vacuum Brake + Banach T_M + Dual-Condition Snap
        act_res = self.actualizer.steer(
            logits=working_logits,
            history=hist,
            target_tokens=tgts,
            W_D=fdsa_res.W_D,
            k_D=fdsa_res.k_D,
        )
        stage_order.extend(["Stage_3_Brake_Banach", "Stage_4_Ultrafilter_Snap"])
        audit_log.append(
            f"Actualizer tok={act_res.selected_token} iters={act_res.iterations} "
            f"v_t={act_res.valuation_v_t:.4f} cryst={act_res.actualized}"
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PipelineResult(
            final_token=act_res.selected_token,
            stage_order=stage_order,
            matched_operators=ops,
            theta_target=theta_target,
            domain_lens=lens,
            fdsa_result=fdsa_res,
            qca_result=qca_res,
            actualizer_result=act_res,
            elapsed_ms=elapsed_ms,
            audit_log=audit_log,
        )


def verify_ordinal_canonicality(
    vocab_size: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Empirically verifies Pillar 3 Theorem 4.2 Ordinal Canonicality:
      Canonical (FDSA -> Actualizer) vs. Reversed (Actualizer -> FDSA).
    Returns wasted arithmetic work fraction and wall-clock latency ratio.
    """
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 2.0, size=vocab_size)
    tgts = set(range(10, 25))
    logits[list(tgts)] += 3.0

    # Canonical: FDSA first -> Actualizer only on active subset
    pipe = PBIPipeline(PipelineConfig(vocab_size=vocab_size, execution_mode="sequential"))
    t0 = time.perf_counter()
    res_canon = pipe.run(logits, query="Why does this follow?", semantic_targets=tgts)
    t_canon = (time.perf_counter() - t0) * 1000.0
    canon_ops = res_canon.fdsa_result.active_count * res_canon.actualizer_result.iterations

    # Reversed: Actualizer on full V -> FDSA afterwards
    act_full = NumpyActualizerEngine(vocab_size=vocab_size)
    t1 = time.perf_counter()
    res_rev = act_full.steer(logits, target_tokens=tgts)
    _ = pipe.fdsa.prune(logits, semantic_targets=tgts)
    t_rev = (time.perf_counter() - t1) * 1000.0
    rev_ops = vocab_size * res_rev.iterations

    wasted_frac = 1.0 - (canon_ops / max(1.0, float(rev_ops)))
    return {
        "vocab_size": float(vocab_size),
        "active_count": float(res_canon.fdsa_result.active_count),
        "canon_ops": float(canon_ops),
        "reversed_ops": float(rev_ops),
        "wasted_ops_fraction": float(wasted_frac),
        "canon_ms": float(t_canon),
        "reversed_ms": float(t_rev),
    }
