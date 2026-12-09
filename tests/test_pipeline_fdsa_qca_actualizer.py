import numpy as np

from pbi.adapters.simulator import SimulatedAttentionAdapter
from pbi.core.actualizer_jax import HAS_JAX, JaxActualizerEngine
from pbi.core.actualizer_numpy import NumpyActualizerEngine
from pbi.core.fdsa import VectorizedFDSAPruner, verify_isomorphic_pullback
from pbi.core.pcm6 import PCM6Manifold
from pbi.core.pipeline import PBIPipeline, PipelineConfig, verify_ordinal_canonicality
from pbi.core.primes import D_canon
from pbi.core.qca import QuenchClusterEngine, quench_temperature_rgg


def test_fdsa_isomorphic_pullback_exactness():
    W_D = np.diag([1.25, 1.00, 0.75, 1.25, 0.75])
    W_half = np.sqrt(W_D)
    a_star = np.ones(5) / np.sqrt(5.0)
    D_D_star = W_half @ D_canon(a_star) @ W_half
    J_D = np.array(
        [[0.8, 0.1, 0.0], [0.0, 0.9, 0.2], [0.3, 0.0, 0.7], [-0.2, 0.5, 0.4], [0.4, -0.3, 0.6]]
    )
    c_D = 12.5
    B_cost_D = c_D * J_D.T @ D_D_star @ J_D
    Psi_phi = np.array([[1.1, 0.2, 0.0], [0.0, 0.95, 0.15], [-0.1, 0.0, 1.25]])
    M_phi = np.diag([1.2, 0.85, 1.1, 0.9, 1.35])
    err = verify_isomorphic_pullback(B_cost_D, D_D_star, J_D, c_D, Psi_phi, M_phi, 1.75, 18.0)
    assert err < 1e-12


def test_ordinal_canonicality_and_pipeline_modes():
    stats = verify_ordinal_canonicality(vocab_size=1200)
    assert stats["wasted_ops_fraction"] > 0.85

    sim = SimulatedAttentionAdapter(vocab_size=500, scenario="repetition_trap", semantic_targets={10, 11, 12})
    history = [200, 201, 202, 203]
    logits = sim.next_token_logits(history)

    # Sequential mode
    pipe_seq = PBIPipeline(PipelineConfig(vocab_size=500, execution_mode="sequential"))
    res_seq = pipe_seq.run(logits, query="Why is this true?", history=history, semantic_targets={10, 11, 12})
    assert res_seq.stage_order == [
        "Stage_A0_QuestionOps",
        "Stage_1_FDSA_Truncate",
        "Stage_3_Brake_Banach",
        "Stage_4_Ultrafilter_Snap",
    ]
    # Moral anti-repetition + semantic target steering should avoid picking a recent trap token
    assert res_seq.final_token not in history

    # Parallel QCA mode
    pipe_par = PBIPipeline(PipelineConfig(vocab_size=500, execution_mode="parallel", qca_clusters=4))
    res_par = pipe_par.run(logits, query="How should we solve this?", history=history, semantic_targets={10, 11, 12})
    assert "Stage_2_QCA_Parallel" in res_par.stage_order
    assert res_par.qca_result is not None
    assert res_par.qca_result.quench_temp >= 0.0

    # Coarse-to-fine QCA-first mode across K sweep
    for k_val in (4, 16, 64):
        pipe_qf = PBIPipeline(PipelineConfig(vocab_size=500, execution_mode="qca_first", qca_clusters=k_val))
        res_qf = pipe_qf.run(logits, query="Why is this true?", history=history, semantic_targets={10, 11, 12})
        assert res_qf.stage_order == [
            "Stage_A0_QuestionOps",
            "Stage_1_QCA_Coarse_Quench",
            "Stage_2_FDSA_Truncate",
            "Stage_3_Brake_Banach",
            "Stage_4_Ultrafilter_Snap",
        ]
        assert res_qf.qca_result is not None
        assert res_qf.qca_result.k_clusters == k_val
        assert res_qf.qca_result.quench_temp > 0.0
        assert res_qf.final_token not in history


def test_qca_coarse_quench_partition_counts():
    rng = np.random.default_rng(11)
    logits = rng.normal(0.0, 2.0, size=1000)
    for k_val in (4, 16, 64):
        qca = QuenchClusterEngine(K=k_val)
        qres = qca.coarse_quench_partition(logits, min_keep=16)
        assert qres.meta_logits is not None
        finite_count = int(np.sum(np.isfinite(qres.meta_logits)))
        expected = max(16, int(np.ceil(1000.0 / float(k_val))))
        assert finite_count == expected
        assert abs(qres.quench_temp - quench_temperature_rgg(1000, k_val)) < 1e-12


def test_qca_rgg_temperature_and_pcm6():
    tq = quench_temperature_rgg(N=100, K=4, A=1.0, gamma=1.0)
    assert abs(tq - np.sqrt(np.log(25.0) / (np.pi * 100.0))) < 1e-12

    qca = QuenchClusterEngine(K=3)
    logits = np.linspace(-2.0, 4.0, 60)
    qres = qca.parallel_steer_logits(logits, lambda idx, vals: {int(i): float(v) for i, v in zip(idx, vals)})
    assert len(qres.clusters) == 3

    pcm = PCM6Manifold(embed_dim=32)
    proj = pcm.project(np.ones(32) * 0.25)
    assert proj.coords_6d.shape == (6,)
    assert np.all((proj.coords_6d >= 0.0) & (proj.coords_6d <= 1.0))


def test_numpy_jax_actualizer_equivalence():
    rng = np.random.default_rng(77)
    logits = rng.normal(0.0, 1.8, size=120)
    logits[5:8] += 3.0
    np_eng = NumpyActualizerEngine(vocab_size=120, k_D=0.42)
    r_np = np_eng.steer(logits, history=[1, 2], target_tokens={5, 6, 7})

    if HAS_JAX:
        jax_eng = JaxActualizerEngine(vocab_size=120, k_D=0.42)
        r_jax = jax_eng.steer(logits, history=[1, 2], target_tokens={5, 6, 7})
        assert r_np.selected_token == r_jax.selected_token
        assert np.max(np.abs(r_np.distribution - r_jax.distribution)) < 1e-5
