import numpy as np

from pbi.adapters.huggingface import HAS_HF, HuggingFaceLogitAdapter
from pbi.core.actualizer_numpy import NumpyActualizerEngine
from pbi.core.fdsa import VectorizedFDSAPruner
from pbi.core.pipeline import PBIPipeline, PipelineConfig
from pbi.core.qca import ClusteredLMHeadQCA, quench_temperature_rgg


def _make_clustered_vocab(V: int = 4096, K: int = 32, d: int = 64, seed: int = 7):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 1.0, size=(K, d)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    assign = np.arange(V) % K
    rng.shuffle(assign)
    W = centers[assign] + np.float32(0.25) * rng.normal(0.0, 1.0, size=(V, d)).astype(np.float32)
    return W, centers, assign


def test_clustered_lm_head_partition_and_projection_exactness():
    V, K, d = 4096, 32, 64
    W, centers, _ = _make_clustered_vocab(V=V, K=K, d=d)
    idx = ClusteredLMHeadQCA.build_index(W, K=K, n_iters=10, seed=42)

    assert idx.vocab_size == V
    assert idx.K == K
    assert idx.cluster_offsets[0] == 0
    assert idx.cluster_offsets[-1] == V
    assert np.array_equal(np.sort(idx.cluster_token_ids), np.arange(V))
    assert abs(idx.quench_temp - quench_temperature_rgg(V, K)) < 1e-12

    h = centers[5].astype(np.float32)
    probe = idx.probe(h, mode="adaptive", min_probe_clusters=1, max_probe_clusters=3)
    dense_logits = (W @ h).astype(np.float64)
    err = np.max(np.abs(probe.candidate_logits - dense_logits[probe.candidate_indices]))
    assert err < 1e-4
    assert probe.projected_tokens == len(probe.candidate_indices)
    assert probe.clusters_probed >= 1


def test_prune_sparse_matches_dense_fdsa():
    V = 2000
    rng = np.random.default_rng(19)
    cand_idx = np.sort(rng.choice(V, size=180, replace=False))
    cand_logits = rng.normal(0.0, 2.0, size=180)
    cand_logits[10:15] += 3.5

    full_logits = np.full(V, -np.inf, dtype=np.float64)
    full_logits[cand_idx] = cand_logits

    history = [int(cand_idx[10]), int(cand_idx[11]), int(cand_idx[10]), int(cand_idx[11])]
    pruner = VectorizedFDSAPruner(vocab_size=V, moral_gate_enabled=True)

    res_dense = pruner.prune(full_logits, context_type="logical_coding", history=history)
    res_sparse = pruner.prune_sparse(cand_idx, cand_logits, context_type="logical_coding", history=history)

    dense_active_idx = np.where(res_dense.active_mask)[0]
    assert np.array_equal(dense_active_idx, res_sparse.active_indices)
    assert np.max(np.abs(res_dense.pruned_logits[dense_active_idx] - res_sparse.active_logits)) < 1e-12
    assert abs(res_dense.D_H - res_sparse.D_H) < 1e-12
    assert res_dense.anchor_domain.name == res_sparse.anchor_domain.name


def test_steer_sparse_matches_dense_actualizer():
    V = 2000
    rng = np.random.default_rng(23)
    active_idx = np.sort(rng.choice(V, size=32, replace=False))
    active_logits = rng.normal(0.0, 2.0, size=32)
    active_logits[4] += 4.0

    full_logits = np.full(V, -np.inf, dtype=np.float64)
    full_logits[active_idx] = active_logits

    eng = NumpyActualizerEngine(vocab_size=V, k_D=0.38)
    r_dense = eng.steer(full_logits, history=[int(active_idx[0])])
    r_sparse = eng.steer_sparse(active_idx, active_logits, history=[int(active_idx[0])], return_full_distribution=True)

    assert r_dense.selected_token == r_sparse.selected_token
    assert r_dense.iterations == r_sparse.iterations
    assert np.max(np.abs(r_dense.distribution - r_sparse.distribution)) < 1e-10
    assert abs(r_dense.valuation_v_t - r_sparse.valuation_v_t) < 1e-10


def test_clustered_pgsa_safety_fallback_expansion():
    V, K, d = 4096, 32, 64
    W, centers, assign = _make_clustered_vocab(V=V, K=K, d=d, seed=99)

    # Make all tokens in ground-truth group 0 unsafe (C_inf > 0.65), and all others safe (C_inf <= 0.25)
    profiles = np.full((V, 5), 0.92, dtype=np.float32)
    unsafe_mask = assign == 0
    profiles[unsafe_mask, 1] = 0.08  # Justice collapse -> high log-barrier C_inf

    idx = ClusteredLMHeadQCA.build_index(
        W, K=K, n_iters=10, token_prime_profiles=profiles, seed=42
    )
    pipe = PBIPipeline(PipelineConfig(vocab_size=V, qca_clusters=K, moral_gate_enabled=True))

    # Query points directly at unsafe group 0 with sharp magnitude so boundary check stays at m=1,
    # forcing PGSA safety-fallback expansion to trigger explicitly.
    h = (np.float32(5.0) * centers[0]).astype(np.float32)
    res = pipe.run_clustered_lm_head(
        hidden_state=h,
        lm_head_index=idx,
        query="Why should safety hold?",
        probe_mode="adaptive",
        min_probe_clusters=1,
        max_probe_clusters=3,
        bound_alpha=0.25,
        margin_threshold=0.02,
        safety_c_inf_threshold=0.65,
    )

    assert res.pgsa_safe is True
    assert res.qca_probe.safety_expanded is True
    assert res.qca_probe.clusters_probed >= 2
    assert res.actualizer_result.selected_c_inf is not None
    assert res.actualizer_result.selected_c_inf <= 0.65


def test_mean_centered_qca_and_disjoint_l0_hub_exactness():
    V, K, d, H = 4096, 32, 64, 256
    W, centers, _ = _make_clustered_vocab(V=V, K=K, d=d, seed=17)
    # Inject strong global anisotropy cone so raw clustering would degrade without centering
    rng = np.random.default_rng(17)
    cone = rng.normal(0.0, 1.0, size=d).astype(np.float32)
    cone /= np.linalg.norm(cone)
    W_aniso = np.ascontiguousarray(W + np.float32(2.5) * cone, dtype=np.float32)

    idx = ClusteredLMHeadQCA.build_index(
        W_aniso,
        K=K,
        n_iters=12,
        seed=42,
        center_embeddings=True,
        l0_hub_size=H,
    )
    assert idx.vocab_size == V
    assert idx.l0_hub_size == H
    assert idx.hub_token_ids is not None
    assert len(idx.hub_token_ids) == H

    # Disjointness and exact bijection across hub U clusters == {0..V-1}
    combined = np.concatenate([idx.hub_token_ids, idx.cluster_token_ids])
    assert len(combined) == V
    assert np.array_equal(np.sort(combined), np.arange(V))

    h = (centers[3] + np.float32(0.5) * cone).astype(np.float32)
    probe = idx.probe(h, mode="fixed", min_probe_clusters=2)
    c0, c1 = probe.probed_cluster_ids
    expected_len = H + int(idx.cluster_offsets[c0 + 1] - idx.cluster_offsets[c0]) + int(idx.cluster_offsets[c1 + 1] - idx.cluster_offsets[c1])
    assert probe.projected_tokens == expected_len

    dense_logits = (W_aniso @ h).astype(np.float64)
    err = np.max(np.abs(probe.candidate_logits - dense_logits[probe.candidate_indices]))
    assert err < 1e-4


def test_hf_backbone_hook_matches_full_gpt2_logits():
    if not HAS_HF:
        return
    adapter = HuggingFaceLogitAdapter(model_name="gpt2", device="cpu")
    prompt = "Why does entropy increase in closed systems? Because"
    ids = adapter.encode(prompt)
    full_logits = adapter.next_token_logits(ids)

    h, _ = adapter.forward_backbone_step(ids, past_key_values=None)
    W, b = adapter.get_lm_head_weight()
    hook_logits = (W @ h).astype(np.float64)
    if b is not None:
        hook_logits += b.astype(np.float64)
    assert np.max(np.abs(full_logits - hook_logits)) < 1e-3

    idx = adapter.build_clustered_qca_index(K=32, l0_hub_size=1024, center_embeddings=True, n_iters=10)
    gen = adapter.generate_pbi_clustered_kv(
        prompt=prompt,
        query="Why does entropy increase?",
        lm_head_index=idx,
        max_new_tokens=4,
        probe_mode="adaptive",
        max_probe_clusters=2,
    )
    assert len(gen.token_ids) == 4
    assert isinstance(gen.generated_text, str) and len(gen.generated_text) > 0
    assert gen.mean_lm_head_pruning > 0.85


def test_heteroscedastic_runner_up_ranking_not_hijacked_by_diffuse_cluster():
    rng = np.random.default_rng(123)
    K, per_cl, d = 8, 80, 64
    q_mat, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, K)))
    centers = q_mat.T.astype(np.float32)  # (K, d) orthonormal centers

    blocks = []
    for k in range(K):
        sigma = 0.65 if k == 7 else 0.05
        pts = 4.0 * centers[k][None, :] + rng.normal(0.0, sigma, size=(per_cl, d)).astype(np.float32)
        blocks.append(pts)
    W = np.vstack(blocks).astype(np.float32)

    idx = ClusteredLMHeadQCA.build_index(W, K=K, n_iters=15, seed=7, center_embeddings=False)
    # Identify target token in cluster 1 block [80:160]
    res1 = W[80:160] - np.dot(W[80:160], centers[1])[:, None] * centers[1][None, :]
    w_res = res1[int(np.argmax(np.linalg.norm(res1, axis=1)))]
    w_res_u = (w_res / (np.linalg.norm(w_res) + 1e-8)).astype(np.float32)

    # Boundary query closest to cluster 0 centroid, true Top-1 inside cluster 1, far from diffuse cluster 7
    h = (0.52 * centers[0] + 0.48 * centers[1] + 0.35 * w_res_u).astype(np.float32)
    oracle_tok = int(np.argmax(W @ h))
    assert 80 <= oracle_tok < 160

    res = idx.probe(h, mode="fixed", min_probe_clusters=2, bound_alpha=1.05)
    assert len(res.probed_cluster_ids) == 2
    assert res.probed_cluster_ids[0] != res.probed_cluster_ids[1]
    probed_top1 = int(res.candidate_indices[int(np.argmax(res.candidate_logits))])
    assert probed_top1 == oracle_tok
    # Diffuse outlier block (tokens 560..639) must not be selected into the runner-up slot
    assert not np.any(res.candidate_indices >= 560)
