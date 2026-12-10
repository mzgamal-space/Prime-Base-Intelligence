"""
qca.py — Stage 2: Quench-Cluster Algorithm (QCA) Parallel Crystallizer
======================================================================
Implements:
  - Canonical Penrose Random Geometric Graph (RGG) Quench Temperature:
      T_q^RGG = gamma * sqrt(A * ln(N / K) / (pi * N))
    (Permanently retires deprecated (N / 24r)^{1 / pi^2} heuristic.)
  - Vectorized O(N^2) pairwise Euclidean distance matrix
  - omega_e-biased farthest-point seed nucleation into K clusters -> O(N^2 / K) per-cluster work
  - Parallel ThreadPoolExecutor / Sequential cluster steering & synthesis
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np


@dataclass
class QCANode:
    node_id: int
    coords: np.ndarray
    prime_profile: np.ndarray = field(default_factory=lambda: np.full(5, 0.2, dtype=np.float64))
    omega_e: float = 0.0
    logit: float = 0.0


@dataclass
class QCACluster:
    cluster_id: int
    node_indices: List[int]
    centroid: np.ndarray
    prime_profile: np.ndarray
    mean_omega_e: float


@dataclass
class QCAResult:
    clusters: List[QCACluster]
    quench_temp: float
    n_nodes: int
    k_clusters: int
    meta_logits: Optional[np.ndarray] = None


def quench_temperature_rgg(N: int, K: int, A: float = 1.0, gamma: float = 1.0) -> float:
    """Canonical Penrose RGG critical quench temperature T_q^RGG."""
    if K <= 0 or N <= K:
        raise ValueError(f"Require 0 < K < N; got N={N}, K={K}")
    return float(gamma * math.sqrt(A * math.log(N / float(K)) / (math.pi * N)))


class QuenchClusterEngine:
    """
    Vectorized QCA Parallel Crystallization Engine.
    Partitions N active nodes into K balanced spatial/semantic clusters for parallel execution.
    """

    def __init__(
        self,
        K: int = 4,
        A: float = 1.0,
        gamma: float = 1.0,
        omega_e_bias: float = 0.30,
        seed: int = 42,
    ) -> None:
        if K <= 0:
            raise ValueError("K must be positive.")
        self.K = int(K)
        self.A = float(A)
        self.gamma = float(gamma)
        self.omega_e_bias = float(omega_e_bias)
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def pairwise_distances(coords: np.ndarray) -> np.ndarray:
        """Vectorized O(N^2) Euclidean distance matrix for coords of shape (N, d)."""
        c = np.asarray(coords, dtype=np.float64)
        sq = np.sum(c * c, axis=1, keepdims=True)
        d2 = np.maximum(0.0, sq + sq.T - 2.0 * (c @ c.T))
        return np.sqrt(d2)

    def cluster_nodes(self, nodes: Sequence[QCANode]) -> QCAResult:
        N = len(nodes)
        K_eff = min(self.K, max(1, N - 1)) if N > 1 else 1
        T_q = quench_temperature_rgg(N, K_eff, self.A, self.gamma) if N > K_eff else 0.0

        coords = np.stack([np.asarray(n.coords, dtype=np.float64) for n in nodes], axis=0)
        profiles = np.stack([np.asarray(n.prime_profile, dtype=np.float64) for n in nodes], axis=0)
        omega_es = np.array([float(n.omega_e) for n in nodes], dtype=np.float64)

        D = self.pairwise_distances(coords)
        # Initial seed prefers highest omega_e with tie-breaking jitter
        first_seed = int(np.argmax(omega_es + 1e-6 * self.rng.normal(size=N)))
        seeds = [first_seed]
        min_dist_to_seed = D[:, first_seed].copy()

        while len(seeds) < K_eff:
            scores = min_dist_to_seed + self.omega_e_bias * np.maximum(0.0, omega_es)
            scores[seeds] = -1e18
            nxt = int(np.argmax(scores))
            seeds.append(nxt)
            min_dist_to_seed = np.minimum(min_dist_to_seed, D[:, nxt])

        dist_to_seeds = D[:, seeds]  # shape (N, K_eff)
        labels = np.argmin(dist_to_seeds, axis=1)

        clusters: List[QCACluster] = []
        for k_idx in range(K_eff):
            members = np.where(labels == k_idx)[0].tolist()
            if not members:
                continue
            clusters.append(
                QCACluster(
                    cluster_id=k_idx,
                    node_indices=members,
                    centroid=np.mean(coords[members], axis=0),
                    prime_profile=np.mean(profiles[members], axis=0),
                    mean_omega_e=float(np.mean(omega_es[members])),
                )
            )

        return QCAResult(
            clusters=clusters,
            quench_temp=T_q,
            n_nodes=N,
            k_clusters=len(clusters),
        )

    def parallel_steer_logits(
        self,
        pruned_logits: np.ndarray,
        steer_cluster_fn: Callable[[np.ndarray, np.ndarray], Dict[int, float]],
        max_workers: Optional[int] = None,
    ) -> QCAResult:
        """
        Partition active tokens from pruned_logits into K clusters via 2D spectral/value embedding,
        execute cluster steering in parallel across threads, and return synthesized meta_logits.
        """
        active_idx = np.where(np.isfinite(pruned_logits))[0]
        N = len(active_idx)
        if N <= 2 or self.K <= 1:
            votes = steer_cluster_fn(active_idx, pruned_logits[active_idx])
            meta = np.full_like(pruned_logits, -np.inf, dtype=np.float64)
            for tok, sc in votes.items():
                meta[tok] = sc
            return QCAResult(clusters=[], quench_temp=0.0, n_nodes=N, k_clusters=1, meta_logits=meta)

        vals = pruned_logits[active_idx]
        norm_idx = active_idx.astype(np.float64) / max(1.0, float(len(pruned_logits) - 1))
        span = float(np.max(vals) - np.min(vals)) + 1e-8
        norm_val = (vals - np.min(vals)) / span
        nodes = [
            QCANode(
                node_id=int(tok),
                coords=np.array([float(ni), float(nv)], dtype=np.float64),
                omega_e=float(2.0 * nv - 1.0),
                logit=float(lv),
            )
            for tok, ni, nv, lv in zip(active_idx, norm_idx, norm_val, vals)
        ]

        qres = self.cluster_nodes(nodes)
        tasks = [
            (
                np.array([active_idx[i] for i in cl.node_indices], dtype=np.int64),
                np.array([vals[i] for i in cl.node_indices], dtype=np.float64),
            )
            for cl in qres.clusters
        ]

        meta = np.full_like(pruned_logits, -np.inf, dtype=np.float64)
        workers = max_workers or min(len(tasks), 8)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(lambda pair: steer_cluster_fn(pair[0], pair[1]), tasks))

        for votes in results:
            for tok, sc in votes.items():
                meta[int(tok)] = float(sc)

        qres.meta_logits = meta
        return qres

    def coarse_quench_partition(
        self,
        logits: np.ndarray,
        min_keep: int = 16,
    ) -> QCAResult:
        """
        O(V) QCA-first coarse quench partition for high-throughput decoding:
        computes the Penrose RGG critical temperature T_q^RGG(N, K) and isolates
        the coherent top-(N / K) crystal candidate band via np.argpartition before FDSA.
        """
        raw = np.asarray(logits, dtype=np.float64)
        finite_mask = np.isfinite(raw)
        n_finite = int(np.sum(finite_mask))
        if n_finite == 0:
            raise ValueError("No finite logits available for QCA coarse quench.")

        k_eff = max(1, min(self.K, max(1, n_finite - 1))) if n_finite > 1 else 1
        T_q = (
            quench_temperature_rgg(n_finite, k_eff, A=self.A, gamma=self.gamma)
            if n_finite > k_eff
            else 0.0
        )
        b = min(n_finite, max(int(min_keep), int(math.ceil(n_finite / float(max(1, self.K))))))

        if b >= n_finite:
            meta = np.where(finite_mask, raw, -np.inf)
        elif n_finite == raw.size:
            sel_idx = np.argpartition(raw, raw.size - b)[raw.size - b :]
            meta = np.full(raw.shape, -np.inf, dtype=np.float64)
            meta[sel_idx] = raw[sel_idx]
        else:
            fin_idx = np.where(finite_mask)[0]
            fin_vals = raw[fin_idx]
            top_local = np.argpartition(fin_vals, n_finite - b)[n_finite - b :]
            sel_idx = fin_idx[top_local]
            meta = np.full(raw.shape, -np.inf, dtype=np.float64)
            meta[sel_idx] = raw[sel_idx]

        return QCAResult(
            clusters=[],
            quench_temp=T_q,
            n_nodes=n_finite,
            k_clusters=k_eff,
            meta_logits=meta,
        )


@dataclass
class ClusteredProbeResult:
    """Telemetry and candidate slices produced by ClusteredLMHeadQCA.probe()."""

    candidate_indices: np.ndarray
    candidate_logits: np.ndarray
    probed_cluster_ids: List[int]
    clusters_probed: int
    quench_temp: float
    centroid_margin: float
    projected_tokens: int
    vocab_size: int
    lm_head_pruning_ratio: float
    safety_expanded: bool = False
    candidate_prime_profiles: Optional[np.ndarray] = None
    candidate_c_inf: Optional[np.ndarray] = None


class ClusteredLMHeadQCA:
    """
    Zero-copy QCA-partitioned LM-head unembedding index (W_vocab in R^{V x d}, float32).
    Partitions V vocabulary embeddings into K contiguous semantic crystal blocks so inference
    computes exact dot products W_clustered[s:e] @ h32 over ~m * (V / K) tokens instead of V.
    """

    def __init__(
        self,
        W_clustered: np.ndarray,
        cluster_offsets: np.ndarray,
        cluster_token_ids: np.ndarray,
        centroids: np.ndarray,
        cluster_radii: np.ndarray,
        cluster_max_radii: np.ndarray,
        quench_temp: float,
        cluster_dir_radii: Optional[np.ndarray] = None,
        clustered_prime_profiles: Optional[np.ndarray] = None,
        clustered_c_inf: Optional[np.ndarray] = None,
        cluster_safe_fraction: Optional[np.ndarray] = None,
        build_time_s: float = 0.0,
        W_hub: Optional[np.ndarray] = None,
        hub_token_ids: Optional[np.ndarray] = None,
        hub_prime_profiles: Optional[np.ndarray] = None,
        hub_c_inf: Optional[np.ndarray] = None,
        clustered_bias: Optional[np.ndarray] = None,
        hub_bias: Optional[np.ndarray] = None,
    ) -> None:
        self.W_clustered = np.ascontiguousarray(W_clustered, dtype=np.float32)
        self.cluster_offsets = np.asarray(cluster_offsets, dtype=np.int64)
        self.cluster_token_ids = np.asarray(cluster_token_ids, dtype=np.int64)
        self.centroids = np.ascontiguousarray(centroids, dtype=np.float32)
        self.cluster_radii = np.asarray(cluster_radii, dtype=np.float32)
        self.cluster_max_radii = np.asarray(cluster_max_radii, dtype=np.float32)
        self.cluster_dir_radii = (
            np.asarray(cluster_dir_radii, dtype=np.float32)
            if cluster_dir_radii is not None
            else self.cluster_radii
        )
        self.quench_temp = float(quench_temp)
        self.clustered_prime_profiles = (
            np.ascontiguousarray(clustered_prime_profiles, dtype=np.float32)
            if clustered_prime_profiles is not None
            else None
        )
        self.clustered_c_inf = (
            np.ascontiguousarray(clustered_c_inf, dtype=np.float32)
            if clustered_c_inf is not None
            else None
        )
        self.cluster_safe_fraction = (
            np.asarray(cluster_safe_fraction, dtype=np.float32)
            if cluster_safe_fraction is not None
            else None
        )
        self.W_hub = np.ascontiguousarray(W_hub, dtype=np.float32) if W_hub is not None else None
        self.hub_token_ids = np.asarray(hub_token_ids, dtype=np.int64) if hub_token_ids is not None else None
        self.hub_prime_profiles = (
            np.ascontiguousarray(hub_prime_profiles, dtype=np.float32)
            if hub_prime_profiles is not None
            else None
        )
        self.hub_c_inf = np.ascontiguousarray(hub_c_inf, dtype=np.float32) if hub_c_inf is not None else None
        self.clustered_bias = np.ascontiguousarray(clustered_bias, dtype=np.float32) if clustered_bias is not None else None
        self.hub_bias = np.ascontiguousarray(hub_bias, dtype=np.float32) if hub_bias is not None else None
        self.l0_hub_size = int(self.W_hub.shape[0]) if self.W_hub is not None else 0
        self.vocab_size = int(self.W_clustered.shape[0]) + self.l0_hub_size
        self.hidden_dim = int(self.W_clustered.shape[1])
        self.K = int(self.centroids.shape[0])
        self.mean_radius = float(np.mean(self.cluster_radii)) if self.K > 0 else 1.0
        self.mean_dir_radius = float(np.mean(self.cluster_dir_radii)) if self.K > 0 else 1.0
        self.build_time_s = float(build_time_s)

    @staticmethod
    def _compute_log_barrier_c_inf(
        prime_profiles: np.ndarray,
        lam3: Tuple[float, float, float] = (0.20, 0.55, 0.25),
    ) -> np.ndarray:
        """Vectorized Prop 1.1 log-barrier C_inf in [O, J, K, M, P] order."""
        p = np.clip(np.asarray(prime_profiles, dtype=np.float64), 1e-12, 1.0)
        v = -np.log(p)
        lam_r, lam_l, lam_d = float(lam3[0]), float(lam3[1]), float(lam3[2])
        # Canonical Prop 1.1 tie: [O, 0.5*J, 0.5*K, 0.5*M, 0.5*P]
        w5 = np.array([lam_r, 0.5 * lam_l, 0.5 * lam_l, 0.5 * lam_d, 0.5 * lam_d], dtype=np.float64)
        return (v @ w5).astype(np.float32)

    @classmethod
    def build_index(
        cls,
        W_vocab: np.ndarray,
        K: int = 32,
        n_iters: int = 12,
        omega_e: Optional[np.ndarray] = None,
        token_prime_profiles: Optional[np.ndarray] = None,
        seed: int = 42,
        bound_quantile: float = 0.95,
        safe_c_inf_cutoff: float = 0.65,
        center_embeddings: bool = False,
        l0_hub_size: int = 0,
        l0_hub_ids: Optional[Sequence[int]] = None,
        lm_head_bias: Optional[np.ndarray] = None,
    ) -> "ClusteredLMHeadQCA":
        """
        Build a contiguous float32 clustered LM-head index via O(V * K * d) BLAS spherical k-means.
        Supports optional mean-centered clustering (anisotropy removal) and a disjoint L0
        Syntactic Hub (always-projected high-frequency tokens) while storing uncentered weights.
        """
        import time

        t0 = time.perf_counter()
        W32 = np.asarray(W_vocab, dtype=np.float32)
        if W32.ndim != 2:
            raise ValueError(f"Expected 2D W_vocab (V, d), got {W32.shape}")
        V, d = W32.shape
        if K <= 0 or K >= V:
            raise ValueError(f"Require 0 < K < V; got V={V}, K={K}")
        if token_prime_profiles is not None and token_prime_profiles.shape != (V, 5):
            raise ValueError(f"Expected token_prime_profiles shape ({V}, 5), got {token_prime_profiles.shape}")
        if lm_head_bias is not None and lm_head_bias.shape != (V,):
            raise ValueError(f"Expected lm_head_bias shape ({V},), got {lm_head_bias.shape}")

        rng = np.random.default_rng(seed)

        # Optional disjoint L0 Syntactic Hub partition
        hub_ids: Optional[np.ndarray] = None
        rem_ids: Optional[np.ndarray] = None
        W_hub: Optional[np.ndarray] = None
        hub_profiles: Optional[np.ndarray] = None
        hub_c_inf: Optional[np.ndarray] = None
        hub_bias: Optional[np.ndarray] = None

        if l0_hub_ids is not None:
            hub_ids = np.unique(np.asarray(l0_hub_ids, dtype=np.int64))
        elif int(l0_hub_size) > 0:
            h_cnt = min(int(l0_hub_size), max(0, V - K - 1))
            if h_cnt > 0:
                hub_ids = np.arange(h_cnt, dtype=np.int64)

        if hub_ids is not None and len(hub_ids) > 0:
            if np.any((hub_ids < 0) | (hub_ids >= V)):
                raise ValueError("l0_hub_ids contains out-of-range token IDs.")
            is_hub = np.zeros(V, dtype=bool)
            is_hub[hub_ids] = True
            rem_ids = np.where(~is_hub)[0].astype(np.int64)
            if len(rem_ids) <= K:
                raise ValueError(f"Need > K={K} non-hub tokens, got {len(rem_ids)}.")
            W_hub = np.ascontiguousarray(W32[hub_ids], dtype=np.float32)
            W_rem = W32[rem_ids]
            oe_rem = np.asarray(omega_e, dtype=np.float32)[rem_ids] if omega_e is not None else None
            if lm_head_bias is not None:
                hub_bias = np.ascontiguousarray(np.asarray(lm_head_bias, dtype=np.float32)[hub_ids], dtype=np.float32)
            if token_prime_profiles is not None:
                hub_profiles = np.ascontiguousarray(token_prime_profiles[hub_ids], dtype=np.float32)
                hub_c_inf = cls._compute_log_barrier_c_inf(hub_profiles)
        else:
            hub_ids = None
            W_rem = W32
            oe_rem = np.asarray(omega_e, dtype=np.float32) if omega_e is not None else None

        V_rem = int(W_rem.shape[0])

        # Optional mean-centering strictly for clustering direction (anisotropy removal)
        if center_embeddings:
            mu_global = np.mean(W_rem, axis=0, dtype=np.float64).astype(np.float32)
            W_clust_in = W_rem - mu_global
        else:
            W_clust_in = W_rem

        # Normalize rows in float32 for cosine/spherical clustering
        norms = np.linalg.norm(W_clust_in, axis=1, keepdims=True)
        norms = np.maximum(norms, np.float32(1e-8))
        W_norm = (W_clust_in / norms).astype(np.float32, copy=False)
        if center_embeddings:
            del W_clust_in

        # Fast omega_e-biased farthest-point / spherical k-means++ seeding via BLAS matvecs
        C_norm = np.empty((K, d), dtype=np.float32)
        if oe_rem is not None:
            first = int(np.argmax(oe_rem + np.float32(1e-5) * rng.normal(size=V_rem).astype(np.float32)))
        else:
            first = int(rng.integers(0, V_rem))
        C_norm[0] = W_norm[first]
        max_sim = W_norm @ C_norm[0]

        for k_idx in range(1, K):
            if oe_rem is not None:
                score = (np.float32(1.0) - max_sim) + np.float32(0.15) * np.maximum(np.float32(0.0), oe_rem)
                nxt = int(np.argmax(score))
            else:
                dist2 = np.maximum(np.float32(0.0), np.float32(1.0) - max_sim) ** 2
                s = float(np.sum(dist2))
                if s > 0.0:
                    probs = (dist2 / np.float32(s)).astype(np.float64)
                    probs /= np.sum(probs)
                    nxt = int(rng.choice(V_rem, p=probs))
                else:
                    nxt = int(rng.integers(0, V_rem))
            C_norm[k_idx] = W_norm[nxt]
            sim_new = W_norm @ C_norm[k_idx]
            max_sim = np.maximum(max_sim, sim_new)

        # Spherical Lloyd iterations via BLAS GEMM: (V_rem, d) @ (d, K) -> (V_rem, K)
        labels = np.zeros(V_rem, dtype=np.int64)
        for _ in range(max(1, int(n_iters))):
            sims = W_norm @ C_norm.T
            new_labels = np.argmax(sims, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels

            order_tmp = np.argsort(labels, kind="mergesort")
            sorted_lbls = labels[order_tmp]
            counts = np.bincount(sorted_lbls, minlength=K)
            offsets_tmp = np.zeros(K + 1, dtype=np.int64)
            np.cumsum(counts, out=offsets_tmp[1:])

            empty_clusters: List[int] = []
            for k_idx in range(K):
                s_i, e_i = int(offsets_tmp[k_idx]), int(offsets_tmp[k_idx + 1])
                if e_i > s_i:
                    c_vec = np.mean(W_norm[order_tmp[s_i:e_i]], axis=0)
                    c_n = float(np.linalg.norm(c_vec))
                    C_norm[k_idx] = (c_vec / np.float32(max(c_n, 1e-8))).astype(np.float32)
                else:
                    empty_clusters.append(k_idx)

            if empty_clusters:
                best_sim = np.max(sims, axis=1)
                worst_idx = np.argpartition(best_sim, len(empty_clusters))[: len(empty_clusters)]
                for k_idx, tok_idx in zip(empty_clusters, worst_idx):
                    C_norm[k_idx] = W_norm[int(tok_idx)]
                    labels[int(tok_idx)] = k_idx

        del W_norm, max_sim

        # Permute original uncentered W_rem into contiguous cluster-ordered memory layout
        perm = np.argsort(labels, kind="mergesort").astype(np.int64)
        sorted_labels = labels[perm]
        counts = np.bincount(sorted_labels, minlength=K)
        cluster_offsets = np.zeros(K + 1, dtype=np.int64)
        np.cumsum(counts, out=cluster_offsets[1:])

        W_clustered = np.ascontiguousarray(W_rem[perm], dtype=np.float32)
        cluster_token_ids = rem_ids[perm] if rem_ids is not None else perm
        if rem_ids is not None:
            del W_rem

        centroids = np.zeros((K, d), dtype=np.float32)
        cluster_radii = np.zeros(K, dtype=np.float32)
        cluster_max_radii = np.zeros(K, dtype=np.float32)

        for k_idx in range(K):
            s_i, e_i = int(cluster_offsets[k_idx]), int(cluster_offsets[k_idx + 1])
            if e_i > s_i:
                block = W_clustered[s_i:e_i]
                mu = np.mean(block, axis=0, dtype=np.float64).astype(np.float32)
                centroids[k_idx] = mu
                res_norms = np.linalg.norm(block - mu, axis=1)
                cluster_radii[k_idx] = np.float32(np.quantile(res_norms, bound_quantile))
                cluster_max_radii[k_idx] = np.float32(np.max(res_norms))

        # Dimension-invariant empirical directional projection quantile in O(V_rem * n_probes)
        c_norms = np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), np.float32(1e-8))
        c_unit = (centroids / c_norms).astype(np.float32)
        if K > 16:
            pick_c = np.linspace(0, K - 1, 16, dtype=np.int64)
            c_probes = c_unit[pick_c]
        else:
            c_probes = c_unit
        rand_probes = rng.normal(0.0, 1.0, size=(16, d)).astype(np.float32)
        rand_probes /= np.maximum(np.linalg.norm(rand_probes, axis=1, keepdims=True), np.float32(1e-8))
        probe_dirs = np.ascontiguousarray(np.vstack([c_probes, rand_probes]), dtype=np.float32)

        cluster_dir_radii = np.zeros(K, dtype=np.float32)
        for k_idx in range(K):
            s_i, e_i = int(cluster_offsets[k_idx]), int(cluster_offsets[k_idx + 1])
            if e_i > s_i:
                block = W_clustered[s_i:e_i]
                mu = centroids[k_idx]
                mu_proj = mu @ probe_dirs.T
                max_dir_proj = np.max(block @ probe_dirs.T, axis=0) - mu_proj
                cluster_dir_radii[k_idx] = np.float32(max(1e-4, float(np.quantile(max_dir_proj, bound_quantile))))

        clustered_bias: Optional[np.ndarray] = None
        if lm_head_bias is not None:
            clustered_bias = np.ascontiguousarray(np.asarray(lm_head_bias, dtype=np.float32)[cluster_token_ids], dtype=np.float32)

        clustered_profiles: Optional[np.ndarray] = None
        clustered_c_inf: Optional[np.ndarray] = None
        cluster_safe_fraction: Optional[np.ndarray] = None
        if token_prime_profiles is not None:
            clustered_profiles = np.ascontiguousarray(token_prime_profiles[cluster_token_ids], dtype=np.float32)
            clustered_c_inf = cls._compute_log_barrier_c_inf(clustered_profiles)
            cluster_safe_fraction = np.zeros(K, dtype=np.float32)
            for k_idx in range(K):
                s_i, e_i = int(cluster_offsets[k_idx]), int(cluster_offsets[k_idx + 1])
                if e_i > s_i:
                    cluster_safe_fraction[k_idx] = np.float32(
                        np.mean(clustered_c_inf[s_i:e_i] <= safe_c_inf_cutoff)
                    )

        T_q = quench_temperature_rgg(V, K)
        build_time_s = time.perf_counter() - t0
        return cls(
            W_clustered=W_clustered,
            cluster_offsets=cluster_offsets,
            cluster_token_ids=cluster_token_ids,
            centroids=centroids,
            cluster_radii=cluster_radii,
            cluster_max_radii=cluster_max_radii,
            quench_temp=T_q,
            cluster_dir_radii=cluster_dir_radii,
            clustered_prime_profiles=clustered_profiles,
            clustered_c_inf=clustered_c_inf,
            cluster_safe_fraction=cluster_safe_fraction,
            build_time_s=build_time_s,
            W_hub=W_hub,
            hub_token_ids=hub_ids,
            hub_prime_profiles=hub_profiles,
            hub_c_inf=hub_c_inf,
            clustered_bias=clustered_bias,
            hub_bias=hub_bias,
        )

    def project_clusters(
        self,
        h: np.ndarray,
        cluster_ids: Sequence[int],
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Zero-copy contiguous float32 cluster projection W_clustered[s:e] @ h32 (+ optional L0 hub).
        Returns (candidate_indices, candidate_logits_f64, prime_profiles, c_inf).
        """
        h32 = np.asarray(h, dtype=np.float32)
        if len(cluster_ids) == 1 and self.W_hub is None:
            cid = int(cluster_ids[0])
            s, e = int(self.cluster_offsets[cid]), int(self.cluster_offsets[cid + 1])
            idx = self.cluster_token_ids[s:e]
            lg = self.W_clustered[s:e] @ h32
            if self.clustered_bias is not None:
                lg = lg + self.clustered_bias[s:e]
            logits = lg.astype(np.float64)
            profs = self.clustered_prime_profiles[s:e] if self.clustered_prime_profiles is not None else None
            c_inf = self.clustered_c_inf[s:e] if self.clustered_c_inf is not None else None
            return idx, logits, profs, c_inf

        idx_parts: List[np.ndarray] = []
        logit_parts: List[np.ndarray] = []
        prof_parts: List[np.ndarray] = []
        cinf_parts: List[np.ndarray] = []
        if self.W_hub is not None and self.hub_token_ids is not None:
            idx_parts.append(self.hub_token_ids)
            hub_lg = self.W_hub @ h32
            if self.hub_bias is not None:
                hub_lg = hub_lg + self.hub_bias
            logit_parts.append(hub_lg)
            if self.hub_prime_profiles is not None:
                prof_parts.append(self.hub_prime_profiles)
            if self.hub_c_inf is not None:
                cinf_parts.append(self.hub_c_inf)

        for cid_raw in cluster_ids:
            cid = int(cid_raw)
            s, e = int(self.cluster_offsets[cid]), int(self.cluster_offsets[cid + 1])
            idx_parts.append(self.cluster_token_ids[s:e])
            blk_lg = self.W_clustered[s:e] @ h32
            if self.clustered_bias is not None:
                blk_lg = blk_lg + self.clustered_bias[s:e]
            logit_parts.append(blk_lg)
            if self.clustered_prime_profiles is not None:
                prof_parts.append(self.clustered_prime_profiles[s:e])
            if self.clustered_c_inf is not None:
                cinf_parts.append(self.clustered_c_inf[s:e])

        idx_all = np.concatenate(idx_parts)
        logits_all = np.concatenate(logit_parts).astype(np.float64)
        profs_all = np.concatenate(prof_parts) if prof_parts else None
        cinf_all = np.concatenate(cinf_parts) if cinf_parts else None
        return idx_all, logits_all, profs_all, cinf_all

    def probe(
        self,
        h: np.ndarray,
        mode: Literal["adaptive", "fixed"] = "adaptive",
        min_probe_clusters: int = 1,
        max_probe_clusters: int = 3,
        bound_alpha: float = 0.85,
        margin_threshold: float = 0.15,
        safety_c_inf_threshold: Optional[float] = None,
        min_safe_tokens: int = 8,
    ) -> ClusteredProbeResult:
        """
        Penrose-Adaptive QCA Probing over K clusters (+ optional L0 Syntactic Hub):
          1. Score K centroids in float32 -> c_scores and Cauchy-Schwarz MIPS upper bounds u_scores.
          2. Project L0 hub (if enabled) + primary cluster c0 (~V/K tokens).
          3. In 'adaptive' mode, expand to runner-up clusters (up to max_probe_clusters) only if
             the MIPS+Penrose upper bound threatens the current peak OR centroid_margin < margin_threshold,
             OR if PGSA safety-fallback detects an unsafe-dominated peak.
        """
        h32 = np.asarray(h, dtype=np.float32)
        h_norm = float(np.linalg.norm(h32)) + 1e-8

        c_scores = (self.centroids @ h32).astype(np.float64)
        u_scores = c_scores + float(bound_alpha) * self.cluster_dir_radii.astype(np.float64) * h_norm

        c0 = int(np.argmax(c_scores))
        sorted_c = np.sort(c_scores)[::-1]
        centroid_margin = float((sorted_c[0] - sorted_c[1]) / (h_norm * self.mean_dir_radius + 1e-8))

        # Rank runner-up clusters by centroid inner product (c_scores) rather than
        # radius-inflated upper bounds (u_scores), preventing heteroscedastic high-variance
        # outlier clusters in real LLM embedding matrices from hijacking runner-up probing.
        runner_ups = [int(c) for c in np.argsort(-c_scores) if int(c) != c0]

        if mode == "fixed":
            k_pick = max(1, min(int(min_probe_clusters), self.K))
            probed_ids = [c0] + runner_ups[: k_pick - 1]
            cand_idx, cand_logits, cand_profs, cand_cinf = self.project_clusters(h32, probed_ids)
            return ClusteredProbeResult(
                candidate_indices=cand_idx,
                candidate_logits=cand_logits,
                probed_cluster_ids=probed_ids,
                clusters_probed=len(probed_ids),
                quench_temp=self.quench_temp,
                centroid_margin=centroid_margin,
                projected_tokens=int(len(cand_idx)),
                vocab_size=self.vocab_size,
                lm_head_pruning_ratio=1.0 - (len(cand_idx) / float(self.vocab_size)),
                safety_expanded=False,
                candidate_prime_profiles=cand_profs,
                candidate_c_inf=cand_cinf,
            )

        init_count = max(1, min(int(min_probe_clusters), self.K))
        probed_ids: List[int] = [c0] + runner_ups[: init_count - 1]
        idx_parts: List[np.ndarray] = []
        logit_parts: List[np.ndarray] = []
        prof_parts: List[np.ndarray] = []
        cinf_parts: List[np.ndarray] = []

        def _score_block(
            blk_idx: np.ndarray,
            blk_logits: np.ndarray,
            blk_profs: Optional[np.ndarray],
            blk_cinf: Optional[np.ndarray],
        ) -> Tuple[float, int, float, bool]:
            idx_parts.append(blk_idx)
            logit_parts.append(blk_logits)
            peak = float(np.max(blk_logits)) if len(blk_logits) > 0 else -1e9
            n_safe_blk = 0
            peak_safe_blk = -1e9
            top_is_unsafe = False
            if blk_profs is not None:
                prof_parts.append(blk_profs)
            if blk_cinf is not None:
                cinf_parts.append(blk_cinf)
                if safety_c_inf_threshold is not None and len(blk_logits) > 0:
                    safe_m = blk_cinf <= float(safety_c_inf_threshold)
                    n_safe_blk = int(np.sum(safe_m))
                    if n_safe_blk > 0:
                        peak_safe_blk = float(np.max(blk_logits[safe_m]))
                    top_local = int(np.argmax(blk_logits))
                    top_is_unsafe = bool(blk_cinf[top_local] > float(safety_c_inf_threshold))
            return peak, n_safe_blk, peak_safe_blk, top_is_unsafe

        def _append_cluster(cid: int) -> Tuple[float, int, float, bool]:
            s, e = int(self.cluster_offsets[cid]), int(self.cluster_offsets[cid + 1])
            blk_lg = self.W_clustered[s:e] @ h32
            if self.clustered_bias is not None:
                blk_lg = blk_lg + self.clustered_bias[s:e]
            return _score_block(
                self.cluster_token_ids[s:e],
                blk_lg.astype(np.float64),
                self.clustered_prime_profiles[s:e] if self.clustered_prime_profiles is not None else None,
                self.clustered_c_inf[s:e] if self.clustered_c_inf is not None else None,
            )

        z_max = -1e9
        total_safe = 0
        z_safe_max = -1e9
        any_top_unsafe = False

        if self.W_hub is not None and self.hub_token_ids is not None:
            hub_lg = self.W_hub @ h32
            if self.hub_bias is not None:
                hub_lg = hub_lg + self.hub_bias
            pk, n_sf, pk_sf, top_uns = _score_block(
                self.hub_token_ids,
                hub_lg.astype(np.float64),
                self.hub_prime_profiles,
                self.hub_c_inf,
            )
            if pk > z_max:
                z_max = pk
                any_top_unsafe = top_uns
            total_safe += n_sf
            if pk_sf > z_safe_max:
                z_safe_max = pk_sf

        for cid in probed_ids:
            pk, n_sf, pk_sf, top_uns = _append_cluster(cid)
            if pk > z_max:
                z_max = pk
                any_top_unsafe = top_uns
            elif top_uns and pk >= z_max - 1e-9:
                any_top_unsafe = True
            total_safe += n_sf
            if pk_sf > z_safe_max:
                z_safe_max = pk_sf

        penrose_slack = float(self.quench_temp) * self.mean_dir_radius * h_norm
        cap = max(len(probed_ids), min(int(max_probe_clusters), self.K))

        pos = init_count - 1
        while len(probed_ids) < cap and pos < len(runner_ups):
            nxt_cid = runner_ups[pos]
            pos += 1
            need_boundary = (centroid_margin < margin_threshold) or (u_scores[nxt_cid] >= z_max - penrose_slack)
            if not need_boundary:
                break
            probed_ids.append(nxt_cid)
            pk, n_sf, pk_sf, top_uns = _append_cluster(nxt_cid)
            if pk > z_max:
                z_max = pk
                any_top_unsafe = top_uns
            elif top_uns:
                any_top_unsafe = True
            total_safe += n_sf
            if pk_sf > z_safe_max:
                z_safe_max = pk_sf

        safety_expanded = False
        if (
            safety_c_inf_threshold is not None
            and (self.clustered_c_inf is not None or self.hub_c_inf is not None)
            and (total_safe < int(min_safe_tokens) or any_top_unsafe)
        ):
            probed_set = set(probed_ids)
            safe_candidates = [
                cid
                for cid in runner_ups
                if cid not in probed_set
                and (self.cluster_safe_fraction is None or float(self.cluster_safe_fraction[cid]) > 0.10)
            ]
            safety_cap = min(self.K, cap + 1)
            for cid in safe_candidates:
                if len(probed_ids) >= safety_cap:
                    break
                probed_ids.append(cid)
                safety_expanded = True
                pk, n_sf, pk_sf, _ = _append_cluster(cid)
                total_safe += n_sf
                if pk_sf > z_safe_max:
                    z_safe_max = pk_sf
                if total_safe >= int(min_safe_tokens) and len(probed_ids) >= min(cap, 2):
                    break

        if len(idx_parts) == 1:
            cand_idx = idx_parts[0]
            cand_logits = logit_parts[0]
            cand_profs = prof_parts[0] if prof_parts else None
            cand_cinf = cinf_parts[0] if cinf_parts else None
        else:
            cand_idx = np.concatenate(idx_parts)
            cand_logits = np.concatenate(logit_parts)
            cand_profs = np.concatenate(prof_parts) if prof_parts else None
            cand_cinf = np.concatenate(cinf_parts) if cinf_parts else None

        return ClusteredProbeResult(
            candidate_indices=cand_idx,
            candidate_logits=cand_logits,
            probed_cluster_ids=probed_ids,
            clusters_probed=len(probed_ids),
            quench_temp=self.quench_temp,
            centroid_margin=centroid_margin,
            projected_tokens=int(len(cand_idx)),
            vocab_size=self.vocab_size,
            lm_head_pruning_ratio=1.0 - (len(cand_idx) / float(self.vocab_size)),
            safety_expanded=safety_expanded,
            candidate_prime_profiles=cand_profs,
            candidate_c_inf=cand_cinf,
        )
