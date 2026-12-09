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
from typing import Callable, Dict, List, Optional, Sequence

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
