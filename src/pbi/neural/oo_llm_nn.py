"""
oo_llm_nn.py — Object-Oriented LLM Neural Network (OO-LLM-NN) PoC
===================================================================
Demonstrates Frozen Super Clusters (L0-L2 verified primitives) combined with
lightweight mutable Super Position Clusters (O(N) composition updates vs.
O(N^2) dense full-weight backpropagation) on compositional tasks.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class FrozenSuperCluster:
    """Immutable L1/L2 verified primitive transform matrix."""

    name: str
    weight_matrix: np.ndarray  # shape (d, d)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weight_matrix


class SuperPositionCluster:
    """
    Mutable composition layer over K frozen Super Clusters:
      y = sum_{k=1}^K w_k * (x @ M_k)
    Only the K scalar composition weights w_k are updated (O(K) = O(N) vs O(d^2) dense).
    """

    def __init__(self, primitives: List[FrozenSuperCluster], lr: float = 0.25) -> None:
        self.primitives = primitives
        self.K = len(primitives)
        self.weights = np.full(self.K, 1.0 / self.K, dtype=np.float64)
        self.lr = float(lr)

    def forward(self, x: np.ndarray) -> np.ndarray:
        basis_outs = np.stack([p.forward(x) for p in self.primitives], axis=0)  # (K, batch, d)
        return np.tensordot(self.weights, basis_outs, axes=(0, 0))

    def train_composition(self, x: np.ndarray, y_target: np.ndarray, steps: int = 40) -> List[float]:
        basis_outs = np.stack([p.forward(x) for p in self.primitives], axis=0)  # (K, B, d)
        losses: List[float] = []
        for _ in range(steps):
            pred = np.tensordot(self.weights, basis_outs, axes=(0, 0))
            diff = pred - y_target
            loss = float(np.mean(diff * diff))
            losses.append(loss)
            grad = np.array([2.0 * np.mean(diff * basis_outs[k]) for k in range(self.K)], dtype=np.float64)
            self.weights -= self.lr * grad
        return losses


def run_oo_llm_nn_scaling_benchmark(dim: int = 32, n_clusters: int = 6, batch_size: int = 64, seed: int = 42) -> Dict[str, float]:
    """
    Compare SuperPositionCluster (O(K) trainable composition weights) against a dense
    MLP/linear layer (O(dim^2) trainable weights) on compositional primitive recovery.
    """
    rng = np.random.default_rng(seed)
    primitives: List[FrozenSuperCluster] = []
    for k in range(n_clusters):
        q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        primitives.append(FrozenSuperCluster(f"SC_{k}", q))

    true_w = np.array([0.55, -0.25, 0.40, 0.15, -0.10, 0.25][:n_clusters], dtype=np.float64)
    if len(true_w) < n_clusters:
        true_w = rng.normal(0.0, 0.4, size=n_clusters)

    X = rng.normal(size=(batch_size, dim))
    Y = np.zeros_like(X)
    for w, p in zip(true_w, primitives):
        Y += w * p.forward(X)

    # 1. OO-LLM-NN SuperPositionCluster
    sp = SuperPositionCluster(primitives, lr=0.45)
    t0 = time.perf_counter()
    sp_losses = sp.train_composition(X, Y, steps=50)
    oo_ms = (time.perf_counter() - t0) * 1000.0
    oo_params = n_clusters

    # 2. Dense full-weight GD baseline
    W_dense = np.zeros((dim, dim), dtype=np.float64)
    t1 = time.perf_counter()
    dense_losses: List[float] = []
    for _ in range(50):
        pred = X @ W_dense
        diff = pred - Y
        dense_losses.append(float(np.mean(diff * diff)))
        grad_W = (2.0 / (batch_size * dim)) * (X.T @ diff)
        W_dense -= 0.45 * grad_W
    dense_ms = (time.perf_counter() - t1) * 1000.0
    dense_params = dim * dim

    return {
        "dim": float(dim),
        "n_clusters": float(n_clusters),
        "oo_params": float(oo_params),
        "dense_params": float(dense_params),
        "param_reduction_ratio": float(dense_params / max(1, oo_params)),
        "oo_final_mse": float(sp_losses[-1]),
        "dense_final_mse": float(dense_losses[-1]),
        "oo_time_ms": float(oo_ms),
        "dense_time_ms": float(dense_ms),
    }
