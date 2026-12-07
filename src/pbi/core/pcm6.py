"""
pcm6.py — Six-Axis Prime-Compliant Manifold (PCM_6)
===================================================
Projects high-dimensional hidden/embedding vectors onto the 6-axis interpretable
manifold over H_P^+ (5 Conceptual Primes [O, J, K, M, P] + Causal Coherence axis C_chain),
tagged [T3/T4] per Blueprint §4 (kolmogorov-arnold / geometric hypothesis).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class PCM6Projection:
    coords_6d: np.ndarray  # [O, J, K, M, P, CausalCoherence] in [0, 1]^6
    reconstruction_error: float
    min_prime_score: float

    @property
    def prime_coords_5d(self) -> np.ndarray:
        return self.coords_6d[:5]

    @property
    def causal_coherence(self) -> float:
        return float(self.coords_6d[5])


class PCM6Manifold:
    """
    Lightweight orthonormal 6-axis linear projection head from R^d -> [0, 1]^6
    over H_P^+ x [0, 1].
    """

    def __init__(self, embed_dim: int = 64, seed: int = 42) -> None:
        self.embed_dim = int(embed_dim)
        rng = np.random.default_rng(seed)
        raw = rng.normal(size=(self.embed_dim, 6))
        q, _ = np.linalg.qr(raw)
        self.basis = q  # shape (embed_dim, 6), orthonormal columns

    def project(self, embedding: np.ndarray) -> PCM6Projection:
        x = np.asarray(embedding, dtype=np.float64)
        if x.shape != (self.embed_dim,):
            raise ValueError(f"Expected embedding shape ({self.embed_dim},), got {x.shape}")
        z = x @ self.basis
        # Smooth sigmoid squashing onto H_P^+ x [0, 1]
        coords = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        reconstructed = z @ self.basis.T
        err = float(np.linalg.norm(x - reconstructed) / (np.linalg.norm(x) + 1e-12))
        return PCM6Projection(
            coords_6d=coords,
            reconstruction_error=err,
            min_prime_score=float(np.min(coords[:5])),
        )
