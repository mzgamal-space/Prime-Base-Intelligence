"""
kan_lut.py — KAN B-Spline Crystallization to O(1) LUT & "Enough Thinking" Protocol
====================================================================================
Implements:
  - Piecewise-linear/cubic-spline 1D KAN basis primitive fitted to a target function
  - Crystallization into an O(1) quantized Lookup Table (LUT) once CAKI plateaus
  - "Enough Thinking" metacognitive stopping gate (CAKI plateau + P3 N_term -> 1)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np

from pbi.core.caki import evaluate_caki


@dataclass
class EnoughThinkingState:
    halted: bool
    step: int
    caki: float
    delta_caki: float
    n_term: int
    reason: str


class EnoughThinkingController:
    """
    Metacognitive stopping gate: halts iterative refinement once CAKI gain falls
    below eps_caki AND contraction steps N_term collapse to <= target_n_term.
    """

    def __init__(self, eps_caki: float = 1e-3, min_caki: float = 0.65, target_n_term: int = 2) -> None:
        self.eps_caki = float(eps_caki)
        self.min_caki = float(min_caki)
        self.target_n_term = int(target_n_term)
        self._prev_caki: float = 0.0

    def step(self, step_idx: int, I_nc: float, I_scale: float = 100.0, s_drift: float = 0.02) -> EnoughThinkingState:
        st = evaluate_caki(I_nc=I_nc, I_scale=I_scale, k_D=0.42, rho_nc=0.95, sigma=0.03, s_drift=s_drift)
        delta = abs(st.caki - self._prev_caki)
        self._prev_caki = st.caki
        halted = bool((step_idx >= 3) and (st.caki >= self.min_caki) and (delta < self.eps_caki) and (st.n_term <= self.target_n_term))
        reason = "CAKI plateau & N_term contraction gate satisfied -> freeze LUT." if halted else "Continuing refinement."
        return EnoughThinkingState(
            halted=halted,
            step=step_idx,
            caki=st.caki,
            delta_caki=delta,
            n_term=st.n_term,
            reason=reason,
        )


class CrystallizedKANPrimitive:
    """
    1D KAN B-spline / RBF primitive that crystallizes into an O(1) Lookup Table (LUT).
    """

    def __init__(self, x_min: float = -3.0, x_max: float = 3.0, n_basis: int = 24, lut_size: int = 256) -> None:
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.n_basis = int(n_basis)
        self.lut_size = int(lut_size)
        self.centers = np.linspace(self.x_min, self.x_max, self.n_basis)
        self.width = (self.x_max - self.x_min) / max(1, self.n_basis - 1) * 1.4
        self.weights = np.zeros(self.n_basis, dtype=np.float64)
        self._lut: np.ndarray | None = None

    def _basis_eval(self, x: np.ndarray) -> np.ndarray:
        # Smooth cubic B-spline-like Gaussian/cubic RBF matrix (len(x), n_basis)
        diff = np.abs(x[:, None] - self.centers[None, :]) / self.width
        return np.exp(-0.5 * diff * diff)

    def fit(self, fn: Callable[[np.ndarray], np.ndarray], n_samples: int = 400) -> float:
        xs = np.linspace(self.x_min, self.x_max, n_samples)
        ys = fn(xs)
        Phi = self._basis_eval(xs)
        # Ridge least squares
        reg = 1e-6 * np.eye(self.n_basis)
        self.weights = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ ys)
        preds = Phi @ self.weights
        return float(np.mean((preds - ys) ** 2))

    def eval_spline(self, x: np.ndarray) -> np.ndarray:
        return self._basis_eval(np.asarray(x, dtype=np.float64)) @ self.weights

    def freeze_lut(self) -> None:
        grid = np.linspace(self.x_min, self.x_max, self.lut_size)
        self._lut = self.eval_spline(grid)

    def eval_lut(self, x: np.ndarray) -> np.ndarray:
        if self._lut is None:
            raise RuntimeError("Call freeze_lut() before eval_lut().")
        arr = np.asarray(x, dtype=np.float64)
        scaled = (np.clip(arr, self.x_min, self.x_max) - self.x_min) / (self.x_max - self.x_min)
        idx = np.clip((scaled * (self.lut_size - 1) + 0.5).astype(np.int64), 0, self.lut_size - 1)
        return self._lut[idx]


def run_kan_lut_benchmark(n_queries: int = 50000, seed: int = 42) -> Dict[str, float]:
    """Measure spline evaluation vs. crystallized O(1) LUT speedup and MSE."""
    rng = np.random.default_rng(seed)
    target_fn = lambda x: np.sin(1.5 * x) + 0.35 * np.cos(3.0 * x)
    kan = CrystallizedKANPrimitive(x_min=-3.0, x_max=3.0, n_basis=32, lut_size=512)
    fit_mse = kan.fit(target_fn)
    kan.freeze_lut()

    xs = rng.uniform(-3.0, 3.0, size=n_queries)
    t0 = time.perf_counter()
    y_spline = kan.eval_spline(xs)
    spline_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    y_lut = kan.eval_lut(xs)
    lut_ms = (time.perf_counter() - t1) * 1000.0

    y_true = target_fn(xs)
    lut_mse = float(np.mean((y_lut - y_true) ** 2))
    spline_mse = float(np.mean((y_spline - y_true) ** 2))

    return {
        "n_queries": float(n_queries),
        "fit_mse": float(fit_mse),
        "spline_mse": float(spline_mse),
        "lut_mse": float(lut_mse),
        "spline_ms": float(spline_ms),
        "lut_ms": float(lut_ms),
        "speedup_x": float(spline_ms / max(lut_ms, 1e-6)),
    }
