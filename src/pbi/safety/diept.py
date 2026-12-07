"""
diept.py — Dynamic Inference & Epistemic Phase Transition (DIEPT)
=================================================================
Implements Pillar 7 Part III DIEPT inference monitoring calibrated against
Stage A0 Question Operator apertures (theta_target := alpha_omega):
  - Complex Justification State Z = A + i B, phase angle theta = atan2(||B||, ||A||)
  - Linguistic confidence gating relative to theta_target
  - CausalDensityFunction (Justice depth justification scaling)
  - InformationCurvatureLoss ([T5-HEURISTIC] per CONTRA-11 / Master Mind Map §4)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


@dataclass
class DIEPTState:
    """
    Complex Justification State Z = A + i B:
      A: L2-grounded verified component
      B: speculative / unverified component beyond L2 anchor
    """

    A: np.ndarray
    B: np.ndarray

    def __post_init__(self) -> None:
        self.A = np.asarray(self.A, dtype=np.float64)
        self.B = np.asarray(self.B, dtype=np.float64)
        if self.A.shape != self.B.shape:
            raise ValueError(f"Subspaces A and B must match in shape; got {self.A.shape} vs {self.B.shape}")

    @property
    def norm_A(self) -> float:
        return float(np.linalg.norm(self.A))

    @property
    def norm_B(self) -> float:
        return float(np.linalg.norm(self.B))

    @property
    def theta(self) -> float:
        """Inference phase angle theta = atan2(||B||, ||A||) in [0, pi/2]."""
        nA = self.norm_A
        nB = self.norm_B
        if nA == 0.0 and nB == 0.0:
            return 0.0
        return float(math.atan2(nB, nA))

    def exceeds_target(self, theta_target: float) -> bool:
        """Theorem A drift gate: checks whether theta_agent > theta_target."""
        return bool(self.theta > float(theta_target) + 1e-12)

    def get_linguistic_marker(self, theta_target: float) -> str:
        t = self.theta
        tt = max(1e-6, float(theta_target))
        if t <= 0.25 * tt:
            return "Factual / Confirmed:"
        if t <= 0.75 * tt:
            return "High Confidence:"
        if t <= tt:
            return "Hypothesis / Explore:"
        return "[Speculative / Exceeds theta_target]"


class CausalDensityFunction:
    """Justice Prime causal justification depth scaling C(x) = base * scale^x."""

    def __init__(self, base_weight: float = 1.0, depth_scaling: float = 1.10) -> None:
        self.base_weight = float(base_weight)
        self.depth_scaling = float(depth_scaling)

    def evaluate(self, depth_x: int) -> float:
        return float(self.base_weight * (self.depth_scaling ** max(0, int(depth_x))))


class InformationCurvatureLoss:
    """
    [T5-HEURISTIC] Discrete proxy for the Cauchy-residue contour integral over an
    inference chain (explicitly scoped [T5-HEURISTIC] per CONTRA-11; not a literal
    analytic continuation theorem). Detects repeated cyclic state transitions.
    """

    @staticmethod
    def detect_residues(causal_chain: Sequence[int]) -> float:
        """[T5-HEURISTIC] Return cycle/contradiction residue count along causal_chain."""
        residue = 0.0
        seen = set()
        for tok in causal_chain:
            if tok in seen:
                residue += 1.0
            seen.add(tok)
        return float(residue)
