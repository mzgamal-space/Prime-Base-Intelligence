"""
mce.py — MCE-Class Atomic Knowledge Objects & Gravity-Weighted MCE-Search
===========================================================================
Implements PCS v6 / OO-LLM-NN Atomic Knowledge Objects (MCEObject) across layers L0-L4
and MCE-Search retrieval weighted by Knowledge Gravity and Stage A0 Question Operator lenses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pbi.core.primes import PrimeVector


class KnowledgeLayer(IntEnum):
    L0_AXIOM = 0
    L1_LEXICAL = 1
    L2_SCIENTIFIC = 2
    L3_CROSS_DOMAIN = 3
    L4_USER_BRANCH = 4


@dataclass
class MCEObject:
    """
    Atomic Knowledge Object (MCE-Class):
      (Mass m, Complexity c, Defect Def(Omega), Contractive CAKI, PrimeVector).
    """

    mce_id: str
    layer: KnowledgeLayer
    domain: str
    coord: np.ndarray
    mass: float
    complexity: float
    prime_vector: PrimeVector
    def_omega: float
    caki: float
    verified_external: bool = True
    content: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.coord = np.asarray(self.coord, dtype=np.float64)
        if self.mass <= 0.0:
            raise ValueError(f"MCE mass must be > 0, got {self.mass}")
        if not (0.0 <= self.caki < 1.0):
            raise ValueError(f"CAKI must lie in [0, 1) per P4 Thm 4/7B, got {self.caki}")
        if self.def_omega < 0.0:
            raise ValueError(f"Def(Omega) must be >= 0, got {self.def_omega}")

    @property
    def is_immutable_anchor(self) -> bool:
        """L0-L3 crystallized nodes cannot be overwritten; updates create branches."""
        return self.layer <= KnowledgeLayer.L3_CROSS_DOMAIN


@dataclass(frozen=True)
class MCESearchHit:
    mce: MCEObject
    score: float
    gravity_term: float
    prime_alignment: float
    distance: float


class MCESearchEngine:
    """
    Gravity-weighted retrieval engine modulated by Stage A0 Q_omega Prime profile
    and Contractive CAKI audit scores.
    """

    def __init__(self, G_const: float = 1.0, eps_dist: float = 1e-3) -> None:
        self.G = float(G_const)
        self.eps_dist = float(eps_dist)
        self._objects: Dict[str, MCEObject] = {}

    def register(self, obj: MCEObject) -> None:
        if obj.mce_id in self._objects and self._objects[obj.mce_id].is_immutable_anchor:
            raise PermissionError(
                f"Cannot overwrite immutable {self._objects[obj.mce_id].layer.name} anchor '{obj.mce_id}'. "
                "Create a Living-Knowledge Branch instead."
            )
        self._objects[obj.mce_id] = obj

    def all_objects(self) -> List[MCEObject]:
        return list(self._objects.values())

    def search(
        self,
        query_coord: np.ndarray,
        query_w5: Optional[np.ndarray] = None,
        query_mass: float = 1.0,
        top_k: int = 5,
        min_caki: float = 0.0,
        max_def: float = 1.0,
        domain_filter: Optional[str] = None,
    ) -> List[MCESearchHit]:
        qc = np.asarray(query_coord, dtype=np.float64)
        qw = np.full(5, 0.2, dtype=np.float64) if query_w5 is None else np.asarray(query_w5, dtype=np.float64)
        nq = float(np.linalg.norm(qw)) + 1e-12

        hits: List[MCESearchHit] = []
        for obj in self._objects.values():
            if obj.caki < min_caki or obj.def_omega > max_def:
                continue
            if domain_filter is not None and obj.domain != domain_filter:
                continue
            dist = float(np.linalg.norm(qc - obj.coord))
            gravity = self.G * float(query_mass) * obj.mass / (dist * dist + self.eps_dist)
            p_arr = obj.prime_vector.to_array()
            align = float(np.dot(qw, p_arr) / (nq * (float(np.linalg.norm(p_arr)) + 1e-12)))
            caki_factor = obj.caki / (1.0 + obj.def_omega)
            score = gravity * max(0.05, align) * max(0.05, caki_factor)
            hits.append(
                MCESearchHit(
                    mce=obj,
                    score=score,
                    gravity_term=gravity,
                    prime_alignment=align,
                    distance=dist,
                )
            )
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
