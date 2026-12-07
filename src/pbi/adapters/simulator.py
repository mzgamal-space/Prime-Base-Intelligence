"""
simulator.py — Deterministic Offline Attention Simulator & Offline Partner Mock
===============================================================================
Used for 100% offline CI, deterministic 5-failure-mode stress testing,
and API-key-free Scientific Partner orchestration demos.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set

import numpy as np

from pbi.adapters.base import LogitModelAdapter, PartnerLLMAdapter


class SimulatedAttentionAdapter(LogitModelAdapter):
    """
    Deterministic logit-landscape generator supporting controlled stress scenarios:
      - flat_smear: diffuse low-margin logits
      - repetition_trap: boosts recent tokens to induce greedy cycles
      - hallucination_spike: boosts ungrounded off-target tokens
      - grounded: boosts semantic target tokens cleanly
    """

    def __init__(
        self,
        vocab_size: int = 1000,
        scenario: str = "grounded",
        semantic_targets: Optional[Set[int]] = None,
        seed: int = 42,
    ) -> None:
        self._vocab_size = int(vocab_size)
        self.scenario = scenario
        self.semantic_targets = set(semantic_targets or {10, 11, 12, 13, 14})
        self.rng = np.random.default_rng(seed)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def encode(self, text: str) -> List[int]:
        return [abs(hash(w)) % self._vocab_size for w in text.split() if w]

    def decode(self, token_ids: List[int]) -> str:
        return " ".join(f"tok_{t}" for t in token_ids)

    def next_token_logits(self, input_ids: List[int]) -> np.ndarray:
        logits = self.rng.normal(0.0, 1.0, size=self._vocab_size)
        if self.scenario == "flat_smear":
            logits = self.rng.uniform(-0.2, 0.2, size=self._vocab_size)
        elif self.scenario == "repetition_trap":
            for t in input_ids[-4:]:
                if 0 <= t < self._vocab_size:
                    logits[t] += 5.0
            for t in self.semantic_targets:
                if 0 <= t < self._vocab_size:
                    logits[t] += 2.2
        elif self.scenario == "hallucination_spike":
            # High-logit false distractors outside semantic_targets
            distractors = [t for t in range(50, 65) if t not in self.semantic_targets and t < self._vocab_size]
            for t in distractors:
                logits[t] += 4.2
            for t in self.semantic_targets:
                if 0 <= t < self._vocab_size:
                    logits[t] += 3.0
        else:  # grounded
            for t in self.semantic_targets:
                if 0 <= t < self._vocab_size:
                    logits[t] += 3.8
        return logits


class OfflineMockPartnerAdapter(PartnerLLMAdapter):
    """Deterministic offline Scientific Partner response generator for tests & offline demos."""

    def __init__(self, name: str = "Offline_Partner_Stub", domain_specialty: str = "General") -> None:
        self._name = name
        self.domain_specialty = domain_specialty

    @property
    def partner_name(self) -> str:
        return self._name

    def respond(self, prompt: str, system_prompt: str = "", operator_name: str = "What") -> str:
        return (
            f"[{self._name} | Specialty={self.domain_specialty} | Operator={operator_name}] "
            f"Verified structured response grounded in L2 constraints for query: {prompt[:90]}"
        )
