"""
base.py — Abstract Interfaces for Logit Steering & Multi-Agent Scientific Partner Adapters
==========================================================================================
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import numpy as np


class LogitModelAdapter(ABC):
    """Abstract adapter for obtaining raw next-token logits and decoding tokens."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        ...

    @abstractmethod
    def encode(self, text: str) -> List[int]:
        ...

    @abstractmethod
    def decode(self, token_ids: List[int]) -> str:
        ...

    @abstractmethod
    def next_token_logits(self, input_ids: List[int]) -> np.ndarray:
        ...


class PartnerLLMAdapter(ABC):
    """Abstract adapter for specialist API-level Scientific Partner agents."""

    @property
    @abstractmethod
    def partner_name(self) -> str:
        ...

    @abstractmethod
    def respond(self, prompt: str, system_prompt: str = "", operator_name: str = "What") -> str:
        ...
