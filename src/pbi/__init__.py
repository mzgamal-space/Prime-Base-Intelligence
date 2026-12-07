"""
Prime-Base Intelligence (pbi) — Canonical Pillar 7 Prototype of The Conciseness Framework.
"""

__version__ = "1.0.0"

from pbi.core.pipeline import PBIPipeline, PipelineConfig, PipelineResult
from pbi.core.primes import PRIME_ORDER, PrimeVector
from pbi.knowledge.branching import KnowledgeBranch, LivingKnowledgePool
from pbi.knowledge.marketplace import WisdomMarketplace
from pbi.knowledge.mce import KnowledgeLayer, MCEObject, MCESearchEngine
from pbi.neural.agi_os import AGIOS, AGIOSDecision
from pbi.safety.consilience import ConsilienceRouter, PartnerDelegationCertificate
from pbi.safety.diept import DIEPTState
from pbi.safety.pgsa import PGSASafetyStack
from pbi.safety.sovereignty import HardSovereigntyPartition

__all__ = [
    "__version__",
    "PRIME_ORDER",
    "PrimeVector",
    "PipelineConfig",
    "PipelineResult",
    "PBIPipeline",
    "KnowledgeLayer",
    "MCEObject",
    "MCESearchEngine",
    "KnowledgeBranch",
    "LivingKnowledgePool",
    "WisdomMarketplace",
    "DIEPTState",
    "PGSASafetyStack",
    "HardSovereigntyPartition",
    "PartnerDelegationCertificate",
    "ConsilienceRouter",
    "AGIOS",
    "AGIOSDecision",
]
