"""
Prime-Base Intelligence (pbi) — Canonical Pillar 7 Prototype of The Conciseness Framework.
"""

__version__ = "1.2.0"

from pbi.core.consilience_standard import (
    ConsilienceStandard,
    ConversationConsilienceSession,
    PromotionReadiness,
)
from pbi.core.pipeline import PBIPipeline, PipelineConfig, PipelineResult
from pbi.core.primes import PRIME_ORDER, PrimeVector
from pbi.knowledge.branching import KnowledgeBranch, LivingKnowledgePool, PromotionDecision
from pbi.knowledge.marketplace import WisdomMarketplace
from pbi.knowledge.mce import KnowledgeLayer, MCEObject, MCESearchEngine
from pbi.neural.agi_os import AGIOS, AGIOSDecision, OpenCIDataCollection, OpenDCUpdateDecision
from pbi.safety.consilience import (
    APIConsilienceJudge,
    BackgroundConsilienceExecutor,
    ConsilienceLLMJudge,
    ConsilienceRouter,
    HuggingFaceConsilienceJudge,
    JudgeScore,
    JudgeWorkerConfig,
    PartnerDelegationCertificate,
)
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
    "PromotionDecision",
    "WisdomMarketplace",
    "DIEPTState",
    "PGSASafetyStack",
    "HardSovereigntyPartition",
    "PartnerDelegationCertificate",
    "ConsilienceStandard",
    "ConversationConsilienceSession",
    "PromotionReadiness",
    "JudgeScore",
    "JudgeWorkerConfig",
    "ConsilienceLLMJudge",
    "HuggingFaceConsilienceJudge",
    "APIConsilienceJudge",
    "BackgroundConsilienceExecutor",
    "ConsilienceRouter",
    "AGIOS",
    "AGIOSDecision",
    "OpenCIDataCollection",
    "OpenDCUpdateDecision",
]
