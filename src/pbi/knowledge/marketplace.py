"""
marketplace.py — Wisdom Marketplace for CAKI & [bits/s] P_wisdom Audited Branches
=================================================================================
Scores and ranks admitted KnowledgeBranch objects by Contractive CAKI,
zero/low Def(Omega), and Landauer-bounded Wisdom Power P_wisdom [bits/s].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from pbi.core.caki import wisdom_power_bits_per_s
from pbi.knowledge.branching import BranchStatus, KnowledgeBranch


@dataclass(frozen=True)
class MarketplaceListing:
    branch_id: str
    domain: str
    layer_name: str
    caki: float
    p_wisdom_bits_per_s: float
    def_omega: float
    p_hat_D: float
    certified: bool


class WisdomMarketplace:
    """
    Registry of Prime-certified knowledge branches scored by CAKI and P_wisdom [bits/s].
    """

    def __init__(self, max_def_allowed: float = 0.15, min_caki_allowed: float = 0.55) -> None:
        self.max_def_allowed = float(max_def_allowed)
        self.min_caki_allowed = float(min_caki_allowed)
        self._listings: Dict[str, MarketplaceListing] = {}

    def publish(
        self,
        branch: KnowledgeBranch,
        c_problem_bits: float = 256.0,
        elapsed_s: float = 0.05,
    ) -> MarketplaceListing:
        pw = wisdom_power_bits_per_s(c_problem_bits, branch.caki, elapsed_s)
        certified = bool(
            branch.status != BranchStatus.ARCHIVED
            and branch.def_omega <= self.max_def_allowed
            and branch.caki >= self.min_caki_allowed
        )
        listing = MarketplaceListing(
            branch_id=branch.branch_id,
            domain=branch.domain,
            layer_name=branch.layer.name,
            caki=branch.caki,
            p_wisdom_bits_per_s=pw,
            def_omega=branch.def_omega,
            p_hat_D=branch.p_hat_D,
            certified=certified,
        )
        self._listings[branch.branch_id] = listing
        return listing

    def query(self, domain: Optional[str] = None, certified_only: bool = True) -> List[MarketplaceListing]:
        items = list(self._listings.values())
        if domain is not None:
            items = [it for it in items if it.domain == domain]
        if certified_only:
            items = [it for it in items if it.certified]
        items.sort(key=lambda it: (it.caki, it.p_wisdom_bits_per_s, -it.def_omega), reverse=True)
        return items
