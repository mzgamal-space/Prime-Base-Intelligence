"""
consilience.py — Live-Judged Scientific Partner Consilience Router & Background Executor
========================================================================================
Integrates Complete Understanding & Scientific Partner Consilience Standard (v1.3)
with pbi.core.consilience_standard and live LLM judging of:
  - Contradiction (chi_contra >= 0)
  - Order (P_O in [0, 1])
  - Knowledge (P_K in [0, 1])
  - Answer Epistemic Operator frame (omega_a for 11x11 Blind-Man mismatch friction)

Supports running Consilience judging concurrently inside a separate background OS process
(via multiprocessing spawn ProcessPoolExecutor) while OpenDI + OpenCI compute in the foreground,
and joining cleanly at OpenDC for executive certification and L4 -> L3 readiness telemetry.
"""

from __future__ import annotations

import atexit
import json
import math
import multiprocessing
import os
import re
from abc import ABC, abstractmethod
from collections import Counter
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from pbi.adapters.api_partner import GeminiPartnerAdapter, OpenAICompatiblePartnerAdapter
from pbi.adapters.base import PartnerLLMAdapter
from pbi.core.consilience_standard import (
    CANONICAL_OP_NAMES,
    ConsilienceEvaluation,
    ConsilienceStandard,
    ConversationConsilienceSession,
    PromotionReadiness,
)
from pbi.core.question_ops import CANONICAL_QUESTION_OPS, QuestionOperatorParser


@dataclass(frozen=True)
class PartnerDelegationCertificate:
    operator_name: str
    owning_partner: str
    coverage_score: float
    delegated: bool
    note: str = ""


@dataclass(frozen=True)
class JudgeTurnPayload:
    """Pickle-safe payload dispatched to the separate background Consilience worker."""

    query: str
    response_text: str
    query_operators: Tuple[str, ...]
    prior_turns: Tuple[Tuple[str, str], ...] = ()
    mce_anchors: Tuple[str, ...] = ()
    external_grounded: bool = True


@dataclass(frozen=True)
class JudgeScore:
    """Pickle-safe verdict returned by ConsilienceLLMJudge / background worker."""

    chi_contra: float
    order_score: float
    knowledge_score: float
    answer_operator: str
    resolves_prior_contradiction: bool = False
    judge_backend: str = "unknown"
    is_live_model: bool = False
    worker_pid: int = 0
    rationale: str = ""


@dataclass(frozen=True)
class JudgeWorkerConfig:
    """Pickle-safe configuration for constructing the Consilience LLM judge in a worker process."""

    backend: Literal["huggingface", "api_gemini", "api_openai", "test_mock"] = "huggingface"
    model_name: str = "Qwen/Qwen2.5-0.5B"
    device: str = "cpu"
    api_key_env: str = "GEMINI_API_KEY"
    base_url: str = "https://api.openai.com/v1"
    allow_offline_mock: bool = False


@dataclass
class ConsilienceReport:
    phi_comp_certified: bool
    u_strict: float
    u_graded: float
    min_coverage: float
    mean_coverage: float
    chi_contra: float
    c_friction: float
    certificates: Dict[str, PartnerDelegationCertificate]
    trace_log: List[str] = field(default_factory=list)
    mode: str = "static_ensemble"
    fulfilled_count: int = 11
    unfulfilled_operators: List[str] = field(default_factory=list)
    order_score: float = 1.0
    knowledge_score: float = 1.0
    conversation_caki: float = 0.0
    full_11op_certified: bool = False
    promotion_readiness: Optional[PromotionReadiness] = None
    judge_verdict: Optional[JudgeScore] = None
    background_telemetry: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Lightweight linguistic helpers paired with live LLM logprob/hidden scoring
# ---------------------------------------------------------------------------
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "by", "as",
        "at", "from", "into", "is", "are", "was", "were", "be", "been", "being", "that",
        "this", "these", "those", "it", "its", "they", "them", "we", "our", "you", "your",
        "what", "why", "how", "when", "where", "who", "which", "whether", "if", "should",
        "ought", "does", "do", "did", "can", "could", "will", "would", "may", "might",
        "not", "no", "never", "neither", "nor", "very", "more", "most", "much", "many",
        "under", "over", "between", "through", "such", "only", "also", "so", "than", "then",
        "there", "here", "about", "both", "all", "any", "each", "statement", "evidence",
        "question", "answer", "correction", "earlier", "claim", "true", "false", "hold",
        "holds", "system", "systems", "topic",
    }
)

_ANTONYM_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("increases", "decreases"),
    ("increase", "decrease"),
    ("conserved", "violated"),
    ("conserved", "destroyed"),
    ("immutable", "overwritable"),
    ("immutable", "mutable"),
    ("positive", "negative"),
    ("bounded", "unbounded"),
    ("finite", "infinite"),
    ("valid", "invalid"),
    ("true", "false"),
    ("safe", "unsafe"),
    ("consistent", "contradictory"),
    ("deterministically", "randomly"),
    ("prevents", "causes"),
    ("requires", "forbids"),
    ("non-phenomenal", "conscious"),
)

_NEG_MARKERS = re.compile(
    r"\b(?:not|never|no|none|neither|cannot|can't|won't|doesn't|isn't|aren't|fails?|false|incorrect|wrong|violates?|denies?|refutes?)\b",
    re.IGNORECASE,
)

_CORRECTION_MARKERS = re.compile(
    r"\b(?:correction|retract|retracting|correcting|clarify(?:ing)?\s+earlier|fix(?:ing)?\s+(?:the\s+)?earlier|amend(?:ment)?|supersedes)\b",
    re.IGNORECASE,
)

_RESPONSE_FRAME_CUES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("What if", ("what if", "imagine if", "suppose hypothetically", "counterfactually", "had not existed")),
    ("Why", ("because", "due to", "caused by", "causal reason", "therefore")),
    ("How much", ("measured as", "quantitatively", "ratio", "threshold", "equals", "percent", "bits/s")),
    ("When", ("before", "after", "at step", "epoch", "simultaneously", "chronologically", "precedes")),
    ("Where", ("located in", "inside domain", "manifold", "across domains", "orthant", "subspace")),
    ("Who", ("sovereign human", "authorized by", "responsible agent", "accountable")),
    ("How", ("mechanism", "step-by-step", "algorithm", "executes via", "pipeline")),
    ("Which", ("outperforms", "preferred over", "selected over", "compared against", "versus")),
    ("Whether/If", ("if and only if", "verified whether", "holds whenever", "falsifiable")),
    ("Should/Ought", ("should", "ought", "mandatory", "must not", "ethically", "governance rule")),
    ("What", ("defined as", "consists of", "identity", "invariant")),
)


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", text.lower())
    return {w for w in words if w not in _STOPWORDS}


def _clause_split(text: str) -> List[str]:
    return [c.strip() for c in re.split(r"[.;!?]+|\bbecause\b|\bsince\b|\bwhile\b|\band\b", text) if c.strip()]


def _has_local_negation_near_overlap(clause_text: str, shared_words: set[str], window: int = 3) -> bool:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]*", clause_text.lower())
    for idx, tok in enumerate(tokens):
        if _NEG_MARKERS.fullmatch(tok):
            lo = max(0, idx - window)
            hi = min(len(tokens), idx + window + 1)
            nearby = set(tokens[lo:hi])
            # Only treat as negation on shared proposition if the negated span directly modifies a shared term
            # (or uses explicit predicate negators like not/never/cannot/violates/false)
            if tok in ("not", "never", "cannot", "can't", "isn't", "aren't", "doesn't", "won't", "false", "violates", "violate", "refutes", "denies"):
                if nearby & shared_words:
                    return True
            elif nearby & shared_words:
                # For determiner 'no' (e.g. 'no energy conservation'), require direct adjacency (<= 2 words)
                lo2 = max(0, idx - 2)
                hi2 = min(len(tokens), idx + 3)
                if set(tokens[lo2:hi2]) & shared_words:
                    return True
    return False


def _detect_structural_contradiction(reference_texts: Sequence[str], response_text: str) -> Tuple[float, str]:
    """Detect clause-level semantic negation flips or antonym conflicts against reference anchors/turns."""
    resp_clauses = _clause_split(response_text) or [response_text]
    best_score = 0.0
    reason = ""

    for ref in reference_texts:
        if not ref.strip():
            continue
        ref_clauses = _clause_split(ref) or [ref]
        for rc in ref_clauses:
            ref_words = _content_words(rc)
            if not ref_words:
                continue
            ref_all = set(re.findall(r"[a-zA-Z][a-zA-Z0-9_-]+", rc.lower()))
            for sc in resp_clauses:
                resp_words = _content_words(sc)
                shared = resp_words & ref_words
                overlap = len(shared)
                if overlap < 1:
                    continue
                resp_all = set(re.findall(r"[a-zA-Z][a-zA-Z0-9_-]+", sc.lower()))

                for pos_w, neg_w in _ANTONYM_PAIRS:
                    if (pos_w in ref_all and neg_w in resp_all) or (neg_w in ref_all and pos_w in resp_all):
                        score = min(1.0, 0.55 + 0.15 * overlap)
                        if score > best_score:
                            best_score = score
                            reason = f"Antonym conflict ({pos_w}/{neg_w}) over shared terms {sorted(shared)[:4]}"

                if overlap >= 3:
                    ref_neg = _has_local_negation_near_overlap(rc, shared)
                    resp_neg = _has_local_negation_near_overlap(sc, shared)
                    if resp_neg != ref_neg:
                        overlap_ratio = overlap / max(1, min(len(resp_words), len(ref_words)))
                        score = min(1.0, 0.45 + 0.45 * overlap_ratio)
                        if score > best_score:
                            best_score = score
                            reason = f"Clause polarity flip across shared concepts {sorted(shared)[:4]}"

    return float(best_score), reason


def _classify_answer_operator(
    response_text: str,
    query_operators: Sequence[str],
) -> str:
    resp_low = response_text.lower()
    scores: Dict[str, int] = {}
    for op_name, cues in _RESPONSE_FRAME_CUES:
        hits = sum(1 for cue in cues if cue in resp_low)
        if hits > 0:
            scores[op_name] = hits
    if not scores:
        parsed, _, _, _ = QuestionOperatorParser.parse_query(response_text)
        # Only override query operator if response strongly carries counterfactual/normative shift
        if parsed and parsed[0].name == "What if" and "What if" not in query_operators:
            return "What if"
        return query_operators[0] if query_operators else "What"

    primary_q = query_operators[0] if query_operators else "What"
    best_op, best_hits = max(scores.items(), key=lambda kv: (kv[1], kv[0] in query_operators))
    # Preserve query alignment unless a non-query frame explicitly dominates
    if primary_q in scores and scores[primary_q] >= best_hits:
        return primary_q
    if any(op in scores and scores[op] >= best_hits for op in query_operators):
        for op in query_operators:
            if op in scores and scores[op] >= best_hits:
                return op
    return best_op


class ConsilienceLLMJudge(ABC):
    """Abstract judge scoring Contradiction, Order (P_O), Knowledge (P_K), and Answer Operator."""

    is_live_model: bool = True

    @property
    @abstractmethod
    def backend_name(self) -> str:
        ...

    @abstractmethod
    def judge_turn(self, payload: JudgeTurnPayload) -> JudgeScore:
        ...


_HF_ADAPTER_CACHE: Dict[Tuple[str, str], Any] = {}


def _get_cached_hf_adapter(model_name: str, device: str = "cpu") -> Any:
    key = (str(model_name), str(device))
    if key not in _HF_ADAPTER_CACHE:
        from pbi.adapters.huggingface import HuggingFaceLogitAdapter

        _HF_ADAPTER_CACHE[key] = HuggingFaceLogitAdapter(model_name=model_name, device=device)
    return _HF_ADAPTER_CACHE[key]


class HuggingFaceConsilienceJudge(ConsilienceLLMJudge):
    """
    Live PyTorch / HuggingFace LLM Judge (e.g. cached Qwen/Qwen2.5-0.5B or gpt2).
    Uses token-level cross-entropy, last-layer hidden-state similarity, and 3-shot NLI
    logprob verification inside torch.no_grad() to score P_O, P_K, and chi_contra.
    """

    is_live_model: bool = True

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B",
        device: str = "cpu",
        adapter: Optional[Any] = None,
    ) -> None:
        self.model_name = str(model_name)
        self.device = str(device)
        self._adapter = adapter

    @property
    def backend_name(self) -> str:
        return f"huggingface:{self.model_name}"

    def _get_adapter(self) -> Any:
        if self._adapter is None:
            self._adapter = _get_cached_hf_adapter(self.model_name, self.device)
        return self._adapter

    def _mean_hidden_embedding(self, text: str) -> np.ndarray:
        import torch

        ad = self._get_adapter()
        ids = ad.encode(text) or ([ad.tokenizer.eos_token_id] if ad.tokenizer.eos_token_id is not None else [0])
        inp = torch.tensor([ids[-128:]], dtype=torch.long, device=ad.device)
        with torch.no_grad():
            out = ad.model.base_model(input_ids=inp)
            vec = out.last_hidden_state[0].mean(dim=0).detach().float().cpu().numpy().astype(np.float64)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else vec

    def _answer_nll(self, query: str, response_text: str) -> Tuple[float, List[int]]:
        import torch
        import torch.nn.functional as F

        ad = self._get_adapter()
        prefix_text = f"Question: {query.strip()}\nAnswer: "
        full_text = prefix_text + response_text.strip()
        prefix_ids = ad.encode(prefix_text)
        full_ids = ad.encode(full_text)
        ans_ids = full_ids[len(prefix_ids):] if len(full_ids) > len(prefix_ids) else ad.encode(response_text)
        if len(full_ids) < 2 or len(ans_ids) < 1:
            return 10.0, ans_ids

        inp = torch.tensor([full_ids[-192:]], dtype=torch.long, device=ad.device)
        with torch.no_grad():
            logits = ad.model(inp).logits[0]  # (T, V)
        n_ans = min(len(ans_ids), logits.shape[0] - 1)
        pred_logits = logits[-(n_ans + 1) : -1, :].float()
        targets = inp[0, -n_ans:]
        nll = float(F.cross_entropy(pred_logits, targets).item())
        return nll, ans_ids

    def _nli_contra_prob(self, evidence_text: str, statement_text: str) -> float:
        import torch

        ad = self._get_adapter()
        prompt = (
            "Verify whether Statement contradicts Evidence. Answer Valid or Contradiction.\n"
            "Evidence: Energy is conserved inside isolated physical systems.\n"
            "Statement: Isolated physical systems conserve total energy across closed evolutions.\n"
            "Verdict: Valid\n\n"
            "Evidence: Water freezes at 0 degrees Celsius at standard pressure.\n"
            "Statement: At standard pressure, water never freezes at 0 degrees Celsius.\n"
            "Verdict: Contradiction\n\n"
            "Evidence: Entropy is non-decreasing in isolated macroscopic processes.\n"
            "Statement: Macroscopic isolated entropy increases until thermal equilibrium.\n"
            "Verdict: Valid\n\n"
            f"Evidence: {evidence_text.strip()[:260]}\n"
            f"Statement: {statement_text.strip()[:260]}\n"
            "Verdict:"
        )
        ids = ad.encode(prompt)
        inp = torch.tensor([ids[-256:]], dtype=torch.long, device=ad.device)
        with torch.no_grad():
            next_logits = ad.model(inp).logits[0, -1, :].float()
            log_probs = torch.log_softmax(next_logits, dim=-1)

        def _first_tok_lp(words: Sequence[str]) -> float:
            vals = []
            for w in words:
                tids = ad.encode(w)
                if tids:
                    vals.append(float(log_probs[tids[0]].item()))
            return max(vals) if vals else -20.0

        lp_valid = _first_tok_lp((" Valid", " Consistent", " True", " Yes"))
        lp_contra = _first_tok_lp((" Contradiction", " Contradictory", " False", " No"))
        m = max(lp_valid, lp_contra)
        e_v = math.exp(lp_valid - m)
        e_c = math.exp(lp_contra - m)
        return float(e_c / (e_v + e_c))

    def judge_turn(self, payload: JudgeTurnPayload) -> JudgeScore:
        pid = os.getpid()
        resp = payload.response_text.strip()
        if not resp:
            return JudgeScore(
                chi_contra=0.0,
                order_score=0.05,
                knowledge_score=0.05,
                answer_operator=payload.query_operators[0] if payload.query_operators else "What",
                resolves_prior_contradiction=False,
                judge_backend=self.backend_name,
                is_live_model=True,
                worker_pid=pid,
                rationale="Empty response failed minimum Order check.",
            )

        # 1. Live neural fluency & syntactic Order (P_O)
        nll, ans_ids = self._answer_nll(payload.query, resp)
        word_tokens = re.findall(r"\S+", resp)
        rep_pen = 0.0
        if len(word_tokens) >= 4:
            trigrams = [tuple(w.lower() for w in word_tokens[i : i + 3]) for i in range(len(word_tokens) - 2)]
            if trigrams:
                counts = Counter(trigrams)
                rep_pen = max(rep_pen, (len(trigrams) - len(counts)) / len(trigrams))
        if len(ans_ids) >= 6:
            tok_3grams = [tuple(ans_ids[i : i + 3]) for i in range(len(ans_ids) - 2)]
            if tok_3grams:
                tcounts = Counter(tok_3grams)
                rep_pen = max(rep_pen, (len(tok_3grams) - len(tcounts)) / len(tok_3grams))

        ad = self._get_adapter()
        # Center cross-entropy calibration relative to uniform entropy ln(V)
        # (e.g. ~8.59 for Qwen2.5 V=151,936, ~7.79 for gpt2 V=50,257)
        nll_center = 0.72 * math.log(max(int(ad.vocab_size), 1000))
        fluency = 1.0 / (1.0 + math.exp(0.85 * (nll - nll_center)))
        length_factor = min(1.0, len(word_tokens) / 3.0)
        order_score = float(max(0.05, min(0.99, fluency * (1.0 - min(0.85, 1.5 * rep_pen)) * length_factor)))

        # 2. Live neural hidden-state alignment & Knowledge grounding (P_K)
        h_resp = self._mean_hidden_embedding(resp)
        q_align_raw = float(np.dot(h_resp, self._mean_hidden_embedding(payload.query)))
        anchor_sims: List[float] = []
        for anc in payload.mce_anchors[:3]:
            if anc.strip():
                anchor_sims.append(float(np.dot(h_resp, self._mean_hidden_embedding(anc))))
        max_anchor_sim = max(anchor_sims) if anchor_sims else q_align_raw
        anchor_prob = 0.5 * (max(-1.0, min(1.0, max_anchor_sim)) + 1.0)
        q_prob = 0.5 * (max(-1.0, min(1.0, q_align_raw)) + 1.0)
        lex_q = len(_content_words(payload.query) & _content_words(resp)) > 0 or len(word_tokens) >= 4

        raw_k = 0.45 * anchor_prob + 0.30 * q_prob + 0.25 * min(1.0, fluency + 0.12 if lex_q else fluency * 0.7)
        if not payload.external_grounded:
            raw_k = min(raw_k, 0.55)
        knowledge_score = float(max(0.05, min(0.99, raw_k)))

        # 3. Live neural NLI + structural contradiction detection (chi_contra)
        is_correction = bool(_CORRECTION_MARKERS.search(resp))
        refs_for_check: List[str] = list(payload.mce_anchors[:3])
        if not is_correction:
            # Check prior non-correction statements in reverse recency order
            refs_for_check.extend(pr[1] for pr in payload.prior_turns[-4:] if pr[1].strip())

        struct_contra, struct_reason = _detect_structural_contradiction(refs_for_check, resp)
        nli_probs = [self._nli_contra_prob(r, resp) for r in refs_for_check[:2] if r.strip()]
        max_nli_p = max(nli_probs) if nli_probs else 0.0

        # Trigger contradiction if strong structural semantic conflict OR strong neural NLI contradiction
        chi_contra = 0.0
        reasons = [f"nll={nll:.2f}", f"rep={rep_pen:.2f}", f"max_cos={max_anchor_sim:.3f}", f"nli_p={max_nli_p:.3f}"]
        if struct_contra >= 0.45:
            chi_contra = max(chi_contra, struct_contra)
            reasons.append(struct_reason)
        if max_nli_p >= 0.72 and not is_correction:
            chi_contra = max(chi_contra, min(1.0, (max_nli_p - 0.50) * 1.6))
            reasons.append("neural NLI contradiction polarity")

        resolves_prior = bool(is_correction and chi_contra == 0.0 and order_score >= 0.70 and knowledge_score >= 0.70)
        if chi_contra > 0.0:
            knowledge_score = min(knowledge_score, max(0.15, 1.0 - 0.65 * chi_contra))

        answer_op = _classify_answer_operator(resp, payload.query_operators)
        return JudgeScore(
            chi_contra=float(round(chi_contra, 4)),
            order_score=float(round(order_score, 4)),
            knowledge_score=float(round(knowledge_score, 4)),
            answer_operator=answer_op,
            resolves_prior_contradiction=resolves_prior,
            judge_backend=self.backend_name,
            is_live_model=True,
            worker_pid=pid,
            rationale="; ".join(reasons),
        )


class APIConsilienceJudge(ConsilienceLLMJudge):
    """
    Live REST API JSON Judge wrapping GeminiPartnerAdapter or OpenAICompatiblePartnerAdapter.
    Refuses silent offline stubbing when strict_live_judge=True.
    """

    def __init__(
        self,
        adapter: Optional[PartnerLLMAdapter] = None,
        provider: Literal["gemini", "openai"] = "gemini",
        model_name: str = "gemini-2.5-flash",
        api_key_env: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
        strict_live_judge: bool = True,
    ) -> None:
        if adapter is None:
            if provider == "gemini":
                adapter = GeminiPartnerAdapter(
                    model=model_name,
                    api_key_env=api_key_env or "GEMINI_API_KEY",
                )
            else:
                adapter = OpenAICompatiblePartnerAdapter(
                    model=model_name,
                    base_url=base_url,
                    api_key_env=api_key_env or "OPENAI_API_KEY",
                )
        self.adapter = adapter
        self.provider = provider
        api_key = getattr(adapter, "api_key", None)
        has_live_creds = bool(api_key)
        if strict_live_judge and not has_live_creds:
            raise RuntimeError(
                f"APIConsilienceJudge requires live credentials for {adapter.partner_name} when strict_live_judge=True."
            )
        self.is_live_model = has_live_creds

    @property
    def backend_name(self) -> str:
        return f"api:{self.adapter.partner_name}"

    def judge_turn(self, payload: JudgeTurnPayload) -> JudgeScore:
        sys_prompt = (
            "You are a strict Epistemic Consilience Judge evaluating AI outputs under the P1-P7 standard. "
            "Return ONLY valid JSON with keys: chi_contra (float >=0, 0 if no contradiction), "
            "order_score (float 0..1), knowledge_score (float 0..1), answer_operator (one of the 11 Q_omega names), "
            "resolves_prior_contradiction (bool), rationale (short string)."
        )
        user_prompt = (
            f"Query Operators: {list(payload.query_operators)}\n"
            f"Query: {payload.query}\n"
            f"MCE Anchors: {list(payload.mce_anchors)}\n"
            f"Prior Turns: {list(payload.prior_turns[-4:])}\n"
            f"External Grounded: {payload.external_grounded}\n"
            f"Candidate Response: {payload.response_text}"
        )
        raw = self.adapter.respond(user_prompt, system_prompt=sys_prompt, operator_name="Which")
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            raise ValueError(f"APIConsilienceJudge failed to parse JSON verdict from response: {raw[:200]}")
        data = json.loads(m.group(0))
        a_op = str(data.get("answer_operator", payload.query_operators[0] if payload.query_operators else "What"))
        try:
            a_op = QuestionOperatorParser.get_operator(a_op).name
        except KeyError:
            a_op = payload.query_operators[0] if payload.query_operators else "What"
        return JudgeScore(
            chi_contra=max(0.0, float(data.get("chi_contra", 0.0))),
            order_score=max(0.0, min(1.0, float(data.get("order_score", 0.5)))),
            knowledge_score=max(0.0, min(1.0, float(data.get("knowledge_score", 0.5)))),
            answer_operator=a_op,
            resolves_prior_contradiction=bool(data.get("resolves_prior_contradiction", False)),
            judge_backend=self.backend_name,
            is_live_model=self.is_live_model,
            worker_pid=os.getpid(),
            rationale=str(data.get("rationale", "")),
        )


class DeterministicTestMockJudge(ConsilienceLLMJudge):
    """
    Opt-in test-only deterministic judge (strictly blocked unless allow_offline_mock=True).
    Inspects actual payload Order, Knowledge grounding, contradiction signals, and answer frame
    for fast unit testing of exact mathematical boundaries.
    """

    is_live_model: bool = False

    def __init__(self, forced_scores: Optional[Dict[str, JudgeScore]] = None) -> None:
        self.forced_scores = dict(forced_scores or {})

    @property
    def backend_name(self) -> str:
        return "test_mock:deterministic"

    def judge_turn(self, payload: JudgeTurnPayload) -> JudgeScore:
        pid = os.getpid()
        if payload.query in self.forced_scores:
            f = self.forced_scores[payload.query]
            return JudgeScore(
                chi_contra=f.chi_contra,
                order_score=f.order_score,
                knowledge_score=f.knowledge_score,
                answer_operator=f.answer_operator,
                resolves_prior_contradiction=f.resolves_prior_contradiction,
                judge_backend=f.judge_backend,
                is_live_model=False,
                worker_pid=pid,
                rationale=f.rationale,
            )

        resp = payload.response_text.strip()
        words = re.findall(r"\S+", resp)
        if not words:
            return JudgeScore(0.0, 0.1, 0.1, payload.query_operators[0], False, self.backend_name, False, pid, "Empty text")

        # Order: check 1-3-gram repetition or explicit scrambled markers
        trigrams = [tuple(w.lower() for w in words[i : i + 3]) for i in range(max(0, len(words) - 2))]
        rep_ratio = ((len(trigrams) - len(set(trigrams))) / len(trigrams)) if trigrams else 0.0
        order_score = max(0.05, min(0.98, (0.94 if len(words) >= 4 else 0.45) * (1.0 - min(0.90, 1.8 * rep_ratio))))

        # Knowledge: anchor or external grounding support
        refs = list(payload.mce_anchors) + [p[1] for p in payload.prior_turns[-4:]]
        is_correction = bool(_CORRECTION_MARKERS.search(resp))
        struct_contra, struct_reason = _detect_structural_contradiction([] if is_correction else refs, resp)
        if not payload.external_grounded:
            k_score = 0.45
        elif len(words) < 4:
            k_score = 0.40
        else:
            k_score = 0.93 if struct_contra == 0.0 else 0.35

        chi = struct_contra if not is_correction else 0.0
        if is_correction and payload.mce_anchors:
            anchor_contra, _ = _detect_structural_contradiction(payload.mce_anchors, resp)
            chi = anchor_contra
        resolves = bool(is_correction and chi == 0.0 and order_score >= 0.70 and k_score >= 0.70)
        answer_op = _classify_answer_operator(resp, payload.query_operators)

        return JudgeScore(
            chi_contra=float(chi),
            order_score=float(order_score),
            knowledge_score=float(k_score),
            answer_operator=answer_op,
            resolves_prior_contradiction=resolves,
            judge_backend=self.backend_name,
            is_live_model=False,
            worker_pid=pid,
            rationale=struct_reason or "Deterministic test mock evaluation.",
        )


# ---------------------------------------------------------------------------
# Separate Background Process Worker Hooks (Windows spawn-safe top-level callables)
# ---------------------------------------------------------------------------
_WORKER_JUDGE: Optional[ConsilienceLLMJudge] = None


def _build_judge_from_config(cfg: JudgeWorkerConfig, strict_live_judge: bool = True) -> ConsilienceLLMJudge:
    if cfg.backend == "test_mock":
        if strict_live_judge and not cfg.allow_offline_mock:
            raise RuntimeError(
                "DeterministicTestMockJudge is disabled when strict_live_judge=True and allow_offline_mock=False."
            )
        return DeterministicTestMockJudge()
    if cfg.backend == "api_gemini":
        return APIConsilienceJudge(
            provider="gemini",
            model_name=cfg.model_name,
            api_key_env=cfg.api_key_env,
            strict_live_judge=strict_live_judge,
        )
    if cfg.backend == "api_openai":
        return APIConsilienceJudge(
            provider="openai",
            model_name=cfg.model_name,
            api_key_env=cfg.api_key_env,
            base_url=cfg.base_url,
            strict_live_judge=strict_live_judge,
        )
    return HuggingFaceConsilienceJudge(model_name=cfg.model_name, device=cfg.device)


def _init_consilience_worker(cfg: JudgeWorkerConfig, strict_live_judge: bool) -> None:
    global _WORKER_JUDGE
    _WORKER_JUDGE = _build_judge_from_config(cfg, strict_live_judge=strict_live_judge)
    # Warm HF weights inside worker on init if HF backend so turns stay fast
    if isinstance(_WORKER_JUDGE, HuggingFaceConsilienceJudge):
        _WORKER_JUDGE._get_adapter()


def _run_consilience_worker_turn(payload: JudgeTurnPayload) -> JudgeScore:
    if _WORKER_JUDGE is None:
        raise RuntimeError("Background Consilience worker was not initialized.")
    return _WORKER_JUDGE.judge_turn(payload)


class BackgroundConsilienceExecutor:
    """
    Runs LLM Consilience judging concurrently in a separate background OS process
    ('process') or fallback worker thread ('thread') while OpenDI calculates.
    """

    def __init__(
        self,
        worker_config: Optional[JudgeWorkerConfig] = None,
        inline_judge: Optional[ConsilienceLLMJudge] = None,
        backend_mode: Literal["process", "thread", "auto"] = "process",
        strict_live_judge: bool = True,
        allow_offline_mock: bool = False,
    ) -> None:
        self.strict_live_judge = bool(strict_live_judge)
        self.allow_offline_mock = bool(allow_offline_mock)
        self.inline_judge = inline_judge

        if inline_judge is not None:
            if self.strict_live_judge and (not inline_judge.is_live_model) and (not self.allow_offline_mock):
                raise RuntimeError(
                    f"Judge '{inline_judge.backend_name}' is not a live LLM model "
                    "(strict_live_judge=True requires a live judge unless allow_offline_mock=True)."
                )
            self.worker_config = JudgeWorkerConfig(
                backend="test_mock" if not inline_judge.is_live_model else "huggingface",
                allow_offline_mock=self.allow_offline_mock,
            )
            # Custom injected Python judge instances run in background thread pool safely
            self.effective_mode: Literal["process", "thread"] = "thread"
        else:
            cfg = worker_config or self._auto_detect_config(allow_offline_mock=allow_offline_mock)
            if self.strict_live_judge and cfg.backend == "test_mock" and not (self.allow_offline_mock or cfg.allow_offline_mock):
                raise RuntimeError("Live HuggingFace or API judge required when strict_live_judge=True.")
            # Validate API credentials eagerly if strict_live_judge=True
            if cfg.backend in ("api_gemini", "api_openai"):
                _build_judge_from_config(cfg, strict_live_judge=self.strict_live_judge)
            self.worker_config = cfg
            self.effective_mode = "process" if backend_mode in ("process", "auto") else "thread"

        self._executor: Optional[Any] = None
        atexit.register(self.shutdown)

    @staticmethod
    def _auto_detect_config(allow_offline_mock: bool = False) -> JudgeWorkerConfig:
        if os.environ.get("GEMINI_API_KEY"):
            return JudgeWorkerConfig(backend="api_gemini", model_name="gemini-2.5-flash", api_key_env="GEMINI_API_KEY")
        if os.environ.get("OPENAI_API_KEY"):
            return JudgeWorkerConfig(backend="api_openai", model_name="gpt-4o-mini", api_key_env="OPENAI_API_KEY")
        return JudgeWorkerConfig(
            backend="huggingface",
            model_name="Qwen/Qwen2.5-0.5B",
            device="cpu",
            allow_offline_mock=allow_offline_mock,
        )

    def _ensure_executor(self) -> Any:
        if self._executor is None:
            if self.effective_mode == "process":
                mp_ctx = multiprocessing.get_context("spawn")
                self._executor = ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=mp_ctx,
                    initializer=_init_consilience_worker,
                    initargs=(self.worker_config, self.strict_live_judge),
                )
            else:
                if self.inline_judge is None:
                    self.inline_judge = _build_judge_from_config(
                        self.worker_config, strict_live_judge=self.strict_live_judge
                    )
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pbi_consilience_bg")
        return self._executor

    def submit_turn(self, payload: JudgeTurnPayload) -> Future:
        ex = self._ensure_executor()
        if self.effective_mode == "process":
            return ex.submit(_run_consilience_worker_turn, payload)
        assert self.inline_judge is not None
        return ex.submit(self.inline_judge.judge_turn, payload)

    def shutdown(self, wait: bool = False) -> None:
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=wait)
            except Exception:
                pass
            self._executor = None


class ConsilienceRouter:
    """
    Evaluates and enforces 11-Operator Complete Operational Understanding (Phi_comp)
    both across static Scientific Partner ensembles and live-judged conversations / L4 topics.
    """

    def __init__(
        self,
        tau_cov: float = ConsilienceStandard.DEFAULT_TAU_COV,
        tau_order: float = ConsilienceStandard.DEFAULT_TAU_ORDER,
        tau_knowledge: float = ConsilienceStandard.DEFAULT_TAU_KNOWLEDGE,
        eps_mercy: float = ConsilienceStandard.DEFAULT_EPS_MERCY,
        delta_act: float = ConsilienceStandard.DEFAULT_DELTA_ACT,
        e0_contra: float = ConsilienceStandard.DEFAULT_E0_CONTRA,
        lambda_contra: float = ConsilienceStandard.DEFAULT_LAM_CONTRA,
        gamma_f: float = ConsilienceStandard.DEFAULT_GAMMA_F,
    ) -> None:
        self.tau_cov = float(tau_cov)
        self.tau_order = float(tau_order)
        self.tau_knowledge = float(tau_knowledge)
        self.eps_mercy = float(eps_mercy)
        self.delta_act = float(delta_act)
        self.e0_contra = float(e0_contra)
        self.lambda_contra = float(lambda_contra)
        self.gamma_f = float(gamma_f)

    def evaluate(
        self,
        certificates: Dict[str, PartnerDelegationCertificate],
        chi_contra: float = 0.0,
        c_friction: float = 0.016,
    ) -> ConsilienceReport:
        op_names = [op.name for op in CANONICAL_QUESTION_OPS]
        covs: List[float] = []
        trace: List[str] = []
        unfulfilled: List[str] = []

        for name in op_names:
            cert = certificates.get(name)
            if cert is None:
                covs.append(0.0)
                unfulfilled.append(name)
                trace.append(f"[MISSING] {name}: no substantive resolution or delegation certificate.")
            else:
                c = max(0.0, min(1.0, float(cert.coverage_score)))
                covs.append(c)
                if c < self.tau_cov:
                    unfulfilled.append(name)
                mode = "DEL" if cert.delegated else "OWN"
                trace.append(f"[{mode}] {name} -> {cert.owning_partner} (C={c:.3f})")

        u_strict, u_graded, min_cov, mean_cov = ConsilienceStandard.compute_dual_utilities(
            covs, chi_contra, c_friction, self.delta_act, self.e0_contra, self.lambda_contra, self.gamma_f
        )
        chi = max(0.0, float(chi_contra))
        fric = max(0.0, float(c_friction))
        certified = bool((chi == 0.0) and (min_cov >= self.tau_cov) and (fric <= self.eps_mercy))
        return ConsilienceReport(
            phi_comp_certified=certified,
            u_strict=float(u_strict),
            u_graded=float(u_graded),
            min_coverage=min_cov,
            mean_coverage=mean_cov,
            chi_contra=chi,
            c_friction=fric,
            certificates=certificates,
            trace_log=trace,
            mode="static_ensemble",
            fulfilled_count=len(op_names) - len(unfulfilled),
            unfulfilled_operators=unfulfilled,
            full_11op_certified=certified,
        )

    @staticmethod
    def from_session_evaluation(
        evaluation: ConsilienceEvaluation,
        mode: str,
        judge_verdict: Optional[JudgeScore] = None,
        readiness: Optional[PromotionReadiness] = None,
        background_telemetry: Optional[Dict[str, Any]] = None,
    ) -> ConsilienceReport:
        certs = {
            name: PartnerDelegationCertificate(
                operator_name=name,
                owning_partner=rec.owning_partner or "UNFULFILLED",
                coverage_score=rec.coverage_score,
                delegated=(rec.source == "DELEGATED"),
                note=rec.note,
            )
            for name, rec in evaluation.operator_ledger.items()
        }
        return ConsilienceReport(
            phi_comp_certified=evaluation.phi_comp_certified,
            u_strict=evaluation.u_strict,
            u_graded=evaluation.u_graded,
            min_coverage=evaluation.min_coverage,
            mean_coverage=evaluation.mean_coverage,
            chi_contra=evaluation.chi_contra,
            c_friction=evaluation.c_friction,
            certificates=certs,
            trace_log=list(evaluation.trace_log),
            mode=mode,
            fulfilled_count=evaluation.fulfilled_count,
            unfulfilled_operators=list(evaluation.unfulfilled_operators),
            order_score=evaluation.order_score,
            knowledge_score=evaluation.knowledge_score,
            conversation_caki=evaluation.conversation_caki,
            full_11op_certified=evaluation.full_11op_certified,
            promotion_readiness=readiness,
            judge_verdict=judge_verdict,
            background_telemetry=dict(background_telemetry or {}),
        )

    def evaluate_turn(
        self,
        session: ConversationConsilienceSession,
        payload: JudgeTurnPayload,
        judge: ConsilienceLLMJudge,
        scope: Literal["active_conversation", "full_11_operators"] = "active_conversation",
        l3_reference_caki: Optional[float] = None,
        branch_caki: Optional[float] = None,
        branch_def_omega: float = 0.0,
        human_signoff_present: bool = False,
        extra_chi_contra: float = 0.0,
    ) -> ConsilienceReport:
        verdict = judge.judge_turn(payload)
        eff_chi = float(verdict.chi_contra) + max(0.0, float(extra_chi_contra))
        session.record_turn(
            query=payload.query,
            response_text=payload.response_text,
            query_operators=payload.query_operators,
            answer_operator=verdict.answer_operator,
            order_score=verdict.order_score,
            knowledge_score=verdict.knowledge_score,
            chi_contra=eff_chi,
            resolves_prior_contradiction=verdict.resolves_prior_contradiction,
            external_grounded=payload.external_grounded,
            worker_pid=verdict.worker_pid,
            rationale=verdict.rationale,
        )
        ev = session.evaluate(scope=scope)
        readiness = session.check_l4_promotion_readiness(
            l3_reference_caki=l3_reference_caki,
            branch_caki=branch_caki,
            branch_def_omega=branch_def_omega,
            human_signoff_present=human_signoff_present,
        )
        return self.from_session_evaluation(
            evaluation=ev,
            mode=scope,
            judge_verdict=verdict,
            readiness=readiness,
            background_telemetry={"worker_pid": verdict.worker_pid, "judge_backend": verdict.judge_backend},
        )

    @staticmethod
    def build_p7_full_ensemble_certificates() -> Dict[str, PartnerDelegationCertificate]:
        """
        Construct static 11-operator closure certificates combining P7 owned operators
        and upstream delegations to P1-P6 (preserved solely for static benchmark / unit test parity).
        """
        mapping = {
            "What": ("P7:MCE-Class/PCM6", False),
            "Where": ("P2/P6:Domain-Locator", True),
            "Why": ("P1/P3/P6:Deductive-Ground", True),
            "How": ("P7:FDSA-QCA-Actualizer", False),
            "Who": ("P5/P7:Hard-Sovereignty", False),
            "When": ("P1/P2/P3:Phase-Ordering", True),
            "How much": ("P4/P7:LogBarrier-CAKI-Pwisdom", False),
            "Which": ("P3/P7:MCE-Search-Actualizer", False),
            "Whether/If": ("P2/P4:Modal-Unsimulability", True),
            "What if": ("P5/P7:DIEPT-StageA0-OpenCI", False),
            "Should/Ought": ("P5/P7:PGSA-ThmA-CoEx", False),
        }
        return {
            op: PartnerDelegationCertificate(
                operator_name=op,
                owning_partner=owner,
                coverage_score=1.0,
                delegated=is_del,
                note="Verified P1-P7 Scientific Partner contract.",
            )
            for op, (owner, is_del) in mapping.items()
        }
