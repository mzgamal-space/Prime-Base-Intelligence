"""
api_partner.py — Optional API-Level Scientific Partner Adapter (Gemini / OpenAI-Compatible)
===========================================================================================
Reads credentials strictly from environment variables (GEMINI_API_KEY / OPENAI_API_KEY).
Gracefully falls back to OfflineMockPartnerAdapter when no key is set or offline mode is chosen.
"""

from __future__ import annotations

import os
from typing import Optional

from pbi.adapters.base import PartnerLLMAdapter
from pbi.adapters.simulator import OfflineMockPartnerAdapter

try:
    import httpx

    HAS_HTTPX = True
except Exception:  # pragma: no cover
    httpx = None  # type: ignore
    HAS_HTTPX = False


class OpenAICompatiblePartnerAdapter(PartnerLLMAdapter):
    """Lightweight OpenAI-compatible chat completions Scientific Partner client."""

    def __init__(
        self,
        name: str = "OpenAI_Partner",
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout_s: float = 30.0,
    ) -> None:
        self._name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        self.timeout_s = float(timeout_s)
        self._fallback = OfflineMockPartnerAdapter(name=f"{name}_OfflineFallback", domain_specialty=model)

    @property
    def partner_name(self) -> str:
        return self._name

    def respond(self, prompt: str, system_prompt: str = "", operator_name: str = "What") -> str:
        if not self.api_key or not HAS_HTTPX:
            return self._fallback.respond(prompt, system_prompt=system_prompt, operator_name=operator_name)
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload = {"model": self.model, "messages": messages, "temperature": 0.2}
        resp = httpx.post(f"{self.base_url}/chat/completions", headers=headers, json=payload, timeout=self.timeout_s)
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"])


class GeminiPartnerAdapter(PartnerLLMAdapter):
    """Lightweight Google Gemini REST API Scientific Partner client."""

    def __init__(
        self,
        name: str = "Gemini_Partner",
        model: str = "gemini-2.5-flash",
        api_key_env: str = "GEMINI_API_KEY",
        timeout_s: float = 30.0,
    ) -> None:
        self._name = name
        self.model = model
        self.api_key = os.environ.get(api_key_env, "")
        self.timeout_s = float(timeout_s)
        self._fallback = OfflineMockPartnerAdapter(name=f"{name}_OfflineFallback", domain_specialty=model)

    @property
    def partner_name(self) -> str:
        return self._name

    def respond(self, prompt: str, system_prompt: str = "", operator_name: str = "What") -> str:
        if not self.api_key or not HAS_HTTPX:
            return self._fallback.respond(prompt, system_prompt=system_prompt, operator_name=operator_name)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        full_text = f"{system_prompt}\n\n{prompt}".strip() if system_prompt else prompt
        payload = {"contents": [{"parts": [{"text": full_text}]}]}
        resp = httpx.post(url, json=payload, timeout=self.timeout_s)
        resp.raise_for_status()
        data = resp.json()
        return str(data["candidates"][0]["content"]["parts"][0]["text"])
