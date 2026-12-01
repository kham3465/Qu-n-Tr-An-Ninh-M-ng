"""OpenAI-compatible and Anthropic API backends for FPShield triage."""
from __future__ import annotations

import os
from typing import Any

from .llm import LLMBackend


class APILLMBackend(LLMBackend):
    """Call any OpenAI-compatible chat API (GPT-4o, Mistral, local vLLM/Ollama, etc.)."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("API_KEY", "")
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries

    def generate(self, system: str, user: str, *, temperature: float = 0.0, max_new_tokens: int = 512) -> str:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("pip install openai  # required for APILLMBackend")

        client_kwargs: dict[str, Any] = {
            "api_key": self.api_key,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
        }
        if self.base_url:
            client_kwargs["base_url"] = self.base_url

        client = OpenAI(**client_kwargs)
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_new_tokens,
        )
        return resp.choices[0].message.content or ""


class AnthropicLLMBackend(LLMBackend):
    """Call Anthropic Claude API directly (not via openai compatibility layer)."""

    DEFAULT_MODEL = "claude-3-5-haiku-20241022"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.timeout = timeout
        self.max_retries = max_retries

    def generate(self, system: str, user: str, *, temperature: float = 0.0, max_new_tokens: int = 512) -> str:
        try:
            import anthropic
        except ImportError:
            raise ImportError("pip install anthropic  # required for AnthropicLLMBackend")

        client = anthropic.Anthropic(
            api_key=self.api_key,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        msg = client.messages.create(
            model=self.model,
            max_tokens=max_new_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        block = msg.content[0] if msg.content else None
        return block.text if block and hasattr(block, "text") else ""


_OPENAI_DEFAULT = "gpt-4o-mini"
_ANTHROPIC_DEFAULT = "claude-3-5-haiku-20241022"


def get_api_backend(
    provider: str = "openai",
    model: str | None = None,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    **kwargs: Any,
) -> LLMBackend:
    """Factory for API backends.

    provider: "openai" | "anthropic" | "mock"
    model: override default model for the provider
    base_url: for openai-compatible local servers (vLLM, Ollama, LM Studio)
    """
    from .llm import MockLLM

    if provider == "mock":
        return MockLLM()
    if provider == "anthropic":
        return AnthropicLLMBackend(
            model=model or _ANTHROPIC_DEFAULT,
            api_key=api_key,
            **kwargs,
        )
    if provider in ("openai", "openai-compatible"):
        return APILLMBackend(
            model=model or _OPENAI_DEFAULT,
            api_key=api_key,
            base_url=base_url,
            **kwargs,
        )
    raise ValueError(f"Unknown provider: {provider!r}. Use 'openai', 'anthropic', or 'mock'.")
