"""Pick the LLM from a single string so the agent can run on whatever is free.

SUPPORT_MODEL formats:
    ollama_chat/<model>:cloud   Ollama Cloud through the local, signed-in Ollama daemon (default)
    ollama_chat/<model>         a fully local Ollama model (must support tools)
    ollama_cloud/<model>        Ollama Cloud directly over its API; needs OLLAMA_API_KEY
    gemini-<...>                Google Gemini, native in ADK; needs GOOGLE_API_KEY (e.g. gemini-flash-latest)
    openai/<model>, anthropic/<model>, ...   any other LiteLLM provider string
"""

from __future__ import annotations

import os

from google.adk.models import Gemini
from google.adk.models.base_llm import BaseLlm
from google.adk.models.lite_llm import LiteLlm
from google.genai import types

DEFAULT_MODEL = "ollama_chat/gpt-oss:120b-cloud"
OLLAMA_CLOUD_OPENAI_BASE = "https://ollama.com/v1"

# Free-tier Gemini often answers 429/503 under load; back off and retry instead of failing the turn.
GEMINI_RETRY = types.HttpRetryOptions(attempts=5, initial_delay=2.0, max_delay=30.0,
                                      http_status_codes=[429, 500, 502, 503, 504])


class ModelConfigError(ValueError):
    pass


def resolve_model_name(name: str | None = None) -> str:
    return (name or os.environ.get("SUPPORT_MODEL") or DEFAULT_MODEL).strip()


def make_model(name: str | None = None) -> str | BaseLlm:
    name = resolve_model_name(name)
    if name.startswith("gemini-"):
        return Gemini(model=name, retry_options=GEMINI_RETRY)
    if name.startswith("ollama/"):
        # Per the ADK docs, the plain `ollama` provider can loop on tool calls.
        raise ModelConfigError(f"use 'ollama_chat/...' instead of {name!r}")
    if name.startswith("ollama_cloud/"):
        api_key = os.environ.get("OLLAMA_API_KEY")
        if not api_key:
            raise ModelConfigError("ollama_cloud/... needs OLLAMA_API_KEY (create one at ollama.com/settings/keys)")
        # Ollama Cloud exposes an OpenAI-compatible endpoint.
        model = name.split("/", 1)[1]
        return LiteLlm(model=f"openai/{model}", api_base=OLLAMA_CLOUD_OPENAI_BASE, api_key=api_key)
    if "/" in name and not name.startswith("/") and not name.endswith("/"):
        return LiteLlm(model=name)
    raise ModelConfigError(f"unrecognised model {name!r}; see agents/support/model.py for supported formats")
