"""A scripted stand-in for an LLM, so agent tests run offline and deterministically."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

Step = str | dict[str, Any] | list[dict[str, Any]]
"""A text reply, one function call {"name", "args"}, or several calls in one turn."""


class ScriptedLlm(BaseLlm):
    """Replies from a script chosen by a key found in the first user message.

    The turn number is derived from the request (how many model turns it already
    contains), so the fake is stateless and safe to share across sessions.
    """

    model: str = "scripted"
    scripts: dict[str, list[Step]]
    requests: list[LlmRequest] = []

    def _script_for(self, request: LlmRequest) -> list[Step]:
        first = next((c for c in request.contents if c.role == "user"), None)
        text = " ".join(p.text or "" for p in first.parts) if first and first.parts else ""
        for key, script in self.scripts.items():
            if key != "*" and key in text:
                return script
        return self.scripts["*"]

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.requests.append(llm_request)
        script = self._script_for(llm_request)
        turn = sum(1 for c in llm_request.contents if c.role == "model")
        step = script[turn] if turn < len(script) else "Done."
        if isinstance(step, str):
            parts = [types.Part(text=step)]
        else:
            calls = step if isinstance(step, list) else [step]
            parts = [types.Part(function_call=types.FunctionCall(name=c["name"], args=c["args"])) for c in calls]
        yield LlmResponse(content=types.Content(role="model", parts=parts))


def call(name: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args}
