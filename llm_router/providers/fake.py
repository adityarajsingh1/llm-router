"""
A provider that never leaves the process, for tests and for trying the router without API keys.

    fake = FakeProvider(reply=lambda req: "4" if "2 + 2" in req.prompt_text() else "not sure")
    fake = FakeProvider(fail={"small": ProviderError("overloaded", retryable=True)})

By default it echoes the last user message. Every request it gets is kept in `calls`, so a test can
check which model the router picked and what it sent.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping

from llm_router.providers import ChatRequest, ChatResponse, ProviderError, register


def count_tokens(text: str) -> int:
    """Words, as a stand-in for tokens. Real tokenizers give more (about 1.3 per English word),
    but the fake only needs counts that grow with the text."""
    return len(text.split())


def echo(request: ChatRequest) -> str:
    users = [m.content for m in request.messages if m.role == "user"]
    return users[-1] if users else ""


@register("fake")
class FakeProvider:
    name = "fake"

    def __init__(
        self,
        reply: str | Callable[[ChatRequest], str] = echo,
        fail: Mapping[str, ProviderError] | None = None,
        latency_ms: float = 0.0,
    ) -> None:
        self.reply = reply
        # model id -> the error to raise for it
        self.fail = dict(fail or {})
        self.latency_ms = latency_ms
        self.calls: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.calls.append(request)
        start = time.perf_counter()
        if self.latency_ms:
            await asyncio.sleep(self.latency_ms / 1000)
        if request.model in self.fail:
            raise self.fail[request.model]
        text = self.reply(request) if callable(self.reply) else self.reply
        finish = "stop"
        if request.max_tokens is not None and count_tokens(text) > request.max_tokens:
            text = " ".join(text.split()[: request.max_tokens])
            finish = "length"
        return ChatResponse(
            text=text,
            model=request.model,
            input_tokens=count_tokens(request.prompt_text()),
            output_tokens=count_tokens(text),
            finish_reason=finish,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
