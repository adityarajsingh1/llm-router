"""
A provider for any API that speaks OpenAI's chat completions format: OpenAI itself, and the many
servers and gateways that copy it (vLLM, Ollama's /v1, LM Studio, OpenRouter, Together, Groq...).

In the catalog::

    providers:
      openai:
        base_url: https://api.openai.com/v1
        api_key_env: OPENAI_API_KEY      # the variable's name, not the key
    models:
      - {name: small, provider: openai, model: <the API's model id>, ...}

To use two such APIs at once, register the class under a second name in your own code
(`register("local")(OpenAICompatProvider)`) and give each its own settings.

Needs httpx (the `server` extra).
"""

from __future__ import annotations

import os
import time
from typing import Any

from llm_router.providers import ChatRequest, ChatResponse, ProviderError, register

# worth trying again, or trying another model: rate limits, timeouts and server trouble
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


@register("openai")
class OpenAICompatProvider:
    name = "openai"

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str | None = "OPENAI_API_KEY",
        timeout: float = 60.0,
        headers: dict[str, str] | None = None,
        transport: Any = None,
    ) -> None:
        import httpx

        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        # transport is for tests (httpx.MockTransport); leave it out otherwise
        self._client = httpx.AsyncClient(timeout=timeout, transport=transport, headers=headers or {})

    def _auth(self) -> dict[str, str]:
        if not self.api_key_env:
            return {}  # a local server that needs no key
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ProviderError(f"{self.api_key_env} isn't set", status=401)
        return {"Authorization": f"Bearer {key}"}

    async def complete(self, request: ChatRequest) -> ChatResponse:
        import httpx

        body: dict[str, Any] = {
            "model": request.model,
            "messages": [m.model_dump() for m in request.messages],
        }
        if request.max_tokens is not None:
            body["max_tokens"] = request.max_tokens
        if request.temperature is not None:
            body["temperature"] = request.temperature
        start = time.perf_counter()
        try:
            r = await self._client.post(f"{self.base_url}/chat/completions", json=body, headers=self._auth())
        except httpx.TimeoutException as e:
            raise ProviderError(f"timed out: {e}", retryable=True) from e
        except httpx.TransportError as e:
            raise ProviderError(f"couldn't reach {self.base_url}: {e}", retryable=True) from e
        latency = (time.perf_counter() - start) * 1000
        if r.status_code >= 400:
            raise ProviderError(
                f"{r.status_code} from {request.model}: {_error_message(r)}",
                retryable=r.status_code in RETRYABLE_STATUS,
                status=r.status_code,
            )
        try:
            data = r.json()
            choice = data["choices"][0]
            usage = data.get("usage") or {}
            return ChatResponse(
                text=choice["message"].get("content") or "",
                model=data.get("model", request.model),
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                finish_reason=choice.get("finish_reason") or "stop",
                latency_ms=latency,
            )
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"unexpected response from {request.model}: {e}", retryable=True) from e

    async def aclose(self) -> None:
        await self._client.aclose()


def _error_message(r: Any) -> str:
    try:
        return str(r.json()["error"]["message"])
    except (ValueError, KeyError, TypeError):
        return str(r.text[:200] or r.reason_phrase)
