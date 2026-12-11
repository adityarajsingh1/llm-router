"""
A small client for the proxy, for Python code that doesn't already use the OpenAI SDK.

    from llm_router.client import RouterClient

    client = RouterClient("http://localhost:8000")
    answer = client.chat("Summarise this email: ...", policy="budget")
    answer.text, answer.model, answer.cost

The OpenAI SDK works against the proxy as it is (see the README); this exists to make the
router's own options and its explanation first-class instead of extras.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llm_router.providers import Message


class RouterError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"{status}: {message}")
        self.status = status


@dataclass(frozen=True)
class Answer:
    text: str
    model: str
    task: str
    difficulty: int
    cost: float
    reasons: list[str]
    attempts: list[dict[str, Any]]
    raw: dict[str, Any]


class RouterClient:
    def __init__(
        self, base_url: str = "http://127.0.0.1:8000", timeout: float = 120.0, transport: Any = None
    ) -> None:
        import httpx

        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self._http = httpx.Client(timeout=timeout, transport=transport)

    def chat(
        self,
        messages: str | list[Message] | list[dict[str, str]],
        model: str = "auto",
        max_tokens: int | None = None,
        temperature: float | None = None,
        **router_options: Any,
    ) -> Answer:
        """Send one request. `router_options` are `RouteOptions` fields: policy, min_quality,
        max_cost, allowed."""
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        body: dict[str, Any] = {
            "model": model,
            "messages": [m.model_dump() if isinstance(m, Message) else m for m in messages],
        }
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
        if router_options:
            body["router"] = router_options
        r = self._http.post(f"{self.base_url}/v1/chat/completions", json=body)
        data = r.json()
        if r.status_code >= 400:
            raise RouterError(r.status_code, data.get("error", {}).get("message", r.text))
        info = data["router"]
        return Answer(
            text=data["choices"][0]["message"]["content"],
            model=data["model"],
            task=info["task"],
            difficulty=info["difficulty"],
            cost=info["cost"],
            reasons=info["reasons"],
            attempts=info["attempts"],
            raw=data,
        )

    def models(self) -> list[str]:
        r = self._http.get(f"{self.base_url}/v1/models")
        r.raise_for_status()
        return [m["id"] for m in r.json()["data"]]

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> RouterClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
