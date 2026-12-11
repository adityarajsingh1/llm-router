"""
An OpenAI-compatible HTTP proxy, so an existing app can use the router by changing its base URL.

    llm-router serve --catalog my-models.yaml
    # then point the app at http://localhost:8000/v1

`POST /v1/chat/completions` accepts the usual body. The `model` field picks how to route:

- `auto`: the router decides (the server's default policy);
- `auto:quality`, `auto:budget`, `auto:fast`, `auto:balanced`: the router decides with that policy;
- a catalog model's name: no routing, that model (but still logged and costed).

Anything else a request wants to say to the router goes in an extra `router` object in the body,
with the same keys as `RouteOptions` (`policy`, `min_quality`, `max_cost`, `allowed`). The
response is a normal chat completion, plus a `router` object saying which model answered, why,
and what each attempt cost, and an `x-router-model` header.

Needs the `server` extra (`pip install -e ".[server]"`). Streaming isn't supported yet; a request
with `"stream": true` gets a clear 400 rather than a hang.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from llm_router import __version__
from llm_router.catalog import CatalogError
from llm_router.escalation import EscalationError, Result, RoutedClient
from llm_router.policy import POLICIES, RouteOptions
from llm_router.providers import Message, ProviderError

AUTO = "auto"


class ChatCompletionRequest(BaseModel):
    # OpenAI clients send plenty of fields we don't use (top_p, user, ...); ignore them
    model_config = ConfigDict(extra="ignore")

    model: str = AUTO
    messages: list[Message] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0, le=2)
    stream: bool = False
    router: dict[str, Any] = Field(default_factory=dict)


def error(status: int, message: str, kind: str = "invalid_request_error") -> JSONResponse:
    """An error in OpenAI's shape, which client libraries know how to raise."""
    return JSONResponse({"error": {"message": message, "type": kind, "code": status}}, status_code=status)


def options_for(body: ChatCompletionRequest) -> RouteOptions:
    data = dict(body.router)
    if body.model == AUTO:
        pass
    elif body.model.startswith(AUTO + ":"):
        data.setdefault("policy", body.model.split(":", 1)[1])
    else:
        data["model"] = body.model
    return RouteOptions.from_mapping(data)


def completion(result: Result) -> dict[str, Any]:
    r, d = result.response, result.decision
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": result.model.name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": r.text},
                "finish_reason": r.finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": r.input_tokens,
            "completion_tokens": r.output_tokens,
            "total_tokens": r.input_tokens + r.output_tokens,
        },
        "router": {
            "model": result.model.name,
            "task": d.classification.task,
            "difficulty": d.classification.difficulty,
            "confidence": d.classification.confidence,
            "policy": d.policy,
            "min_quality": d.min_quality,
            "reasons": d.classification.reasons + d.notes,
            "attempts": [
                {"model": a.model, "outcome": a.outcome, "cost": a.cost, "latency_ms": round(a.latency_ms, 1)}
                for a in result.attempts
            ],
            "cost": result.cost,
        },
    }


def create_app(client: RoutedClient) -> FastAPI:
    app = FastAPI(title="llm-router", version=__version__)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        names = [AUTO, *(f"{AUTO}:{p}" for p in POLICIES), *(m.name for m in client.router.catalog)]
        return {
            "object": "list",
            "data": [{"id": n, "object": "model", "owned_by": "llm-router"} for n in names],
        }

    @app.post("/v1/chat/completions", response_model=None)
    async def chat(request: Request) -> JSONResponse:
        try:
            body = ChatCompletionRequest.model_validate(await request.json())
        except ValidationError as e:
            first = e.errors()[0]
            return error(400, f"{'.'.join(map(str, first['loc']))}: {first['msg']}")
        except ValueError:
            return error(400, "the body isn't valid JSON")
        if body.stream:
            return error(400, "streaming isn't supported yet; send the request with stream=false")
        try:
            options = options_for(body)
            max_tokens = body.max_completion_tokens or body.max_tokens
            result = await client.complete(body.messages, max_tokens, body.temperature, options)
        except (ValueError, CatalogError) as e:
            return error(400, str(e))
        except EscalationError as e:
            return error(502, str(e), "upstream_error")
        except ProviderError as e:
            status = e.status if e.status and 400 <= e.status < 600 else 502
            return error(status, f"upstream: {e}", "upstream_error")
        return JSONResponse(completion(result), headers={"x-router-model": result.model.name})

    return app
