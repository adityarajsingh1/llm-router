"""
Providers are what actually talk to a model API. The router only needs one method from them:

    class MyProvider:
        name = "my-provider"

        async def complete(self, request: ChatRequest) -> ChatResponse: ...

Register a provider with `@register("name")` in this package, or from your own package through the
`llm_router.providers` entry point, and refer to it by that name in the model catalog. The fake
provider in `llm_router.providers.fake` is the smallest complete example, and it's what the tests
use, so nothing needs an API key.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib.metadata import entry_points
from typing import Any, Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant"]


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Role
    content: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # the provider's model id (ModelSpec.provider_model), filled in by the router
    model: str
    messages: list[Message] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0, le=2)

    def prompt_text(self) -> str:
        return "\n".join(m.content for m in self.messages)


class ChatResponse(BaseModel):
    text: str
    model: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    # "stop" when the model finished, "length" when it hit max_tokens
    finish_reason: str = "stop"
    latency_ms: float = Field(default=0.0, ge=0)


class ProviderError(RuntimeError):
    """A failed call. `retryable` says whether trying again (or another model) might work, as
    with timeouts and rate limits, as opposed to a bad request that will fail anywhere."""

    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status


@runtime_checkable
class Provider(Protocol):
    name: str

    async def complete(self, request: ChatRequest) -> ChatResponse: ...


ProviderFactory = Callable[..., Provider]
F = TypeVar("F", bound=ProviderFactory)
_REGISTRY: dict[str, ProviderFactory] = {}
ENTRY_POINT_GROUP = "llm_router.providers"


def register(name: str) -> Callable[[F], F]:
    """Class decorator: make a provider available under `name`."""

    def deco(factory: F) -> F:
        if name in _REGISTRY and _REGISTRY[name] is not factory:
            raise ValueError(f"a provider called {name!r} is already registered")
        _REGISTRY[name] = factory
        return factory

    return deco


def _load_builtins() -> None:
    # both register themselves; openai_compat only needs httpx once it's used
    from llm_router.providers import fake, openai_compat  # noqa: F401


def available() -> list[str]:
    _load_builtins()
    names = set(_REGISTRY) | {ep.name for ep in entry_points(group=ENTRY_POINT_GROUP)}
    return sorted(names)


def get_provider(name: str, **options: Any) -> Provider:
    """Create the provider registered as `name`, passing `options` to it."""
    _load_builtins()
    factory = _REGISTRY.get(name)
    if factory is None:
        for ep in entry_points(group=ENTRY_POINT_GROUP):
            if ep.name == name:
                factory = ep.load()
                _REGISTRY[name] = factory
                break
    if factory is None:
        raise KeyError(f"no provider called {name!r}; available: {', '.join(available())}")
    provider = factory(**options)
    if not isinstance(provider, Provider):
        raise TypeError(f"provider {name!r} doesn't have a name and an async complete() method")
    return provider
