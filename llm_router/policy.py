"""
Policies: how much quality to ask for, and what to optimise among the models that are good enough.

- `balanced` (the default): a model at least as good as the request's difficulty, cheapest first.
- `quality`: one level above the difficulty, for when a wrong answer costs more than the model.
- `budget`: one level below it, for bulk work where some misses are fine.
- `fast`: as good as `balanced`, but the lowest latency in the catalog rather than the lowest price.

A request can also carry its own options (`RouteOptions`): a policy, a fixed model, a minimum
quality, a spending cap, or the list of models it may use. Policies are small dataclasses, so a
custom one is one call to `register_policy`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from llm_router.catalog import MAX_QUALITY, MIN_QUALITY, ModelSpec

Prefer = Literal["cost", "latency"]


@dataclass(frozen=True)
class Policy:
    name: str
    # added to the request's difficulty to get the quality the model needs
    margin: int = 0
    prefer: Prefer = "cost"
    description: str = ""

    def need(self, difficulty: int) -> int:
        return max(MIN_QUALITY, min(MAX_QUALITY, difficulty + self.margin))

    def choose(self, models: Sequence[tuple[ModelSpec, float]]) -> ModelSpec:
        """Pick from (model, cost for this request) pairs that all qualify."""
        if not models:
            raise ValueError("no models to choose from")
        if self.prefer == "latency":
            # models with no latency figure go last
            key = lambda mc: (mc[0].latency_ms if mc[0].latency_ms is not None else math.inf, mc[1])  # noqa: E731
        else:
            key = lambda mc: (mc[1], -mc[0].quality)  # noqa: E731
        return min(models, key=key)[0]


POLICIES: dict[str, Policy] = {}


def register_policy(policy: Policy) -> Policy:
    POLICIES[policy.name] = policy
    return policy


register_policy(Policy("balanced", 0, "cost", "good enough for the request, cheapest"))
register_policy(Policy("quality", 1, "cost", "one level better than the request needs, cheapest"))
register_policy(Policy("budget", -1, "cost", "one level below what the request needs, cheapest"))
register_policy(Policy("fast", 0, "latency", "good enough for the request, lowest latency"))


def get_policy(name: str) -> Policy:
    try:
        return POLICIES[name]
    except KeyError:
        raise ValueError(f"no policy called {name!r}; policies are {', '.join(POLICIES)}") from None


@dataclass(frozen=True)
class RouteOptions:
    """Per-request overrides. Everything is optional."""

    policy: str | None = None
    # use exactly this catalog model, whatever the classifier says
    model: str | None = None
    min_quality: int | None = None
    # USD for this one request, at the estimated token counts
    max_cost: float | None = None
    # only these catalog models
    allowed: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.policy is not None:
            get_policy(self.policy)
        if self.min_quality is not None and not MIN_QUALITY <= self.min_quality <= MAX_QUALITY:
            raise ValueError(f"min_quality must be {MIN_QUALITY}-{MAX_QUALITY}, not {self.min_quality}")
        if self.max_cost is not None and self.max_cost < 0:
            raise ValueError("max_cost can't be negative")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> RouteOptions:
        """From a dict such as a request's `router` field or headers already parsed by the caller.
        Unknown keys are an error, so a typo doesn't silently do nothing."""
        known = {"policy", "model", "min_quality", "max_cost", "allowed"}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown routing option(s): {', '.join(sorted(unknown))}")
        allowed = data.get("allowed") or []
        if isinstance(allowed, str):
            allowed = [m.strip() for m in allowed.split(",") if m.strip()]
        return cls(
            policy=data.get("policy"),
            model=data.get("model"),
            min_quality=int(data["min_quality"]) if data.get("min_quality") is not None else None,
            max_cost=float(data["max_cost"]) if data.get("max_cost") is not None else None,
            allowed=list(allowed),
        )
