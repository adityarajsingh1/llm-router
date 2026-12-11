"""
Calling the routed model, and stepping up to a stronger one when the answer is no good.

The router's choice is a guess, so `RoutedClient` checks what comes back. It moves to the next
stronger model (for the request's task) when:

- the provider fails with a retryable error (timeouts, rate limits, overloaded servers);
- the model refuses or returns nothing;
- the router wasn't confident in its guess, in which case it starts one level higher to begin
  with, rather than finding out the hard way.

Errors that would fail on any model (a malformed request, a bad API key) are raised straight away.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from llm_router.catalog import Catalog, ModelSpec
from llm_router.policy import RouteOptions
from llm_router.providers import ChatRequest, ChatResponse, Message, Provider, ProviderError, get_provider
from llm_router.router import Decision, Router

# phrases that start most refusals; deliberately narrow, since a false alarm costs a second call
REFUSAL = re.compile(
    r"^\s*(?:i'?m sorry,? but |sorry,? )?(?:i can(?:no|')t|i(?: am|'m) (?:not able|unable) to|i won'?t|"
    r"i(?: am|'m) not (?:allowed|permitted) to|as an ai\b)"
    r".{0,80}?\b(?:help|assist|do that|provide|answer|comply|fulfil+|complete|with that)",
    re.IGNORECASE | re.DOTALL,
)


def looks_like_refusal(text: str) -> bool:
    return bool(REFUSAL.match(text))


def default_check(response: ChatResponse) -> str | None:
    if not response.text.strip():
        return "empty answer"
    if looks_like_refusal(response.text):
        return "refused"
    return None


@dataclass(frozen=True)
class EscalationSettings:
    # most models to try for one request, the first included
    max_attempts: int = 3
    # below this classifier confidence, ask for one quality level more from the start; a
    # confidence of exactly 0 means "no evidence for any task" (plain chat), which isn't doubt
    low_confidence: float = 0.4
    # returns why a response isn't acceptable, or None if it is
    check: Callable[[ChatResponse], str | None] = default_check


@dataclass(frozen=True)
class Attempt:
    model: str
    # "ok", or why the router moved on: the error, "refused", "empty answer"
    outcome: str
    cost: float = 0.0
    latency_ms: float = 0.0


@dataclass(frozen=True)
class Result:
    response: ChatResponse
    model: ModelSpec
    decision: Decision
    attempts: list[Attempt]

    @property
    def cost(self) -> float:
        return sum(a.cost for a in self.attempts)

    @property
    def escalated(self) -> bool:
        return len(self.attempts) > 1


class EscalationError(RuntimeError):
    """Every model tried failed with a retryable error."""

    def __init__(self, attempts: Sequence[Attempt]) -> None:
        tried = "; ".join(f"{a.model}: {a.outcome}" for a in attempts)
        super().__init__(f"no model could answer ({tried})")
        self.attempts = list(attempts)


def build_providers(
    catalog: Catalog, options: Mapping[str, Mapping[str, object]] | None = None
) -> dict[str, Provider]:
    """One provider instance for each provider the catalog uses, created with the settings from
    the catalog's `providers` section, overridden by `options`."""
    options = options or {}
    providers = {}
    for name in sorted(catalog.providers()):
        settings = {**catalog.provider_options.get(name, {}), **dict(options.get(name, {}))}
        providers[name] = get_provider(name, **settings)
    return providers


class RoutedClient:
    def __init__(
        self,
        router: Router,
        providers: Mapping[str, Provider],
        settings: EscalationSettings | None = None,
    ) -> None:
        missing = router.catalog.providers() - set(providers)
        if missing:
            raise ValueError(f"no provider instance for: {', '.join(sorted(missing))}")
        self.router = router
        self.providers = dict(providers)
        self.settings = settings or EscalationSettings()

    def plan(self, decision: Decision, options: RouteOptions) -> list[ModelSpec]:
        """The routed model, then stronger ones for the task, weakest (and cheapest) first."""
        first = decision.model
        if options.model:
            return [first]  # the request named its model; don't second-guess it
        task = decision.classification.task
        usable = {o.name for o in decision.options if not o.excluded or o.excluded == "not good enough"}
        stronger = [
            m
            for m in self.router.catalog
            if m.name in usable and m.name != first.name and m.quality_for(task) > first.quality_for(task)
        ]
        cost = {o.name: o.cost for o in decision.options}
        stronger.sort(key=lambda m: (m.quality_for(task), cost[m.name]))
        return [first, *stronger][: self.settings.max_attempts]

    def decide(self, messages: Sequence[Message], max_tokens: int | None, options: RouteOptions) -> Decision:
        decision = self.router.route(messages, max_tokens, options)
        confidence = decision.classification.confidence
        doubtful = 0 < confidence < self.settings.low_confidence
        if options.model or options.min_quality is not None or not doubtful:
            return decision
        bumped = self.router.route(
            messages, max_tokens, replace(options, min_quality=min(5, decision.min_quality + 1))
        )
        note = f"low confidence ({confidence:.2f}), so one quality level more than the guess"
        return replace(
            bumped, notes=[n for n in bumped.notes if not n.startswith("the request asked")] + [note]
        )

    async def complete(
        self,
        messages: Sequence[Message],
        max_tokens: int | None = None,
        temperature: float | None = None,
        options: RouteOptions | None = None,
    ) -> Result:
        options = options or RouteOptions()
        decision = self.decide(messages, max_tokens, options)
        attempts: list[Attempt] = []
        last: tuple[ChatResponse, ModelSpec] | None = None
        for model in self.plan(decision, options):
            request = ChatRequest(
                model=model.provider_model,
                messages=list(messages),
                max_tokens=max_tokens,
                temperature=temperature,
            )
            start = time.perf_counter()
            try:
                response = await self.providers[model.provider].complete(request)
            except ProviderError as e:
                if not e.retryable:
                    raise
                ms = (time.perf_counter() - start) * 1000
                attempts.append(Attempt(model.name, f"error: {e}", 0.0, ms))
                continue
            cost = model.cost(response.input_tokens, response.output_tokens)
            problem = self.settings.check(response)
            attempts.append(Attempt(model.name, problem or "ok", cost, response.latency_ms))
            last = (response, model)
            if problem is None:
                return Result(response, model, decision, attempts)
        if last is None:
            raise EscalationError(attempts)
        # every model refused or said nothing; that is still the answer
        return Result(last[0], last[1], decision, attempts)
