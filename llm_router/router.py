"""
Picking a model: classify the request, then take the cheapest model in the catalog whose quality
for that task is at least the request's difficulty.

    router = Router(load_catalog())
    decision = router.route("Write a Python function that merges two sorted lists")
    decision.model.name      # 'medium' with the example catalog
    print(decision.explain())

If no model is good enough, the router uses the strongest one for the task and says so.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from llm_router.catalog import Catalog, ModelSpec
from llm_router.features import Features, extract
from llm_router.policy import RouteOptions, get_policy
from llm_router.providers import Message
from llm_router.rules import Classification, classify

# when the request doesn't set max_tokens, assume an answer about this long for cost estimates
DEFAULT_OUTPUT_TOKENS = 500

Classifier = Callable[[Features], Classification]


@dataclass(frozen=True)
class Option:
    """A catalog model as the router saw it for one request."""

    name: str
    quality: int
    cost: float
    # why it was ruled out; empty for models that qualified
    excluded: str = ""
    latency_ms: float | None = None


@dataclass(frozen=True)
class Decision:
    model: ModelSpec
    classification: Classification
    min_quality: int
    input_tokens: int
    output_tokens: int
    # nothing met min_quality, so this is the strongest model for the task instead
    fallback: bool = False
    options: list[Option] = field(default_factory=list)
    policy: str = "balanced"
    # anything the request's own options changed, or a constraint that couldn't be met
    notes: list[str] = field(default_factory=list)

    @property
    def estimated_cost(self) -> float:
        return self.model.cost(self.input_tokens, self.output_tokens)

    def explain(self) -> str:
        c = self.classification
        lines = [
            f"model: {self.model.name} (about ${self.estimated_cost:.5f} for ~{self.input_tokens} input"
            f" + {self.output_tokens} output tokens)",
            f"task: {c.task}, difficulty {c.difficulty} (confidence {c.confidence:.2f})",
            f"policy: {self.policy}",
            "why:",
            *(f"  - {r}" for r in c.reasons),
            *(f"  - {n}" for n in self.notes),
            f"needs quality >= {self.min_quality} for {c.task}:",
        ]
        width = max(len(o.name) for o in self.options)
        for o in self.options:
            note = o.excluded or f"${o.cost:.5f}"
            if o.latency_ms is not None and not o.excluded:
                note += f", ~{o.latency_ms:g} ms"
            if o.name == self.model.name:
                note += "  <- fallback (see above)" if self.fallback else "  <- picked"
            lines.append(f"  {o.name:<{width}}  quality {o.quality}  {note}")
        return "\n".join(lines)


class Router:
    def __init__(
        self,
        catalog: Catalog,
        classifier: Classifier = classify,
        default_output_tokens: int = DEFAULT_OUTPUT_TOKENS,
        policy: str = "balanced",
    ) -> None:
        self.catalog = catalog
        self.classifier = classifier
        self.default_output_tokens = default_output_tokens
        self.policy = get_policy(policy)

    def route(
        self,
        messages: Sequence[Message] | str,
        max_tokens: int | None = None,
        options: RouteOptions | None = None,
    ) -> Decision:
        opts = options or RouteOptions()
        for name in [*opts.allowed, *([opts.model] if opts.model else [])]:
            self.catalog.get(name)  # unknown names are an error, not an empty choice
        features = extract(messages)
        c = self.classifier(features)
        policy = get_policy(opts.policy) if opts.policy else self.policy
        tokens_in = features.tokens
        tokens_out = max_tokens or self.default_output_tokens
        need = opts.min_quality if opts.min_quality is not None else policy.need(c.difficulty)
        notes: list[str] = []
        if opts.min_quality is not None:
            notes.append(f"the request asked for quality >= {need}")

        def exclusion(m: ModelSpec, cost: float) -> str:
            if opts.allowed and m.name not in opts.allowed:
                return "not allowed for this request"
            if not m.fits(tokens_in, tokens_out):
                return f"too long for its {m.context_window}-token context"
            if opts.max_cost is not None and cost > opts.max_cost:
                return f"over the ${opts.max_cost:g} limit"
            if m.quality_for(c.task) < need:
                return "not good enough"
            return ""

        costs = {m.name: m.cost(tokens_in, tokens_out) for m in self.catalog}
        options_seen = [
            Option(m.name, m.quality_for(c.task), costs[m.name], exclusion(m, costs[m.name]), m.latency_ms)
            for m in self.catalog
        ]
        qualifying = [
            (m, costs[m.name]) for m, o in zip(self.catalog, options_seen, strict=True) if not o.excluded
        ]

        fallback = False
        if opts.model:
            picked = self.catalog.get(opts.model)
            notes.append(f"the request asked for {picked.name}")
        elif qualifying:
            picked = policy.choose(qualifying)
        else:
            fallback = True
            picked, why = self._fallback(c.task, tokens_in, tokens_out, opts, costs)
            notes.append(why)
        options_seen.sort(key=lambda o: (o.cost, -o.quality))
        return Decision(picked, c, need, tokens_in, tokens_out, fallback, options_seen, policy.name, notes)

    def _fallback(
        self, task: str, tokens_in: int, tokens_out: int, opts: RouteOptions, costs: dict[str, float]
    ) -> tuple[ModelSpec, str]:
        """Nothing met every constraint. Give up quality before the spending limit, and the
        spending limit before the request fitting at all."""
        usable = [m for m in self.catalog if not opts.allowed or m.name in opts.allowed]
        fits = [m for m in usable if m.fits(tokens_in, tokens_out)]
        affordable = [m for m in fits if opts.max_cost is None or costs[m.name] <= opts.max_cost]
        if affordable:
            return Catalog(affordable).strongest(
                task
            ), "no model was good enough, so the strongest one that fits"
        if fits:
            cheapest = min(fits, key=lambda m: costs[m.name])
            return cheapest, f"nothing fits the ${opts.max_cost:g} limit, so the cheapest model that fits"
        return Catalog(usable).strongest(task), "the request is longer than every model's context window"
