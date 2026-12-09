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

    @property
    def estimated_cost(self) -> float:
        return self.model.cost(self.input_tokens, self.output_tokens)

    def explain(self) -> str:
        c = self.classification
        lines = [
            f"model: {self.model.name} (about ${self.estimated_cost:.5f} for ~{self.input_tokens} input"
            f" + {self.output_tokens} output tokens)",
            f"task: {c.task}, difficulty {c.difficulty} (confidence {c.confidence:.2f})",
            "why:",
            *(f"  - {r}" for r in c.reasons),
            f"needs quality >= {self.min_quality} for {c.task}:",
        ]
        width = max(len(o.name) for o in self.options)
        for o in self.options:
            note = o.excluded or f"${o.cost:.5f}"
            if o.name == self.model.name:
                note += "  <- strongest available (none good enough)" if self.fallback else "  <- picked"
            lines.append(f"  {o.name:<{width}}  quality {o.quality}  {note}")
        return "\n".join(lines)


class Router:
    def __init__(
        self,
        catalog: Catalog,
        classifier: Classifier = classify,
        default_output_tokens: int = DEFAULT_OUTPUT_TOKENS,
    ) -> None:
        self.catalog = catalog
        self.classifier = classifier
        self.default_output_tokens = default_output_tokens

    def route(self, messages: Sequence[Message] | str, max_tokens: int | None = None) -> Decision:
        features = extract(messages)
        c = self.classifier(features)
        tokens_in = features.tokens
        tokens_out = max_tokens or self.default_output_tokens
        need = c.difficulty

        options = []
        for m in self.catalog:
            quality = m.quality_for(c.task)
            excluded = ""
            if not m.fits(tokens_in, tokens_out):
                excluded = f"too long for its {m.context_window}-token context"
            elif quality < need:
                excluded = "not good enough"
            options.append(Option(m.name, quality, m.cost(tokens_in, tokens_out), excluded))

        picked = self.catalog.cheapest(c.task, need, input_tokens=tokens_in, output_tokens=tokens_out)
        fallback = picked is None
        if picked is None:
            fitting = [m for m in self.catalog if m.fits(tokens_in, tokens_out)] or list(self.catalog)
            picked = Catalog(fitting).strongest(c.task)
        options.sort(key=lambda o: (o.cost, -o.quality))
        return Decision(picked, c, need, tokens_in, tokens_out, fallback, options)
