"""
The model catalog: which models the router can pick from, what they cost, how much context they
take, and how good they are at each kind of task.

It's a YAML file, so adding a model is a few lines and no code::

    models:
      - name: small                 # what the router and its logs call it
        provider: openai            # a registered provider (see llm_router.providers)
        model: gpt-x-mini           # the provider's own id, if it differs from name
        input_cost: 0.15            # USD per million input tokens
        output_cost: 0.60           # USD per million output tokens
        context_window: 128000
        quality: 2                  # 1 (weakest) to 5 (strongest), for any task not listed below
        strengths: {code: 3, math: 1}

Quality tiers are judgements, not measurements. They're what the router uses to decide whether a
model is good enough for a request, so put down what you've seen your models do.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

# the kinds of request the router tells apart; a model's strengths are rated per task
TASKS = ("chat", "code", "math", "reasoning", "writing", "extraction", "translation")
MIN_QUALITY, MAX_QUALITY = 1, 5


class CatalogError(ValueError):
    pass


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str = ""
    input_cost: float = Field(ge=0)
    output_cost: float = Field(ge=0)
    context_window: int = Field(gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    # typical milliseconds for a request, for the "fast" policy; leave it out if you don't know
    latency_ms: float | None = Field(default=None, gt=0)
    quality: int = Field(ge=MIN_QUALITY, le=MAX_QUALITY)
    strengths: dict[str, int] = Field(default_factory=dict)

    @field_validator("strengths")
    @classmethod
    def _known_tasks(cls, value: dict[str, int]) -> dict[str, int]:
        for task, tier in value.items():
            if task not in TASKS:
                raise ValueError(f"unknown task {task!r}; tasks are {', '.join(TASKS)}")
            if not MIN_QUALITY <= tier <= MAX_QUALITY:
                raise ValueError(f"{task}: quality {tier} is outside {MIN_QUALITY}-{MAX_QUALITY}")
        return value

    @property
    def provider_model(self) -> str:
        """The id to send to the provider."""
        return self.model or self.name

    def quality_for(self, task: str) -> int:
        if task not in TASKS:
            raise CatalogError(f"unknown task {task!r}; tasks are {', '.join(TASKS)}")
        return self.strengths.get(task, self.quality)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        """USD for one request."""
        return (input_tokens * self.input_cost + output_tokens * self.output_cost) / 1_000_000

    def fits(self, input_tokens: int, output_tokens: int = 0) -> bool:
        if self.max_output_tokens is not None and output_tokens > self.max_output_tokens:
            return False
        return input_tokens + output_tokens <= self.context_window


class Catalog:
    def __init__(
        self, models: Iterable[ModelSpec], provider_options: Mapping[str, Mapping[str, Any]] | None = None
    ) -> None:
        self.models = list(models)
        # settings for each provider (base URLs, the name of the env var with the key), never secrets
        self.provider_options = {name: dict(opts) for name, opts in (provider_options or {}).items()}
        if not self.models:
            raise CatalogError("the catalog has no models")
        seen: set[str] = set()
        for m in self.models:
            if m.name in seen:
                raise CatalogError(f"two models are called {m.name!r}")
            seen.add(m.name)
        self._by_name = {m.name: m for m in self.models}

    def __iter__(self) -> Iterator[ModelSpec]:
        return iter(self.models)

    def __len__(self) -> int:
        return len(self.models)

    def __contains__(self, name: object) -> bool:
        return name in self._by_name

    def get(self, name: str) -> ModelSpec:
        try:
            return self._by_name[name]
        except KeyError:
            raise CatalogError(f"no model called {name!r} (have: {', '.join(self._by_name)})") from None

    def providers(self) -> set[str]:
        return {m.provider for m in self.models}

    def candidates(
        self, task: str, min_quality: int = MIN_QUALITY, input_tokens: int = 0, output_tokens: int = 0
    ) -> list[ModelSpec]:
        """Models good enough for `task` that fit the request, cheapest first.

        Cost is compared on this request's token counts (a model with cheap input but pricey output
        can lose on long answers), falling back to the per-token prices when they're both zero.
        Ties go to the stronger model, then to catalog order.
        """
        ok = [
            m
            for m in self.models
            if m.quality_for(task) >= min_quality and m.fits(input_tokens, output_tokens)
        ]
        tokens_given = input_tokens or output_tokens

        def key(m: ModelSpec) -> tuple[float, int]:
            cost = m.cost(input_tokens, output_tokens) if tokens_given else m.input_cost + m.output_cost
            return cost, -m.quality_for(task)

        return sorted(ok, key=key)

    def cheapest(self, task: str, min_quality: int = MIN_QUALITY, **tokens: int) -> ModelSpec | None:
        found = self.candidates(task, min_quality, **tokens)
        return found[0] if found else None

    def strongest(self, task: str) -> ModelSpec:
        """The best model for `task`, the cheaper one on a tie."""
        return min(self.models, key=lambda m: (-m.quality_for(task), m.input_cost + m.output_cost))


def _parse(data: Any, where: str) -> Catalog:
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise CatalogError(f"{where}: expected a mapping with a 'models' list")
    unknown = set(data) - {"models", "providers"}
    if unknown:
        raise CatalogError(f"{where}: unknown top-level key(s): {', '.join(sorted(unknown))}")
    providers = data.get("providers") or {}
    if not isinstance(providers, dict) or not all(isinstance(v, dict) for v in providers.values()):
        raise CatalogError(f"{where}: 'providers' should map each provider name to its settings")
    for name, opts in providers.items():
        secret = [k for k in opts if k in ("api_key", "key", "token", "secret")]
        if secret:
            raise CatalogError(
                f"{where}: providers.{name}.{secret[0]}: don't put keys in the catalog; "
                "use api_key_env to name the environment variable that holds it"
            )
    specs = []
    for i, raw in enumerate(data["models"]):
        label = raw.get("name", f"#{i + 1}") if isinstance(raw, dict) else f"#{i + 1}"
        try:
            specs.append(ModelSpec.model_validate(raw))
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(map(str, err['loc'])) or 'model'}: {err['msg']}" for err in e.errors()
            )
            raise CatalogError(f"{where}: model {label}: {problems}") from None
    try:
        return Catalog(specs, providers)
    except CatalogError as e:
        raise CatalogError(f"{where}: {e}") from None


def load_catalog(path: str | Path | None = None) -> Catalog:
    """Load a catalog from a YAML file, or the example one that ships with the package."""
    if path is None:
        text = resources.files("llm_router").joinpath("data/models.yaml").read_text(encoding="utf-8")
        return _parse(yaml.safe_load(text), "built-in catalog")
    path = Path(path)
    return _parse(yaml.safe_load(path.read_text(encoding="utf-8")), str(path))
