# llm-router

Most apps send every request to their most expensive model, even "fix the typo in this sentence". llm-router is going to sit between an app and its model providers and send each request to the cheapest model that can handle it, stepping up to a stronger model when the cheap one fails. It will speak the OpenAI API, so an existing app can switch to it by changing its base URL.

## Status

Early. What exists so far is the foundation the router will be built on:

- **A model catalog** in YAML: each model's provider, price, context window, and a quality tier per kind of task. The catalog can already answer "which models are good enough for this task and fit this request, cheapest first".
- **A provider interface**: one async `complete()` method, so adding a provider is one small class.
- **A fake provider** that runs in-process, for the tests and for trying things without API keys.

There's no routing yet: nothing decides what kind of task a request is, and there are no real providers or proxy. Those come next, and I'll keep this section honest as they land.

## The catalog

```yaml
models:
  - name: small                 # what the router and its logs call it
    provider: fake              # a registered provider
    model: vendor-model-id      # the provider's own id, if it differs from name
    input_cost: 0.10            # USD per million input tokens
    output_cost: 0.40           # USD per million output tokens
    context_window: 32000
    quality: 2                  # 1 (weakest) to 5 (strongest), for any task not listed below
    strengths: {extraction: 3, math: 1}
```

The tasks are `chat`, `code`, `math`, `reasoning`, `writing`, `extraction` and `translation`. The quality tiers are judgements, not benchmark scores: they say which models you trust with which work, and the router will only ever use them to decide whether a model is good enough.

The example catalog in [llm_router/data/models.yaml](llm_router/data/models.yaml) has three made-up models, `small`, `medium` and `large`, on the fake provider. Their prices and tiers are invented to make them clearly different, and aren't those of any real model. For real use, copy it and put in your own models with current prices from the providers' pricing pages.

```python
from llm_router import load_catalog

catalog = load_catalog()                    # or load_catalog("my-models.yaml")
catalog.cheapest("code", min_quality=4).name
# 'medium'
catalog.cheapest("chat", input_tokens=50_000).name   # too long for small's 32k window
# 'medium'
[m.name for m in catalog.candidates("math", min_quality=3)]
# ['medium', 'large']
```

Costs are compared on the request's own token counts when they're given, so a model with cheap input but expensive output loses on long answers. A catalog with a typo (an unknown task, a negative price, a misspelled key, two models with the same name) fails to load with a message naming the model and the field.

## Providers

A provider is anything with a `name` and an async `complete(request) -> response`:

```python
from llm_router.providers import ChatRequest, ChatResponse, register

@register("my-provider")
class MyProvider:
    name = "my-provider"

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    async def complete(self, request: ChatRequest) -> ChatResponse:
        ...
```

`get_provider("my-provider", api_key=...)` creates it, and the catalog refers to it by name. A provider in another package can register itself through the `llm_router.providers` entry point instead, without changing this repo. Failures are raised as `ProviderError`, with `retryable=True` for things like timeouts and rate limits, which is what escalation to another model will key on.

The fake provider echoes the last user message by default, takes a function for anything smarter, can be told to fail for chosen models, and records every request it gets:

```python
from llm_router.providers import ProviderError
from llm_router.providers.fake import FakeProvider

fake = FakeProvider(
    reply=lambda req: "4" if "2 + 2" in req.prompt_text() else "not sure",
    fail={"small": ProviderError("overloaded", retryable=True)},
)
```

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install     # optional
pytest
```

CI runs ruff, mypy (strict) and the tests on Python 3.10 to 3.13 for every push and pull request. Nothing needs an API key.

## License

MIT
