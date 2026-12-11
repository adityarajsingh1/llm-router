# llm-router

Most apps send every request to their most expensive model, even "fix the typo in this sentence". llm-router sits between an app and its model providers and sends each request to the cheapest model that can handle it, stepping up to a stronger model when the cheap one fails. It speaks the OpenAI API, so an existing app can switch to it by changing its base URL.

## Status

Early. What exists so far:

- **A model catalog** in YAML: each model's provider, price, context window, and a quality tier per kind of task.
- **A rule-based router** that works out what kind of task a request is and how hard it is, from the text alone, and picks the cheapest model good enough for it. `llm-router explain` shows every decision and the reasons for it.
- **A provider interface**: one async `complete()` method, so adding a provider is one small class, plus a fake provider for tests and for trying things without API keys.

- **A trained router** (TF-IDF and logistic regression, on top of the rules' signals), measured against 140 hand-labelled prompts. The numbers are [below](#how-well-it-works), and they're modest.
- **Policies** (`balanced`, `quality`, `budget`, `fast`) and per-request options: a fixed model, a minimum quality, a spending limit, or a list of allowed models.

- **Escalation**: when the chosen model errors, refuses or answers with nothing, the next stronger model gets the request.
- **An OpenAI-compatible proxy** (`llm-router serve`), a provider for any OpenAI-compatible API, and a small Python client.

What I haven't done is run it against paid APIs and measure what it saves. Everything is tested against fake models and a mock HTTP API, and the provider sends exactly what those APIs expect, but "it works with OpenAI" is an expectation, not something I've watched happen. Real savings numbers come next.

## The catalog

```yaml
models:
  - name: small                 # what the router and its logs call it
    provider: fake              # a registered provider
    model: vendor-model-id      # the provider's own id, if it differs from name
    input_cost: 0.10            # USD per million input tokens
    output_cost: 0.40           # USD per million output tokens
    context_window: 32000
    latency_ms: 400             # optional: typical time for a request, for the "fast" policy
    quality: 2                  # 1 (weakest) to 5 (strongest), for any task not listed below
    strengths: {extraction: 3, math: 1}
```

The tasks are `chat`, `code`, `math`, `reasoning`, `writing`, `extraction` and `translation`. The quality tiers are judgements, not benchmark scores: they say which models you trust with which work, and the router will only ever use them to decide whether a model is good enough.

The example catalog in [llm_router/data/models.yaml](llm_router/data/models.yaml) has three made-up models, `small`, `medium` and `large`, on the fake provider. Their prices and tiers are invented to make them clearly different, and aren't those of any real model. For real use, copy it and put in your own models with current prices from the providers' pricing pages.

```python
from llm_router import load_catalog

catalog = load_catalog()  # or load_catalog("my-models.yaml")
catalog.cheapest("code", min_quality=4).name
# 'medium'
catalog.cheapest("chat", input_tokens=50_000).name  # too long for small's 32k window
# 'medium'
[m.name for m in catalog.candidates("math", min_quality=3)]
# ['medium', 'large']
```

Costs are compared on the request's own token counts when they're given, so a model with cheap input but expensive output loses on long answers. A catalog with a typo (an unknown task, a negative price, a misspelled key, two models with the same name) fails to load with a message naming the model and the field.

## Routing

The router decides in two steps, both from the request's text, with no model call:

1. **What kind of task, and how hard.** It looks for code (code blocks, syntax, stack traces, programming terms), maths (arithmetic, equations, LaTeX, maths words), and keywords for translation, extraction, writing and reasoning. Code and maths evidence count double, so "write a function" is code rather than writing. Anything else is `chat`. Difficulty starts at 2 and goes up for long requests, for words asking for depth or rigour ("prove", "in detail", "production", "design a") and for text in a non-Latin script, where small models tend to be weaker. It goes down for very short requests and for "quick", "short", "one sentence". It's always between 1 and 5.
2. **Which model.** The cheapest model in the catalog whose quality for that task is at least the difficulty, among the models whose context window fits the request. Costs are compared for this request's token counts (`max_tokens`, or 500 output tokens if it isn't set). If no model is good enough, it uses the strongest one and says so.

```bash
llm-router explain "Design a distributed rate limiter for a production API and explain the trade-offs in detail"
```

```text
model: medium (about $0.00202 for ~23 input + 500 output tokens)
task: code, difficulty 4 (confidence 0.67)
policy: balanced
why:
  - code: programming words: 'API'
  - also scored: reasoning (1)
  - difficulty +2: asks for depth or rigour (design a, distributed, in detail, production)
needs quality >= 4 for code:
  small   quality 2  not good enough
  medium  quality 4  $0.00202, ~1200 ms  <- picked
  large   quality 5  $0.01012, ~3500 ms
```

That's with the example catalog, so the prices are the made-up ones. It also shows the rules' limits. You could argue this request is reasoning rather than code, and it was called code on the strength of one word, "API". The confidence (the winning task's share of the evidence) says as much. Low-confidence decisions are what escalation will look at later. `--json` prints the same decision for scripts, and `-` reads the prompt from stdin.

From Python:

```python
from llm_router import load_catalog
from llm_router.router import Router

router = Router(load_catalog())
decision = router.route("What is 17 * 23?")
decision.model.name  # 'small'
decision.classification  # task='math', difficulty=1, with the reasons
```

The difficulty rules are plain functions from a request's features to an adjustment and a reason, so a new rule is a few lines (see `llm_router/rules.py`). The classifier as a whole can be swapped too: `Router(catalog, classifier=...)` takes any function from features to a classification, which is how the trained router below plugs in.

## Policies and per-request options

A policy says how much quality to ask for, and what to minimise among the models that are good enough:

| policy | quality needed | picks the |
|---|---|---|
| `balanced` (default) | the request's difficulty | cheapest |
| `quality` | one level above it | cheapest |
| `budget` | one level below it | cheapest |
| `fast` | the request's difficulty | lowest `latency_ms` (models without one go last) |

The router has a default policy (`Router(catalog, policy="budget")`), and each request can override it, along with a few other things:

```python
from llm_router.policy import RouteOptions

router.route(prompt, options=RouteOptions(policy="quality"))
router.route(prompt, options=RouteOptions(model="large"))  # skip routing, use this model
router.route(prompt, options=RouteOptions(min_quality=4))  # ignore the difficulty guess
router.route(prompt, options=RouteOptions(max_cost=0.001))  # USD, at the estimated tokens
router.route(prompt, options=RouteOptions(allowed=["small", "medium"]))
```

`RouteOptions.from_mapping` builds the same thing from a dict, and rejects unknown keys, so a typo in an option is an error rather than silently ignored. The proxy will use it for options sent with a request. On the command line they're flags on `explain`. Here's what the rate limiter prompt from above gets with each one, using the example catalog:

| flags | model | quality needed | estimated cost |
|---|---|---|---|
| none | medium | 4 | $0.00202 |
| `--policy quality` | large | 5 | $0.01012 |
| `--policy budget` | medium | 3 | $0.00202 |
| `--policy fast` | medium | 4 | $0.00202 |
| `--max-cost 0.001` | small | 4 | $0.00020 |
| `--use-model small` | small | 4 | $0.00020 |

`budget` still lands on medium here, because small's code rating (2) is below even the lowered bar. When the options can't all be met, the router gives way in a fixed order: quality first, then the spending limit. With `--max-cost 0.001`, nothing good enough is cheap enough, so it uses the strongest model under the limit. The decision says so in its notes. The latencies in the example catalog are made up, like its prices.

## The labelled prompts

To measure the router, it needs requests with known answers. [datasets/prompts.jsonl](datasets/prompts.jsonl) has 140 that I wrote and labelled by hand: 20 for each task, at difficulties 1 to 5, including some in German, French, Russian, Japanese and Hindi.

```bash
llm-router dataset
```

```text
task         d1  d2  d3  d4  d5  total
chat          5   7   6   2   0     20
code          3   5   5   4   3     20
math          3   4   5   4   4     20
reasoning     2   4   5   5   4     20
writing       3   5   5   4   3     20
extraction    3   5   6   4   2     20
translation   3   4   6   4   3     20
all          22  34  38  27  19    140
```

It checks the file too, and lists every problem with its line number. The labels are one person's judgement, which is the dataset's weakest point. [docs/dataset.md](docs/dataset.md) explains how I chose each task and difficulty and how to add prompts. More prompts from other people are the most useful contribution right now.

## How well it works

`llm-router evaluate` checks each router's guesses against the labelled prompts. The rules have nothing to train, so they're measured on all 140. The trained router is cross-validated: trained on four fifths of the prompts and tested on the fifth it hasn't seen, so every prompt gets tested once, repeated with 3 different shuffles (420 held-out guesses).

```bash
pip install -e ".[train]"
llm-router evaluate --cv --confusion
```

| | rules | trained (cross-validated) |
|---|---|---|
| task accuracy | 81.4% | 83.1% |
| difficulty exactly right | 27.9% | 43.3% |
| difficulty within one level | 70.0% | 96.4% |
| difficulty too low | 65.0% | 26.9% |
| difficulty too high | 7.1% | 29.8% |
| mean difficulty error | 1.12 | 0.61 |

What I take from it:

- **The rules underestimate difficulty badly.** Two times in three they guess too low, which is the expensive mistake: it sends the request to a model that may not be good enough. The trained router's errors are balanced between too low and too high, and nearly always within one level.
- **Task accuracy is close.** The trained router is only 1.7 points ahead. It needs the rules' signals to get there. In an experiment with words alone, it scored about 74% on task, below the rules.
- **Maths is the weak spot for both.** Word problems with no symbols ("A bag has 5 red and 7 blue marbles...") get called chat. Extraction is next: "classify these tickets" and "tag this headline" look like other tasks.

Here's the trained router's confusion matrix. Rows are the labels, columns the guesses, and counts are over the 3 shuffles, so each row adds up to 60.

| actual \ predicted | chat | code | math | reaso | writi | extra | trans |
|---|---|---|---|---|---|---|---|
| chat | **57** | · | · | 3 | · | · | · |
| code | · | **54** | · | 6 | · | · | · |
| math | 18 | · | **36** | 3 | · | 3 | · |
| reasoning | 9 | 3 | 3 | **45** | · | · | · |
| writing | · | 3 | · | · | **57** | · | · |
| extraction | 6 | 6 | 5 | · | · | **43** | · |
| translation | 3 | · | · | · | · | · | **57** |

Some caveats. 140 prompts is a small dataset, so a point or two either way is noise. I wrote the prompts, the labels and the rules myself. That probably flatters the rules, since my prompts likely use the words my rules look for. More prompts from other people ([docs/dataset.md](docs/dataset.md)) would make these numbers more trustworthy than anything else would.

To use the trained router:

```bash
llm-router train --out router.pkl     # about 8 seconds on a laptop
llm-router explain "Is 91 a prime number?" --model router.pkl
```

From Python, it's `Router(catalog, classifier=TrainedClassifier.load("router.pkl"))`. The file is a pickle, so only load ones you made yourself.

## Providers

A provider is anything with a `name` and an async `complete(request) -> response`:

```python
from llm_router.providers import ChatRequest, ChatResponse, register


@register("my-provider")
class MyProvider:
    name = "my-provider"

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    async def complete(self, request: ChatRequest) -> ChatResponse: ...
```

`get_provider("my-provider", api_key=...)` creates it, and the catalog refers to it by name. A provider in another package can register itself through the `llm_router.providers` entry point instead, without changing this repo. Failures are raised as `ProviderError`, with `retryable=True` for things like timeouts and rate limits, which is what escalation keys on.

The fake provider echoes the last user message by default, takes a function for anything smarter, can be told to fail for chosen models, and records every request it gets:

```python
from llm_router.providers import ProviderError
from llm_router.providers.fake import FakeProvider

fake = FakeProvider(
    reply=lambda req: "4" if "2 + 2" in req.prompt_text() else "not sure",
    fail={"small": ProviderError("overloaded", retryable=True)},
)
```

## Escalation

`RoutedClient` calls the routed model and checks the answer. It moves on to the next stronger model for the task when:

- the provider fails with a **retryable** error: a timeout, a rate limit (429) or a server error (5xx). Errors that would fail on any model, like a malformed request or a bad key, are raised straight away;
- the answer is a **refusal** ("I'm sorry, but I can't help with that") or **empty**. The refusal check only looks at how the answer starts, and it's deliberately narrow, because a false alarm pays for a second call;
- the classifier **wasn't confident** (between 0 and 0.4). Then it starts one quality level higher instead of finding out the hard way. Plain chat with no evidence for any task (confidence 0) doesn't count as doubt.

It tries at most 3 models, weakest first among the stronger ones, and never one that's excluded for the request (too small a context, over the spending limit, not allowed). A request that named its own model isn't escalated. If every model refuses, the last refusal is the answer. If every model errors, you get an `EscalationError` listing each attempt. Every attempt is recorded with its cost, so a request that escalated shows what the failed tries cost as well.

```python
from llm_router import load_catalog
from llm_router.escalation import EscalationSettings, RoutedClient, build_providers
from llm_router.router import Router

catalog = load_catalog("my-models.yaml")
client = RoutedClient(Router(catalog), build_providers(catalog))
result = await client.complete(messages)
result.response.text, result.model.name, result.cost
[(a.model, a.outcome) for a in result.attempts]  # e.g. [('small', 'refused'), ('medium', 'ok')]
```

`EscalationSettings(check=...)` replaces the answer check with your own, for example one that rejects answers that aren't valid JSON when you asked for JSON.

## The proxy

```bash
pip install -e ".[server]"
llm-router serve --catalog my-models.yaml          # http://127.0.0.1:8000/v1
```

It serves `POST /v1/chat/completions` and `GET /v1/models`, so the OpenAI SDK works with nothing changed but the base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
r = client.chat.completions.create(
    model="auto",  # or auto:quality, auto:budget, auto:fast, or a catalog model's name
    messages=[{"role": "user", "content": "Write a Python function that reverses a string"}],
    extra_body={"router": {"max_cost": 0.002}},  # optional: any per-request option
)
r.model  # the catalog model that answered
r.model_extra["router"]  # task, difficulty, reasons, and each attempt with its cost
```

I checked that against the proxy running on the example catalog, with the official `openai` package. Errors come back in OpenAI's format, so the SDK raises its usual exceptions. A bad option is a `BadRequestError`, and a request every model failed on is a 502. The response also has an `x-router-model` header. Streaming isn't supported yet. A request with `"stream": true` gets a clear 400.

Without the OpenAI SDK, `llm_router.client.RouterClient` does the same, with the router's options as plain arguments:

```python
from llm_router.client import RouterClient

with RouterClient("http://127.0.0.1:8000") as router:
    answer = router.chat("Summarise this email: ...", policy="budget")
    answer.text, answer.model, answer.cost, answer.reasons
```

## Using real models

The `openai` provider talks to any API in OpenAI's chat format: OpenAI itself, and the servers and gateways that copy it (vLLM, Ollama's `/v1`, LM Studio, OpenRouter and others). Its settings go in a `providers` section of the catalog:

```yaml
providers:
  openai:
    base_url: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY   # the name of the variable, not the key

models:
  - name: small
    provider: openai
    model: <the API's id for a small model>
    input_cost: ...               # from the provider's pricing page
    ...
```

The catalog refuses an `api_key` field, so a key can't end up committed next to the prices. For a local server that needs no key, set `api_key_env: null`. I haven't put real model names and prices in an example, because prices change, and a stale price table would quietly make the router wrong.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,train,server]"
pre-commit install     # optional
pytest
```

CI runs ruff, mypy (strict) and the tests on Python 3.10 to 3.13 for every push and pull request. Nothing needs an API key.

## License

MIT
