import asyncio

import pytest

from llm_router.catalog import Catalog, ModelSpec
from llm_router.escalation import (
    EscalationError,
    EscalationSettings,
    RoutedClient,
    build_providers,
    looks_like_refusal,
)
from llm_router.policy import RouteOptions
from llm_router.providers import Message, ProviderError
from llm_router.providers.fake import FakeProvider
from llm_router.router import Router
from llm_router.rules import Classification


def spec(name, cost, quality, window=100_000):
    return ModelSpec(
        name=name,
        provider="fake",
        input_cost=cost,
        output_cost=cost * 4,
        context_window=window,
        quality=quality,
    )


CATALOG = Catalog(
    [spec("small", 0.1, 2), spec("mid", 1, 3), spec("big", 5, 5), spec("tiny-window", 0.01, 5, 10)]
)


def client(fake, difficulty=2, confidence=1.0, **settings):
    router = Router(CATALOG, lambda f: Classification("chat", difficulty, confidence, ["fixed"]))
    return RoutedClient(router, {"fake": fake}, EscalationSettings(**settings))


def ask(c, text="hello there", **kw):
    return asyncio.run(c.complete([Message(role="user", content=text)], **kw))


def test_the_routed_model_answers():
    fake = FakeProvider(reply="hi!")
    r = ask(client(fake))
    assert (r.model.name, r.response.text, r.escalated) == ("small", "hi!", False)
    assert [a.outcome for a in r.attempts] == ["ok"]
    assert r.cost == pytest.approx(CATALOG.get("small").cost(2, 1))


def test_retryable_errors_move_up_one_model_at_a_time():
    fake = FakeProvider(reply="ok", fail={"small": ProviderError("overloaded", retryable=True)})
    r = ask(client(fake))
    assert r.model.name == "mid"
    assert [(a.model, a.outcome) for a in r.attempts] == [("small", "error: overloaded"), ("mid", "ok")]
    assert [c.model for c in fake.calls] == ["small", "mid"]


def test_refusals_and_empty_answers_escalate():
    replies = {"small": "I'm sorry, but I can't help with that.", "mid": "  ", "big": "Here you go."}
    fake = FakeProvider(reply=lambda req: replies[req.model])
    r = ask(client(fake))
    assert [(a.model, a.outcome) for a in r.attempts] == [
        ("small", "refused"),
        ("mid", "empty answer"),
        ("big", "ok"),
    ]
    assert r.response.text == "Here you go."
    # the failed attempts cost money too
    assert r.cost > CATALOG.get("big").cost(r.response.input_tokens, r.response.output_tokens)


def test_models_whose_context_is_too_small_are_skipped():
    fake = FakeProvider(
        fail={"small": ProviderError("busy", retryable=True), "mid": ProviderError("busy", retryable=True)}
    )
    r = ask(client(fake), text="word " * 50)
    assert [a.model for a in r.attempts] == ["small", "mid", "big"]


def test_non_retryable_errors_are_raised():
    fake = FakeProvider(fail={"small": ProviderError("invalid api key", status=401)})
    with pytest.raises(ProviderError, match="invalid api key"):
        ask(client(fake))
    assert len(fake.calls) == 1


def test_when_everything_fails():
    busy = ProviderError("busy", retryable=True)
    fake = FakeProvider(fail={"small": busy, "mid": busy, "big": busy})
    with pytest.raises(
        EscalationError, match="small: error: busy; mid: error: busy; big: error: busy"
    ) as err:
        ask(client(fake))
    assert len(err.value.attempts) == 3


def test_when_every_model_refuses_the_last_answer_stands():
    fake = FakeProvider(reply="I cannot assist with that request.")
    r = ask(client(fake))
    assert r.model.name == "big" and r.attempts[-1].outcome == "refused"


def test_max_attempts():
    fake = FakeProvider(reply="", fail={})
    r = ask(client(fake, max_attempts=2))
    assert len(r.attempts) == 2


def test_a_named_model_is_not_second_guessed():
    fake = FakeProvider(fail={"small": ProviderError("busy", retryable=True)})
    with pytest.raises(EscalationError):
        ask(client(fake), options=RouteOptions(model="small"))


def test_low_confidence_starts_one_level_higher():
    fake = FakeProvider(reply="ok")
    r = ask(client(fake, difficulty=2, confidence=0.3))
    assert r.model.name == "mid" and r.decision.min_quality == 3
    assert r.decision.notes == ["low confidence (0.30), so one quality level more than the guess"]
    # no evidence at all (confidence 0) isn't doubt
    assert ask(client(fake, difficulty=2, confidence=0.0)).model.name == "small"
    # nor is a request that set its own bar
    assert ask(client(fake, confidence=0.3), options=RouteOptions(min_quality=2)).model.name == "small"


def test_custom_check():
    fake = FakeProvider(reply=lambda req: "{}" if req.model == "small" else '{"answer": 4}')
    c = client(fake, check=lambda resp: None if "answer" in resp.text else "missing the answer field")
    r = ask(c)
    assert [a.outcome for a in r.attempts] == ["missing the answer field", "ok"]


@pytest.mark.parametrize(
    "text",
    [
        "I'm sorry, but I can't help with that.",
        "I cannot assist with this request.",
        "Sorry, I am unable to provide that information.",
        "As an AI, I can't do that.",
        "I won't help with that.",
    ],
)
def test_refusals(text):
    assert looks_like_refusal(text)


@pytest.mark.parametrize(
    "text",
    [
        "Sure! Here's the function.",
        "I can't stress enough how useful this is. Here's how to do it...",
        "The function can't handle empty lists, so I added a check.",
    ],
)
def test_not_refusals(text):
    assert not looks_like_refusal(text)


def test_providers_are_built_for_the_catalog():
    providers = build_providers(CATALOG, {"fake": {"reply": "x"}})
    assert set(providers) == {"fake"}
    with pytest.raises(ValueError, match="no provider instance for: fake"):
        RoutedClient(Router(CATALOG), {})
