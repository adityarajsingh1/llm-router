import asyncio

import pytest

from llm_router.providers import (
    ChatRequest,
    ChatResponse,
    Message,
    Provider,
    ProviderError,
    available,
    get_provider,
    register,
)
from llm_router.providers.fake import FakeProvider


def request(text, model="small", **kw):
    return ChatRequest(model=model, messages=[Message(role="user", content=text)], **kw)


def run(coro):
    return asyncio.run(coro)


def test_fake_echoes_and_counts_tokens():
    fake = FakeProvider()
    resp = run(fake.complete(request("what is a heap")))
    assert resp.text == "what is a heap"
    assert (resp.model, resp.input_tokens, resp.output_tokens, resp.finish_reason) == ("small", 4, 4, "stop")
    assert [c.model for c in fake.calls] == ["small"]


def test_fake_reply_can_depend_on_the_request():
    fake = FakeProvider(reply=lambda req: "4" if "2 + 2" in req.prompt_text() else "no idea")
    assert run(fake.complete(request("what is 2 + 2?"))).text == "4"
    assert run(fake.complete(request("what is love?"))).text == "no idea"


def test_fake_stops_at_max_tokens():
    resp = run(FakeProvider(reply="one two three four").complete(request("hi", max_tokens=2)))
    assert (resp.text, resp.finish_reason, resp.output_tokens) == ("one two", "length", 2)


def test_fake_fails_for_chosen_models():
    fake = FakeProvider(fail={"small": ProviderError("overloaded", retryable=True, status=529)})
    with pytest.raises(ProviderError) as err:
        run(fake.complete(request("hi", model="small")))
    assert err.value.retryable and err.value.status == 529
    assert run(fake.complete(request("hi", model="large"))).text == "hi"
    assert len(fake.calls) == 2  # failed calls are recorded too


def test_fake_latency():
    resp = run(FakeProvider(latency_ms=20).complete(request("hi")))
    assert resp.latency_ms >= 15


def test_registry_finds_the_fake_provider():
    assert "fake" in available()
    provider = get_provider("fake", reply="ok")
    assert isinstance(provider, Provider)
    assert run(provider.complete(request("hi"))).text == "ok"


def test_unknown_provider():
    with pytest.raises(KeyError, match="no provider called 'nope'; available: .*fake"):
        get_provider("nope")


def test_registering_a_provider():
    @register("upper-test")
    class Upper:
        name = "upper-test"

        async def complete(self, req):
            text = req.prompt_text().upper()
            return ChatResponse(text=text, model=req.model, input_tokens=1, output_tokens=1)

    assert run(get_provider("upper-test").complete(request("hi"))).text == "HI"
    register("upper-test")(Upper)  # registering the same class again is fine
    with pytest.raises(ValueError, match="already registered"):
        register("upper-test")(FakeProvider)


def test_something_that_isnt_a_provider_is_refused():
    register("not-a-provider")(lambda: object())
    with pytest.raises(TypeError, match="async complete"):
        get_provider("not-a-provider")


def test_requests_are_checked():
    with pytest.raises(ValueError):
        ChatRequest(model="m", messages=[])
    with pytest.raises(ValueError):
        Message(role="tool", content="x")
    with pytest.raises(ValueError):
        request("hi", temperature=3)
