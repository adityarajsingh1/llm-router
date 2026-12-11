import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from llm_router.catalog import load_catalog  # noqa: E402
from llm_router.escalation import RoutedClient  # noqa: E402
from llm_router.providers import ProviderError  # noqa: E402
from llm_router.providers.fake import FakeProvider  # noqa: E402
from llm_router.router import Router  # noqa: E402
from llm_router.server import create_app  # noqa: E402


def make(fake=None, policy="balanced"):
    fake = fake or FakeProvider(reply="4")
    client = RoutedClient(Router(load_catalog(), policy=policy), {"fake": fake})
    return TestClient(create_app(client)), fake


def chat(http, content="What is 2 + 2?", **body):
    return http.post(
        "/v1/chat/completions", json={"messages": [{"role": "user", "content": content}], **body}
    )


def test_a_routed_completion_looks_like_openai():
    http, fake = make()
    r = chat(http, model="auto", max_tokens=10)
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "4"}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert (
        body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
    )
    assert body["model"] == "small" and r.headers["x-router-model"] == "small"
    assert body["router"]["task"] == "math"
    assert body["router"]["attempts"][0]["outcome"] == "ok"
    assert fake.calls[0].max_tokens == 10


def test_model_names_and_policy_aliases():
    http, fake = make()
    assert chat(http, model="large").json()["model"] == "large"
    assert chat(http, model="auto:quality").json()["router"]["policy"] == "quality"
    # max_completion_tokens is the newer name for max_tokens
    chat(http, max_completion_tokens=7)
    assert fake.calls[-1].max_tokens == 7


def test_router_options_in_the_body():
    http, _ = make()
    body = chat(http, router={"min_quality": 5}).json()
    assert body["model"] == "large"
    assert "the request asked for quality >= 5" in body["router"]["reasons"]


def test_escalation_shows_in_the_response():
    fake = FakeProvider(reply="4", fail={"small": ProviderError("overloaded", retryable=True)})
    http, _ = make(fake)
    body = chat(http).json()
    assert body["model"] == "medium"
    assert [a["outcome"] for a in body["router"]["attempts"]] == ["error: overloaded", "ok"]


@pytest.mark.parametrize(
    ("body", "status", "message"),
    [
        ({"messages": []}, 400, "messages"),
        ({"messages": [{"role": "user", "content": "hi"}], "stream": True}, 400, "streaming isn't supported"),
        ({"messages": [{"role": "user", "content": "hi"}], "model": "gpt-9"}, 400, "no model called 'gpt-9'"),
        (
            {"messages": [{"role": "user", "content": "hi"}], "model": "auto:cheap"},
            400,
            "no policy called 'cheap'",
        ),
        (
            {"messages": [{"role": "user", "content": "hi"}], "router": {"budget": 1}},
            400,
            "unknown routing option",
        ),
    ],
)
def test_bad_requests_get_openai_style_errors(body, status, message):
    http, _ = make()
    r = http.post("/v1/chat/completions", json=body)
    assert r.status_code == status
    assert message in r.json()["error"]["message"]
    assert r.json()["error"]["type"] == "invalid_request_error"


def test_not_json():
    http, _ = make()
    r = http.post("/v1/chat/completions", content=b"{nope", headers={"content-type": "application/json"})
    assert r.status_code == 400 and "valid JSON" in r.json()["error"]["message"]


def test_upstream_errors():
    busy = ProviderError("busy", retryable=True)
    http, _ = make(FakeProvider(fail={"small": busy, "medium": busy, "large": busy}))
    r = chat(http)
    assert r.status_code == 502 and r.json()["error"]["type"] == "upstream_error"

    http, _ = make(FakeProvider(fail={"small": ProviderError("bad key", status=401)}))
    r = chat(http)
    assert r.status_code == 401 and "upstream: bad key" in r.json()["error"]["message"]


def test_models_and_health():
    http, _ = make()
    ids = [m["id"] for m in http.get("/v1/models").json()["data"]]
    assert ids[:2] == ["auto", "auto:balanced"]
    assert ids[-3:] == ["small", "medium", "large"]
    assert http.get("/healthz").json() == {"status": "ok"}
