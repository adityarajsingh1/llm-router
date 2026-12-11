import asyncio
import json

import pytest

httpx = pytest.importorskip("httpx")

from llm_router.catalog import CatalogError, load_catalog  # noqa: E402
from llm_router.escalation import build_providers  # noqa: E402
from llm_router.providers import ChatRequest, Message, ProviderError, get_provider  # noqa: E402
from llm_router.providers.openai_compat import OpenAICompatProvider  # noqa: E402


def api(status=200, body=None, seen=None):
    """A fake OpenAI-compatible API."""

    def handler(request):
        if seen is not None:
            seen.append(request)
        if isinstance(body, Exception):
            raise body
        return httpx.Response(status, json=body if body is not None else completion())

    return httpx.MockTransport(handler)


def completion(text="hello", prompt=7, completion_tokens=2, finish="stop"):
    return {
        "model": "m-1",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion_tokens},
    }


def call(provider, **kw):
    req = ChatRequest(model="m-1", messages=[Message(role="user", content="hi")], **kw)
    return asyncio.run(provider.complete(req))


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-test")


def test_sends_an_openai_request_and_reads_the_answer():
    seen = []
    p = OpenAICompatProvider("https://example.test/v1/", api_key_env="TEST_KEY", transport=api(seen=seen))
    r = call(p, max_tokens=50, temperature=0.2)
    assert (r.text, r.input_tokens, r.output_tokens, r.finish_reason) == ("hello", 7, 2, "stop")
    req = seen[0]
    assert str(req.url) == "https://example.test/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer sk-test"
    assert json.loads(req.content) == {
        "model": "m-1",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 50,
        "temperature": 0.2,
    }


def test_no_key_for_local_servers():
    seen = []
    p = OpenAICompatProvider("http://localhost:11434/v1", api_key_env=None, transport=api(seen=seen))
    call(p)
    assert "authorization" not in seen[0].headers


def test_missing_key():
    p = OpenAICompatProvider(api_key_env="NOT_SET_ANYWHERE", transport=api())
    with pytest.raises(ProviderError, match="NOT_SET_ANYWHERE isn't set") as err:
        call(p)
    assert not err.value.retryable


@pytest.mark.parametrize(
    ("status", "retryable"), [(429, True), (503, True), (500, True), (400, False), (401, False)]
)
def test_errors(status, retryable):
    body = {"error": {"message": "nope", "type": "x"}}
    p = OpenAICompatProvider(api_key_env="TEST_KEY", transport=api(status, body))
    with pytest.raises(ProviderError, match=f"{status} from m-1: nope") as err:
        call(p)
    assert err.value.retryable is retryable and err.value.status == status


def test_timeouts_and_garbage_are_retryable():
    p = OpenAICompatProvider(api_key_env="TEST_KEY", transport=api(body=httpx.ReadTimeout("slow")))
    with pytest.raises(ProviderError, match="timed out") as err:
        call(p)
    assert err.value.retryable
    p = OpenAICompatProvider(api_key_env="TEST_KEY", transport=api(body={"choices": []}))
    with pytest.raises(ProviderError, match="unexpected response") as err:
        call(p)
    assert err.value.retryable


def test_registered_and_configured_from_the_catalog(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(
        "providers:\n  openai: {base_url: 'http://localhost:9999/v1', api_key_env: TEST_KEY}\n"
        "models:\n  - {name: a, provider: openai, model: m-1, input_cost: 1, output_cost: 1,"
        " context_window: 1000, quality: 3}\n"
    )
    providers = build_providers(load_catalog(path))
    assert providers["openai"].base_url == "http://localhost:9999/v1"
    assert isinstance(get_provider("openai", api_key_env=None), OpenAICompatProvider)


def test_keys_are_refused_in_the_catalog(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(
        "providers:\n  openai: {api_key: sk-oops}\n"
        "models:\n  - {name: a, provider: openai, input_cost: 1, output_cost: 1,"
        " context_window: 10, quality: 3}\n"
    )
    with pytest.raises(CatalogError, match="don't put keys in the catalog"):
        load_catalog(path)


def test_unknown_top_level_keys(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text("modles: []\nmodels: []\n")
    with pytest.raises(CatalogError, match="unknown top-level key"):
        load_catalog(path)
