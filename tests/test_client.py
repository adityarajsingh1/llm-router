import pytest

pytest.importorskip("fastapi")

import socket  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

import uvicorn  # noqa: E402

from llm_router.catalog import load_catalog  # noqa: E402
from llm_router.client import RouterClient, RouterError  # noqa: E402
from llm_router.escalation import RoutedClient  # noqa: E402
from llm_router.providers.fake import FakeProvider  # noqa: E402
from llm_router.router import Router  # noqa: E402
from llm_router.server import create_app  # noqa: E402


@pytest.fixture(scope="module")
def server():
    """The real proxy, on a free local port, in a background thread."""
    app = create_app(RoutedClient(Router(load_catalog()), {"fake": FakeProvider(reply="Paris.")}))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not srv.started:
        assert time.time() < deadline, "the server didn't start"
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/v1"
    srv.should_exit = True
    thread.join(timeout=5)


@pytest.fixture
def client(server):
    with RouterClient(server) as c:
        yield c


def test_chat(client):
    a = client.chat("What's the capital of France?")
    assert (a.text, a.model, a.task) == ("Paris.", "small", "chat")
    assert a.cost > 0 and a.attempts[0]["outcome"] == "ok"


def test_router_options(client):
    a = client.chat("What's the capital of France?", min_quality=5, max_tokens=20)
    assert a.model == "large"
    assert "the request asked for quality >= 5" in a.reasons


def test_errors(client):
    with pytest.raises(RouterError, match="400: no policy called 'cheap'"):
        client.chat("hi", policy="cheap")


def test_models(client):
    assert "auto:fast" in client.models()
