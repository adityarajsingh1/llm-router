import json

import pytest

from llm_router.catalog import Catalog, ModelSpec, load_catalog
from llm_router.cli import main
from llm_router.router import Router
from llm_router.rules import Classification


def spec(name, cost, quality, window=100_000, **strengths):
    return ModelSpec(
        name=name,
        provider="fake",
        input_cost=cost,
        output_cost=cost * 4,
        context_window=window,
        quality=quality,
        strengths=strengths,
    )


def fixed(task, difficulty):
    """A classifier that always says the same thing, to test the routing on its own."""
    return lambda features: Classification(task, difficulty, 1.0, [f"{task} (fixed)"])


@pytest.fixture
def catalog():
    return Catalog([spec("small", 0.1, 2, window=4000, code=3), spec("medium", 1, 3), spec("large", 5, 5)])


@pytest.mark.parametrize(
    ("task", "difficulty", "model"),
    [("chat", 1, "small"), ("chat", 3, "medium"), ("code", 3, "small"), ("math", 4, "large")],
)
def test_cheapest_model_that_meets_the_difficulty(catalog, task, difficulty, model):
    assert Router(catalog, fixed(task, difficulty)).route("hello").model.name == model


def test_falls_back_to_the_strongest_when_nothing_is_good_enough():
    cat = Catalog([spec("small", 0.1, 1), spec("medium", 1, 3)])
    d = Router(cat, fixed("math", 5)).route("hello")
    assert (d.model.name, d.fallback) == ("medium", True)
    assert "no model was good enough, so the strongest one that fits" in d.explain()
    assert d.explain().endswith("<- fallback (see above)")


def test_long_requests_skip_small_context_windows(catalog):
    d = Router(catalog, fixed("code", 1)).route("word " * 5000)
    assert d.model.name == "medium"
    small = next(o for o in d.options if o.name == "small")
    assert small.excluded == "too long for its 4000-token context"


def test_cost_estimate_uses_max_tokens(catalog):
    router = Router(catalog, fixed("chat", 1))
    assert router.route("hi").output_tokens == 500
    d = router.route("hi", max_tokens=50)
    assert d.output_tokens == 50
    assert d.estimated_cost == pytest.approx(d.model.cost(d.input_tokens, 50))


def test_explain_lists_every_model_cheapest_first(catalog):
    text = Router(catalog, fixed("chat", 3)).route("hello").explain()
    lines = text.splitlines()
    assert lines[0].startswith("model: medium (about $")
    assert lines[1] == "task: chat, difficulty 3 (confidence 1.00)"
    assert lines[-3:] == [
        "  small   quality 2  not good enough",
        "  medium  quality 3  $0.00200  <- picked",
        "  large   quality 5  $0.01001",  # 2 input tokens at $5/M plus 500 output at $20/M
    ]


def test_the_real_classifier_end_to_end():
    router = Router(load_catalog())
    assert router.route("What is 17 * 23?").model.name == "small"
    hard = router.route("Design a distributed rate limiter for a production API, in detail")
    assert hard.classification.difficulty >= 4
    assert hard.model.name in ("medium", "large")


def test_cli_explain(capsys):
    assert main(["explain", "What is 17 * 23?"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("model: small")
    assert "math: arithmetic: '17 * 23'" in out


def test_cli_json_and_stdin(capsys, monkeypatch):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("Translate 'thank you' into Spanish"))
    assert main(["explain", "-", "--json", "--max-tokens", "20"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["task"], out["model"], out["fallback"]) == ("translation", "small", False)
    assert [o["name"] for o in out["options"]] == ["small", "medium", "large"]


def test_cli_errors(capsys, tmp_path):
    assert main(["explain", "   "]) == 2
    bad = tmp_path / "bad.yaml"
    bad.write_text("models: []")
    assert main(["explain", "hi", "--catalog", str(bad)]) == 2
    assert "the catalog has no models" in capsys.readouterr().err
