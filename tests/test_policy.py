import pytest

from llm_router.catalog import Catalog, CatalogError, ModelSpec
from llm_router.policy import POLICIES, Policy, RouteOptions, get_policy, register_policy
from llm_router.router import Router
from llm_router.rules import Classification


def spec(name, cost, quality, latency=None, window=100_000):
    return ModelSpec(
        name=name,
        provider="fake",
        input_cost=cost,
        output_cost=cost * 4,
        context_window=window,
        quality=quality,
        latency_ms=latency,
    )


@pytest.fixture
def catalog():
    # 'swift' is pricier than 'mid' at the same quality, but much faster
    return Catalog(
        [
            spec("small", 0.1, 2, latency=400),
            spec("mid", 1.0, 3, latency=1500),
            spec("swift", 2.0, 3, latency=300),
            spec("big", 5.0, 5, latency=3000),
            spec("unknown-latency", 0.5, 4),
        ]
    )


def router(catalog, difficulty=3, **kw):
    return Router(catalog, lambda f: Classification("chat", difficulty, 1.0, ["fixed"]), **kw)


@pytest.mark.parametrize(
    ("policy", "difficulty", "model", "need"),
    [
        ("balanced", 3, "unknown-latency", 3),
        ("quality", 4, "big", 5),
        ("budget", 3, "small", 2),
        ("fast", 3, "swift", 3),
        ("budget", 1, "small", 1),  # never below 1
        ("quality", 5, "big", 5),  # never above 5
    ],
)
def test_policies(catalog, policy, difficulty, model, need):
    d = router(catalog, difficulty, policy=policy).route("hello")
    assert (d.model.name, d.min_quality, d.policy) == (model, need, policy)


def test_fast_puts_models_without_a_latency_last(catalog):
    d = router(catalog, 4, policy="fast").route("hello")
    assert d.model.name == "big"  # unknown-latency is cheaper and good enough, but has no figure


def test_a_request_can_pick_its_policy(catalog):
    r = router(catalog, 3)
    assert r.route("hi", options=RouteOptions(policy="fast")).model.name == "swift"
    assert r.route("hi").model.name == "unknown-latency"


def test_a_request_can_name_its_model(catalog):
    d = router(catalog, 5).route("hi", options=RouteOptions(model="small"))
    assert d.model.name == "small" and not d.fallback
    assert "the request asked for small" in d.notes


def test_min_quality_overrides_the_difficulty(catalog):
    d = router(catalog, 1).route("hi", options=RouteOptions(min_quality=5))
    assert (d.model.name, d.min_quality) == ("big", 5)
    assert d.notes == ["the request asked for quality >= 5"]


def test_allowed_models(catalog):
    d = router(catalog, 2).route("hi", options=RouteOptions(allowed=["mid", "big"]))
    assert d.model.name == "mid"
    assert next(o for o in d.options if o.name == "small").excluded == "not allowed for this request"


def test_unknown_model_names_are_errors(catalog):
    with pytest.raises(CatalogError):
        router(catalog).route("hi", options=RouteOptions(allowed=["nope"]))
    with pytest.raises(CatalogError):
        router(catalog).route("hi", options=RouteOptions(model="nope"))


def test_spending_limit(catalog):
    r = router(catalog, 5)
    # big costs about $0.01 for 500 output tokens; with a limit below that, quality gives way
    d = r.route("hi", options=RouteOptions(max_cost=0.003))
    assert d.fallback and d.model.name == "unknown-latency"
    assert d.notes == ["no model was good enough, so the strongest one that fits"]
    assert next(o for o in d.options if o.name == "big").excluded == "over the $0.003 limit"


def test_a_limit_nothing_meets(catalog):
    d = router(catalog, 2).route("hi", options=RouteOptions(max_cost=0.00001))
    assert d.model.name == "small"
    assert d.notes == ["nothing fits the $1e-05 limit, so the cheapest model that fits"]


def test_too_long_for_everything():
    cat = Catalog([spec("a", 1, 2, window=100), spec("b", 2, 4, window=200)])
    d = router(cat, 2).route("word " * 1000)
    assert d.model.name == "b"
    assert d.notes == ["the request is longer than every model's context window"]


def test_explain_shows_policy_latency_and_notes(catalog):
    text = router(catalog, 3, policy="fast").route("hi", options=RouteOptions(min_quality=3)).explain()
    assert "policy: fast" in text
    assert "  - the request asked for quality >= 3" in text
    assert "swift            quality 3  $0.00400, ~300 ms  <- picked" in text


def test_options_from_a_mapping():
    o = RouteOptions.from_mapping(
        {"policy": "budget", "max_cost": "0.01", "allowed": "small, mid", "min_quality": 2}
    )
    assert o == RouteOptions(policy="budget", max_cost=0.01, allowed=["small", "mid"], min_quality=2)
    with pytest.raises(ValueError, match="unknown routing option"):
        RouteOptions.from_mapping({"polcy": "fast"})
    with pytest.raises(ValueError, match="no policy called 'cheap'"):
        RouteOptions(policy="cheap")
    with pytest.raises(ValueError, match="min_quality must be 1-5"):
        RouteOptions(min_quality=9)
    with pytest.raises(ValueError, match="can't be negative"):
        RouteOptions(max_cost=-1)


def test_custom_policies(catalog):
    register_policy(Policy("paranoid", margin=2, description="two levels up"))
    try:
        assert router(catalog, 2, policy="paranoid").route("hi").model.name == "unknown-latency"
        assert get_policy("paranoid").need(4) == 5
    finally:
        POLICIES.pop("paranoid")


def test_unknown_policy(catalog):
    with pytest.raises(ValueError, match="policies are balanced, quality, budget, fast"):
        router(catalog, policy="cheapest")


def test_cli_options(capsys):
    import json

    from llm_router.cli import main

    args = ["explain", "Write a haiku about rain", "--json"]
    assert main([*args, "--policy", "quality"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["policy"] == "quality" and out["min_quality"] == out["difficulty"] + 1
    assert main([*args, "--use-model", "large"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["model"] == "large" and out["notes"] == ["the request asked for large"]
    assert main([*args, "--allow", "medium", "large", "--min-quality", "4"]) == 0
    assert json.loads(capsys.readouterr().out)["model"] == "medium"
    assert main([*args, "--use-model", "huge"]) == 2
    assert "no model called 'huge'" in capsys.readouterr().err
