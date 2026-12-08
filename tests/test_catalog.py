import re

import pytest

from llm_router.catalog import TASKS, Catalog, CatalogError, ModelSpec, load_catalog


def spec(name, input_cost, output_cost, quality, **kw):
    return ModelSpec(
        name=name,
        provider="fake",
        input_cost=input_cost,
        output_cost=output_cost,
        context_window=kw.pop("context_window", 8000),
        quality=quality,
        **kw,
    )


@pytest.fixture
def catalog():
    return Catalog(
        [
            spec("tiny", 0.1, 0.4, 1, strengths={"extraction": 3}),
            spec("mid", 1.0, 4.0, 3, strengths={"code": 4}),
            spec("big", 5.0, 20.0, 5, context_window=200_000),
        ]
    )


def test_the_built_in_catalog_loads_and_uses_only_the_fake_provider():
    cat = load_catalog()
    assert [m.name for m in cat] == ["small", "medium", "large"]
    assert cat.providers() == {"fake"}


def test_cost_is_per_million_tokens():
    m = spec("m", 2.0, 8.0, 3)
    assert m.cost(1_000_000, 0) == pytest.approx(2.0)
    assert m.cost(1000, 500) == pytest.approx((1000 * 2 + 500 * 8) / 1e6)


def test_quality_per_task_falls_back_to_the_overall_tier(catalog):
    tiny = catalog.get("tiny")
    assert tiny.quality_for("extraction") == 3
    assert tiny.quality_for("code") == 1
    with pytest.raises(CatalogError, match="unknown task 'poetry'"):
        tiny.quality_for("poetry")


def test_candidates_are_good_enough_and_cheapest_first(catalog):
    assert [m.name for m in catalog.candidates("chat")] == ["tiny", "mid", "big"]
    assert [m.name for m in catalog.candidates("chat", min_quality=3)] == ["mid", "big"]
    # tiny is rated higher for extraction than overall
    assert catalog.cheapest("extraction", min_quality=3).name == "tiny"
    assert catalog.cheapest("code", min_quality=4).name == "mid"
    assert catalog.cheapest("math", min_quality=5).name == "big"


def test_nothing_good_enough():
    cat = Catalog([spec("tiny", 0.1, 0.4, 1)])
    assert cat.cheapest("math", min_quality=4) is None


def test_requests_that_dont_fit_the_context_window_skip_the_model(catalog):
    assert catalog.cheapest("chat", input_tokens=50_000).name == "big"
    assert catalog.cheapest("chat", input_tokens=7_000, output_tokens=2_000).name == "big"
    assert spec("m", 1, 1, 3, max_output_tokens=100).fits(10, 101) is False


def test_cost_is_compared_on_the_request_not_the_list_price():
    cheap_in = spec("cheap-in", 0.1, 10.0, 3, context_window=100_000)
    cheap_out = spec("cheap-out", 1.0, 1.0, 3, context_window=100_000)
    cat = Catalog([cheap_in, cheap_out])
    assert cat.cheapest("chat", input_tokens=10_000, output_tokens=10).name == "cheap-in"
    assert cat.cheapest("chat", input_tokens=100, output_tokens=5_000).name == "cheap-out"


def test_ties_go_to_the_stronger_model():
    cat = Catalog([spec("a", 1, 1, 2), spec("b", 1, 1, 4)])
    assert cat.cheapest("chat").name == "b"


def test_strongest(catalog):
    assert catalog.strongest("code").name == "big"
    cat = Catalog([spec("pricey", 9, 9, 4), spec("cheap", 1, 1, 4)])
    assert cat.strongest("chat").name == "cheap"


def test_provider_model_defaults_to_the_name():
    assert spec("m", 1, 1, 3).provider_model == "m"
    assert spec("m", 1, 1, 3, model="vendor/m-2026").provider_model == "vendor/m-2026"


GOOD = "name: a, provider: fake, input_cost: 1, output_cost: 1, context_window: 10, quality: 3"


def one_model(fields=GOOD, **changes):
    for key, value in changes.items():
        fields = re.sub(rf"{key}: [^,]+", f"{key}: {value}", fields)
    return f"models:\n  - {{{fields}}}"


@pytest.mark.parametrize(
    ("yaml_text", "message"),
    [
        ("[]", "expected a mapping with a 'models' list"),
        ("models: []", "the catalog has no models"),
        (one_model(input_cost=-1), "model a: input_cost: Input should be greater than or equal to 0"),
        (one_model(quality=6), "model a: quality"),
        (one_model(GOOD + ", strengths: {poetry: 4}"), "unknown task 'poetry'"),
        (one_model(GOOD + ", strengths: {code: 9}"), "code: quality 9 is outside 1-5"),
        (one_model(GOOD + ", price: 2"), "model a: price: Extra inputs are not permitted"),
        (one_model() + "\n  - {" + GOOD + "}", "two models are called 'a'"),
    ],
)
def test_bad_catalogs_say_what_is_wrong_and_where(tmp_path, yaml_text, message):
    path = tmp_path / "models.yaml"
    path.write_text(yaml_text)
    with pytest.raises(CatalogError, match="models.yaml") as err:
        load_catalog(path)
    assert message in str(err.value)


def test_get_unknown_model(catalog):
    with pytest.raises(CatalogError, match="no model called 'huge' \\(have: tiny, mid, big\\)"):
        catalog.get("huge")


def test_every_task_has_a_name():
    assert len(set(TASKS)) == len(TASKS)
