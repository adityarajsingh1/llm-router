import pytest

from llm_router.features import estimate_tokens, extract, main_script
from llm_router.providers import Message


def signals(text):
    return set(extract(text).evidence)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Fix this bug:\n```python\ndef f(x):\n    return x+1\n```", {"code"}),
        ("Traceback (most recent call last):\n  File 'a.py'\nKeyError: 'a'", {"code"}),
        ("Write a SQL query: SELECT name FROM users JOIN orders ON ...", {"code", "writing"}),
        ("What is 17 * 23?", {"math"}),
        ("Solve the equation 2x + 3 = 11", {"math"}),
        ("What's the integral of \\frac{1}{x}?", {"math"}),
        ("Translate 'good morning' into French", {"translation"}),
        ("Extract every date from this text as JSON", {"extraction"}),
        ("Write a poem about rain", {"writing"}),
        ("Should I use Postgres or MongoDB? Compare the trade-offs.", {"reasoning"}),
        ("hi there, how are you?", set()),
    ],
)
def test_signals(text, expected):
    assert signals(text) == expected


def test_evidence_says_what_matched():
    f = extract("Solve x + 2 = 5 and explain why")
    assert "maths words: 'Solve'" in f.evidence["math"]
    assert "arithmetic: '2 = 5'" not in f.evidence["math"]  # '=' isn't an operator
    assert f.evidence["reasoning"] == ["explain why"]  # the longer phrase wins
    assert extract("What is 17 * 23?").evidence["math"] == ["arithmetic: '17 * 23'"]


def test_difficulty_markers():
    assert extract("Design a distributed rate limiter, in detail").evidence["hard"] == [
        "design a",
        "distributed",
        "in detail",
    ]
    assert extract("Just a quick one: capital of Peru?").evidence["easy"] == ["just", "quick"]


@pytest.mark.parametrize(
    ("text", "script"),
    [
        ("Wie spät ist es?", "LATIN"),
        ("Привет, как дела?", "CYRILLIC"),
        ("日本の首都はどこですか", "CJK"),
        ("मुझे एक कहानी सुनाओ", "DEVANAGARI"),
        ("مرحبا كيف حالك", "ARABIC"),
        ("1234 !!", "LATIN"),  # no letters at all
    ],
)
def test_script(text, script):
    assert main_script(text)[0] == script
    assert extract(text).non_latin == (script != "LATIN")


def test_mixed_script_share():
    script, share = main_script("Привет hello мир")
    assert script == "CYRILLIC" and share == pytest.approx(9 / 14)


def test_only_the_last_user_message_is_scanned_but_everything_counts_for_size():
    messages = [
        Message(role="system", content="You are a helpful assistant."),
        Message(role="user", content="Write me a Python function to reverse a list."),
        Message(role="assistant", content="def rev(xs): return xs[::-1]"),
        Message(role="user", content="thanks! and what's the capital of France?"),
    ]
    f = extract(messages)
    assert f.evidence == {}
    assert (f.turns, f.has_system) == (2, True)
    assert f.tokens == sum(estimate_tokens(m.content) for m in messages)


def test_token_estimate():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 4000) == 1000
