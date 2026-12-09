import pytest

from llm_router.features import Features, extract
from llm_router.rules import DIFFICULTY_RULES, classify


def cls(text):
    return classify(extract(text))


@pytest.mark.parametrize(
    ("text", "task"),
    [
        ("Write a Python function that reverses a linked list", "code"),
        ("Why does this raise?\nTraceback (most recent call last):\nKeyError: 'id'", "code"),
        ("What is 17 * 23?", "math"),
        ("Translate this email into German: thanks for the quick reply", "translation"),
        ("Extract every company name from this paragraph as JSON", "extraction"),
        ("Write a cover letter for a junior data analyst role", "writing"),
        ("Should we rent or buy? Compare the pros and cons", "reasoning"),
        ("hey, how's it going?", "chat"),
    ],
)
def test_task(text, task):
    assert cls(text).task == task


def test_code_beats_writing_when_both_match():
    c = cls("Write a function in Python that parses dates")
    assert c.task == "code"
    assert any(r.startswith("also scored: writing") for r in c.reasons)
    assert 0.5 < c.confidence < 1


def test_nothing_matched_is_chat_with_no_confidence():
    c = cls("tell me something nice")
    assert (c.task, c.confidence) == ("chat", 0.0)
    assert c.reasons[0] == "chat: nothing pointed to a more specific task"


def test_ties_go_by_priority():
    # one extraction keyword and one writing keyword, same weight
    c = cls("summarize the attached and tag it, I need the result soon please")
    assert c.task == "extraction"
    assert c.confidence == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("text", "difficulty"),
    [
        ("What is 17 * 23?", 1),  # very short
        ("Just give me a quick one-line summary of what TCP does, keep it short", 1),
        ("Write a Python function that checks whether a string is a palindrome", 2),
        ("Design a distributed rate limiter for a production API and explain the trade-offs in detail", 4),
        ("Prove rigorously that there are infinitely many primes, step by step, with a formal proof", 4),
        ("Объясни, как работает механизм внимания в трансформерах и зачем он нужен", 3),
    ],
)
def test_difficulty(text, difficulty):
    assert cls(text).difficulty == difficulty


def test_long_inputs_are_harder():
    base = cls("Summarise this report for the board. " + "Revenue grew in every region. " * 10)
    long = cls("Summarise this report for the board. " + "Revenue grew in every region. " * 900)
    assert long.difficulty == base.difficulty + 2
    assert any("a long request" in r for r in long.reasons)


def test_difficulty_stays_between_1_and_5():
    hard = "prove rigorous formal derive optimise distributed concurrency security " * 3000
    assert cls(hard).difficulty == 5
    assert cls("hi").difficulty == 1


def test_every_adjustment_is_explained():
    c = cls("Design a distributed cache in detail")
    assert c.reasons == [
        "chat: nothing pointed to a more specific task",
        "difficulty +2: asks for depth or rigour (design a, distributed, in detail)",
    ]


def test_extra_rules():
    def many_turns(f: Features):
        return (1, "a long conversation") if f.turns >= 2 else None

    f = extract("hello")
    f = Features(tokens=f.tokens, turns=3, has_system=False, script="LATIN", evidence={})
    assert classify(f).difficulty == 1
    c = classify(f, [*DIFFICULTY_RULES, many_turns])
    assert c.difficulty == 2 and c.reasons[-1] == "difficulty +1: a long conversation"
