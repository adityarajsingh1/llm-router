"""
The rule-based classifier: from a request's features to a task and a difficulty from 1 to 5.

It's the baseline every smarter router has to beat. It's fast, needs no training data, and every
decision comes with the reasons behind it. Difficulty rules are plain functions, so adding one is
a few lines::

    def long_conversations(f: Features) -> Adjustment | None:
        return (1, "a long conversation") if f.turns >= 6 else None

    classify(features, difficulty_rules=[*DIFFICULTY_RULES, long_conversations])
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from llm_router.catalog import TASKS
from llm_router.features import Features

# how much one piece of evidence counts towards a task; code and maths patterns are specific,
# so they outweigh a stray keyword ("write a function" is code, not writing)
WEIGHTS = {"code": 2.0, "math": 2.0, "translation": 1.5, "extraction": 1.0, "reasoning": 1.0, "writing": 1.0}
# on a tie, the first of these wins: it's the one a weaker model is likelier to get wrong
PRIORITY = ("code", "math", "translation", "extraction", "reasoning", "writing", "chat")
BASE_DIFFICULTY = 2

Adjustment = tuple[int, str]
DifficultyRule = Callable[[Features], "Adjustment | None"]


@dataclass(frozen=True)
class Classification:
    task: str
    difficulty: int
    # the winning task's share of all the task evidence; 0 when nothing matched at all
    confidence: float
    reasons: list[str] = field(default_factory=list)


def long_input(f: Features) -> Adjustment | None:
    if f.tokens > 6000:
        return 2, f"a long request (about {f.tokens} tokens)"
    if f.tokens > 1500:
        return 1, f"a longish request (about {f.tokens} tokens)"
    return None


def hard_markers(f: Features) -> Adjustment | None:
    n = f.count("hard")
    if not n:
        return None
    return min(n, 2), f"asks for depth or rigour ({', '.join(f.evidence['hard'])})"


def easy_markers(f: Features) -> Adjustment | None:
    if f.count("easy") and not f.count("hard"):
        return -1, f"asks for something short or simple ({', '.join(f.evidence['easy'])})"
    return None


def tiny_request(f: Features) -> Adjustment | None:
    # a one-line question with nothing that marks it as hard
    if f.tokens <= 12 and not f.count("hard") and not f.count("code"):
        return -1, "a very short request"
    return None


def non_latin(f: Features) -> Adjustment | None:
    # small models are usually noticeably weaker outside English and other Latin-script languages
    if f.non_latin:
        return 1, f"written in {f.script.lower()} script"
    return None


DIFFICULTY_RULES: list[DifficultyRule] = [long_input, hard_markers, easy_markers, tiny_request, non_latin]


def task_scores(f: Features) -> dict[str, float]:
    return {task: f.count(task) * WEIGHTS[task] for task in WEIGHTS if f.count(task)}


def classify(f: Features, difficulty_rules: Sequence[DifficultyRule] = DIFFICULTY_RULES) -> Classification:
    reasons: list[str] = []
    scores = task_scores(f)
    if scores:
        task = max(scores, key=lambda t: (scores[t], -PRIORITY.index(t)))
        confidence = scores[task] / sum(scores.values())
        reasons.append(f"{task}: {', '.join(f.evidence[task])}")
        others = [f"{t} ({s:g})" for t, s in sorted(scores.items(), key=lambda x: -x[1]) if t != task]
        if others:
            reasons.append(f"also scored: {', '.join(others)}")
    else:
        task, confidence = "chat", 0.0
        reasons.append("chat: nothing pointed to a more specific task")
    assert task in TASKS

    difficulty = BASE_DIFFICULTY
    for rule in difficulty_rules:
        adjustment = rule(f)
        if adjustment:
            delta, why = adjustment
            difficulty += delta
            reasons.append(f"difficulty {delta:+d}: {why}")
    difficulty = max(1, min(5, difficulty))
    return Classification(task, difficulty, round(confidence, 3), reasons)
