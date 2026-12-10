"""
Cheap signals about a request, worked out from its text alone: no model call, no network, a
fraction of a millisecond. The rule-based router decides from these, and every signal keeps the
evidence it matched on, so a routing decision can always say why.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field

from llm_router.providers import Message


def estimate_tokens(text: str) -> int:
    """About four characters a token, which is close for English with GPT- and Llama-style
    tokenizers. Good enough for picking a model; providers report the real count afterwards."""
    return (len(text) + 3) // 4


def _words(*words: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(words) + r")\b", re.IGNORECASE)


# patterns grouped by the signal they count towards; each is (name, pattern)
CODE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("code block", re.compile(r"```")),
    (
        "code syntax",
        re.compile(
            r"(?m)^\s*(?:def |class |import |from \S+ import |function |const |let |#include|public static)"
        ),
    ),
    ("code syntax", re.compile(r"[;{}]\s*$|=>|\(\)\s*\{|\w+\(\w*\)\.\w+", re.MULTILINE)),
    ("stack trace", re.compile(r"Traceback \(most recent call last\)|\bat [\w.$]+\([\w.]+:\d+\)|\w+Error:")),
    ("sql", re.compile(r"\bSELECT\b.+\bFROM\b|\bCREATE TABLE\b|\bJOIN\b.+\bON\b", re.IGNORECASE | re.DOTALL)),
    (
        "programming language",
        _words(
            "python",
            "javascript",
            "typescript",
            "java",
            "rust",
            "golang",
            "c\\+\\+",
            "c#",
            "sql",
            "bash",
            "regex",
            "html",
            "css",
            "react",
            "django",
            "pandas",
            "kotlin",
            "swift",
        ),
    ),
    (
        "programming words",
        _words(
            "function",
            "method",
            "class",
            "variable",
            "bug",
            "debug",
            "compile",
            "compiler",
            "refactor",
            "unit tests?",
            "api",
            "endpoint",
            "script",
            "algorithm",
            "exception",
            "stack trace",
            "git",
            "dockerfile",
            "query",
            "recursion",
            "big-o",
            "time complexity",
        ),
    ),
]

MATH_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("arithmetic", re.compile(r"\d+(?:\.\d+)?\s*[-+*/^×÷]\s*\d+(?:\.\d+)?")),
    ("equation", re.compile(r"\b[a-z]\s*\^?\d*\s*[-+*/]?\s*\d*\s*=\s*[-\d a-z]", re.IGNORECASE)),
    ("latex", re.compile(r"\\(?:frac|int|sum|sqrt|lim|cdot)|\$[^$]+\$")),
    (
        "maths words",
        _words(
            "solve",
            "equation",
            "integral",
            "integrate",
            "derivative",
            "differentiate",
            "probability",
            "prove",
            "proof",
            "theorem",
            "matrix",
            "eigenvalues?",
            "calculate",
            "compute",
            "percent(?:age)?",
            "how many",
            "average",
            "mean",
            "median",
            "factorial",
            "prime",
            "geometry",
            "triangle",
            "expected value",
            "variance",
            "limit",
        ),
    ),
]

TASK_KEYWORDS: dict[str, re.Pattern[str]] = {
    "translation": re.compile(
        r"\btranslat\w*\b|\b(?:in|into|to) (?:english|french|german|spanish|italian|portuguese|"
        r"japanese|chinese|korean|hindi|arabic|russian|dutch|polish|turkish)\b",
        re.IGNORECASE,
    ),
    "extraction": _words(
        "extract",
        "pull out",
        "list all",
        "list every",
        "find all",
        "parse",
        "as json",
        "into json",
        "to json",
        "json",
        "csv",
        "table",
        "fields?",
        "named entities",
        "entities",
        "classify",
        "tag",
        "categori[sz]e",
        "label",
    ),
    "writing": _words(
        "write",
        "draft",
        "rewrite",
        "rephrase",
        "paraphrase",
        "essay",
        "email",
        "blog post",
        "story",
        "poem",
        "cover letter",
        "tweet",
        "headline",
        "slogan",
        "summari[sz]e",
        "summary",
        "tone",
        "proofread",
        "edit",
    ),
    "reasoning": _words(
        "why",
        "explain why",
        "step by step",
        "compare",
        "pros and cons",
        "trade-?offs?",
        "should i",
        "plan",
        "strategy",
        "analy[sz]e",
        "evaluate",
        "argue",
        "reason",
        "decide",
        "puzzle",
        "riddle",
        "what would happen",
        "implications",
    ),
}

HARD_MARKERS = _words(
    "prove",
    "proof",
    "rigorous",
    "optimi[sz]e",
    "edge cases",
    "in depth",
    "in detail",
    "detailed",
    "comprehensive",
    "design a",
    "architecture",
    "distributed",
    "concurrency",
    "race condition",
    "production",
    "scal(?:e|able|ability)",
    "security",
    "formal",
    "derive",
    "research",
    "nuanced",
    "step by step",
    "thread-safe",
)
EASY_MARKERS = _words(
    "quick(?:ly)?",
    "simple",
    "brief(?:ly)?",
    "short",
    "one word",
    "one sentence",
    "one line",
    "yes or no",
    "just",
    "tl;?dr",
    "eli5",
    "in a sentence",
)

# Unicode scripts we tell apart; anything else counts as "other"
SCRIPTS = (
    "LATIN",
    "CYRILLIC",
    "GREEK",
    "ARABIC",
    "HEBREW",
    "DEVANAGARI",
    "CJK",
    "HIRAGANA",
    "KATAKANA",
    "HANGUL",
    "THAI",
)


def _script(ch: str) -> str:
    name = unicodedata.name(ch, "")
    for script in SCRIPTS:
        if name.startswith(script):
            return "CJK" if script in ("HIRAGANA", "KATAKANA") else script
    return "OTHER"


def main_script(text: str) -> tuple[str, float]:
    """The writing system most of the letters are in, and the share of letters in it."""
    counts: dict[str, int] = {}
    for ch in text:
        if ch.isalpha():
            s = _script(ch)
            counts[s] = counts.get(s, 0) + 1
    if not counts:
        return "LATIN", 1.0
    script = max(counts, key=lambda s: counts[s])
    return script, counts[script] / sum(counts.values())


@dataclass(frozen=True)
class Features:
    tokens: int
    turns: int
    has_system: bool
    # main writing system of the user's text, e.g. LATIN, CYRILLIC, CJK
    script: str
    # for each signal (code, math, a task keyword group, hard, easy): what it matched on
    evidence: dict[str, list[str]] = field(default_factory=dict)
    # the last user message, for classifiers that look at the words themselves
    text: str = field(default="", repr=False, compare=False)

    def count(self, signal: str) -> int:
        return len(self.evidence.get(signal, []))

    @property
    def non_latin(self) -> bool:
        return self.script != "LATIN"


def _matches(patterns: Sequence[tuple[str, re.Pattern[str]]], text: str, limit: int = 3) -> list[str]:
    found: list[str] = []
    for name, pattern in patterns:
        hits = {m.group(0).strip() for m in pattern.finditer(text)}
        for hit in sorted(hits)[:limit]:
            label = f"{name}: {hit[:40]!r}" if hit else name
            if label not in found:
                found.append(label)
    return found


def _keywords(pattern: re.Pattern[str], text: str) -> list[str]:
    return sorted({m.group(0).lower() for m in pattern.finditer(text)})


def extract(messages: Sequence[Message] | str) -> Features:
    """Features of a request. Only the last user message is scanned for signals (earlier turns
    are context), but every message counts towards the size."""
    if isinstance(messages, str):
        messages = [Message(role="user", content=messages)]
    users = [m.content for m in messages if m.role == "user"]
    last = users[-1] if users else ""
    evidence: dict[str, list[str]] = {}

    def add(signal: str, found: list[str]) -> None:
        if found:
            evidence[signal] = found

    add("code", _matches(CODE_PATTERNS, last))
    add("math", _matches(MATH_PATTERNS, last))
    for task, pattern in TASK_KEYWORDS.items():
        add(task, _keywords(pattern, last))
    add("hard", _keywords(HARD_MARKERS, last))
    add("easy", _keywords(EASY_MARKERS, last))
    script, _ = main_script(last)
    return Features(
        tokens=sum(estimate_tokens(m.content) for m in messages),
        turns=len(users),
        has_system=any(m.role == "system" for m in messages),
        script=script,
        evidence=evidence,
        text=last,
    )
