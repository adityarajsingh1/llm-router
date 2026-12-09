"""
The labelled prompt dataset: real-looking requests, each with the task it is and how hard it is,
labelled by hand. It's what routers are measured against and what the trained router learns from.

One JSON object per line::

    {"id": "math-003", "prompt": "Is 91 a prime number?", "task": "math", "difficulty": 1}

`note` is optional, for anything a later reader should know about the label. See
docs/dataset.md for how to label a prompt and add it.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from llm_router.catalog import TASKS
from llm_router.text import normalize

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "datasets" / "prompts.jsonl"
ID_PATTERN = re.compile(r"^[a-z]+-\d{3}$")


class DatasetError(ValueError):
    pass


class LabelledPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    prompt: str = Field(min_length=1)
    task: str
    difficulty: int = Field(ge=1, le=5)
    note: str = ""

    @field_validator("task")
    @classmethod
    def _known_task(cls, value: str) -> str:
        if value not in TASKS:
            raise ValueError(f"unknown task {value!r}; tasks are {', '.join(TASKS)}")
        return value

    @field_validator("id")
    @classmethod
    def _id_format(cls, value: str) -> str:
        if not ID_PATTERN.match(value):
            raise ValueError(f"id {value!r} should look like 'code-001'")
        return value


def load_dataset(path: str | Path = DEFAULT_PATH) -> list[LabelledPrompt]:
    """Read and check the whole file. Every problem is reported at once, with its line number."""
    path = Path(path)
    items: list[LabelledPrompt] = []
    problems: list[str] = []
    seen_ids: dict[str, int] = {}
    seen_prompts: dict[str, int] = {}
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                item = LabelledPrompt.model_validate(json.loads(line))
            except json.JSONDecodeError as e:
                problems.append(f"{path}:{lineno}: not valid JSON ({e.msg})")
                continue
            except ValidationError as e:
                for err in e.errors():
                    where = ".".join(map(str, err["loc"])) or "record"
                    problems.append(f"{path}:{lineno}: {where}: {err['msg']}")
                continue
            if not item.id.startswith(item.task + "-"):
                problems.append(f"{path}:{lineno}: id {item.id!r} should start with its task, {item.task!r}")
            if item.id in seen_ids:
                problems.append(f"{path}:{lineno}: id {item.id!r} is also on line {seen_ids[item.id]}")
            key = normalize(item.prompt)
            if key in seen_prompts:
                problems.append(f"{path}:{lineno}: same prompt as line {seen_prompts[key]}")
            seen_ids.setdefault(item.id, lineno)
            seen_prompts.setdefault(key, lineno)
            items.append(item)
    if problems:
        raise DatasetError("\n".join(problems))
    return items


@dataclass(frozen=True)
class Summary:
    total: int
    by_task: dict[str, int]
    by_difficulty: dict[int, int]
    # task -> difficulty -> count
    grid: dict[str, dict[int, int]]


def summarize(items: Sequence[LabelledPrompt]) -> Summary:
    grid = {t: {d: 0 for d in range(1, 6)} for t in TASKS}
    for item in items:
        grid[item.task][item.difficulty] += 1
    return Summary(
        total=len(items),
        by_task={t: sum(grid[t].values()) for t in TASKS},
        by_difficulty=dict(sorted(Counter(i.difficulty for i in items).items())),
        grid=grid,
    )
