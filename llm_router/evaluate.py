"""
Measuring a classifier against the labelled prompts.

Task accuracy is the obvious number, but for routing the difficulty errors aren't symmetric:

- guessing too **low** sends a request to a model that may not be good enough (the costly mistake:
  a wrong answer, or an escalation later);
- guessing too **high** only spends more than needed.

So the report counts the two separately.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from llm_router.catalog import TASKS
from llm_router.dataset import LabelledPrompt
from llm_router.features import Features, extract
from llm_router.rules import Classification

Classifier = Callable[[Features], Classification]


@dataclass(frozen=True)
class Prediction:
    item: LabelledPrompt
    task: str
    difficulty: int


@dataclass(frozen=True)
class Report:
    n: int
    task_accuracy: float
    difficulty_exact: float
    difficulty_within_one: float
    # predicted difficulty below the label (a model might be too weak) / above it (overspend)
    too_low: float
    too_high: float
    mean_abs_error: float
    # actual task -> predicted task -> count
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)
    per_task_accuracy: dict[str, float] = field(default_factory=dict)

    def confusion_table(self) -> str:
        """The task confusion matrix as a Markdown table: rows are the labels, columns the guesses."""
        short = {t: t[:5] for t in TASKS}
        lines = [
            "| actual \\ predicted | " + " | ".join(short[t] for t in TASKS) + " |",
            "|---|" + "---|" * len(TASKS),
        ]
        for actual in TASKS:
            row = self.confusion[actual]
            cells = [f"**{row[p]}**" if p == actual else (str(row[p]) if row[p] else "·") for p in TASKS]
            lines.append(f"| {actual} | " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def summary(self) -> str:
        return "\n".join(
            [
                f"prompts: {self.n}",
                f"task accuracy: {self.task_accuracy:.1%}",
                f"difficulty exact: {self.difficulty_exact:.1%}, within one: {self.difficulty_within_one:.1%}"
                f" (mean error {self.mean_abs_error:.2f})",
                f"difficulty too low: {self.too_low:.1%}, too high: {self.too_high:.1%}",
                "task accuracy by label: "
                + ", ".join(f"{t} {a:.0%}" for t, a in self.per_task_accuracy.items()),
            ]
        )


def predict(classifier: Classifier, items: Sequence[LabelledPrompt]) -> list[Prediction]:
    out = []
    for item in items:
        c = classifier(extract(item.prompt))
        out.append(Prediction(item, c.task, c.difficulty))
    return out


def score(predictions: Sequence[Prediction]) -> Report:
    if not predictions:
        raise ValueError("nothing to score")
    n = len(predictions)
    confusion = {a: {p: 0 for p in TASKS} for a in TASKS}
    for p in predictions:
        confusion[p.item.task][p.task] += 1
    errors = [p.difficulty - p.item.difficulty for p in predictions]
    per_task = {t: confusion[t][t] / total for t in TASKS if (total := sum(confusion[t].values()))}
    return Report(
        n=n,
        task_accuracy=sum(p.task == p.item.task for p in predictions) / n,
        difficulty_exact=sum(e == 0 for e in errors) / n,
        difficulty_within_one=sum(abs(e) <= 1 for e in errors) / n,
        too_low=sum(e < 0 for e in errors) / n,
        too_high=sum(e > 0 for e in errors) / n,
        mean_abs_error=sum(abs(e) for e in errors) / n,
        confusion=confusion,
        per_task_accuracy=per_task,
    )


def evaluate(classifier: Classifier, items: Sequence[LabelledPrompt]) -> Report:
    return score(predict(classifier, items))
