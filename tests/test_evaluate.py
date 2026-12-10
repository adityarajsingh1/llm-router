import pytest

from llm_router.cli import main
from llm_router.dataset import LabelledPrompt
from llm_router.evaluate import Prediction, evaluate, score
from llm_router.rules import Classification


def item(task, difficulty, n=1):
    return LabelledPrompt(id=f"{task}-{n:03d}", prompt=f"p{n}", task=task, difficulty=difficulty)


def test_scores():
    preds = [
        Prediction(item("code", 3, 1), "code", 3),  # right
        Prediction(item("code", 4, 2), "code", 2),  # two too low
        Prediction(item("math", 2, 3), "chat", 3),  # wrong task, one too high
        Prediction(item("chat", 1, 4), "chat", 1),
    ]
    r = score(preds)
    assert r.n == 4
    assert r.task_accuracy == 0.75
    assert r.difficulty_exact == 0.5
    assert r.difficulty_within_one == 0.75
    assert (r.too_low, r.too_high) == (0.25, 0.25)
    assert r.mean_abs_error == pytest.approx(3 / 4)
    assert r.confusion["math"]["chat"] == 1
    assert r.per_task_accuracy == {"chat": 1.0, "code": 1.0, "math": 0.0}


def test_confusion_table_marks_the_diagonal():
    r = score([Prediction(item("code", 3), "code", 3), Prediction(item("math", 2, 2), "code", 2)])
    table = r.confusion_table().splitlines()
    assert table[0].startswith("| actual \\ predicted | chat | code | math |")
    code = next(line for line in table if line.startswith("| code |"))
    math = next(line for line in table if line.startswith("| math |"))
    assert code.split(" | ")[2] == "**1**"
    assert math.split(" | ")[2] == "1" and math.split(" | ")[3] == "**0**"


def test_evaluate_runs_the_classifier_on_each_prompt():
    seen = []

    def classifier(features):
        seen.append(features.tokens)
        return Classification("chat", 2, 1.0)

    r = evaluate(classifier, [item("chat", 2), item("code", 4, 2)])
    assert len(seen) == 2
    assert r.task_accuracy == 0.5 and r.too_low == 0.5


def test_nothing_to_score():
    with pytest.raises(ValueError):
        score([])


def test_cli(capsys):
    assert main(["evaluate", "--confusion"]) == 0
    out = capsys.readouterr().out
    assert "prompts: 140" in out
    assert "task accuracy: " in out
    assert "| actual \\ predicted |" in out
