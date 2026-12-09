import json

import pytest

from llm_router.catalog import TASKS
from llm_router.dataset import DatasetError, load_dataset, summarize


def test_the_shipped_dataset_is_valid_and_covers_every_task_and_difficulty():
    items = load_dataset()
    s = summarize(items)
    assert s.total == len(items) >= 140
    # at least 15 examples of every task, and every difficulty used
    assert min(s.by_task.values()) >= 15, s.by_task
    assert set(s.by_difficulty) == {1, 2, 3, 4, 5}
    assert set(s.by_task) == set(TASKS)


def write(tmp_path, *records):
    path = tmp_path / "prompts.jsonl"
    lines = [r if isinstance(r, str) else json.dumps(r) for r in records]
    path.write_text("\n".join(lines) + "\n")
    return path


def rec(id="chat-001", prompt="hello", task="chat", difficulty=1, **extra):
    return {"id": id, "prompt": prompt, "task": task, "difficulty": difficulty, **extra}


def test_a_valid_file(tmp_path):
    path = write(tmp_path, rec(), "", rec(id="math-001", prompt="2+2?", task="math", note="trivial"))
    items = load_dataset(path)
    assert [i.id for i in items] == ["chat-001", "math-001"]
    assert items[1].note == "trivial"


def test_every_problem_is_reported_with_its_line(tmp_path):
    path = write(
        tmp_path,
        rec(),
        "{not json",
        rec(id="chat-002", task="poetry"),
        rec(id="chat-003", difficulty=7),
        rec(id="code-001", prompt="something else"),  # task is chat, id says code
        rec(id="chat-001", prompt="different"),
        rec(id="chat-004", prompt="  HELLO "),
        rec(id="Chat_5", prompt="x"),
        rec(id="chat-006", prompt="y", extra="field"),
    )
    with pytest.raises(DatasetError) as err:
        load_dataset(path)
    lines = str(err.value).splitlines()
    assert [line.split(":")[1] for line in lines] == ["2", "3", "4", "5", "6", "7", "8", "9"]
    text = str(err.value)
    assert "not valid JSON" in text
    assert "unknown task 'poetry'" in text
    assert "difficulty: Input should be less than or equal to 5" in text
    assert "id 'code-001' should start with its task, 'chat'" in text
    assert "id 'chat-001' is also on line 1" in text
    assert "same prompt as line 1" in text
    assert "should look like 'code-001'" in text
    assert "extra: Extra inputs are not permitted" in text


def test_summary_grid(tmp_path):
    path = write(
        tmp_path,
        rec(),
        rec(id="chat-002", prompt="hi", difficulty=3),
        rec(id="math-001", prompt="1+1", task="math"),
    )
    s = summarize(load_dataset(path))
    assert s.by_task["chat"] == 2 and s.by_task["code"] == 0
    assert s.grid["chat"] == {1: 1, 2: 0, 3: 1, 4: 0, 5: 0}
    assert s.by_difficulty == {1: 2, 3: 1}


def test_cli_counts_the_dataset(capsys):
    from llm_router.cli import main

    assert main(["dataset"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].endswith("prompts.jsonl: 140 prompts, all valid")
    assert out[2].split() == ["task", "d1", "d2", "d3", "d4", "d5", "total"]
    assert out[-1].split()[-1] == "140"


def test_cli_reports_problems(tmp_path, capsys):
    from llm_router.cli import main

    path = write(tmp_path, rec(task="poetry"))
    assert main(["dataset", str(path)]) == 2
    assert "unknown task 'poetry'" in capsys.readouterr().err
    assert main(["dataset", str(tmp_path / "missing.jsonl")]) == 2
