import pytest

pytest.importorskip("sklearn")

from llm_router.cli import main  # noqa: E402
from llm_router.dataset import load_dataset  # noqa: E402
from llm_router.features import extract  # noqa: E402
from llm_router.trained import TrainedClassifier, cross_validate, rule_signals, train  # noqa: E402


@pytest.fixture(scope="module")
def items():
    return load_dataset()


@pytest.fixture(scope="module")
def clf(items):
    return train(items)


def test_learns_the_training_prompts(clf, items):
    # not a measure of anything (it has seen them all), but a broken pipeline fails it
    right = sum(clf(extract(i.prompt)).task == i.task for i in items)
    assert right / len(items) > 0.95


def test_classification_explains_itself(clf):
    c = clf(extract("Is 91 a prime number?"))
    assert c.task == "math"
    assert 1 <= c.difficulty <= 5
    assert 0 < c.confidence <= 1
    assert c.reasons[0].startswith("math: trained model, probability")
    assert c.reasons[2].startswith("the rules alone would say math")


def test_rule_signals_line_up():
    assert len(rule_signals(extract("hello"))) == len(rule_signals(extract("Prove that 2 + 2 = 4")))


def test_save_and_load(clf, tmp_path):
    path = tmp_path / "router.pkl"
    clf.save(path)
    again = TrainedClassifier.load(path)
    f = extract("Translate 'good night' into Italian")
    assert again(f) == clf(f)
    assert again.trained_on == 140


def test_load_refuses_other_pickles(tmp_path):
    import pickle

    path = tmp_path / "other.pkl"
    path.write_bytes(pickle.dumps({"something": "else"}))
    with pytest.raises(ValueError, match="isn't a router model"):
        TrainedClassifier.load(path)


def test_needs_two_tasks(items):
    with pytest.raises(ValueError, match="at least two tasks"):
        train([i for i in items if i.task == "chat"])


def test_cross_validation_only_scores_held_out_prompts(items):
    subset = [i for i in items if i.task in ("code", "translation")]
    report = cross_validate(subset, folds=2, repeats=2)
    assert report.n == len(subset) * 2
    # code and translation are easy to tell apart, even trained on 20 prompts
    assert report.task_accuracy > 0.9


def test_cli_train_and_explain(tmp_path, capsys):
    out = tmp_path / "r.pkl"
    assert main(["train", "--out", str(out)]) == 0
    assert "trained on 140 prompts" in capsys.readouterr().out
    assert main(["explain", "What is 7 * 8?", "--model", str(out)]) == 0
    assert "trained model, probability" in capsys.readouterr().out
