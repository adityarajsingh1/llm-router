"""
A trained classifier: logistic regression for the task and ridge regression for the difficulty,
on TF-IDF features of the prompt plus the rule-based classifier's signals.

The rules aren't thrown away. Their evidence (code patterns, maths, depth markers, length, script)
goes in as extra features, and the model learns how much each one is worth next to the words. On
140 hand-labelled prompts that combination beats either alone; see the README for the numbers.

Needs the `train` extra (`pip install -e ".[train]"`)::

    from llm_router.trained import train
    clf = train(load_dataset())
    clf.save("router.pkl")
    router = Router(catalog, classifier=TrainedClassifier.load("router.pkl"))

The saved file is a pickle, so only load ones you made or trust.
"""

from __future__ import annotations

import pickle
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from llm_router.catalog import TASKS
from llm_router.dataset import LabelledPrompt
from llm_router.evaluate import Prediction, Report, score
from llm_router.features import Features, extract
from llm_router.rules import WEIGHTS, Classification, classify, task_scores

FORMAT_VERSION = 1


def _require_sklearn() -> None:
    try:
        import sklearn  # noqa: F401
    except ImportError as e:
        raise ImportError('the trained router needs scikit-learn: pip install "llm-router[train]"') from e


def rule_signals(f: Features) -> list[float]:
    """The rule-based classifier's view of a request, as numbers."""
    import math

    c = classify(f)
    scores = task_scores(f)
    return [
        math.log1p(f.tokens),
        float(f.count("hard")),
        float(f.count("easy")),
        float(f.non_latin),
        float(c.difficulty),
        *(scores.get(task, 0.0) for task in WEIGHTS),
        *(float(c.task == task) for task in TASKS),
    ]


class TrainedClassifier:
    def __init__(self, vectorizer: Any, task_model: Any, difficulty_model: Any, trained_on: int) -> None:
        self.vectorizer = vectorizer
        self.task_model = task_model
        self.difficulty_model = difficulty_model
        self.trained_on = trained_on

    def _matrix(self, features: Sequence[Features]) -> Any:
        import numpy as np
        from scipy.sparse import csr_matrix, hstack

        words = self.vectorizer.transform([f.text for f in features])
        signals = csr_matrix(np.array([rule_signals(f) for f in features]))
        return hstack([words, signals]).tocsr()

    def __call__(self, f: Features) -> Classification:
        x = self._matrix([f])
        probs = self.task_model.predict_proba(x)[0]
        best = int(probs.argmax())
        task = str(self.task_model.classes_[best])
        raw = float(self.difficulty_model.predict(x)[0])
        difficulty = max(1, min(5, round(raw)))
        ranked = sorted(zip(self.task_model.classes_, probs, strict=True), key=lambda tp: -tp[1])
        runners_up = ", ".join(f"{t} {p:.2f}" for t, p in ranked[1:3])
        rules = classify(f)
        reasons = [
            f"{task}: trained model, probability {probs[best]:.2f} (next: {runners_up})",
            f"difficulty {difficulty}: trained model estimate {raw:.2f}",
            f"the rules alone would say {rules.task}, difficulty {rules.difficulty}",
        ]
        return Classification(task, difficulty, round(float(probs[best]), 3), reasons)

    def save(self, path: str | Path) -> None:
        with Path(path).open("wb") as fh:
            pickle.dump({"version": FORMAT_VERSION, "classifier": self}, fh)

    @classmethod
    def load(cls, path: str | Path) -> TrainedClassifier:
        _require_sklearn()
        with Path(path).open("rb") as fh:
            data = pickle.load(fh)  # noqa: S301 - see the module docstring
        if not isinstance(data, dict) or data.get("version") != FORMAT_VERSION:
            raise ValueError(f"{path} isn't a router model saved by this version of llm-router")
        clf = data["classifier"]
        if not isinstance(clf, cls):
            raise ValueError(f"{path} doesn't contain a TrainedClassifier")
        return clf


def train(items: Sequence[LabelledPrompt]) -> TrainedClassifier:
    _require_sklearn()
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_union

    if len({i.task for i in items}) < 2:
        raise ValueError("need prompts from at least two tasks to train")
    # words and word pairs, plus character n-grams, which also work for languages without spaces
    vectorizer = make_union(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
    )
    features = [extract(i.prompt) for i in items]
    vectorizer.fit([f.text for f in features])
    clf = TrainedClassifier(vectorizer, None, None, len(items))
    x = clf._matrix(features)
    clf.task_model = LogisticRegression(max_iter=5000).fit(x, [i.task for i in items])
    clf.difficulty_model = Ridge(alpha=1.0).fit(x, [i.difficulty for i in items])
    return clf


def cross_validate(
    items: Sequence[LabelledPrompt], folds: int = 5, repeats: int = 3, seed: int = 0
) -> Report:
    """Train on part of the data and score on the rest, `folds` times so every prompt is held out
    once, repeated with `repeats` different shuffles. The report covers every held-out guess
    (so `n` is the number of prompts times `repeats`)."""
    _require_sklearn()
    from sklearn.model_selection import StratifiedKFold

    labels = [i.task for i in items]
    predictions: list[Prediction] = []
    for r in range(repeats):
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed + r)
        for train_idx, test_idx in splitter.split(list(items), labels):
            clf = train([items[i] for i in train_idx])
            for i in test_idx:
                c = clf(extract(items[i].prompt))
                predictions.append(Prediction(items[i], c.task, c.difficulty))
    return score(predictions)
