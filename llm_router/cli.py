"""The `llm-router` command."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict

from llm_router import __version__
from llm_router.catalog import TASKS, CatalogError, load_catalog
from llm_router.dataset import DEFAULT_PATH, DatasetError, load_dataset, summarize
from llm_router.policy import POLICIES, RouteOptions
from llm_router.router import Classifier, Router
from llm_router.rules import classify


def explain(args: argparse.Namespace) -> int:
    text = sys.stdin.read() if args.prompt == "-" else args.prompt
    if not text.strip():
        print("nothing to route: the prompt is empty", file=sys.stderr)
        return 2
    options = RouteOptions(
        policy=args.policy,
        model=args.use_model,
        min_quality=args.min_quality,
        max_cost=args.max_cost,
        allowed=args.allow or [],
    )
    router = Router(load_catalog(args.catalog), _classifier(args.model))
    decision = router.route(text, args.max_tokens, options)
    if args.json:
        out = {
            "model": decision.model.name,
            "task": decision.classification.task,
            "difficulty": decision.classification.difficulty,
            "confidence": decision.classification.confidence,
            "min_quality": decision.min_quality,
            "fallback": decision.fallback,
            "policy": decision.policy,
            "notes": decision.notes,
            "estimated_cost": decision.estimated_cost,
            "reasons": decision.classification.reasons,
            "options": [asdict(o) for o in decision.options],
        }
        print(json.dumps(out, indent=2))
    else:
        print(decision.explain())
    return 0


def dataset(args: argparse.Namespace) -> int:
    items = load_dataset(args.path)
    s = summarize(items)
    print(f"{args.path}: {s.total} prompts, all valid\n")
    width = max(len(t) for t in TASKS)
    print(f"{'task':<{width}}  " + "  ".join(f"d{d}" for d in range(1, 6)) + "  total")
    for task in TASKS:
        row = "  ".join(f"{s.grid[task][d]:>2}" for d in range(1, 6))
        print(f"{task:<{width}}  {row}  {s.by_task[task]:>5}")
    totals = "  ".join(f"{s.by_difficulty.get(d, 0):>2}" for d in range(1, 6))
    print(f"{'all':<{width}}  {totals}  {s.total:>5}")
    return 0


def _classifier(path: str | None) -> Classifier:
    if not path:
        return classify
    from llm_router.trained import TrainedClassifier

    return TrainedClassifier.load(path)


def evaluate_cmd(args: argparse.Namespace) -> int:
    from llm_router.evaluate import evaluate

    items = load_dataset(args.dataset)
    rules = evaluate(classify, items)
    print("rules (nothing to train, so measured on every prompt)")
    print(rules.summary())
    if args.confusion:
        print()
        print(rules.confusion_table())
    if args.cv:
        from llm_router.trained import cross_validate

        print(f"\ntrained ({args.folds}-fold cross-validation, {args.repeats} shuffles)")
        trained = cross_validate(items, args.folds, args.repeats)
        print(trained.summary())
        if args.confusion:
            print()
            print(trained.confusion_table())
    return 0


def train_cmd(args: argparse.Namespace) -> int:
    from llm_router.trained import train

    items = load_dataset(args.dataset)
    train(items).save(args.out)
    print(f"trained on {len(items)} prompts, saved to {args.out}")
    return 0


def serve(args: argparse.Namespace) -> int:
    import uvicorn

    from llm_router.escalation import RoutedClient, build_providers
    from llm_router.server import create_app

    catalog = load_catalog(args.catalog)
    router = Router(catalog, _classifier(args.model), policy=args.policy)
    client = RoutedClient(router, build_providers(catalog))
    uvicorn.run(create_app(client), host=args.host, port=args.port)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-router", description="Send each request to the cheapest model that can handle it."
    )
    parser.add_argument("--version", action="version", version=f"llm-router {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("explain", help="show which model a prompt would go to, and why")
    p.add_argument("prompt", help="the prompt, or - to read it from stdin")
    p.add_argument("--catalog", help="model catalog YAML (default: the built-in example)")
    p.add_argument("--max-tokens", type=int, help="the answer's token limit, for the cost estimate")
    p.add_argument("--json", action="store_true", help="print the decision as JSON")
    p.add_argument("--model", help="a trained router saved by `llm-router train` (default: the rules)")
    p.add_argument("--policy", choices=list(POLICIES), help="balanced (default), quality, budget or fast")
    p.add_argument(
        "--use-model", metavar="NAME", help="send it to this catalog model, whatever the router thinks"
    )
    p.add_argument("--min-quality", type=int, metavar="1-5", help="ask for at least this quality")
    p.add_argument("--max-cost", type=float, metavar="USD", help="the most this request may cost")
    p.add_argument("--allow", nargs="+", metavar="NAME", help="only consider these catalog models")
    p.set_defaults(func=explain)

    p = sub.add_parser("dataset", help="check a labelled prompt file and count it by task and difficulty")
    p.add_argument(
        "path", nargs="?", default=str(DEFAULT_PATH), help="JSONL file (default: datasets/prompts.jsonl)"
    )
    p.set_defaults(func=dataset)

    p = sub.add_parser(
        "evaluate", help="measure the router's task and difficulty guesses on labelled prompts"
    )
    p.add_argument(
        "--dataset", default=str(DEFAULT_PATH), help="labelled JSONL (default: datasets/prompts.jsonl)"
    )
    p.add_argument("--confusion", action="store_true", help="also print the task confusion matrix")
    p.add_argument("--cv", action="store_true", help="also cross-validate the trained router (needs [train])")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3, help="cross-validation shuffles (default 3)")
    p.set_defaults(func=evaluate_cmd)

    p = sub.add_parser("train", help="train a router on labelled prompts (needs [train])")
    p.add_argument("--dataset", default=str(DEFAULT_PATH))
    p.add_argument("--out", default="router.pkl", help="where to save it (default: router.pkl)")
    p.set_defaults(func=train_cmd)

    p = sub.add_parser("serve", help="run the OpenAI-compatible proxy (needs [server])")
    p.add_argument(
        "--catalog", help="model catalog YAML (default: the built-in example, on the fake provider)"
    )
    p.add_argument("--model", help="a trained router saved by `llm-router train` (default: the rules)")
    p.add_argument("--policy", choices=list(POLICIES), default="balanced", help="the default policy")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=serve)

    args = parser.parse_args(argv)
    try:
        code: int = args.func(args)
    except (CatalogError, DatasetError, FileNotFoundError, ImportError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
