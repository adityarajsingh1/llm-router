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
from llm_router.router import Router


def explain(args: argparse.Namespace) -> int:
    text = sys.stdin.read() if args.prompt == "-" else args.prompt
    if not text.strip():
        print("nothing to route: the prompt is empty", file=sys.stderr)
        return 2
    decision = Router(load_catalog(args.catalog)).route(text, args.max_tokens)
    if args.json:
        out = {
            "model": decision.model.name,
            "task": decision.classification.task,
            "difficulty": decision.classification.difficulty,
            "confidence": decision.classification.confidence,
            "min_quality": decision.min_quality,
            "fallback": decision.fallback,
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


def evaluate_cmd(args: argparse.Namespace) -> int:
    from llm_router.evaluate import evaluate
    from llm_router.rules import classify

    report = evaluate(classify, load_dataset(args.dataset))
    print("rules (no training, so measured on the whole dataset)")
    print(report.summary())
    if args.confusion:
        print()
        print(report.confusion_table())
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
    p.set_defaults(func=evaluate_cmd)

    args = parser.parse_args(argv)
    try:
        code: int = args.func(args)
    except (CatalogError, DatasetError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
