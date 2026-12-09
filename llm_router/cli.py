"""The `llm-router` command."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict

from llm_router import __version__
from llm_router.catalog import CatalogError, load_catalog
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

    args = parser.parse_args(argv)
    try:
        code: int = args.func(args)
    except CatalogError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
