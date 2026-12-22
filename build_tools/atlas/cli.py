"""Command-line entry points for the developer atlas."""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

from .queries import Queries
from .snapshot import build_html

if TYPE_CHECKING:
    import argparse
    from pathlib import Path


def configure(parser: argparse.ArgumentParser) -> None:
    """Register atlas commands with the existing developer helper."""
    actions = parser.add_subparsers(dest="action", required=True)
    build = actions.add_parser("build", help="Generate a standalone HTML atlas")
    build.add_argument("--public", action="store_true", help="Require a clean checkout for Pages")
    actions.add_parser("mcp", help="Serve read-only atlas queries over stdio")
    actions.add_parser("status", help="Show the current revision and fingerprint")
    actions.add_parser("pipeline", help="List phases and handoffs").add_argument(
        "term", nargs="?", default=""
    )
    descriptions = {
        "search": "Find symbols by name, alias, signature or path",
        "grep": "Search indexed text for a literal substring",
        "symbol": "Inspect a definition by name or snapshot ID",
        "source": "Read the source of a definition",
        "examples": "Find uses in tests, examples and documentation",
        "dependencies": "Trace static callers and dependencies",
    }
    for name, description in descriptions.items():
        command = actions.add_parser(name, help=description)
        command.add_argument("term")
        if name != "symbol":
            command.add_argument("--offset", type=int, default=0)
            command.add_argument("--limit", type=int, default=12)


def run(root: Path, args: argparse.Namespace) -> None:
    """Use the same snapshot and filtering as the MCP."""
    if args.action == "mcp":
        from .server import serve

        serve(root)
    elif args.action == "build":
        sys.stdout.write(f"{build_html(root, public=args.public)}\n")
    else:
        queries = Queries(root)
        methods = {
            "search": queries.search_symbols,
            "grep": queries.search_code,
            "symbol": queries.get_symbol,
            "source": queries.get_source,
            "examples": queries.get_examples,
            "dependencies": queries.get_dependencies,
            "status": queries.get_status,
            "pipeline": queries.get_pipeline,
        }
        terms = [args.term] if hasattr(args, "term") else []
        options = {"offset": args.offset, "limit": args.limit} if hasattr(args, "offset") else {}
        result = methods[args.action](*terms, **options)
        sys.stdout.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
