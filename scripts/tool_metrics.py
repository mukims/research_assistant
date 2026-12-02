#!/usr/bin/env python3
"""
CLI report for Marvin's tool performance metrics (retrieval, validation, ingestion,
fetch, LLM, tasks) plus the current corpus & evaluation health snapshot.

Usage:
    python3 scripts/tool_metrics.py
    python3 scripts/tool_metrics.py --since-hours 24
    python3 scripts/tool_metrics.py --category retrieval
    python3 scripts/tool_metrics.py --json
    python3 scripts/tool_metrics.py --reset
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from research_assistant.shared.metrics import (
    clear_metrics,
    collect_system_snapshot,
    format_metrics_report,
    load_events,
    summarize_metrics,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Show performance metrics for Marvin's tools (retrieval, validation, and other tasks)."
    )
    parser.add_argument(
        "--since-hours",
        type=float,
        default=None,
        help="Only include live tool events from the last N hours.",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Filter live tool events to a single category (e.g. retrieval, validation, ingestion, llm).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of the formatted table.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear recorded live tool metrics and exit.",
    )
    args = parser.parse_args(argv)

    if args.reset:
        clear_metrics()
        print("Cleared tool metrics log.")
        return 0

    events = load_events(category=args.category, since_hours=args.since_hours)
    summary = summarize_metrics(events=events)
    snapshot = collect_system_snapshot()

    if args.json:
        print(json.dumps({"summary": summary, "snapshot": snapshot}, indent=2))
    else:
        print(format_metrics_report(summary, snapshot=snapshot))
    return 0


if __name__ == "__main__":
    sys.exit(main())
