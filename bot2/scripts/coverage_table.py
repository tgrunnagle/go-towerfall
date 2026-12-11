"""Print a per-package Markdown coverage table from a coverage.py JSON report.

Usage: uv run python scripts/coverage_table.py coverage.json

A package is the directory of a module under src/, so src/bot/gym/env.py counts
toward bot.gym. The table is informational: it never sets an exit status from the
numbers.
"""

import json
import sys
from pathlib import PurePosixPath


def package_of(path: str) -> str:
    """Return the dotted package name of a source file path."""
    parts = PurePosixPath(path.replace("\\", "/")).parent.parts
    if "src" in parts:
        parts = parts[parts.index("src") + 1 :]
    return ".".join(parts) or "(root)"


def coverage_table(report: dict) -> str:
    """Build the Markdown table, one row per package plus a total row."""
    totals: dict[str, list[int]] = {}
    for path, data in report["files"].items():
        summary = data["summary"]
        counts = totals.setdefault(package_of(path), [0, 0])
        counts[0] += summary["covered_lines"]
        counts[1] += summary["num_statements"]

    lines = [
        "### bot2 coverage",
        "",
        "| Package | Statements | Coverage |",
        "|---|---:|---:|",
    ]
    for package in sorted(totals):
        covered, statements = totals[package]
        percent = 100.0 * covered / statements if statements else 100.0
        lines.append(f"| {package} | {statements} | {percent:.1f}% |")
    total = report["totals"]
    lines.append(
        f"| **Total** | {total['num_statements']} | {total['percent_covered']:.1f}% |"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as f:
        report = json.load(f)
    sys.stdout.write(coverage_table(report))


if __name__ == "__main__":
    main()
