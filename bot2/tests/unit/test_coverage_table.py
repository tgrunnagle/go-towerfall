"""Unit tests for scripts/coverage_table.py, the CI coverage summary.

Tests cover:
- Package names derived from source paths (POSIX and Windows separators)
- Per-package aggregation and the total row
"""

import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "coverage_table.py"
_spec = importlib.util.spec_from_file_location("coverage_table", _SCRIPT)
assert _spec is not None and _spec.loader is not None
coverage_table = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(coverage_table)


def _file(covered: int, statements: int) -> dict:
    return {"summary": {"covered_lines": covered, "num_statements": statements}}


class TestPackageOf:
    def test_module_in_subpackage(self) -> None:
        assert coverage_table.package_of("src/bot/gym/env.py") == "bot.gym"

    def test_windows_separators(self) -> None:
        assert coverage_table.package_of("src\\bot\\client\\http.py") == "bot.client"

    def test_top_level_module(self) -> None:
        assert coverage_table.package_of("src/bot/actions.py") == "bot"


class TestCoverageTable:
    def test_aggregates_files_per_package(self) -> None:
        report = {
            "files": {
                "src/bot/gym/a.py": _file(3, 4),
                "src/bot/gym/b.py": _file(1, 4),
                "src/bot/actions.py": _file(5, 5),
            },
            "totals": {"num_statements": 13, "percent_covered": 69.23},
        }

        table = coverage_table.coverage_table(report)

        assert "| bot | 5 | 100.0% |" in table
        assert "| bot.gym | 8 | 50.0% |" in table
        assert "| **Total** | 13 | 69.2% |" in table
        assert table.index("| bot |") < table.index("| bot.gym |")

    def test_package_without_statements(self) -> None:
        report = {
            "files": {"src/bot/empty/__init__.py": _file(0, 0)},
            "totals": {"num_statements": 0, "percent_covered": 100.0},
        }

        assert "| bot.empty | 0 | 100.0% |" in coverage_table.coverage_table(report)
