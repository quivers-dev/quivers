"""Every test that a QVR module of the repository declares is run.

pytest collects Python alone, so a ``test``, a ``property`` or an ``example`` in a
``.qvr`` file runs only where a Python test runs the module. Each module that
declares any is run here, unless `RUN_BY` names the Python test that runs it.
"""

from __future__ import annotations

import re
import subprocess
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from quivers.testing import run_module

ROOT = Path(__file__).resolve().parents[2]
RUN_BY = {
    "docs/*.qvr.md": "tests/test_doc_blocks.py",
    "docs/tutorials/qvr/source/grammar/fragment/grammar.qvr": (
        "tests/test_grammar_tutorial.py"
    ),
    "tests/fixtures/axes/functor_axis_order/attention.qvr": (
        "tests/dsl/test_written_axis_order.py"
    ),
    "tests/fixtures/axes/functor_axis_order/single.qvr": (
        "tests/dsl/test_written_axis_order.py"
    ),
    "tests/testing/fixtures/ccg_suite.qvr": "tests/testing/test_mutation.py",
    "tests/testing/fixtures/weak_suite.qvr": "tests/testing/test_mutation.py",
    "tests/testing/fixtures/*.qvr": "tests/testing/test_runner.py",
}
"""The Python test that runs each module that is not run here. The runner's own
fixtures are among them, since some fail on purpose. The first pattern that a
path matches is the one that counts."""

RUNS = re.compile(
    r"\b(?:run_module|run_paths|mutate_module)\(|\bmain\(\s*\[\s*\"test\""
)
"""How a Python test runs the tests of a module."""

REFUSED = {
    "tests/fixtures/axes/functor_axis_order/column_sums.qvr": "[qiec-axis]",
}
"""The modules written to be refused, with the code of the refusal."""

DECLARATION = re.compile(
    r"^(?:test|property|example)\b|^[ \t]*#! example\b", re.MULTILINE
)
"""A declared test, or an example in a declaration's documentation. A test is
only read at the top level of a file, so it starts its line."""


def _declaring() -> list[str]:
    """The modules of the repository that declare a test.

    Returns
    -------
    list[str]
        Their paths from the root, sorted.
    """
    asked = ["git", "-C", str(ROOT), "ls-files", "*.qvr", "*.qvr.md"]
    listed = subprocess.run(asked, capture_output=True, text=True, check=True)
    return sorted(
        path
        for path in listed.stdout.splitlines()
        if DECLARATION.search((ROOT / path).read_text())
    )


def _elsewhere(path: str) -> str:
    """The Python test that runs a module.

    Parameters
    ----------
    path : str
        The module's path.

    Returns
    -------
    str
        The test's path, empty for a module that is run here.
    """
    return next((by for given, by in RUN_BY.items() if fnmatchcase(path, given)), "")


DECLARING = _declaring()
RUN = [path for path in DECLARING if not _elsewhere(path)]


@pytest.mark.parametrize("path", RUN)
def test_a_module_passes_the_tests_it_declares(path: str) -> None:
    """Each has a result at its line; a deriving clause may add tests to them."""
    report = run_module(ROOT / path)
    if path in REFUSED:
        assert REFUSED[path] in report.error and not report.results
        return
    assert report.ok, report.error or [
        result.to_data() for result in report.results if result.status != "passed"
    ]
    declared = {
        number
        for number, line in enumerate((ROOT / path).read_text().splitlines(), start=1)
        if DECLARATION.match(line)
    }
    assert declared and declared <= {result.line for result in report.results}


def test_a_module_that_is_not_run_here_is_run_by_the_test_named() -> None:
    """The named test names the module, or takes every literate document."""
    for path in DECLARING:
        if by := _elsewhere(path):
            text = (ROOT / by).read_text()
            named = Path(path).name in text or "_LITERATE" in text
            assert named and RUNS.search(text), f"{by} does not run {path}"
    assert {Path(path).name for path in RUN if path.startswith("tests/stdlib/")} == {
        "ccg.qvr",
        "chart.qvr",
        "lambek.qvr",
        "semantics.qvr",
    }
    assert REFUSED.keys() <= set(RUN)
