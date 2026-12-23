"""The outcomes of a module's QVR tests, with the reason for any that did not pass.

Each outcome is its status, ``"passed"``, ``"failed"`` or ``"error"``. The
runner's message for a test that did not pass is printed as it is collected;
pytest reports a failing test's captured output with the failure, so the log
says why a QVR test failed or erred without rerunning it.
"""

from __future__ import annotations

from collections.abc import Iterable

from quivers.dsl.ast_nodes.testing import TestDecl
from quivers.testing.runner import CheckedModule, TestResult, run_test


def outcome(result: TestResult) -> str:
    """The status of one result, printing its message when it did not pass.

    Parameters
    ----------
    result : TestResult
        The runner's result.

    Returns
    -------
    str
        Its status.
    """
    if result.status != "passed":
        print(f"QVR test {result.name!r} {result.status}: {result.message}")
    return result.status


def qvr_outcomes(checked: CheckedModule, tests: Iterable[TestDecl]) -> dict[str, str]:
    """Run tests of a checked module and give each status by title.

    Parameters
    ----------
    checked : CheckedModule
        The checked module the tests belong to.
    tests : Iterable[TestDecl]
        The tests, properties, examples or laws to run.

    Returns
    -------
    dict of str to str
        Each test's status, by title, in the order given; the message of
        each that did not pass is printed.
    """
    return {test.name: outcome(run_test(checked, test)) for test in tests}
