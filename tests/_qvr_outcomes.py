"""The outcomes of a module's QVR tests, with the reason for any that did not pass.

A comparison of outcomes reads each as its status, so an assertion that a test
passed compares strings; when it fails, pytest prints each outcome's
representation, which carries the message the runner gave for a failed or
erred test, so the log says why without rerunning it.
"""

from __future__ import annotations

from collections.abc import Iterable

from quivers.dsl.ast_nodes.testing import TestDecl
from quivers.testing.runner import CheckedModule, TestResult, run_test


class Outcome(str):
    """A QVR test's status that shows the runner's message in its representation.

    It equals its status, ``"passed"``, ``"failed"`` or ``"error"``, so it
    compares as the status does.

    Parameters
    ----------
    result : TestResult
        The runner's result.
    """

    message: str

    def __new__(cls, result: TestResult) -> Outcome:
        """Build the outcome of a result.

        Parameters
        ----------
        result : TestResult
            The runner's result.

        Returns
        -------
        Outcome
            Its status, keeping its message.
        """
        outcome = super().__new__(cls, result.status)
        outcome.message = result.message
        return outcome

    def __repr__(self) -> str:
        """The status, and the message when the runner gave one.

        Returns
        -------
        str
            ``'error' (<message>)`` for a test with a message, else the
            status's own representation.
        """
        status = str.__repr__(self)
        return f"{status} ({self.message})" if self.message else status


def outcome(result: TestResult) -> Outcome:
    """The outcome of one result.

    Parameters
    ----------
    result : TestResult
        The runner's result.

    Returns
    -------
    Outcome
        Its status, keeping its message.
    """
    return Outcome(result)


def qvr_outcomes(checked: CheckedModule, tests: Iterable[TestDecl]) -> dict[str, str]:
    """Run tests of a checked module and give each outcome by title.

    Parameters
    ----------
    checked : CheckedModule
        The checked module the tests belong to.
    tests : Iterable[TestDecl]
        The tests, properties, examples or laws to run.

    Returns
    -------
    dict of str to str
        Each test's outcome, an `Outcome`, by title, in the order given.
    """
    outcomes: dict[str, str] = {
        test.name: Outcome(run_test(checked, test)) for test in tests
    }
    return outcomes
