"""Where the verdict of checking a flat program comes from.

Checking a flat program (`quivers.dsl.check_flat_program`) compiles its
checking program and its run-time program and checks the laws its models
and matched signatures owe. The verdict of a program that passes is a
function of the program, the names it is checked under, the tables its
relations read, and the compiler, and what it records is the law reports
the check made. A `CheckedVerdicts` provider is consulted with a key of the
first three (`quivers.dsl.loading.verdict_key`); one that keeps verdicts,
such as the project cache a command runs in, adds the compiler's identity,
so a program a command has checked once is not checked again by a later
command. Outside such a block every program is checked afresh.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Protocol

VERDICT_TAG = "checked-verdict"
"""The domain tag of a verdict key."""


class CheckedVerdicts(Protocol):
    """Where the verdict of checking a program comes from."""

    def judged(self, key: str, judge: Callable[[], str]) -> str:
        """The verdict a key names, made by ``judge`` when none is kept.

        Parameters
        ----------
        key : str
            The program's verdict key.
        judge : Callable[[], str]
            Checks the program and returns its verdict as JSON text; its
            exceptions propagate, and nothing is kept for a check that
            raises.

        Returns
        -------
        str
            The verdict as JSON text.
        """
        ...


class DirectVerdicts:
    """Every program checked afresh, as a program outside a command is."""

    def judged(self, key: str, judge: Callable[[], str]) -> str:
        """Check the program.

        Parameters
        ----------
        key : str
            The program's verdict key, unread.
        judge : Callable[[], str]
            Checks the program.

        Returns
        -------
        str
            The verdict ``judge`` returns.
        """
        return judge()


_CHECKED_VERDICTS: ContextVar[CheckedVerdicts] = ContextVar(
    "checked_verdicts", default=DirectVerdicts()
)


def checked_verdicts() -> CheckedVerdicts:
    """The provider of verdicts in the current context.

    Returns
    -------
    CheckedVerdicts
        The provider a command installed, or `DirectVerdicts`.
    """
    return _CHECKED_VERDICTS.get()


@contextmanager
def using_checked_verdicts(verdicts: CheckedVerdicts) -> Iterator[None]:
    """Read verdicts from ``verdicts`` within the block.

    Parameters
    ----------
    verdicts : CheckedVerdicts
        The provider.

    Yields
    ------
    None
        Control, with ``verdicts`` installed.
    """
    token = _CHECKED_VERDICTS.set(verdicts)
    try:
        yield
    finally:
        _CHECKED_VERDICTS.reset(token)


__all__ = [
    "VERDICT_TAG",
    "CheckedVerdicts",
    "DirectVerdicts",
    "checked_verdicts",
    "using_checked_verdicts",
]
