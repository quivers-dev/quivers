"""Pytest configuration: the ``slow`` marker + ``--runslow`` flag.

Recovery and benchmark tests are gated behind ``pytest.mark.slow`` so
the everyday test run stays fast.  Run them explicitly via either::

    pytest -m slow tests/
    pytest --runslow tests/

The marker is declared in ``pyproject.toml`` under
``[tool.pytest.ini_options]``; the default ``addopts`` deselects
slow tests.  ``--runslow`` overrides the deselection by clearing the
marker filter for the current invocation.

Every test runs with its own user configuration directory, so a command
that makes the user's cache signing key or REPL history writes under the
session's temporary directory, never the user's own.

A test that leaves torch's global grad mode other than it found it
fails, and the mode is restored for the tests after it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest
import torch

from quivers.dsl.ast_nodes.module import Spellings
from quivers.dsl.modules import elaborate
from quivers.qiec._recheck_reads import REFUSED_REUSES
from tests.stored_names import stored_names


@pytest.fixture(scope="session", autouse=True)
def _user_configuration(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """Point the user configuration directory at a session directory.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        The session's temporary directories.

    Yields
    ------
    None
        While the session runs.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("config")))
        yield


@pytest.fixture(autouse=True)
def _names_written_as_source(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail a test in which a report names an item as it is stored.

    One function writes the names of every report of a flat program, so
    looking at what it returns covers each message a test provokes, whether
    or not the test reads it. What it returns is unchanged, and what is found
    is reported after the test, beside any failure of the test's own.

    Yields
    ------
    None
        To the test.
    """
    write = elaborate._written_message
    found: list[str] = []

    def observed(
        render: Callable[[Callable[[str], str]], str],
        line: int,
        spellings: Spellings | None,
    ) -> str:
        message = write(render, line, spellings)
        found.extend(
            f"{name} in the report {message!r}"
            for name in stored_names(message, spellings)
        )
        return message

    monkeypatch.setattr(elaborate, "_written_message", observed)
    yield
    if found:
        pytest.fail("a report names an item as it is stored: " + "; ".join(found))


@pytest.fixture(autouse=True)
def _grad_mode_kept() -> Iterator[None]:
    """Fail a test that leaves the global grad mode changed.

    Yields
    ------
    None
        While the test runs.
    """
    enabled = torch.is_grad_enabled()
    yield
    left = torch.is_grad_enabled()
    if left != enabled:
        torch.set_grad_enabled(enabled)
        pytest.fail(
            f"the test left grad mode {'enabled' if left else 'disabled'}, "
            f"where it began {'enabled' if enabled else 'disabled'}"
        )


@pytest.fixture(autouse=True)
def _reused_bodies_check() -> Iterator[None]:
    """Fail a test in which the kernel refused a body another program lowered.

    A body is reused only where everything it refers to is the same, and the
    recheck is the guard behind that. A refusal means its key is too narrow,
    also when the test expects the program to be refused.

    Yields
    ------
    None
        While the test runs.
    """
    REFUSED_REUSES.clear()
    yield
    refused = list(REFUSED_REUSES)
    REFUSED_REUSES.clear()
    if refused:
        pytest.fail(f"the kernel refused reused bodies: {', '.join(refused)}")


def pytest_addoption(parser):
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="run tests marked `slow` in addition to the default suite",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        # Strip the `not slow` deselector so slow tests are collected.
        config.option.markexpr = ""
