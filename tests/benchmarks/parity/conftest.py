"""The parity recorder of a session, and the report it writes.

Every case checked in a session is printed in a table at the end of the run.
When ``QUIVERS_PARITY_REPORT`` names a directory, the session also writes
``parity.json`` (the machine, then every case with both medians, the ratio,
the factor and the verdict of each mode) and ``parity.md`` (the same table as
the terminal) into it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from _pytest.terminal import TerminalReporter

from tests.benchmarks.parity.harness import ParityRecorder, machine, summary

REPORT_DIRECTORY = "QUIVERS_PARITY_REPORT"
"""The variable naming the directory the report is written to."""

_RECORDER = pytest.StashKey[ParityRecorder]()


def _recorder(config: pytest.Config) -> ParityRecorder:
    """The session's recorder, made on first use.

    Parameters
    ----------
    config : pytest.Config
        The session's configuration.

    Returns
    -------
    ParityRecorder
        The recorder.
    """
    if _RECORDER not in config.stash:
        config.stash[_RECORDER] = ParityRecorder()
    return config.stash[_RECORDER]


@pytest.fixture
def parity(request: pytest.FixtureRequest) -> ParityRecorder:
    """The recorder parity cases check themselves with.

    Parameters
    ----------
    request : pytest.FixtureRequest
        The requesting test.

    Returns
    -------
    ParityRecorder
        The session's recorder.
    """
    return _recorder(request.config)


def pytest_terminal_summary(
    terminalreporter: TerminalReporter, config: pytest.Config
) -> None:
    """Print the table of the session's cases.

    Parameters
    ----------
    terminalreporter : TerminalReporter
        The terminal.
    config : pytest.Config
        The session's configuration.
    """
    if _RECORDER not in config.stash or not config.stash[_RECORDER].results:
        return
    terminalreporter.section("performance parity")
    terminalreporter.write_line(summary(config.stash[_RECORDER].results))


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Write the report, when a directory for it is named.

    Parameters
    ----------
    session : pytest.Session
        The finished session.
    """
    directory = os.environ.get(REPORT_DIRECTORY)
    if not directory or _RECORDER not in session.config.stash:
        return
    results = session.config.stash[_RECORDER].results
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    (target / "parity.json").write_text(
        json.dumps(
            {"machine": machine(), "cases": [result.as_json() for result in results]},
            indent=2,
        )
        + "\n"
    )
    (target / "parity.md").write_text(
        "## Performance parity\n\n" + summary(results) + "\n"
    )
