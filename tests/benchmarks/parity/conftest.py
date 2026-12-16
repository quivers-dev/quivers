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
import tomllib
from pathlib import Path

import pytest
from _pytest.terminal import TerminalReporter

from tests.benchmarks.parity.harness import (
    RELEASE_090_ISSUE,
    RELEASE_090_LIMIT,
    ParityRecorder,
    machine,
    summary,
)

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
        release_090 = False
        if os.environ.get("QUIVERS_PARITY_RELEASE") == "0.90.0":
            project = Path(__file__).resolve().parents[3] / "pyproject.toml"
            release_090 = (
                tomllib.loads(project.read_text())["project"].get("version") == "0.90.0"
            )
        config.stash[_RECORDER] = ParityRecorder(release_090=release_090)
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
    recorder = config.stash[_RECORDER]
    terminalreporter.section("performance parity")
    terminalreporter.write_line(summary(recorder.results))
    if recorder.followups:
        terminalreporter.section(f"0.90.0 timing follow-ups ({RELEASE_090_ISSUE})")
        for case, timing in recorder.followups:
            terminalreporter.write_line(timing.describe(case))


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
    recorder = session.config.stash[_RECORDER]
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    followups = {}
    markdown = "## Performance parity\n\n" + summary(recorder.results) + "\n"
    if recorder.followups:
        followups = {
            "release_followups": {
                "issue": RELEASE_090_ISSUE,
                "limit": RELEASE_090_LIMIT,
                "timings": [
                    {"case": case, "mode": timing.mode}
                    for case, timing in recorder.followups
                ],
            }
        }
        markdown += (
            "\n## Timing follow-ups for Quivers 0.90.0\n\n"
            f"[Issue #548]({RELEASE_090_ISSUE}) tracks these measurements.\n\n"
        )
        markdown += "".join(
            f"- {timing.describe(case)}\n" for case, timing in recorder.followups
        )
    report = {
        "machine": machine(),
        "cases": [result.as_json() for result in recorder.results],
        **followups,
    }
    (target / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
    (target / "parity.md").write_text(markdown)
