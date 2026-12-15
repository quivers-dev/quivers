"""The argument parser of ``qvr ci``.

The command is `quivers.cli.ci`; its parser lives apart so building the
``qvr`` parser imports nothing of the package layer.
"""

from __future__ import annotations

import argparse

_MODES = ("layout", "source", "require-main-ci", "plan", "publish", "verify")


def add_ci_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add ``qvr ci`` to the ``qvr`` argument parser.

    Parameters
    ----------
    sub : argparse._SubParsersAction
        The ``qvr`` subcommand table.
    """
    command = sub.add_parser(
        "ci",
        help="Check a package repository and publish its releases, driven by "
        ".github/qvr-ci.toml.",
    )
    command.add_argument("mode", choices=_MODES)
    command.add_argument(
        "--root",
        metavar="DIR",
        help="The repository root (default: the nearest directory at or above "
        "the working directory with .github/qvr-ci.toml).",
    )
    command.add_argument(
        "--member",
        metavar="NAME",
        help="With source: run one source check instead of all of them.",
    )
    command.add_argument(
        "--plan",
        metavar="FILE",
        help="With plan and publish: the publication plan to write or read.",
    )


__all__ = ["add_ci_parser"]
