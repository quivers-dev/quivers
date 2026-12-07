"""The argument parsers of ``qvr experiment`` and ``qvr weave``.

They are built here, apart from the commands, so building the ``qvr``
parser imports no experiment machinery; each command's module is imported
only when it runs.
"""

from __future__ import annotations

import argparse

from quivers.dsl.literate.tangle import LITERATE_SUFFIX


def add_experiment_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Add ``qvr experiment`` and its actions to the command line.

    Parameters
    ----------
    sub : argparse._SubParsersAction[argparse.ArgumentParser]
        The ``qvr`` subcommands.
    """
    experiment = sub.add_parser(
        "experiment",
        help="Run, hash, check, and export experiment declarations.",
    )
    actions = experiment.add_subparsers(dest="experiment_cmd", required=True)
    target_help = (
        f"A .qvr or {LITERATE_SUFFIX} file (or a dotted module path), with "
        ":NAME naming the experiment when the module declares several."
    )
    for name, summary in (
        ("run", "Run every point, reusing stored records."),
        ("hash", "Print the experiment's hash and its points' hashes."),
        ("check", "Compare the runs with the pinned reference results."),
        ("export", "Write a Workflow Run RO-Crate with W3C PROV accounts."),
        ("list", "List the experiments a module declares."),
        ("lock", "Write content pins for an experiment's local files."),
    ):
        action = actions.add_parser(name, help=summary)
        action.add_argument("target", help=target_help)
        action.add_argument(
            "--root",
            action="append",
            default=None,
            metavar="DIR",
            help="A directory module paths are relative to; repeatable.",
        )
        if name in ("run", "hash", "check"):
            action.add_argument("--json", action="store_true", help="Print JSON.")
        if name in ("run", "hash", "check", "export"):
            action.add_argument(
                "--locked", action="store_true", help="Require content pins."
            )
        if name == "lock":
            action.add_argument(
                "--update", action="store_true", help="Accept changes to existing pins."
            )
        if name == "run":
            action.add_argument(
                "--rerun",
                action="store_true",
                help="Compute every point even when its record is stored.",
            )
            action.add_argument(
                "--resume",
                metavar="CHECKPOINT",
                help="Resume a learning plan from this immutable checkpoint.",
            )
            action.add_argument(
                "--stop-after",
                type=int,
                metavar="STEPS",
                help="Checkpoint after this many cumulative learning updates.",
            )
            action.add_argument(
                "--refresh-fit",
                action="store_true",
                help="Fit again while reusing checked preparation and retaining prior runs.",
            )
            action.add_argument(
                "--export",
                default=None,
                metavar="DIR",
                help="Also write a Workflow Run RO-Crate of the runs to DIR.",
            )
        if name == "check":
            action.add_argument(
                "--write-reference",
                default=None,
                metavar="PATH",
                help="Store the current results as the reference file PATH and "
                "print the clause that pins it.",
            )
        if name == "export":
            action.add_argument(
                "--to", required=True, metavar="DIR", help="The crate's directory."
            )


def add_weave_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add ``qvr weave`` to the command line.

    Parameters
    ----------
    sub : argparse._SubParsersAction[argparse.ArgumentParser]
        The ``qvr`` subcommands.
    """
    weave = sub.add_parser(
        "weave",
        help="Weave experiment results into .qvr.md documents, or check them.",
    )
    weave.add_argument("documents", nargs="+", help="Literate .qvr.md modules.")
    mode = weave.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Check legacy weaving and verify typed result requests.",
    )
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Verify stored evidence without executing an experiment.",
    )
    mode.add_argument(
        "--export-evidence",
        action="store_true",
        help="Verify and export pinned results to the document's evidence directory.",
    )
    mode.add_argument(
        "--stage",
        metavar="MANIFEST",
        help="Regenerate a verified Quarto manifest from exported evidence.",
    )
    weave.add_argument(
        "--json", action="store_true", help="Print verification diagnostics as JSON."
    )
    weave.add_argument(
        "--recompute-projection",
        action="store_true",
        help="Replace the staged manifest even when its contents agree.",
    )
    weave.add_argument(
        "--rerun",
        action="store_true",
        help="Compute every run even when its record is stored.",
    )
    weave.add_argument(
        "--root",
        action="append",
        default=None,
        metavar="DIR",
        help="A directory module paths are relative to; repeatable.",
    )


__all__ = ["add_experiment_parser", "add_weave_parser"]
