"""``qvr weave``: write experiment results into literate documents, or check them.

``qvr weave DOC.qvr.md`` runs (or reads the stored records of) every
experiment an ``{experiment}`` directive of the document names, and writes
each directive's body: the experiment's hash, its program's hash, its data
digests, and its result. ``qvr weave --check`` writes nothing: it refuses a
prose reference that names no declaration, a directive that names no
experiment, and a woven result that is missing or stale, each with its
document line and column.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from quivers.cli._targets import search_roots
from quivers.dsl.compiler import CompileError
from quivers.dsl.modules import ModuleError
from quivers.dsl.parser import ParseError
from quivers.experiments.errors import ExperimentError
from quivers.literate.weave import check_document, weave_document
from quivers.qiec.execution import ExecutionFailure


def main(args: argparse.Namespace) -> int:
    """Run a parsed ``qvr weave`` command.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0 when every document is woven (or checks), 1 otherwise.
    """
    roots = search_roots(args.root)
    status = 0
    for name in args.documents:
        document = Path(name)
        try:
            if not args.check:
                result = weave_document(document, roots=roots, rerun=bool(args.rerun))
                document.write_text(result.text, encoding="utf-8")
                sys.stdout.write(
                    f"{document}: wove {len(result.woven)} experiment(s), "
                    f"computed {result.computed} run(s)\n"
                )
            problems = check_document(document, roots=roots)
        except ExperimentError as error:
            sys.stderr.write(f"error[{error.code}]: {error}\n")
            status = 1
            continue
        except ModuleError as error:
            sys.stderr.write(f"{error}\n")
            status = 1
            continue
        except (ParseError, CompileError, ValueError, OSError) as error:
            sys.stderr.write(f"{document}: error: {error}\n")
            status = 1
            continue
        except ExecutionFailure as error:
            sys.stderr.write(
                f"{document}: error[{error.diagnostic.code}]: {error.diagnostic.message}\n"
            )
            status = 1
            continue
        for problem in problems:
            sys.stderr.write(problem.render() + "\n")
        if problems:
            status = 1
        elif args.check:
            sys.stdout.write(f"{document}: ok\n")
    return status


__all__: list[str] = []
