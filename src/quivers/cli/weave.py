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
import json
import sys
from pathlib import Path

from quivers._document_evidence import EvidenceError, stage
from quivers.cli._targets import search_roots
from quivers.dsl.compiler import CompileError
from quivers.dsl.literate.directives import experiment_directives
from quivers.dsl.modules import ModuleError
from quivers.dsl.parser import ParseError
from quivers.experiments.errors import ExperimentError
from quivers.literate.publication import export_evidence, verify_document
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
    for name, default in (
        ("verify", False),
        ("export_evidence", False),
        ("stage", None),
        ("recompute_projection", False),
        ("json", False),
    ):
        if not hasattr(args, name):
            setattr(args, name, default)
    roots = search_roots(args.root)
    if args.stage and len(args.documents) != 1:
        sys.stderr.write("--stage requires one document\n")
        return 1
    if (args.recompute_projection and not args.stage) or (
        args.rerun and (args.check or args.verify or args.export_evidence or args.stage)
    ):
        sys.stderr.write("choose compatible weave options\n")
        return 1
    status = 0
    diagnostics = []
    for name in args.documents:
        document = Path(name)
        try:
            if args.stage:
                stage(document, Path(args.stage), recompute=args.recompute_projection)
                continue
            if args.export_evidence:
                export_evidence(document, roots=roots)
                continue
            if args.verify or args.check:
                projections, errors = verify_document(document, roots=roots)
                for error in errors:
                    diagnostics.append(
                        {
                            "file": str(document),
                            "line": error.line,
                            "column": error.column,
                            "code": error.code,
                            "message": str(error),
                        }
                    )
                    if not args.json:
                        sys.stderr.write(error.render(document) + "\n")
                status |= bool(errors)
                legacy = document.name.endswith(".qvr.md") and (
                    not args.verify
                    or bool(experiment_directives(document.read_text(encoding="utf-8")))
                )
                if not legacy:
                    if not args.json and not errors:
                        sys.stdout.write(
                            f"{document}: verified {len(projections)} result(s)\n"
                        )
                    continue
            if not args.check and not args.verify:
                result = weave_document(document, roots=roots, rerun=bool(args.rerun))
                document.write_text(result.text, encoding="utf-8")
                sys.stdout.write(
                    f"{document}: wove {len(result.woven)} experiment(s), "
                    f"computed {result.computed} run(s)\n"
                )
            problems = check_document(document, roots=roots, verify_content=args.verify)
        except EvidenceError as error:
            diagnostics.append(
                {
                    "file": str(document),
                    "line": error.line,
                    "column": error.column,
                    "code": error.code,
                    "message": str(error),
                }
            )
            if not args.json:
                sys.stderr.write(error.render(document) + "\n")
            status = 1
            continue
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
            diagnostics.append(problem.model_dump())
            if not args.json:
                sys.stderr.write(problem.render() + "\n")
        if problems:
            status = 1
        elif (args.check or args.verify) and not args.json and status == 0:
            sys.stdout.write(f"{document}: ok\n")
    if args.json:
        print(json.dumps({"ok": not status, "diagnostics": diagnostics}))
    return status


__all__: list[str] = []
