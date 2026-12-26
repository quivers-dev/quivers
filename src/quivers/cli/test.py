"""``qvr test``: run the tests, properties, and examples of QVR modules.

``qvr test PATHS...`` runs every test declared in the named ``.qvr`` files
and in every module under the named directories (each a package), and
prints one line per test and a summary, or with ``--json`` the
machine-readable report of [`TestReport`][quivers.testing.TestReport].
A test passes once per content: a pass is cached under the content hashes
of the test and of the code it tests, and ``--no-cache`` runs every test
regardless. ``--mutate`` instead runs each module's tests against every
mutant of its code ([`mutate_module`][quivers.testing.mutation.mutate_module])
and reports the mutants that survive; ``--mutate-module M`` mutates the
code of the imported module ``M`` instead, under the tested module's tests.

The exit status is 0 when every test passes (and, with ``--mutate``, no
mutant survives), and 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from quivers.cli._targets import search_roots
from quivers.dsl.ast_nodes.testing import TestDecl
from quivers.testing.cache import ResultCache
from quivers.testing.mutation import OPERATORS, MutationReport, Operator, mutate_module
from quivers.testing.runner import TestReport, discover, run_paths


def _print_tests(report: TestReport) -> None:
    """Print one line per signature law, per assumption and per test, and a summary.

    Parameters
    ----------
    report : TestReport
        The report.
    """
    for module in report.modules:
        if module.error:
            sys.stdout.write(f"ERROR {module.path}: {module.error}\n")
            continue
        for law in module.laws:
            how = (
                law.status
                if law.status in ("established", "assumed")
                else "checked at every assignment"
                if law.status == "checked"
                else f"tested at {law.cases} "
                f"{'exhaustive' if law.exhaustive else 'drawn'} cases, seed {law.seed}"
                + (f", within {law.within}" if law.within else "")
                + (
                    f", {len(law.instantiations)} instantiations"
                    if law.instantiations
                    else ""
                )
            )
            sys.stdout.write(
                f"law   {module.path} {law.instance} : {law.signature} "
                f"{law.law!r} {how}\n"
            )
        assumptions = sorted(
            (*module.assumed_effect_laws, *module.assumed_effect_interchanges),
            key=lambda record: (record.file, record.line, record.column),
        )
        for record in assumptions:
            sys.stdout.write(
                f"assumed {record.file}:{record.line}:{record.column} "
                f"{record.statement()}\n"
            )
        for result in module.results:
            mark = {"passed": "ok", "failed": "FAIL", "error": "ERROR"}[result.status]
            cached = " (cached)" if result.cached else ""
            cases = (
                f" [{result.cases} {'exhaustive' if result.exhaustive else 'drawn'} cases]"
                if result.kind == "property"
                else ""
            )
            sys.stdout.write(
                f"{mark:5} {result.file or module.path}:{result.line} {result.kind} "
                f"{result.name!r}{cases}{cached}\n"
            )
            if result.status != "passed":
                sys.stdout.write(f"      {result.message}\n")
                for name, value in result.counterexample.items():
                    sys.stdout.write(f"      {name} = {value}\n")
                if result.counterexample:
                    steps = "step" if result.shrinks == 1 else "steps"
                    sys.stdout.write(f"      (shrunk in {result.shrinks} {steps})\n")
    counts = report.counts()
    sys.stdout.write(
        f"{counts['passed']} passed ({counts['cached']} cached), {counts['failed']} "
        f"failed, {counts['error']} errors, {counts['modules_failed']} modules "
        "failed to load\n"
    )


def _print_mutations(reports: list[MutationReport]) -> None:
    """Print each module's mutation score and survivors.

    Parameters
    ----------
    reports : list[MutationReport]
        One per module.
    """
    for report in reports:
        if report.error:
            sys.stdout.write(f"ERROR {report.path}: {report.error}\n")
            continue
        killed = sum(item.status == "killed" for item in report.mutants)
        invalid = sum(item.status == "invalid" for item in report.mutants)
        valid = len(report.mutants) - invalid
        sys.stdout.write(
            f"{report.path}: {killed}/{valid} mutants killed "
            f"({invalid} rejected by the compiler)\n"
        )
        for mutant in report.survivors:
            sys.stdout.write(
                f"  SURVIVED {mutant.file or report.path}:{mutant.line}:{mutant.col} "
                f"{mutant.operator}: {mutant.description}\n"
            )


def _operators(text: str | None) -> tuple[Operator, ...] | None:
    """Read ``--operators``.

    Parameters
    ----------
    text : str | None
        A comma-separated list of operator names, or ``None`` for all.

    Returns
    -------
    tuple[Operator, ...] | None
        The operators, or ``None`` after reporting an unknown one.
    """
    if text is None:
        return OPERATORS
    names = [name.strip() for name in text.split(",") if name.strip()]
    chosen: tuple[Operator, ...] = tuple(
        operator for operator in OPERATORS if operator in names
    )
    unknown = sorted(set(names) - set(OPERATORS))
    if unknown or not chosen:
        sys.stderr.write(
            f"error: unknown mutation operator(s) {', '.join(unknown) or '(none)'}; "
            f"the operators are {', '.join(OPERATORS)}\n"
        )
        return None
    return chosen


def main(args: argparse.Namespace) -> int:
    """Run ``qvr test``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0 when every test passes (and no mutant survives); 1 otherwise.
    """
    paths = [Path(item) for item in args.paths]
    roots = search_roots(getattr(args, "root", None))
    try:
        modules = discover(paths)
    except FileNotFoundError as error:
        sys.stderr.write(f"error: {error}\n")
        return 1
    if args.mutate:
        chosen = _operators(args.operators)
        if chosen is None:
            return 1
        targets = tuple(args.mutate_module or ())
        reports = [
            mutate_module(path, chosen, targets, roots=roots) for path in modules
        ]
        if args.json:
            sys.stdout.write(
                json.dumps(
                    {
                        "ok": all(report.ok for report in reports),
                        "modules": [report.to_data() for report in reports],
                    },
                    indent=2,
                )
                + "\n"
            )
        else:
            _print_mutations(reports)
        return 0 if all(report.ok for report in reports) else 1
    match = args.match

    def select(test: TestDecl) -> bool:
        """Whether a test is selected by ``--match``.

        Parameters
        ----------
        test : TestDecl
            The test.

        Returns
        -------
        bool
            Whether its title contains the text.
        """
        return match is None or match in test.name

    report = run_paths(
        paths,
        cache=None if args.no_cache else ResultCache(),
        select=select,
        roots=roots,
    )
    if args.json:
        sys.stdout.write(json.dumps(report.to_data(), indent=2) + "\n")
    else:
        _print_tests(report)
    return 0 if report.ok else 1


__all__: list[str] = []
