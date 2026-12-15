"""``qvr experiment``: run, hash, check, and export experiment declarations.

``qvr experiment run FILE:NAME`` runs every point of an experiment and stores
each record under its hash in the project's cache, reusing a stored record
when nothing the point depends on changed. ``hash`` prints the experiment's
hash and its points' hashes without running anything. ``check`` compares the
runs with the experiment's pinned reference results within its pinned
tolerances (``--write-reference`` stores the current results as that
reference). ``export`` writes a Workflow Run RO-Crate of the runs, with a
W3C PROV account of each.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from quivers.cli._targets import parse_target, search_roots
from quivers.dsl.compiler import CompileError
from quivers.dsl.modules import FileSystemLoader, ModuleError, parse_module_path
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.experiments._lockfile import write_lock
from quivers.experiments.check import check_experiment, write_reference
from quivers.experiments.comparison import compare_evidence
from quivers.experiments.errors import ExperimentError
from quivers.experiments.plan import (
    ExperimentPlan,
    declared_experiments,
    lock_experiment,
    plan_experiment,
)
from quivers.experiments.provenance import write_crate
from quivers.experiments.runner import PointRun, run_experiment, stored_records
from quivers.incremental.fits import FitCacheError
from quivers.incremental.store import StoreError
from quivers.literate.weave import render_result
from quivers.qiec.execution import ExecutionFailure


def _file(text: str, roots: tuple[Path, ...] | None) -> Path:
    """The module file a target names.

    Parameters
    ----------
    text : str
        A file path or a dotted module path.
    roots : tuple[Path, ...] | None
        The ``--root`` directories.

    Returns
    -------
    Path
        The file.

    Raises
    ------
    ExperimentError
        If a module path names no file, or several.
    """
    target = parse_target(text)
    if target.is_file:
        return Path(target.text)
    found = FileSystemLoader(roots or (Path("."),)).find(parse_module_path(target.text))
    files = [item.file for item in found if item.file is not None]
    if len(files) != 1:
        raise ExperimentError(
            "experiment-unknown",
            f"module {target.text} is provided by {len(files)} files below the roots",
        )
    return Path(files[0])


def _plan(args: argparse.Namespace) -> ExperimentPlan:
    target = parse_target(str(args.target))
    roots = search_roots(args.root)
    return plan_experiment(
        _file(str(args.target), roots),
        target.entry,
        roots=roots,
        locked=bool(getattr(args, "locked", False)),
    )


def _experiment_of(run: PointRun) -> str:
    """The name of the experiment a point's record belongs to."""
    record = run.record
    assert isinstance(record, dict)
    return str(record["experiment"])


def _report_point(run: PointRun, json_output: bool) -> None:
    if json_output:
        return
    state = "stored" if run.hit else "computed"
    label = f" [{run.point.label}]" if run.point.label else ""
    sys.stdout.write(f"point {run.point.hash}{label}: {state}\n")
    for upstream in run.upstream:
        read = "stored" if upstream.hit else "computed"
        sys.stdout.write(
            f"    reads {_experiment_of(upstream)} point {upstream.point.hash}: {read}\n"
        )
    sys.stdout.write(f"    run {run.ref.record}\n")
    for line in render_result((run,)):
        sys.stdout.write(f"    {line}\n")


def _run(args: argparse.Namespace) -> int:
    plan = _plan(args)
    runs = run_experiment(
        plan,
        rerun=bool(args.rerun),
        refresh_fit=bool(getattr(args, "refresh_fit", False)),
        resume=getattr(args, "resume", None),
        stop_after=getattr(args, "stop_after", None),
    )
    json_output = bool(args.json)
    comparisons = compare_evidence(plan, runs) if len(runs) == len(plan.points) else ()
    if json_output:
        sys.stdout.write(
            json.dumps(
                {
                    "ok": True,
                    "experiment": plan.name,
                    "hash": plan.hash,
                    **(
                        {"comparisons": [item.to_json() for item in comparisons]}
                        if comparisons
                        else {}
                    ),
                    "points": [
                        {
                            "hash": run.point.hash,
                            "stored": run.hit,
                            "record": run.record,
                            "run": asdict(run.ref),
                            **(
                                {
                                    "upstream": [
                                        {
                                            "experiment": _experiment_of(item),
                                            "hash": item.point.hash,
                                            "stored": item.hit,
                                        }
                                        for item in run.upstream
                                    ]
                                }
                                if run.upstream
                                else {}
                            ),
                        }
                        for run in runs
                    ],
                },
                indent=2,
            )
            + "\n"
        )
    else:
        sys.stdout.write(f"experiment {plan.name} {plan.hash}\n")
        for run in runs:
            _report_point(run, json_output)
        for item in comparisons:
            given = "".join(f" {value.name}={value.value}" for value in item.given)
            probabilities = ", ".join(
                f"{model}: {probability:.4g}"
                for model, probability in zip(item.models, item.posterior, strict=True)
            )
            sys.stdout.write(
                f"comparison {item.estimator} over {item.compare}{given} "
                f"{item.hash}: posterior {{{probabilities}}}\n"
            )
            effects = item.random_effects
            if effects is not None:
                exceedance = ", ".join(
                    f"{model}: {value:.4g}"
                    for model, value in zip(
                        item.models, effects.protected_exceedance, strict=True
                    )
                )
                sys.stdout.write(
                    f"  random effects over {item.units}: protected exceedance "
                    f"{{{exceedance}}}, omnibus risk {effects.omnibus_risk:.4g}\n"
                )
    if args.export:
        write_crate([run.record for run in runs], file=plan.file, directory=args.export)
    return 0


def _hash(args: argparse.Namespace) -> int:
    plan = _plan(args)
    if args.json:
        sys.stdout.write(
            json.dumps(
                {
                    "experiment": plan.name,
                    "hash": plan.hash,
                    "program": plan.entry_hash,
                    "points": [
                        {
                            "index": list(point.index),
                            "values": {
                                item.name: json.loads(item.value)
                                for item in point.sweep
                            },
                            "hash": point.hash,
                        }
                        for point in plan.points
                    ],
                },
                indent=2,
            )
            + "\n"
        )
        return 0
    sys.stdout.write(f"experiment {plan.name} {plan.hash}\n")
    sys.stdout.write(f"program {plan.program} {plan.entry_hash}\n")
    for point in plan.points:
        label = f" [{point.label}]" if point.label else ""
        sys.stdout.write(f"point {point.hash}{label}\n")
    return 0


def _results_for_report(plan: ExperimentPlan) -> tuple[PointRun, ...]:
    if plan.kind != "learn":
        return run_experiment(plan)
    results = tuple(run for run in stored_records(plan) if run is not None)
    if len(results) != len(plan.points):
        raise ExperimentError(
            "evidence-missing",
            "learning evidence is missing; use qvr experiment run",
            file=plan.file,
            line=plan.line,
        )
    return results


def _check(args: argparse.Namespace) -> int:
    plan = _plan(args)
    runs = _results_for_report(plan)
    if args.write_reference:
        pin = write_reference(plan, runs, args.write_reference)
        declaration = next(
            item for item in declared_experiments(plan.file) if item.name == plan.name
        )
        reference = declaration.reference
        if (
            reference is not None
            and reference.pin is None
            and (
                Path(args.write_reference).resolve()
                == (Path(plan.file).resolve().parent / reference.path).resolve()
            )
        ):
            write_lock(plan.file, declaration, update=True, reference_only=True)
        sys.stdout.write(f'reference "{args.write_reference}" {pin}\n')
        return 0
    report = check_experiment(plan, runs)
    if args.json:
        sys.stdout.write(json.dumps(report.model_dump(), indent=2) + "\n")
    else:
        for point in report.points:
            label = f" [{point.label}]" if point.label else ""
            failed = [item for item in point.comparisons if not item.passed]
            state = "ok" if not failed else "FAIL"
            sys.stdout.write(
                f"{state}  {plan.name}{label}: {len(point.comparisons)} compared, "
                f"{len(failed)} outside tolerance\n"
            )
            for item in failed:
                where = item.site + (
                    f"[{', '.join(str(i) for i in item.position)}]"
                    if item.position
                    else ""
                )
                sys.stdout.write(
                    f"      {where} {item.statistic}: {item.fitted} vs reference "
                    f"{item.reference}, allowed difference {item.bound:.4g}\n"
                )
    return 0 if report.passed else 1


def _export(args: argparse.Namespace) -> int:
    plan = _plan(args)
    runs = _results_for_report(plan)
    metadata = write_crate(
        [run.record for run in runs], file=plan.file, directory=args.to
    )
    sys.stdout.write(f"{metadata}\n")
    return 0


def _list(args: argparse.Namespace) -> int:
    path = _file(str(args.target), search_roots(args.root))
    for experiment in declared_experiments(path):
        sys.stdout.write(
            f"{experiment.name}  {experiment.program}  {experiment.infer.method}\n"
        )
    return 0


def _lock(args: argparse.Namespace) -> int:
    target = parse_target(str(args.target))
    roots = search_roots(args.root)
    path = _file(str(args.target), roots)
    lock = lock_experiment(path, target.entry, update=bool(args.update), roots=roots)
    sys.stdout.write(f"wrote {lock}\n")
    return 0


_ACTIONS = {
    "run": _run,
    "hash": _hash,
    "check": _check,
    "export": _export,
    "list": _list,
    "lock": _lock,
}


def main(args: argparse.Namespace) -> int:
    """Run a parsed ``qvr experiment`` command.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0 on success, 1 when a check fails or anything is refused.
    """
    try:
        return _ACTIONS[str(args.experiment_cmd)](args)
    except ExperimentError as error:
        sys.stderr.write(f"error[{error.code}]: {error}\n")
    except ModuleError as error:
        sys.stderr.write(f"{error}\n")
    except QiecDiagnosticError as error:
        sys.stderr.write(f"{error}\n")
    except (ParseError, CompileError) as error:
        sys.stderr.write(f"error[compile]: {error}\n")
    except ExecutionFailure as error:
        diagnostic = error.diagnostic
        sys.stderr.write(f"error[{diagnostic.code}]: {diagnostic.message}\n")
    except (FitCacheError, StoreError) as error:
        sys.stderr.write(f"error[experiment-record]: {error}\n")
    except OSError as error:
        sys.stderr.write(f"error[experiment-data-read]: {error}\n")
    return 1


__all__: list[str] = []
