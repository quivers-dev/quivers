"""Weaving experiment results into literate documents, and checking them.

An ``{experiment}`` directive in a literate ``.qvr.md`` module names one of
the module's experiments. `weave_document` runs each named experiment (or
reads its stored records) and writes the directive's body: the experiment's
hash, the content hash of its program, the pinned digests of its data, and
the result. `check_document` checks a literate document the way its build
does: every prose reference must name a declaration, every directive must
name an experiment of the module, and every woven result must record the
experiment's current hash. A result woven before its program, data, or
configuration changed records an old hash and is refused as stale, so no
number in the document outlives the program that produced it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import didactic.api as dx

from quivers.dsl import Compiler
from quivers.dsl.literate.directives import (
    experiment_directives,
    weave_directives,
    woven_body,
)
from quivers.dsl.literate.prose import prose_references
from quivers.dsl.literate.tangle import is_literate_path, module_stem
from quivers.dsl.modules import interpret, load_file_graph
from quivers.experiments.data import read_pinned_bytes
from quivers.experiments.errors import ExperimentError
from quivers.experiments.plan import ExperimentPlan, plan_experiment, read_files
from quivers.experiments.runner import PointRun, run_experiment, stored_records
from quivers.incremental.store import ArtifactStore, StoreError
from quivers.literate.references import check_references, declared_names
from quivers.qiec.serialization import JsonValue

type ProblemCode = Literal[
    "prose-reference",
    "woven-stale",
    "woven-missing",
    "woven-experiment",
    "evidence-corrupt",
    "evidence-display",
    "evidence-missing",
]
"""What a document problem is about."""


class DocumentProblem(dx.Model):
    """A problem with a literate document's prose or woven results.

    Parameters
    ----------
    file : str
        The document.
    line : int
        The 1-based line.
    column : int
        The 0-based column.
    code : ProblemCode
        What the problem is about.
    message : str
        What is wrong and what to do.
    """

    file: str
    line: int
    column: int
    code: ProblemCode
    message: str

    def render(self) -> str:
        """The problem as one diagnostic line.

        Returns
        -------
        str
            ``file:line:column: error[code]: message``.
        """
        return (
            f"{self.file}:{self.line}:{self.column}: error[{self.code}]: {self.message}"
        )


def _format(value: JsonValue) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(_format(item) for item in value) + "]"
    if isinstance(value, float):
        return f"{value:.4g}"
    return json.dumps(value)


def render_result(runs: tuple[PointRun, ...]) -> tuple[str, ...]:
    """The woven lines of an experiment's results.

    Parameters
    ----------
    runs : tuple[PointRun, ...]
        Its runs.

    Returns
    -------
    tuple[str, ...]
        For a run, its value (and a program's log joint); for a fit, each
        site's posterior mean and standard deviation, to four significant
        digits. A point of a sweep is prefixed by its swept values.
    """
    lines: list[str] = []
    for run in runs:
        prefix = f"[{run.point.label}] " if run.point.label else ""
        record = run.record
        outputs = record.get("outputs") if isinstance(record, dict) else None
        if not isinstance(outputs, dict):
            raise ExperimentError("experiment-record", "a record has no outputs")
        if outputs.get("kind") == "fit":
            summary = outputs.get("summary")
            if not isinstance(summary, dict):
                raise ExperimentError(
                    "experiment-record", "a fit record has no summary"
                )
            for site in sorted(summary):
                item = summary[site]
                if not isinstance(item, dict):
                    raise ExperimentError(
                        "experiment-record", "a site summary is malformed"
                    )
                lines.append(
                    f"{prefix}{site}: mean {_format(item.get('mean'))} "
                    f"sd {_format(item.get('sd'))}"
                )
            continue
        if outputs.get("kind") == "learn":
            metrics = outputs.get("metrics")
            if not isinstance(metrics, dict):
                raise ExperimentError(
                    "experiment-record", "a learning record has no metrics"
                )
            lines.extend(
                f"{prefix}{name}: {_format(value)}"
                for name, value in sorted(metrics.items())
            )
            continue
        result = outputs.get("result")
        if not isinstance(result, dict):
            raise ExperimentError("experiment-record", "a run record has no result")
        line = f"{prefix}value = {_format(result.get('value'))}"
        if "log_joint" in result:
            line += f"  log_joint = {_format(result.get('log_joint'))}"
        lines.append(line)
    return tuple(lines)


def _fields(plan: ExperimentPlan) -> tuple[tuple[str, str], ...]:
    return (
        ("hash", plan.hash),
        ("program", plan.entry_hash),
        *(
            ("data", f"{item.name}@{item.pin.algorithm}:{item.pin.digest}")
            for item in plan.data
            if item.pin is not None
        ),
    )


class WeaveResult(dx.Model):
    """What weaving a document did.

    Parameters
    ----------
    text : str
        The woven document.
    woven : tuple[str, ...]
        The experiments woven, in document order.
    computed : int
        How many runs were computed rather than read from the store,
        counting the runs of the experiments they read.
    """

    text: str
    woven: tuple[str, ...]
    computed: int


def weave_document(
    path: str | Path,
    *,
    roots: tuple[str | Path, ...] | None = None,
    store: ArtifactStore | None = None,
    rerun: bool = False,
) -> WeaveResult:
    """Weave every ``{experiment}`` directive of a literate document.

    Parameters
    ----------
    path : str | Path
        A ``.qvr.md`` document.
    roots : tuple[str | Path, ...] | None
        The directories module paths are relative to.
    store : ArtifactStore | None
        Where experiment records are kept; the project's store when None.
    rerun : bool
        Compute every run even when its record is stored.

    Returns
    -------
    WeaveResult
        The woven text; the file is not written.

    Raises
    ------
    ExperimentError
        If a directive names no experiment of the module, or an experiment
        cannot be planned or run.
    """
    text = Path(path).read_text(encoding="utf-8")
    bodies: dict[int, str] = {}
    woven: list[str] = []
    computed = 0
    for directive in experiment_directives(text):
        plan = plan_experiment(path, directive.experiment, roots=roots)
        if plan.kind == "learn":
            runs = tuple(
                run for run in stored_records(plan, store=store) if run is not None
            )
            if len(runs) != len(plan.points):
                raise ExperimentError(
                    "evidence-missing",
                    "learning evidence is missing; use qvr experiment run",
                    file=str(path),
                    line=directive.line,
                    column=directive.column,
                )
        else:
            runs = run_experiment(plan, store=store, rerun=rerun)
        computed += len({item.key for run in runs for item in run.computed()})
        bodies[directive.line] = woven_body(_fields(plan), render_result(runs))
        woven.append(directive.experiment)
    return WeaveResult(
        text=weave_directives(text, bodies), woven=tuple(woven), computed=computed
    )


def check_document(
    path: str | Path,
    *,
    roots: tuple[str | Path, ...] | None = None,
    verify_content: bool = False,
) -> tuple[DocumentProblem, ...]:
    """Check a literate document's prose references and woven results.

    Parameters
    ----------
    path : str | Path
        A ``.qvr.md`` document.
    roots : tuple[str | Path, ...] | None
        The directories module paths are relative to.

    Returns
    -------
    tuple[DocumentProblem, ...]
        Every prose reference that names no declaration, every directive
        that names no experiment, and every woven result that is missing or
        stale, in document order; empty when the document checks.

    Raises
    ------
    ValueError
        If the document is not a ``.qvr.md`` module.
    ModuleError
        If its module graph does not load or resolve.
    CompileError
        If its module does not compile.
    """
    if not is_literate_path(path):
        raise ValueError(f"{path} is not a literate .qvr.md module")
    file = str(path)
    text = Path(path).read_text(encoding="utf-8")
    graph = load_file_graph(path, roots=roots)
    flat = interpret(graph)
    module = Compiler(
        flat.module, module_name=module_stem(path), file_path=file
    ).qiec_module
    problems = [
        DocumentProblem(
            file=file,
            line=problem.reference.line,
            column=problem.reference.column,
            code="prose-reference",
            message=problem.message,
        )
        for problem in check_references(
            prose_references(text), graph, declared_names(flat, module)
        )
    ]
    for directive in experiment_directives(text):
        try:
            plan = plan_experiment(path, directive.experiment, roots=roots)
        except ExperimentError as error:
            problems.append(
                DocumentProblem(
                    file=file,
                    line=directive.line,
                    column=directive.column,
                    code="woven-experiment",
                    message=error.message,
                )
            )
            continue
        if not directive.recorded_hash:
            problems.append(
                DocumentProblem(
                    file=file,
                    line=directive.line,
                    column=directive.column,
                    code="woven-missing",
                    message=f"the result of experiment {directive.experiment} is "
                    f"not woven; run qvr weave {file}",
                )
            )
        elif directive.recorded_hash != plan.hash:
            problems.append(
                DocumentProblem(
                    file=file,
                    line=directive.line,
                    column=directive.column,
                    code="woven-stale",
                    message=f"the woven result of experiment {directive.experiment} "
                    f"is stale: it was produced by experiment hash "
                    f"{directive.recorded_hash}, and the experiment now hashes "
                    f"{plan.hash}; run qvr weave {file}",
                )
            )
        elif verify_content:
            code: ProblemCode = "evidence-corrupt"
            try:
                for item in read_files(plan):
                    read_pinned_bytes(
                        Path(item.path),
                        item.pin,
                        origin=plan.file,
                        line=item.line,
                        column=item.column,
                    )
                runs = tuple(run for run in stored_records(plan) if run is not None)
                if len(runs) != len(plan.points):
                    code = "evidence-missing"
                    raise ValueError(
                        "cached evidence for this legacy directive is missing"
                    )
                expected = woven_body(_fields(plan), render_result(runs))
                if directive.body != expected:
                    code = "evidence-display"
                    raise ValueError("woven body differs from the stored evidence")
            except (ExperimentError, StoreError, OSError, ValueError) as error:
                problems.append(
                    DocumentProblem(
                        file=file,
                        line=directive.line,
                        column=directive.column,
                        code=code,
                        message=str(error),
                    )
                )
    return tuple(sorted(problems, key=lambda item: (item.line, item.column)))


__all__ = [
    "DocumentProblem",
    "ProblemCode",
    "WeaveResult",
    "check_document",
    "render_result",
    "weave_document",
]
