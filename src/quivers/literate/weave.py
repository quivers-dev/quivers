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

from quivers.dsl import Compiler, check_module_language
from quivers.dsl.compiler import CompileError
from quivers.dsl.literate.directives import (
    ExperimentDirective,
    experiment_directives,
    weave_directives,
    woven_body,
)
from quivers.dsl.literate.prose import prose_references
from quivers.dsl.literate.tangle import is_literate_path, module_stem
from quivers.dsl.modules import ModuleError, interpret, load_file_graph
from quivers.dsl.parser import ParseError
from quivers.experiments.errors import ExperimentError
from quivers.experiments.plan import (
    ExperimentPlan,
    plan_experiment,
    read_files,
    read_planned_bytes,
)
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
    experiment : str
        The experiment a directive problem is about; empty for a prose
        reference.
    changed : tuple[str, ...]
        For a stale result, the inputs of the experiment's hash that changed
        since it was woven: ``program``, ``data NAME``, ``upstream NAME``,
        or ``settings`` when neither the program nor the data changed.
    """

    file: str
    line: int
    column: int
    code: ProblemCode
    message: str
    experiment: str = ""
    changed: tuple[str, ...] = ()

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
        The experiments woven, in document order; an experiment whose woven
        result was current is not among them.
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
        Compute every run, and rewrite every directive, even when its
        record is stored and its woven result is current.

    Returns
    -------
    WeaveResult
        The woven text; the file is not written. A directive whose woven
        result records the experiment's current hash is left as it is and
        nothing of its experiment is run or read, so a weave computes only
        the results `check_document` reports missing or stale.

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
        if not rerun and directive.recorded_hash == plan.hash:
            continue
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


_PLANNING_ERRORS = (
    ExperimentError,
    CompileError,
    ModuleError,
    ParseError,
    ValueError,
    OSError,
)
"""The errors planning one experiment raises, reported against its directive."""


class StaleInputs(dx.Model):
    """What changed in a stale woven result's hash inputs.

    Parameters
    ----------
    changed : tuple[str, ...]
        The inputs that changed: ``program``, ``data NAME``,
        ``upstream NAME``, or ``settings``.
    reasons : tuple[str, ...]
        One sentence per changed input, naming the recorded and the current
        digest where the body records one.
    """

    changed: tuple[str, ...]
    reasons: tuple[str, ...]


def _short(digest: str) -> str:
    return digest.split(":")[-1][:12] if digest else "nothing"


def stale_inputs(
    directive: ExperimentDirective,
    plan: ExperimentPlan,
    stale_experiments: frozenset[str],
) -> StaleInputs:
    """Which hash inputs of a stale woven result changed.

    A woven body records the experiment's hash, its program's content hash,
    and the pin of each data clause, so a change in the program or in a data
    file is named exactly. An experiment the result reads through an
    upstream data clause is named when its own directive in the document is
    stale. Any other change is in the experiment's settings: its fixed and
    swept values, method, options, seed, preparation stages, or reports.

    Parameters
    ----------
    directive : ExperimentDirective
        The stale directive.
    plan : ExperimentPlan
        The experiment's current plan.
    stale_experiments : frozenset[str]
        The experiments of the document whose woven results are stale; an
        experiment of another module is not among them.

    Returns
    -------
    StaleInputs
        The changed inputs, each with its reason.
    """
    changed: list[str] = []
    reasons: list[str] = []
    recorded_program = directive.recorded("program")
    if recorded_program != (plan.entry_hash,):
        changed.append("program")
        reasons.append(
            f"its program {plan.program} hashes {_short(plan.entry_hash)}, "
            f"not the recorded {_short(recorded_program[0] if recorded_program else '')}"
        )
    recorded_data = dict(
        value.split("@", 1) for value in directive.recorded("data") if "@" in value
    )
    current_data = {
        item.name: f"{item.pin.algorithm}:{item.pin.digest}"
        for item in plan.data
        if item.pin is not None
    }
    for name in sorted(set(recorded_data) | set(current_data)):
        if recorded_data.get(name) == current_data.get(name):
            continue
        changed.append(f"data {name}")
        if name not in current_data:
            reasons.append(f"it no longer reads data {name}")
        elif name not in recorded_data:
            reasons.append(f"it reads data {name}, which the result does not record")
        else:
            reasons.append(
                f"data {name} pins {_short(current_data[name])}, "
                f"not the recorded {_short(recorded_data[name])}"
            )
    for upstream in plan.upstream_plans:
        if (
            Path(upstream.file).resolve() == Path(plan.file).resolve()
            and upstream.name in stale_experiments
        ):
            changed.append(f"upstream {upstream.name}")
            reasons.append(
                f"it reads experiment {upstream.name}, whose woven result is stale"
            )
    if not changed:
        changed.append("settings")
        reasons.append(
            "its program and data are unchanged, so its settings changed: its "
            "values, method, options, seed, preparation stages, reports, or an "
            "experiment it reads"
        )
    return StaleInputs(changed=tuple(changed), reasons=tuple(reasons))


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
    verify_content : bool
        Also check that each current result's data files read and that its
        body is the one its stored records render.

    Returns
    -------
    tuple[DocumentProblem, ...]
        Every prose reference that names no declaration, every directive
        whose experiment does not plan, and every woven result that is
        missing or stale, in document order; empty when the document
        checks. Each directive is checked on its own, so one problem does
        not hide another, and a stale result names the hash inputs that
        changed.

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
    if flat.unfilled:
        module = check_module_language(
            flat, module_name=module_stem(path), file_path=file
        )
    else:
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
    directives = experiment_directives(text)
    plans: dict[int, ExperimentPlan] = {}
    for directive in directives:
        try:
            plans[directive.line] = plan_experiment(
                path, directive.experiment, roots=roots
            )
        except _PLANNING_ERRORS as error:
            problems.append(
                DocumentProblem(
                    file=file,
                    line=directive.line,
                    column=directive.column,
                    code="woven-experiment",
                    message=error.message
                    if isinstance(error, ExperimentError)
                    else f"experiment {directive.experiment} does not plan: {error}",
                    experiment=directive.experiment,
                )
            )
    stale = frozenset(
        directive.experiment
        for directive in directives
        if directive.line in plans
        and directive.recorded_hash
        and directive.recorded_hash != plans[directive.line].hash
    )
    for directive in directives:
        plan = plans.get(directive.line)
        if plan is None:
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
                    experiment=directive.experiment,
                )
            )
        elif directive.recorded_hash != plan.hash:
            inputs = stale_inputs(directive, plan, stale)
            problems.append(
                DocumentProblem(
                    file=file,
                    line=directive.line,
                    column=directive.column,
                    code="woven-stale",
                    message=f"the woven result of experiment {directive.experiment} "
                    f"is stale: {'; '.join(inputs.reasons)}. It was produced by "
                    f"experiment hash {directive.recorded_hash}, and the experiment "
                    f"now hashes {plan.hash}; run qvr weave {file}",
                    experiment=directive.experiment,
                    changed=inputs.changed,
                )
            )
        elif verify_content:
            code: ProblemCode = "evidence-corrupt"
            try:
                for read, item in read_files(plan):
                    read_planned_bytes(read, item)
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
                        experiment=directive.experiment,
                    )
                )
    return tuple(sorted(problems, key=lambda item: (item.line, item.column)))


__all__ = [
    "DocumentProblem",
    "ProblemCode",
    "StaleInputs",
    "WeaveResult",
    "check_document",
    "render_result",
    "stale_inputs",
    "weave_document",
]
