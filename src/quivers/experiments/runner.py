"""Running experiments and storing their records under their hashes.

Each point of an experiment is one run, stored as a *record* in the project's
artifact store ([`ArtifactStore`][quivers.incremental.store.ArtifactStore],
namespace ``experiment``) under the point's hash and the engine's identity.
Running an experiment again returns the stored record without computing
anything: the record is the constructive trace of the point, keyed by
everything that determines it. A changed input changes the point hash, so
the point runs again. The computation itself goes through
[`FitCache`][quivers.incremental.fits.FitCache], so a run or fit another
experiment (or ``qvr run --cache``) computed is reused too.

Every data file is read and checked against its pin on every invocation,
including a cached one: a file whose content no longer matches its pin is
refused rather than silently answered from the store. A data clause that
reads another experiment reads that experiment's stored record, running the
experiment first when the record is absent.

A record holds the experiment's inputs (entry, content hashes, data
digests, values, method, seed, links, handlers, and the source files with
their Software Heritage identifiers) and its outputs: for a run, the value
and the trace; for a fit, the posterior draws and their summaries.
"""

from __future__ import annotations

from functools import partial
import json
import math
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from hashlib import sha256
from os.path import relpath
from pathlib import Path
from typing import cast
from uuid import uuid4

import didactic.api as dx
import torch

from quivers.dsl.modules.elaborate import name_writer
from quivers import __version__
from quivers._document_evidence import RunRef, literate_code_digest
from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.diagnostics.convergence import summary
from quivers.dsl._data_inference import UnsizedObjectError
from quivers.experiments._lockfile import update_command
from quivers.experiments._preparation import PreparationRun, prepare_values
from quivers.experiments._data_sources import CHECKED_READERS
from quivers.experiments._dependencies import dependency_files
from quivers.experiments.data import decode_data
from quivers.experiments.errors import ExperimentError
from quivers.experiments.methods import experiment_method
from quivers.experiments.plan import (
    ExperimentPlan,
    ExperimentPoint,
    PlannedData,
    PlannedUpstream,
    read_files,
    selected_site,
    read_planned_bytes,
)
from quivers.experiments.records import retain_run
from quivers.incremental.engine import engine_identity
from quivers.incremental.fits import ExternalValue, FitCache
from quivers.incremental.store import ArtifactStore
from quivers.inference import MCMCResult
from quivers.inference.modes import (
    LaplaceCurvatureError,
    LaplaceDraws,
    ModeDraws,
    ModeNotFound,
    PosteriorMode,
)
from quivers.experiments.evidence import EvidenceError, evidence_estimator
from quivers.experiments.resampling import run_null
from quivers.inference.reporting import ReportsDiagnostics
from quivers.inference.smc import SMCDraws
from quivers.modeling.model import ModelFit
from quivers.learning.executor import run_plan
from quivers.learning.qvr import check_qvr_plan
from quivers.qiec.content_hash import content_digest, tagged_digest
from quivers.qiec.entries import HostValue, entry_point, invoke_entry, json_value
from quivers.qiec.evaluator import RuntimeRecord
from quivers.qiec.numbers import host_value
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.host_values import (
    ExactJson,
    HostValueError,
    stored_host_value,
    typed_host_value,
)
from quivers.qiec.module import declaration_registry
from quivers.qiec.serialization import JsonValue
from quivers.qiec.axes import product_components
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    STRING,
    RecordType,
    TypeExpr,
)

RECORD_FORMAT = "qvr-experiment-record/v1"
"""The format of an experiment record."""

RECORD_NAMESPACE = "experiment"
"""The artifact-store namespace experiment records are kept in."""


class PointRun(ValueModel):
    """The record of one point of an experiment.

    Parameters
    ----------
    point : ExperimentPoint
        The point.
    key : str
        The record's store key: the point hash with the engine identity.
    hit : bool
        Whether the record came from the store.
    record : JsonValue
        The record as mutable JSON data, compared by identity.
    upstream : tuple[PointRun, ...]
        The upstream points this point read when it was computed, in the
        order of its upstream data clauses; empty for a stored record,
        which read none.
    """

    @property
    def ref(self) -> RunRef:
        """The immutable publication reference for this attempt."""
        return RunRef.of(self.record)

    point: ExperimentPoint
    key: str
    hit: bool
    record: JsonValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    upstream: tuple[PointRun, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def computed(self) -> tuple[PointRun, ...]:
        """Every run computed for this point, itself and its upstream points.

        Returns
        -------
        tuple[PointRun, ...]
            The runs not read from the store, each record once, upstream
            points first.
        """
        seen: set[str] = set()
        found: list[PointRun] = []

        def visit(run: PointRun) -> None:
            for item in run.upstream:
                visit(item)
            if not run.hit and run.key not in seen:
                seen.add(run.key)
                found.append(run)

        visit(self)
        return tuple(found)


def record_key(point_hash: str, engine: str) -> str:
    """The store key of a point's record.

    Parameters
    ----------
    point_hash : str
        The point hash.
    engine : str
        The engine identity digest.

    Returns
    -------
    str
        The digest of both: a record is reused only by the engine that
        computed it.
    """
    return tagged_digest("experiment-record", [point_hash, engine])


def _finite(value: JsonValue) -> JsonValue:
    """Replace every non-finite float of a JSON value by None."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, list):
        return [_finite(item) for item in value]
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    return value


def _tensor_json(tensor: torch.Tensor) -> JsonValue:
    return _finite(cast(JsonValue, tensor.detach().cpu().to(torch.float64).tolist()))


def _relative(path: str, base: Path) -> str:
    resolved = Path(path).resolve()
    return (
        str(resolved.relative_to(base))
        if resolved.is_relative_to(base)
        else str(resolved)
    )


def _values(plan: ExperimentPlan, point: ExperimentPoint) -> dict[str, JsonValue]:
    return {
        item.name: cast(JsonValue, json.loads(item.value))
        for item in (*plan.fixed, *point.sweep)
    }


type _DataValue = JsonValue | HostValue


def _read_input(plan: ExperimentPlan, item: PlannedData) -> _DataValue:
    remedy = None if item.inline_pin else f"run {update_command(plan.file, plan.name)}"
    digest, payload = read_planned_bytes(plan.file, item, remedy=remedy)
    if item.reader_identity is None:
        return decode_data(
            payload,
            item.reader,
            shown=item.written,
            origin=plan.file,
            line=item.line,
            column=item.column,
        )
    try:
        reader = CHECKED_READERS.get(item.reader)
        if reader is None or reader.identity() != item.reader_identity:
            raise ValueError("the typed reader or its schema changed after planning")
        return reader.decode(payload, digest, plan.module)
    except (OSError, ValueError) as error:
        raise ExperimentError(
            "experiment-data-read",
            f"data {item.written} does not read: {error}",
            file=plan.file,
            line=item.line,
            column=item.column,
        ) from error


def read_data(plan: ExperimentPlan) -> dict[str, _DataValue]:
    """Read and check every data file of an experiment.

    Typed readers return checked host values. Other readers return JSON-shaped
    values. A file that cannot be read or fails its pin raises `ExperimentError`.
    """
    return {item.name: _read_input(plan, item) for item in plan.data}


def _flat_draws(value: JsonValue) -> list[JsonValue]:
    """A site's draws, chains first, as one sequence of draws."""
    assert isinstance(value, list)
    return [draw for chain in value for draw in cast(list[JsonValue], chain)]


def _upstream_value(
    plan: ExperimentPlan,
    upstream: PlannedUpstream,
    source: ExperimentPlan,
    record: JsonValue,
) -> ExactJson:
    """The value an upstream data clause binds, read from the upstream record.

    Parameters
    ----------
    plan : ExperimentPlan
        The experiment reading it.
    upstream : PlannedUpstream
        The data clause.
    source : ExperimentPlan
        The experiment it reads.
    record : JsonValue
        The record of the upstream point it reads.

    Returns
    -------
    ExactJson
        A run's value, in the form a data file gives it, an exact number as
        a `fractions.Fraction`; for a fit, a
        site's posterior mean or ``K`` of its draws, or a record of these
        over every site.

    Raises
    ------
    ExperimentError
        With code ``experiment-upstream`` if the upstream run failed, its
        value does not read at its type, the fit has fewer draws than
        asked for, or the fit stored no draws of a site.
    """
    assert isinstance(record, dict)
    outputs = record["outputs"]
    assert isinstance(outputs, dict)
    located = {"file": plan.file, "line": upstream.line, "column": upstream.column}
    prefix = f"data {upstream.name} <- experiment {upstream.experiment}: "
    if upstream.select is None:
        result = outputs["result"]
        assert isinstance(result, dict)
        if not result.get("ok"):
            raise ExperimentError(
                "experiment-upstream",
                f"{prefix}the run of {upstream.experiment} failed, so it has no value",
                **located,
            )
        assert upstream.value_type is not None
        try:
            return stored_host_value(
                declaration_registry(source.module),
                upstream.value_type,
                result["value"],
                f"${upstream.name}",
            )
        except HostValueError as error:
            raise ExperimentError(
                "experiment-upstream", f"{prefix}{error}", **located
            ) from error
    summaries = outputs["summary"]
    draws = outputs["draws"]
    assert isinstance(summaries, dict) and isinstance(draws, dict)
    site = selected_site(upstream.select)
    sites = sorted(summaries) if site is None else [site]
    missing = [name for name in sites if name not in summaries or name not in draws]
    if missing:
        raise ExperimentError(
            "experiment-upstream",
            f"{prefix}the fit stored no draws of {', '.join(missing)}",
            **located,
        )
    if upstream.select.startswith("mean"):
        means: dict[str, JsonValue] = {}
        for name in sites:
            entry = summaries[name]
            assert isinstance(entry, dict)
            means[name] = entry["mean"]
        return means[sites[0]] if site is not None else cast(JsonValue, means)
    count = int(upstream.select.partition("(")[2].rstrip(")").split(",")[0])
    chosen: dict[str, JsonValue] = {}
    for name in sites:
        flat = _flat_draws(draws[name])
        if count > len(flat):
            raise ExperimentError(
                "experiment-upstream",
                f"{prefix}select asks for {count} draws of {name}, but the fit "
                f"kept {len(flat)}",
                **located,
            )
        # evenly spaced over the chains in order, so the draws do not
        # crowd into the first chain
        chosen[name] = [flat[(index * len(flat)) // count] for index in range(count)]
    return chosen[sites[0]] if site is not None else cast(JsonValue, chosen)


def _consumer_types(plan: ExperimentPlan) -> dict[str, list[TypeExpr]]:
    """The checked types each experiment value is read at.

    A value is read by the preparation stages that take it and by the
    experiment's entry, when it names one of the entry's parameters.

    Parameters
    ----------
    plan : ExperimentPlan
        The planned experiment.

    Returns
    -------
    dict[str, list[TypeExpr]]
        Each value's name with the types of the parameters it fills.
    """
    computations = {item.name: item for item in plan.module.computations}
    types: dict[str, list[TypeExpr]] = {}
    for stage in plan.preparation:
        computation = computations.get(stage.entry)
        if computation is None:
            continue
        for dependency, parameter in zip(
            stage.arguments, computation.parameters, strict=False
        ):
            types.setdefault(dependency, []).append(parameter.type)
    program = next(
        (item for item in plan.module.entries if item.name == plan.entry), None
    )
    parameters = (
        tuple((item.name, item.type) for item in program.parameters)
        if program is not None
        else tuple(
            (item.name, item.type)
            for item in getattr(computations.get(plan.entry), "parameters", ())
        )
    )
    for name, type_ in parameters:
        types.setdefault(name, []).append(type_)
    return types


def _written(source: PlannedData | PlannedUpstream) -> str:
    """How a data clause names where its value comes from."""
    if isinstance(source, PlannedData):
        return repr(source.written)
    select = "" if source.select is None else f" [select={source.select}]"
    return f"experiment {source.experiment}{select}"


def _labeled(value: object) -> bool:
    """Whether a value is labeled data: an xarray dictionary or a table."""
    return isinstance(value, Mapping) and (
        {"dims", "data"} <= set(value) or "columns" in value
    )


def _host_values(
    plan: ExperimentPlan,
    point: ExperimentPoint,
    data: Mapping[str, _DataValue],
    upstream: Mapping[str, ExactJson],
) -> dict[str, HostValue]:
    clauses: dict[str, PlannedData | PlannedUpstream] = {
        **{item.name: item for item in plan.data},
        **{item.name: item for item in plan.upstreams},
    }
    consumers: dict[str, list[TypeExpr]] | None = None
    values = {}
    for name, value in {**data, **upstream, **_values(plan, point)}.items():
        if name in plan.indexing:
            continue
        source = clauses.get(name)
        if isinstance(source, PlannedData) and source.reader_identity is not None:
            values[name] = cast(HostValue, value)
            continue
        if source is not None:
            # a data file's value is read at the types it fills, and a value
            # that does not read is refused at its data clause
            if consumers is None:
                consumers = _consumer_types(plan)
            registry = declaration_registry(plan.module)
            for type_ in consumers.get(name, ()):
                if _labeled(value) and tensor_shape(type_) is not None:
                    # labeled data is aligned to the type's axes later
                    continue
                try:
                    typed_host_value(registry, type_, value, f"${name}")
                except HostValueError as error:
                    raise ExperimentError(
                        "experiment-data-read",
                        f"cannot bind {name!r} from {_written(source)}: {error}",
                        file=plan.file,
                        line=source.line,
                        column=source.column,
                    ) from error
        if value is None and not plan.preparation:
            continue
        try:
            values[name] = json_value(cast(JsonValue, value))
        except ValueError as error:
            path = f" from {_written(source)}" if source is not None else ""
            raise ExperimentError(
                "experiment-data-read",
                f"cannot bind {name!r}{path}: {error}",
                file=plan.file,
                line=source.line if source is not None else 0,
                column=source.column if source is not None else 0,
            ) from error
    return values


def _carrier(type_: TypeExpr) -> JsonValue:
    for scalar, name in (
        (BOOL, "Bool"),
        (INT, "Int"),
        (REAL, "Real"),
        (STRING, "String"),
    ):
        if scalar == type_:
            return {"family": name}
    if isinstance(type_, RecordType) and type_.row.tail is None:
        return {
            "family": "Record",
            "fields": {field.label: _carrier(field.type) for field in type_.row.fields},
        }
    components = product_components(type_)
    if components is not None:
        return {
            "family": "Product",
            "fields": [_carrier(item) for item in components],
        }
    return {"family": "QIEC"}


def _result_carrier(plan: ExperimentPlan) -> JsonValue:
    if plan.entry_kind == "program":
        entry = next(item for item in plan.module.entries if item.name == plan.entry)
        computation = next(
            item for item in plan.module.computations if item.id == entry.computation
        )
    else:
        computation = next(
            item for item in plan.module.computations if item.name == plan.entry
        )
    return _carrier(computation.type.result)


def _run_outputs(
    plan: ExperimentPlan,
    given: Mapping[str, HostValue],
    cache: FitCache,
    fixed: Mapping[str, JsonValue],
) -> JsonValue:
    """Run one point of a sampling experiment through the run cache.

    Parameters
    ----------
    plan : ExperimentPlan
        The experiment.
    given : Mapping[str, HostValue]
        The entry's inputs at the point, by name.
    cache : FitCache
        The cache the run is stored in and read from.
    fixed : Mapping[str, JsonValue]
        The point's ``fix`` and ``sweep`` values, by name, from which a
        computation's fixed static extents are read.

    Returns
    -------
    JsonValue
        The run's outputs: its key, its result, and its result's schema.

    Raises
    ------
    ExperimentError
        With code ``experiment-method`` if the method does not run an
        entry.
    """
    method = experiment_method(plan.method)
    if method is None or method.build_run is None:
        raise ExperimentError("experiment-method", f"{plan.method} is not a run method")
    settings = method.build_run(plan.option_values())
    point = entry_point(plan.module, plan.entry)
    parameters = [parameter.name for parameter in point.parameters]
    arguments: tuple[HostValue, ...] = ()
    data: dict[str, HostValue] = {}
    sites: dict[str, HostValue] = {}
    statics: tuple[str, ...] = ()
    if point.kind == "computation":
        arguments = tuple(given[name] for name in parameters)
        # an extent the experiment fixes or sweeps; the run reads the
        # others off the arguments they shape
        statics = tuple(
            f"{name}={json.dumps(fixed[name])}"
            for name in point.statics
            if name in fixed
        )
    else:
        data = {name: value for name, value in given.items() if name in parameters}
        sites = {name: value for name, value in given.items() if name not in parameters}
    cached = cache.run(
        plan.module,
        plan.entry,
        arguments,
        data=data,
        sites=sites,
        static_arguments=statics,
        fuel=settings.fuel,
        seed=plan.seed,
        numbers=settings.numbers,
    )
    return {
        "kind": "run",
        "run_key": cached.key,
        "result": _finite(cached.payload),
        "schema": _result_carrier(plan),
    }


def _report_draws(
    plan: ExperimentPlan,
    given: Mapping[str, HostValue],
    draws: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """A fit's reported values at each retained draw.

    The report entry runs on the reference machine once per draw, with the
    program's data and every sample site the draws hold given, so each
    report is the deterministic value the program computes at that draw.

    Parameters
    ----------
    plan : ExperimentPlan
        The fit.
    given : Mapping[str, HostValue]
        The program's parameters by name.
    draws : Mapping[str, torch.Tensor]
        The retained draws, each with leading chain and draw axes.

    Returns
    -------
    dict[str, torch.Tensor]
        Each report's values with the same leading axes; empty when the
        program reports nothing.

    Raises
    ------
    ExperimentError
        With code ``experiment-report`` if the fit kept no draws to read
        the reports at.
    """
    if plan.report_entry is None:
        return {}
    entry = next(item for item in plan.module.entries if item.name == plan.report_entry)
    if not draws:
        raise ExperimentError(
            "experiment-report",
            f"{plan.program} reports values, but the fit kept no draws to read them at",
            file=plan.file,
            line=plan.line,
        )
    names = {parameter.name for parameter in entry.parameters}
    data = {name: value for name, value in given.items() if name in names}
    latent = [
        site.name
        for site in entry.sites
        if site.kind == "sample" and site.name in draws
    ]
    chains, count = next(iter(draws.values())).shape[:2]
    companion = plan.report_entry != plan.entry
    several = len(entry.return_names) > 1
    values: dict[str, list[torch.Tensor]] = {item.name: [] for item in plan.reports}
    for chain in range(chains):
        for position in range(count):
            run = invoke_entry(
                plan.module,
                plan.report_entry,
                data=data,
                sites={name: draws[name][chain, position] for name in latent},
                seed=plan.seed,
            )
            value = run.value
            result, record = (
                cast(tuple[HostValue, RuntimeRecord], value)
                if companion
                else (value, None)
            )
            for item in plan.reports:
                if item.item is None:
                    assert record is not None
                    reported = record.values[record.labels.index(item.name)]
                else:
                    reported = (
                        cast(tuple[HostValue, ...], result)[item.item]
                        if several
                        else result
                    )
                values[item.name].append(
                    torch.as_tensor(host_value(reported), dtype=torch.float64)
                )
    return {
        name: torch.stack(items).reshape(chains, count, *items[0].shape)
        for name, items in values.items()
    }


def _objects(names: tuple[str, ...]) -> str:
    """Name open objects in a refusal.

    Parameters
    ----------
    names : tuple[str, ...]
        The objects.

    Returns
    -------
    str
        ``object 'A'`` or ``objects 'A', 'B'``.
    """
    listed = ", ".join(repr(name) for name in names)
    return f"object {listed}" if len(names) == 1 else f"objects {listed}"


def _mode_diagnostics(mode: PosteriorMode) -> dict[str, JsonValue]:
    """What a mode search reports.

    Parameters
    ----------
    mode : PosteriorMode
        The search's result.

    Returns
    -------
    dict[str, JsonValue]
        The unconstrained position, the objective there, the largest
        gradient entry, the iteration and evaluation counts, why the search
        stopped, and whether the objective included the log-Jacobian.
    """
    return {
        "position": _tensor_json(mode.position),
        "log_density": mode.log_density,
        "gradient_max": mode.gradient_max,
        "iterations": mode.iterations,
        "evaluations": mode.evaluations,
        "termination": mode.termination,
        "jacobian": mode.jacobian,
    }


def _fit_outputs(
    plan: ExperimentPlan,
    given: Mapping[str, HostValue],
    cache: FitCache,
    *,
    lineage: tuple[str, ...],
    refresh: bool,
) -> JsonValue:
    method = experiment_method(plan.method)
    if method is None or method.build_fit is None or plan.model is None:
        raise ExperimentError("experiment-method", f"{plan.method} is not a fit method")
    options = plan.option_values()
    fit_method = method.build_fit(options, plan.seed)
    # File and literal reals enter inference at the default tensor dtype.
    # Treat tensors computed in the reference machine's float64 domain
    # the same way at this boundary.
    data = cast(
        Mapping[str, ExternalValue],
        {
            name: value.to(torch.get_default_dtype())
            if isinstance(value, torch.Tensor) and value.is_floating_point()
            else value
            for name, value in given.items()
        },
    )
    try:
        fit = cache.fit(
            plan.model,
            data,
            method=fit_method,
            seed=plan.seed,
            lineage=lineage,
            refresh=refresh,
            retain=True,
        )
    except UnsizedObjectError as error:
        write = partial(name_writer(plan.model.syntax.spellings), line=error.line)
        raise ExperimentError(
            "experiment-data-read",
            f"no datum of {plan.program} determines the size of the open "
            f"{_objects(tuple(map(write, error.objects)))} it reaches; supply data whose shape or "
            "index range determines it, or replace `FinSet _` with an explicit "
            "size",
            file=plan.file,
            line=plan.program_line,
        ) from error
    if not isinstance(fit, ModelFit):
        raise ExperimentError(
            "experiment-method", f"{plan.method} did not return a posterior fit"
        )
    draws_option = options.get("draws")
    draws = fit.draws(
        num_samples=draws_option if isinstance(draws_option, int) else None,
        seed=plan.seed,
    )
    draws = {**draws, **_report_draws(plan, given, draws)}
    summaries = summary(draws)
    posterior = fit.posterior
    diagnostics: JsonValue = {}
    if isinstance(posterior, MCMCResult):
        diagnostics = {
            "log_densities": _tensor_json(posterior.log_densities),
            "acceptance_rates": _tensor_json(posterior.acceptance_rates),
            "divergence_counts": _tensor_json(posterior.divergence_counts),
            "sample_stats": {
                name: _tensor_json(value)
                for name, value in posterior.sample_stats.items()
            },
            "component_acceptance": {
                name: _tensor_json(value)
                for name, value in posterior.component_acceptance.items()
            },
            "num_warmup": posterior.num_warmup,
            "num_samples": posterior.num_samples,
            "stopped_by": list(posterior.stopped_by),
        }
    elif isinstance(posterior, ModeDraws):
        diagnostics = _mode_diagnostics(posterior.mode)
    elif isinstance(posterior, LaplaceDraws):
        approximation = posterior.approximation
        diagnostics = {
            **_mode_diagnostics(approximation.mode),
            "log_evidence": approximation.log_evidence,
            "covariance": _tensor_json(approximation.covariance),
        }
    elif isinstance(posterior, SMCDraws):
        result = posterior.result
        diagnostics = {
            "log_evidence": result.log_evidence,
            "temperatures": _tensor_json(result.temperatures),
            "ess": _tensor_json(result.ess),
            "acceptance": _tensor_json(result.acceptance),
            "log_evidence_increments": _tensor_json(result.log_evidence_increments),
            "num_particles": result.num_particles,
            "num_evaluations": result.num_evaluations,
        }
    elif isinstance(posterior, ReportsDiagnostics):
        diagnostics = posterior.diagnostics()
    evidence: dict[str, JsonValue] = {}
    for planned in plan.evidence:
        estimator = evidence_estimator(planned.estimator)
        assert estimator is not None
        try:
            estimate = estimator.estimate(fit, planned.option_values(), plan.seed)
        except (EvidenceError, ModeNotFound, LaplaceCurvatureError) as error:
            raise ExperimentError(
                "experiment-evidence",
                f"evidence {planned.estimator}: {error}",
                file=plan.file,
                line=planned.line,
                column=planned.column,
            ) from error
        evidence[planned.estimator] = {
            "log_evidence": estimate.log_evidence,
            "error": estimate.error,
            "diagnostics": cast(JsonValue, dict(estimate.diagnostics)),
        }
    return {
        **({"evidence": evidence} if evidence else {}),
        "kind": "fit",
        "fit_artifact": cache.log[-1].artifact,
        "draw_schema": {
            name: {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "axes": [
                    "chain",
                    "draw",
                    *[f"event_{i}" for i in range(value.ndim - 2)],
                ],
            }
            for name, value in draws.items()
        },
        "diagnostics": diagnostics,
        "draws": {site: _tensor_json(tensor) for site, tensor in draws.items()},
        "summary": {
            site: {
                "mean": _tensor_json(item.mean),
                "sd": _tensor_json(item.sd),
                "r_hat": _tensor_json(item.r_hat),
                "ess_bulk": _tensor_json(item.ess_bulk),
                "ess_tail": _tensor_json(item.ess_tail),
                "mcse_mean": _tensor_json(item.mcse_mean),
                "mcse_sd": _tensor_json(item.mcse_sd),
            }
            for site, item in summaries.items()
        },
    }


def _portable_inputs(plan: ExperimentPlan) -> dict[str, JsonValue]:
    """Pin local source and data bytes with a codec available to offline readers."""
    module = Path(plan.file).resolve()
    stdlib = Path(__file__).resolve().parents[1] / "stdlib"
    pins = {}
    for source in plan.sources:
        path = Path(source.path).resolve()
        if path.is_relative_to(stdlib):
            continue
        payload = path.read_bytes()
        if content_digest(payload) != source.digest:
            raise ExperimentError(
                "evidence-stale",
                f"checked source {path} changed during planning",
                file=plan.file,
                line=plan.line,
            )
        pins[relpath(path, module.parent)] = (
            {"codec": "qvr-literate-code/v1", "digest": literate_code_digest(payload)}
            if path.name.endswith(".qvr.md")
            else sha256(payload).hexdigest()
        )
    for item in plan.data:
        if item.dependency:
            read_planned_bytes(plan.file, item)
            for path in dependency_files(
                plan.file,
                item.name,
                item.dependency,
                line=item.line,
                column=item.column,
            ):
                pins[relpath(path, module.parent)] = sha256(
                    path.read_bytes()
                ).hexdigest()
            continue
        _, payload = read_planned_bytes(plan.file, item)
        pins[relpath(item.path, module.parent)] = sha256(payload).hexdigest()
    return pins


def _record(
    plan: ExperimentPlan,
    point: ExperimentPoint,
    engine: str,
    outputs: JsonValue,
    started: datetime,
    ended: datetime,
    log: list[str],
    preparation: list[PreparationRun],
    portable_inputs: dict[str, JsonValue],
    upstream: list[JsonValue],
) -> JsonValue:
    base = Path(plan.file).resolve().parent
    return {
        "format": RECORD_FORMAT,
        "attempt": uuid4().hex,
        "experiment": plan.name,
        "module": plan.root,
        "file": Path(plan.file).name,
        "hash": point.hash,
        "experiment_hash": plan.hash,
        "point": {
            "index": list(point.index),
            "values": {item.name: json.loads(item.value) for item in point.sweep},
        },
        "engine": engine,
        "quivers": __version__,
        "inputs": {
            "program": plan.program,
            "entry": plan.entry,
            "entry_kind": plan.entry_kind,
            "entry_hash": plan.entry_hash,
            "portable_files": portable_inputs,
            "data": [
                {
                    "name": item.name,
                    "path": item.written
                    if not item.dependency
                    else _relative(item.path, base),
                    **({"dependency": item.dependency} if item.dependency else {}),
                    "algorithm": item.pin.algorithm if item.pin else "",
                    "digest": item.pin.digest if item.pin else "",
                    **(
                        {"reader": item.reader_identity}
                        if item.reader_identity is not None
                        else {}
                    ),
                }
                for item in plan.data
            ],
            **({"upstream": upstream} if upstream else {}),
            "values": _values(plan, point),
            **(
                {
                    "preparation": [
                        {
                            "entry": run.entry,
                            "key": run.key,
                            "reused": run.reused,
                            "computation": stage.digest,
                            "arguments": list(stage.arguments),
                            "outputs": [stage.source.binder.name],
                        }
                        for stage, run in zip(
                            plan.preparation, preparation, strict=True
                        )
                    ]
                }
                if preparation
                else {}
            ),
            "method": plan.method,
            "options": {item.name: json.loads(item.value) for item in plan.options},
            "seed": plan.seed,
            "links": {link.hole: link.module for link in plan.links},
            "handlers": list(plan.handlers),
            "sources": [
                {
                    "path": _relative(item.path, base),
                    "module": item.module,
                    "digest": item.digest,
                    "swhid": item.swhid,
                }
                for item in plan.sources
            ],
        },
        "outputs": outputs,
        "log": list(log),
        "started": started.isoformat(timespec="seconds"),
        "ended": ended.isoformat(timespec="seconds"),
    }


def _store(store: ArtifactStore | None, plan: ExperimentPlan) -> ArtifactStore:
    return store if store is not None else ArtifactStore.for_project(Path(plan.file))


def stored_records(
    plan: ExperimentPlan,
    *,
    store: ArtifactStore | None = None,
    engine: str | None = None,
) -> tuple[PointRun | None, ...]:
    """The stored records of an experiment's points, without running any.

    Parameters
    ----------
    plan : ExperimentPlan
        The experiment.
    store : ArtifactStore | None
        Where records are kept; the project's store when None.
    engine : str | None
        The engine identity; `engine_identity` when None.

    Returns
    -------
    tuple[PointRun | None, ...]
        One entry per point, None for a point with no stored record.

    Raises
    ------
    StoreError
        If a stored record is corrupt.
    """
    artifacts = _store(store, plan)
    identity = engine_identity() if engine is None else engine
    found: list[PointRun | None] = []
    for point in plan.points:
        key = record_key(point.hash, identity)
        stored = artifacts.get(RECORD_NAMESPACE, key)
        found.append(
            None
            if stored is None
            else PointRun(point=point, key=key, hit=True, record=json.loads(stored))
        )
    return tuple(found)


def run_experiment(
    plan: ExperimentPlan,
    *,
    store: ArtifactStore | None = None,
    engine: str | None = None,
    rerun: bool = False,
    refresh_fit: bool = False,
    resume: str | None = None,
    stop_after: int | None = None,
) -> tuple[PointRun, ...]:
    """Run every point of an experiment, reusing stored records.

    Parameters
    ----------
    plan : ExperimentPlan
        The experiment.
    store : ArtifactStore | None
        Where records are kept; the project's store when None.
    engine : str | None
        The engine identity; `engine_identity` when None.
    rerun : bool
        Compute every point even when its record is stored, and replace the
        record, still allowing reuse of the full fit.
    refresh_fit : bool
        Bypass the point and fit cache, reusing compatible preparation.
    resume : str | None
        A checkpoint digest for a single learning point.
    stop_after : int | None
        Cumulative update budget for a partial learning run.

    Returns
    -------
    tuple[PointRun, ...]
        One record per point, in sweep order.

    Raises
    ------
    ExperimentError
        If a data file does not match its pin or cannot be read.
    ExecutionFailure
        If a run fails on the reference machine.
    FitCacheError
        If a run or fit has no content identity.
    StoreError
        If a stored record is corrupt.
    """
    artifacts = _store(store, plan)
    identity = engine_identity() if engine is None else engine
    if (resume is not None or stop_after is not None) and plan.kind != "learn":
        raise ExperimentError(
            "experiment-method", "resume and stop-after require infer learn"
        )
    if resume is not None and len(plan.points) != 1:
        raise ExperimentError(
            "experiment-method", "resume requires a single learning point"
        )
    if refresh_fit and plan.kind == "run":
        raise ExperimentError(
            "experiment-method", "fit refresh requires a fit or learning experiment"
        )
    data = read_data(plan)
    # the files of the experiments this one reads are checked against their
    # pins too, since a stored record of this one stands on them
    for file, item in {
        (item.path, item.line, item.column): (file, item)
        for source in plan.upstream_plans
        for file, item in read_files(source)
    }.values():
        read_planned_bytes(file, item)
    provenance = {
        item.name: tagged_digest(
            "experiment-data-input",
            [item.reader_identity or item.reader, item.pin.algorithm, item.pin.digest],
        )
        for item in plan.data
        if item.pin is not None
    }
    checked_inputs = frozenset(
        item.name for item in plan.data if item.reader_identity is not None
    )
    target_names = (
        {parameter.name for parameter in plan.model.schema.entry.parameters}
        if plan.model is not None
        else None
    )
    if plan.preparation and target_names is None:
        entry = entry_point(plan.module, plan.entry)
        target_names = {parameter.name for parameter in entry.parameters} | set(
            entry.sites
        )
    cache = FitCache(artifacts, engine=identity)
    runs: list[PointRun] = []
    portable_inputs = None
    upstream_runs: list[tuple[PointRun, ...]] | None = None
    for position, point in enumerate(plan.points):
        key = record_key(point.hash, identity)
        stored = (
            None
            if rerun or refresh_fit or resume is not None or stop_after is not None
            else artifacts.get(RECORD_NAMESPACE, key)
        )
        if stored is not None:
            record = json.loads(stored)
            retain_run(artifacts, record)
            runs.append(PointRun(point=point, key=key, hit=True, record=record))
            continue
        if portable_inputs is None:
            portable_inputs = _portable_inputs(plan)
        if upstream_runs is None:
            # an upstream experiment runs only when a point needs it, reusing
            # its stored records
            upstream_runs = [
                run_experiment(source, store=artifacts, engine=identity)
                for source in plan.upstream_plans
            ]
        read = [
            (item, source, upstream_run[item.points[position]])
            for item, source, upstream_run in zip(
                plan.upstreams, plan.upstream_plans, upstream_runs, strict=True
            )
        ]
        given = _host_values(
            plan,
            point,
            data,
            {
                item.name: _upstream_value(plan, item, source, run.record)
                for item, source, run in read
            },
        )
        started = datetime.now(UTC)
        clock = time.perf_counter()
        before = len(cache.log)
        preparation: list[PreparationRun] = []
        scope: Mapping[str, HostValue] = given
        if plan.preparation:
            assert target_names is not None
            prepared, preparation = prepare_values(
                plan.module,
                plan.file,
                plan.preparation,
                given,
                provenance,
                artifacts,
                identity,
                checked_inputs=checked_inputs,
            )
            scope = prepared
            given = {
                name: value for name, value in prepared.items() if name in target_names
            }
        lineage = (
            *(provenance[name] for name in sorted(checked_inputs)),
            *(run.key for run in preparation),
        )
        learning_log: list[str] = []
        complete = True
        if plan.kind == "learn":
            checked = check_qvr_plan(plan, given, artifacts, identity)
            try:
                outputs, hit = run_plan(
                    checked,
                    artifacts,
                    engine=identity,
                    refresh=refresh_fit,
                    resume=resume,
                    stop_after=stop_after,
                    lineage=(
                        *(
                            provenance[name]
                            for name in sorted(set(provenance) - checked_inputs)
                        ),
                        *lineage,
                    ),
                )
            except ValueError as error:
                raise ExperimentError(
                    "experiment-learning", str(error), file=plan.file, line=plan.line
                ) from error
            learning_log.append(
                f"learn {outputs['key']}: {'reused' if hit else 'computed'}"
            )
            complete = outputs["complete"] is True
        elif plan.kind == "fit":
            outputs = _fit_outputs(
                plan, given, cache, lineage=lineage, refresh=refresh_fit
            )
        else:
            outputs = _run_outputs(plan, given, cache, _values(plan, point))
        if plan.nulls:
            if not isinstance(outputs, dict):
                raise ExperimentError(
                    "experiment-null", f"{plan.method} records no outputs a null joins"
                )
            nulls_clock = time.perf_counter()
            nulls: dict[str, JsonValue] = {
                item.source.name: run_null(plan.module, item, scope)
                for item in plan.nulls
            }
            outputs["nulls"] = nulls
            nulls_log = f"nulls took {time.perf_counter() - nulls_clock:.3f} s"
        else:
            nulls_log = ""
        ended = datetime.now(UTC)
        log = [
            *learning_log,
            *(
                f"let {run.key}: {'reused' if run.reused else 'computed'}"
                for run in preparation
            ),
            *(
                f"{event.kind} {event.key}: {'reused' if event.hit else 'computed'}"
                for event in cache.log[before:]
            ),
        ]
        log.append(f"{plan.method} took {time.perf_counter() - clock:.3f} s")
        if nulls_log:
            log.append(nulls_log)
        record = _record(
            plan,
            point,
            identity,
            outputs,
            started,
            ended,
            log,
            preparation,
            portable_inputs,
            [
                {
                    "name": item.name,
                    "module": item.module,
                    "experiment": item.experiment,
                    "select": item.select,
                    "hash": run.point.hash,
                    "record": run.key,
                }
                for item, _, run in read
            ],
        )
        retain_run(artifacts, record)
        if complete:
            artifacts.put(
                RECORD_NAMESPACE,
                key,
                json.dumps(record, sort_keys=True, allow_nan=False).encode("utf-8"),
                label=f"experiment {plan.name} {point.label}".rstrip(),
            )
        runs.append(
            PointRun(
                point=point,
                key=key,
                hit=False,
                record=record,
                upstream=tuple(run for _, _, run in read),
            )
        )
    return tuple(runs)


__all__ = [
    "PointRun",
    "RECORD_FORMAT",
    "RECORD_NAMESPACE",
    "read_data",
    "record_key",
    "run_experiment",
    "stored_records",
]
