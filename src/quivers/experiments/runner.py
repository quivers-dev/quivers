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
refused rather than silently answered from the store.

A record holds the experiment's inputs (entry, content hashes, data
digests, values, method, seed, links, handlers, and the source files with
their Software Heritage identifiers) and its outputs: for a run, the value
and the trace; for a fit, the posterior draws and their summaries.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import didactic.api as dx
import torch

from quivers import __version__
from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.diagnostics.convergence import summary
from quivers.experiments.data import checked_data_reader, read_pinned, read_pinned_bytes
from quivers.experiments.errors import ExperimentError
from quivers.experiments._lockfile import update_command
from quivers.experiments.methods import experiment_method
from quivers.experiments.plan import ExperimentPlan, ExperimentPoint, PlannedData
from quivers.experiments._preparation import PreparationRun, prepare_values
from quivers.incremental.engine import engine_identity
from quivers.incremental.fits import ExternalValue, FitCache
from quivers.incremental.store import ArtifactStore
from quivers.modeling.model import ModelFit
from quivers.qiec.content_hash import tagged_digest
from quivers.qiec.entries import HostValue, entry_point, json_value
from quivers.qiec.serialization import JsonValue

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
    """

    point: ExperimentPoint
    key: str
    hit: bool
    record: JsonValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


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
    path = Path(item.path)
    remedy = None if item.inline_pin else f"run {update_command(plan.file, plan.name)}"
    if item.reader_identity is None:
        _, json_data = read_pinned(
            path,
            item.pin,
            origin=plan.file,
            line=item.line,
            column=item.column,
            remedy=remedy,
        )
        return json_data
    digest, payload = read_pinned_bytes(
        path,
        item.pin,
        origin=plan.file,
        line=item.line,
        column=item.column,
        remedy=remedy,
    )
    try:
        reader = checked_data_reader(path)
        if reader is None or reader.identity() != item.reader_identity:
            raise ValueError("the typed reader or its schema changed after planning")
        return reader.decode(payload, digest, plan.module)
    except (OSError, ValueError) as error:
        raise ExperimentError(
            "experiment-data-read",
            f"data file {path} does not read: {error}",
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


def _host_values(
    plan: ExperimentPlan, point: ExperimentPoint, data: Mapping[str, _DataValue]
) -> dict[str, HostValue]:
    clauses = {item.name: item for item in plan.data}
    values = {}
    for name, value in {**data, **_values(plan, point)}.items():
        source = clauses.get(name)
        if source is not None and source.reader_identity is not None:
            values[name] = cast(HostValue, value)
            continue
        if value is None and not plan.preparation:
            continue
        try:
            values[name] = json_value(cast(JsonValue, value))
        except ValueError as error:
            path = f" from {source.written!r}" if source is not None else ""
            raise ExperimentError(
                "experiment-data-read",
                f"cannot bind {name!r}{path}: {error}",
                file=plan.file,
                line=source.line if source is not None else 0,
                column=source.column if source is not None else 0,
            ) from error
    return values


def _run_outputs(
    plan: ExperimentPlan,
    given: Mapping[str, HostValue],
    cache: FitCache,
) -> JsonValue:
    method = experiment_method(plan.method)
    if method is None or method.build_run is None:
        raise ExperimentError("experiment-method", f"{plan.method} is not a run method")
    settings = method.build_run(plan.option_values())
    point = entry_point(plan.module, plan.entry)
    parameters = [parameter.name for parameter in point.parameters]
    arguments: tuple[HostValue, ...] = ()
    data: dict[str, HostValue] = {}
    sites: dict[str, HostValue] = {}
    if point.kind == "computation":
        arguments = tuple(given[name] for name in parameters)
    else:
        data = {name: value for name, value in given.items() if name in parameters}
        sites = {name: value for name, value in given.items() if name not in parameters}
    cached = cache.run(
        plan.module,
        plan.entry,
        arguments,
        data=data,
        sites=sites,
        fuel=settings.fuel,
        seed=plan.seed,
        numbers=settings.numbers,
    )
    return {"kind": "run", "run_key": cached.key, "result": _finite(cached.payload)}


def _fit_outputs(
    plan: ExperimentPlan,
    given: Mapping[str, HostValue],
    cache: FitCache,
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
    fit = cache.fit(plan.model, data, method=fit_method, seed=plan.seed)
    if not isinstance(fit, ModelFit):
        raise ExperimentError(
            "experiment-method", f"{plan.method} did not return a posterior fit"
        )
    draws_option = options.get("draws")
    draws = fit.draws(
        num_samples=draws_option if isinstance(draws_option, int) else None,
        seed=plan.seed,
    )
    summaries = summary(draws)
    return {
        "kind": "fit",
        "draws": {site: _tensor_json(tensor) for site, tensor in draws.items()},
        "summary": {
            site: {
                "mean": _tensor_json(item.mean),
                "sd": _tensor_json(item.sd),
                "r_hat": _tensor_json(item.r_hat),
                "ess_bulk": _tensor_json(item.ess_bulk),
                "ess_tail": _tensor_json(item.ess_tail),
            }
            for site, item in summaries.items()
        },
    }


def _record(
    plan: ExperimentPlan,
    point: ExperimentPoint,
    engine: str,
    outputs: JsonValue,
    started: datetime,
    ended: datetime,
    log: list[str],
    preparation: list[PreparationRun],
) -> JsonValue:
    base = Path(plan.file).resolve().parent
    return {
        "format": RECORD_FORMAT,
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
            "data": [
                {
                    "name": item.name,
                    "path": item.written,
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
        record.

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
    data = read_data(plan)
    provenance = {
        item.name: tagged_digest(
            "experiment-data-input",
            [item.reader, item.pin.algorithm, item.pin.digest],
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
    for point in plan.points:
        key = record_key(point.hash, identity)
        stored = None if rerun else artifacts.get(RECORD_NAMESPACE, key)
        if stored is not None:
            runs.append(
                PointRun(point=point, key=key, hit=True, record=json.loads(stored))
            )
            continue
        given = _host_values(plan, point, data)
        started = datetime.now(UTC)
        clock = time.perf_counter()
        before = len(cache.log)
        preparation: list[PreparationRun] = []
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
            given = {
                name: value for name, value in prepared.items() if name in target_names
            }
        outputs = (
            _run_outputs(plan, given, cache)
            if plan.kind == "run"
            else _fit_outputs(plan, given, cache)
        )
        ended = datetime.now(UTC)
        log = [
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
        record = _record(
            plan, point, identity, outputs, started, ended, log, preparation
        )
        artifacts.put(
            RECORD_NAMESPACE,
            key,
            json.dumps(record, sort_keys=True, allow_nan=False).encode("utf-8"),
            label=f"experiment {plan.name} {point.label}".rstrip(),
        )
        runs.append(PointRun(point=point, key=key, hit=False, record=record))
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
