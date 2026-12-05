"""Checked computation stages that prepare inputs for an experiment."""

from __future__ import annotations

from io import BytesIO
import pickle
from collections.abc import Mapping
from typing import cast

import didactic.api as dx
import torch

from quivers.dsl.ast_nodes.experiments import ExperimentPreparation
from quivers.experiments.errors import ExperimentError
from quivers.incremental.fits import FitCacheError, value_digest
from quivers.modeling._artifact_codec import _Codec
from quivers.incremental.store import ArtifactStore, StoreError
from quivers.qiec.axes import named_dimensions, tensor_axes
from quivers.qiec.axis_data import ModuleDeclarations, align_value
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.content_hash import ModuleContent, tagged_digest
from quivers.qiec.entries import HostValue, invoke_entry, json_value
from quivers.qiec.evaluator import RuntimeRecord
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.module import QiecModule
from quivers.qiec.numbers import NumberDomain, machine_value
from quivers.qiec.serialization import JsonValue
from quivers.qiec.types import RecordType, TypeExpr, render_static

PREPARATION_NAMESPACE = "experiment-preparation"


class PlannedPreparation(dx.Model):
    """One checked stage, with its declared outputs and content digest."""

    source: ExperimentPreparation
    fields: tuple[str, ...]
    digest: str


def _error(file: str, step: ExperimentPreparation, message: str) -> ExperimentError:
    return ExperimentError(
        "experiment-prepare", message, file=file, line=step.line, column=step.col
    )


def plan_preparation(
    module: QiecModule,
    file: str,
    preparation: tuple[ExperimentPreparation, ...],
    inputs: set[str],
    parameters: Mapping[str, TypeExpr],
) -> tuple[PlannedPreparation, ...]:
    """Check the flow of named values through pure record-producing stages."""
    if not preparation:
        return ()
    computations = {item.name: item for item in module.computations}
    programs = {entry.computation for entry in module.entries}
    content = ModuleContent(module)
    bindings: dict[str, TypeExpr | None] = {
        name: parameters.get(name) for name in inputs
    }
    stages = []
    produced: dict[str, ExperimentPreparation] = {}
    used = set(parameters)
    for step in preparation:
        computation = computations.get(step.entry)
        if computation is None or computation.id in programs:
            raise _error(file, step, f"{step.entry} must name a define computation")
        effects = computation.type.effects
        if computation.telescope or effects.entries or effects.tail is not None:
            raise _error(
                file,
                step,
                f"{step.entry} must have no static parameters and a closed empty effect row",
            )
        result = computation.type.result
        if not isinstance(result, RecordType) or not result.row.closed:
            raise _error(file, step, f"{step.entry} must return a closed record")
        if len(step.arguments) != len(computation.parameters):
            raise _error(
                file,
                step,
                f"{step.entry} takes {len(computation.parameters)} preparation arguments",
            )
        for name, parameter in zip(step.arguments, computation.parameters, strict=True):
            if name not in bindings:
                raise _error(file, step, f"preparation input {name!r} is unavailable")
            previous = bindings[name]
            if previous is not None and previous != parameter.type:
                raise _error(
                    file,
                    step,
                    f"{name} has type {render_static(previous)}; "
                    f"{step.entry} expects {render_static(parameter.type)}",
                )
            bindings[name] = parameter.type
            used.add(name)
        fields = []
        for field in result.row.fields:
            name = field.label
            if name in bindings:
                raise _error(
                    file, step, f"preparation would overwrite the binding {name!r}"
                )
            expected = parameters.get(name)
            if expected is not None and expected != field.type:
                raise _error(
                    file,
                    step,
                    f"prepared {name} has type {render_static(field.type)}; "
                    f"the program expects {render_static(expected)}",
                )
            bindings[name] = field.type
            produced[name] = step
            fields.append(name)
        stages.append(
            PlannedPreparation(
                source=step,
                fields=tuple(fields),
                digest=content.hashes.declaration("computation", step.entry).hash,
            )
        )
    for name, step in produced.items():
        if name not in used:
            raise _error(file, step, f"prepared field {name!r} is unused")
    return tuple(stages)


def _record_argument(
    value: HostValue, type_: TypeExpr, declarations: ModuleDeclarations, name: str
) -> HostValue:
    if (
        isinstance(type_, RecordType)
        and type_.row.closed
        and isinstance(value, Mapping)
    ):
        fields = type_.row.fields
        labels = tuple(field.label for field in fields)
        if set(value) == set(labels):
            return RuntimeRecord(
                labels=labels,
                values=tuple(
                    machine_value(
                        field.type,
                        align_value(
                            _record_argument(
                                value[field.label],
                                field.type,
                                declarations,
                                f"{name}.{field.label}",
                            ),
                            field.type,
                            declarations,
                            name=f"{name}.{field.label}",
                        ),
                        NumberDomain(),
                    )
                    for field in fields
                ),
            )
    return value


def _prepared_argument(
    value: HostValue, type_: TypeExpr, declarations: ModuleDeclarations
) -> HostValue:
    shape = tensor_shape(type_)
    if shape is None or not named_dimensions(tuple(shape[1])):
        return value
    axes = tensor_axes(tuple(shape[1]), declarations)
    return {
        "dims": tuple(axis.name for axis in axes),
        "coords": {axis.name: axis.coordinates for axis in axes},
        "data": json_value(cast(JsonValue, value.tolist()))
        if isinstance(value, torch.Tensor)
        else value,
    }


def _pack(record: RuntimeRecord) -> bytes:
    codec = _Codec()
    encoded = codec.encode(record)
    buffer = BytesIO()
    torch.save((encoded, codec.tensors), buffer)
    return buffer.getvalue()


def _unpack(data: bytes) -> RuntimeRecord:
    encoded, tensors = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    return cast(RuntimeRecord, _Codec(tensors=tensors).decode(encoded))


class PreparationRun(dx.Model):
    """Provenance of one preparation stage in an experiment record."""

    entry: str
    key: str
    reused: bool


def prepare_values(
    module: QiecModule,
    file: str,
    stages: tuple[PlannedPreparation, ...],
    inputs: Mapping[str, HostValue],
    provenance: Mapping[str, str],
    artifacts: ArtifactStore,
    engine: str,
) -> tuple[dict[str, HostValue], list[PreparationRun]]:
    """Evaluate each stage or reuse its checked record from the artifact store."""
    values = dict(inputs)
    identities = dict(provenance)
    computations = {item.name: item for item in module.computations}
    declarations = ModuleDeclarations(module)
    runs = []
    for stage in stages:
        step = stage.source
        computation = computations[step.entry]
        try:
            arguments = tuple(
                _record_argument(values[name], parameter.type, declarations, name)
                for name, parameter in zip(
                    step.arguments, computation.parameters, strict=True
                )
            )
            key = tagged_digest(
                "experiment-preparation",
                [
                    engine,
                    stage.digest,
                    [value_digest(argument) for argument in arguments],
                    [identities.get(name) for name in step.arguments],
                ],
            )
        except (FitCacheError, ValueError) as error:
            raise _error(file, step, str(error)) from error
        cached = artifacts.get(PREPARATION_NAMESPACE, key)
        if cached is None:
            try:
                result = invoke_entry(module, step.entry, arguments)
                record = result.value
                if (
                    not isinstance(record, RuntimeRecord)
                    or record.labels != stage.fields
                ):
                    raise ValueError(
                        "the result disagrees with the checked record fields"
                    )
                payload = _pack(record)
            except (ExecutionFailure, TypeError, ValueError) as error:
                raise _error(file, step, str(error)) from error
            artifacts.put(
                PREPARATION_NAMESPACE, key, payload, label=f"prepare {step.entry}"
            )
        else:
            try:
                record = _unpack(cached)
                if (
                    not isinstance(record, RuntimeRecord)
                    or record.labels != stage.fields
                ):
                    raise ValueError(
                        "the artifact disagrees with the checked record fields"
                    )
            except (
                EOFError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
                pickle.UnpicklingError,
            ) as error:
                raise StoreError(
                    f"invalid preparation artifact {key}: {error}"
                ) from error
        result_type = computation.type.result
        assert isinstance(result_type, RecordType)
        for field, value in zip(result_type.row.fields, record.values, strict=True):
            values[field.label] = _prepared_argument(
                cast(HostValue, value), field.type, declarations
            )
            identities[field.label] = key
        runs.append(
            PreparationRun(entry=step.entry, key=key, reused=cached is not None)
        )
    return values, runs
