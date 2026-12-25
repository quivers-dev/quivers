"""Checked computation stages that prepare inputs for an experiment."""

from __future__ import annotations

from io import BytesIO
import json
import pickle
from collections.abc import Mapping
from typing import cast

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_VALUE, ValueModel

from quivers.dsl.modules.elaborate import written_message, written_refusal
from quivers.dsl.ast_nodes import (
    Module,
    QiecCallComputation,
    QiecLocalBinding,
    QiecReturnComputation,
)
from quivers.dsl.ast_nodes.experiments import (
    ExperimentBinding,
    ExperimentDecl,
    ExperimentNull,
)
from quivers.dsl._row_elaboration import match_static
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.term_elaboration import checked_elaborator
from quivers.dsl.row_inference import InferenceError, _Inference
from quivers.experiments._dependencies import content_path
from quivers.experiments.data import checked_data_reader
from quivers.experiments._nulls import PlannedNull, lower_nulls
from quivers.experiments.errors import ExperimentError
from quivers.incremental.fits import FitCacheError, value_digest
from quivers.modeling._artifact_codec import _Codec
from quivers.incremental.store import ArtifactStore, StoreError
from quivers.qiec.axes import named_dimensions, tensor_axes
from quivers.qiec.axis_data import ModuleDeclarations, align_value
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.content_hash import CoreJson, ModuleContent, tagged_digest
from quivers.qiec.checking import CheckContext, KernelError, infer_computation
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.elimination import free_locals, nodes
from quivers.qiec.entries import HostValue, aligned_arguments, json_value
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.terms import Local
from quivers.qiec.evaluator import RuntimeRecord
from quivers.qiec.execution import (
    ExecutionFailure,
    RuntimeConfiguration,
    RuntimeSelection,
    run_named,
)
from quivers.qiec.module import (
    NamedComputation,
    QiecModule,
    reached_handlers,
)
from quivers.qiec.numbers import NumberDomain, machine_value
from quivers.qiec.program_runtime import foreign_handler_configuration
from quivers.qiec.serialization import JsonValue
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    STRING,
    FunctionType,
    RecordType,
    StaticArgument,
    TypeExpr,
    product_type,
    render_static,
)

PREPARATION_NAMESPACE = "experiment-preparation"


class PlannedPreparation(dx.Model):
    """One checked experiment binding and the free inputs of its RHS."""

    source: ExperimentBinding
    arguments: tuple[str, ...]
    entry: str
    digest: str


def _null_error(file: str, step: ExperimentBinding, message: str) -> ExperimentError:
    return ExperimentError(
        "experiment-null", message, file=file, line=step.line, column=step.col
    )


def _error(file: str, step: ExperimentBinding, message: str) -> ExperimentError:
    return ExperimentError(
        "experiment-binding", message, file=file, line=step.line, column=step.col
    )


def _literal_type(values: tuple[str, ...]) -> TypeExpr | None:
    types = {type(json.loads(value)) for value in values}
    if len(types) != 1:
        return None
    return {bool: BOOL, int: INT, float: REAL, str: STRING}.get(next(iter(types)))


class _Bindings:
    """Elaborate experiment expressions against the checked module."""

    def __init__(self, source: Module, module: QiecModule, file: str) -> None:
        self.lowerer = checked_elaborator(module, source, file)
        self.file = file

    def input_types(
        self,
        bindings: tuple[ExperimentBinding, ...],
        inputs: set[str],
        parameters: Mapping[str, TypeExpr],
        literals: Mapping[str, tuple[str, ...]],
        annotations: Mapping[str, TypeExpr],
        source_types: Mapping[str, TypeExpr],
    ) -> dict[str, TypeExpr]:
        """Find the types of external inputs from their uses and literal values."""
        inference = _Inference()
        initial = {
            name: source_types.get(name)
            or parameters.get(name)
            or inference.fresh("type")
            for name in inputs
        }
        env = dict(initial)
        functions = {
            name: FunctionType(
                parameter=signature.parameters[0]
                if len(signature.parameters) == 1
                else product_type(*signature.parameters),
                result=signature.result,
                effects=EMPTY_ROW,
            )
            for name, signature in self.lowerer.computation_signatures.items()
            if signature.parameters and not signature.telescope
        }

        def closed(t: TypeExpr) -> bool:
            return not any(inference.is_meta(term) for term in nodes(t))

        for step in bindings:
            name = step.binder.name
            wanted = (
                annotations.get(name) or parameters.get(name) or inference.fresh("type")
            )
            rhs = step.rhs
            snapshot = (
                dict(inference.solution),
                {key: set(value) for key, value in inference.lacks.items()},
                list(inference.predicates),
            )
            try:
                type_var = inference.fresh("type")
                # The same inference pass handles values, and first-order
                # computation signatures provide the argument constraints.
                expressions = {
                    **functions,
                    "select": FunctionType(
                        parameter=product_type(BOOL, type_var, type_var),
                        result=type_var,
                        effects=EMPTY_ROW,
                    ),
                    **env,
                }
                if isinstance(rhs, QiecReturnComputation):
                    result = inference.infer(rhs.value, expressions)
                    inference.unify(wanted, result, rhs)
                elif isinstance(rhs, QiecCallComputation) and not rhs.static_arguments:
                    signature = self.lowerer.computation_signatures.get(rhs.callee)
                    if signature is not None and not signature.telescope:
                        for argument, expected in zip(
                            rhs.arguments, signature.parameters
                        ):
                            # A parameter describes the argument independently
                            # of the result type.
                            given = inference.infer(argument, expressions)
                            inference.unify(expected, given, argument)
                        inference.unify(wanted, signature.result, rhs)
            except InferenceError:
                # The ordinary lowerer checks the RHS with the closed types
                # that its other uses establish.
                inference.solution, inference.lacks, inference.predicates = snapshot
            env[name] = wanted

        known = {}
        for name, type_ in initial.items():
            inferred = inference.resolve(type_)
            if closed(inferred):
                known[name] = inferred
                continue
            literal = _literal_type(literals.get(name, ()))
            if literal is not None:
                known[name] = literal
        return known

    def lower(
        self,
        step: ExperimentBinding,
        types: Mapping[str, TypeExpr],
        expected: TypeExpr | None,
        entry: str,
    ) -> NamedComputation:
        path = ("experiment", entry, "binding")
        context = CheckContext(
            locals=tuple(Local(name=name, type=type_) for name, type_ in types.items())
        )
        lowerer = self.lowerer
        with lowerer._expect_result(expected):
            body = lowerer._lower_computation(step.rhs, (), context, path)
        actual = infer_computation(body, lowerer.registry, context)
        if actual.effects != EMPTY_ROW:
            raise _error(
                self.file,
                step,
                "an experiment binding requires a closed empty effect row",
            )
        if expected is not None and actual.result != expected:
            raise _error(
                self.file,
                step,
                f"{step.binder.name} has type {render_static(actual.result)}, "
                f"expected {render_static(expected)}",
            )
        return NamedComputation(
            id=ComputationId.owned(
                lowerer.source.module_name, entry, "experiment-binding", entry
            ),
            name=entry,
            telescope=(),
            parameters=free_locals(body),
            body=body,
            type=actual,
            origin=lowerer._origin(step, path, "computation"),
        )


class ExperimentScope(ValueModel):
    """The checked computations an experiment adds to its module.

    Parameters
    ----------
    module : QiecModule
        The module with one computation per let clause and four per null
        clause.
    stages : tuple[PlannedPreparation, ...]
        The let clauses' stages, in order.
    nulls : tuple[PlannedNull, ...]
        The null clauses' plans, in order.
    """

    module: QiecModule = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    stages: tuple[PlannedPreparation, ...] = ()
    nulls: tuple[PlannedNull, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


def check_experiment_bindings(
    module: QiecModule,
    syntax: Module,
    file: str,
    experiment: ExperimentDecl,
    *,
    entry: str | None = None,
    upstream_types: Mapping[str, TypeExpr] | None = None,
) -> tuple[QiecModule, tuple[PlannedPreparation, ...]]:
    """Check the experiment's let and null clauses, returning the lets' stages.

    Parameters
    ----------
    module : QiecModule
        The checked module the entry runs in.
    syntax : Module
        The module's syntax, which the clauses' expressions are read in.
    file : str
        The file declaring the experiment, for diagnostics.
    experiment : ExperimentDecl
        The experiment.
    entry : str | None
        The entry it runs, when it is not the ``program`` clause's.
    upstream_types : Mapping[str, TypeExpr] | None
        The checked type of each value an upstream data clause binds.

    Returns
    -------
    tuple[QiecModule, tuple[PlannedPreparation, ...]]
        The module with the clauses' computations, and the lets' stages.

    Raises
    ------
    ExperimentError
        As `check_experiment_scope` raises.
    """
    scope = check_experiment_scope(
        module,
        syntax,
        file,
        experiment,
        entry=entry,
        upstream_types=upstream_types,
    )
    return scope.module, scope.stages


def check_experiment_scope(
    module: QiecModule,
    syntax: Module,
    file: str,
    experiment: ExperimentDecl,
    *,
    entry: str | None = None,
    upstream_types: Mapping[str, TypeExpr] | None = None,
) -> ExperimentScope:
    """Check the experiment's let and null clauses using declarations and literals only.

    Parameters
    ----------
    module : QiecModule
        The checked module the entry runs in.
    syntax : Module
        The module's syntax, which the clauses' expressions are read in.
    file : str
        The file declaring the experiment, for diagnostics.
    experiment : ExperimentDecl
        The experiment.
    entry : str | None
        The entry it runs, when it is not the ``program`` clause's (the
        computation installing its handlers).
    upstream_types : Mapping[str, TypeExpr] | None
        The checked type of each value an upstream data clause binds from
        a run; a projection of a fit has none and is read at the types it
        fills.

    Returns
    -------
    ExperimentScope
        The module with one computation per let clause and four per null
        clause, the lets' stages, and the nulls' plans.

    Raises
    ------
    ExperimentError
        If the entry is not in the module, a typed input's type differs
        from the parameter it fills, or a let or null clause does not
        check.
    """
    try:
        return _experiment_scope(
            module, syntax, file, experiment, entry=entry, upstream_types=upstream_types
        )
    except ExperimentError as error:
        # the checker names a type's parts by their flat names
        raise error.with_message(
            written_message(error.message, error.line, syntax.spellings)
        ) from error
    except QiecDiagnosticError as error:
        raise error.with_message(written_refusal(error, syntax.spellings)) from error


def _experiment_scope(
    module: QiecModule,
    syntax: Module,
    file: str,
    experiment: ExperimentDecl,
    *,
    entry: str | None = None,
    upstream_types: Mapping[str, TypeExpr] | None = None,
) -> ExperimentScope:
    """The scope `check_experiment_scope` gives, its refusals naming flat names.

    Parameters
    ----------
    module, syntax, file, experiment, entry, upstream_types
        As `check_experiment_scope` takes them.

    Returns
    -------
    ExperimentScope
        The scope.

    Raises
    ------
    ExperimentError
        As `check_experiment_scope` raises it, before its names are written.
    """
    target_name = experiment.program if entry is None else entry
    program = next((item for item in module.entries if item.name == target_name), None)
    target = (
        program
        if program is not None
        else next(
            (item for item in module.computations if item.name == target_name), None
        )
    )
    if target is None:
        raise ExperimentError(
            "experiment-entry",
            f"{experiment.program} is not an entry of the checked module",
            file=file,
            line=experiment.program_line,
        )
    parameters = {parameter.name: parameter.type for parameter in target.parameters}
    # an extent the entry leaves open, as a program's ``FinSet _`` object,
    # is read off the value that fills it, so a source of any one extent fits
    open_extents = frozenset(binder.name for binder in target.telescope)
    solved: dict[str, StaticArgument] = {}
    source_types = {}
    for item in experiment.content_data():
        reader = checked_data_reader(content_path(file, item))
        if reader is None:
            continue
        try:
            type_ = reader.type(module)
        except ValueError as error:
            raise ExperimentError(
                "experiment-data-read",
                str(error),
                file=file,
                line=item.line,
                column=item.col,
            ) from error
        expected = parameters.get(item.name)
        if expected is not None and not match_static(
            expected, type_, open_extents, solved
        ):
            raise ExperimentError(
                "experiment-data-read",
                f"data {item.name} binds {render_static(type_)}, "
                f"but the entry expects {render_static(expected)}",
                file=file,
                line=item.line,
                column=item.col,
            )
        source_types[item.name] = type_
    for upstream, source in experiment.upstream_data():
        type_ = (upstream_types or {}).get(upstream.name)
        if type_ is None:
            continue
        expected = parameters.get(upstream.name)
        if expected is not None and not match_static(
            expected, type_, open_extents, solved
        ):
            raise ExperimentError(
                "experiment-upstream",
                f"data {upstream.name} <- experiment {source.experiment} binds "
                f"{render_static(type_)}, but the entry expects "
                f"{render_static(expected)}",
                file=file,
                line=upstream.line,
                column=upstream.col,
            )
        source_types[upstream.name] = type_
    return plan_preparation(
        module,
        syntax,
        file,
        experiment.bindings,
        experiment.nulls,
        {
            item.name
            for item in (
                *experiment.data,
                *experiment.fixed,
                *experiment.sweeps,
            )
        },
        parameters,
        {
            **{item.name: (item.value,) for item in experiment.fixed},
            **{item.name: item.values for item in experiment.sweeps},
        },
        source_types,
    )


def plan_preparation(
    module: QiecModule,
    syntax: Module,
    file: str,
    preparation: tuple[ExperimentBinding, ...],
    nulls: tuple[ExperimentNull, ...],
    inputs: set[str],
    parameters: Mapping[str, TypeExpr],
    literals: Mapping[str, tuple[str, ...]],
    source_types: Mapping[str, TypeExpr],
) -> ExperimentScope:
    """Check each let RHS and each null clause as pure QIEC with its exact inputs.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    syntax : Module
        The module's syntax.
    file : str
        The experiment's file.
    preparation : tuple[ExperimentBinding, ...]
        The let clauses, in order.
    nulls : tuple[ExperimentNull, ...]
        The null clauses, in order.
    inputs : set[str]
        The names the experiment's data, fixed, and swept values bind.
    parameters : Mapping[str, TypeExpr]
        The entry's parameter types.
    literals : Mapping[str, tuple[str, ...]]
        The literal values of each fixed or swept name.
    source_types : Mapping[str, TypeExpr]
        The checked types of data read by typed readers or upstreams.

    Returns
    -------
    ExperimentScope
        The module with the clauses' computations, the lets' stages, and
        the nulls' plans.

    Raises
    ------
    ExperimentError
        If a let is defined twice, does not check, or is unused, or a null
        clause does not check.
    """
    if not preparation and not nulls:
        return ExperimentScope(module=module)
    checker = _Bindings(syntax, module, file)
    annotations = {}
    produced = set(inputs)
    for step in preparation:
        name = step.binder.name
        if name in produced:
            raise _error(file, step, f"experiment binding {name!r} is already defined")
        produced.add(name)
        if step.binder.type_expr is not None:
            annotations[name] = checker.lowerer._lower_type(step.binder.type_expr, ())
    types = checker.input_types(
        preparation, inputs, parameters, literals, annotations, source_types
    )
    used = set(parameters)
    occupied = {item.name for item in module.computations}
    computations = []
    for index, step in enumerate(preparation):
        name = step.binder.name
        entry = f"__experiment_bind_{index}"
        while entry in occupied:
            entry += "_"
        occupied.add(entry)
        try:
            computation = checker.lower(
                step, types, annotations.get(name) or parameters.get(name), entry
            )
        except QiecDiagnosticError as error:
            raise _error(file, step, error.message) from error
        except (KernelError, dx.ValidationError) as error:
            raise _error(file, step, str(error)) from error
        target = parameters.get(name)
        if target is not None and computation.type.result != target:
            raise _error(
                file, step, f"the program expects {name} : {render_static(target)}"
            )
        types[name] = computation.type.result
        used.update(item.name for item in computation.parameters)
        computations.append(computation)

    def lower_null(
        step: ExperimentBinding,
        types: Mapping[str, TypeExpr],
        expected: TypeExpr | None,
        entry: str,
    ) -> NamedComputation:
        try:
            return checker.lower(step, types, expected, entry)
        except QiecDiagnosticError as error:
            raise _null_error(file, step, error.message) from error
        except (KernelError, dx.ValidationError) as error:
            raise _null_error(file, step, str(error)) from error
        except ExperimentError as error:
            raise _null_error(file, step, error.message) from error

    lowered = lower_nulls(lower_null, nulls, types, occupied, file)
    for item in lowered.nulls:
        used.update(item.arguments)

    for step in preparation:
        if step.binder.name not in used:
            raise _error(
                file, step, f"experiment binding {step.binder.name!r} is unused"
            )
    module = module.with_(
        computations=(*module.computations, *computations, *lowered.computations)
    )
    opaque = {
        item.id: item.name
        for item in module.handlers
        if item.implementation == "foreign" and item.foreign is None
    }
    if opaque:
        for step, computation in zip(preparation, computations, strict=True):
            names = sorted(
                opaque[handler]
                for handler in reached_handlers(module, computation.id)
                if handler in opaque
            )
            if names:
                raise _error(
                    file,
                    step,
                    "experiment bindings require declared handler semantics for "
                    + ", ".join(names),
                )
        for item in lowered.nulls:
            names = sorted(
                opaque[handler]
                for entry in (item.size, item.observed, item.exact, item.random)
                for handler in reached_handlers(
                    module,
                    next(c.id for c in lowered.computations if c.name == entry),
                )
                if handler in opaque
            )
            if names:
                raise _null_error(
                    file,
                    ExperimentBinding(
                        binder=QiecLocalBinding(name=item.source.name),
                        rhs=item.source.statistic,
                        line=item.source.line,
                        col=item.source.col,
                    ),
                    "a null requires declared handler semantics for "
                    + ", ".join(sorted(set(names))),
                )
    content = ModuleContent(module)
    return ExperimentScope(
        module=module,
        stages=tuple(
            PlannedPreparation(
                source=step,
                arguments=tuple(item.name for item in computation.parameters),
                entry=computation.name,
                digest=content.hashes.declaration("computation", computation.name).hash,
            )
            for step, computation in zip(preparation, computations, strict=True)
        ),
        nulls=tuple(
            item.with_(
                digest=tagged_digest(
                    "experiment-null/v1",
                    cast(
                        CoreJson,
                        [
                            content.hashes.declaration("computation", entry).hash
                            for entry in (
                                item.size,
                                item.observed,
                                item.exact,
                                item.random,
                            )
                        ],
                    ),
                )
            )
            for item in lowered.nulls
        ),
    )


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


def _pack(value: object) -> bytes:
    codec = _Codec()
    encoded = codec.encode(value)
    buffer = BytesIO()
    torch.save((encoded, codec.tensors), buffer)
    return buffer.getvalue()


def _unpack(data: bytes) -> object:
    encoded, tensors = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    return _Codec(tensors=tensors).decode(encoded)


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
    *,
    checked_inputs: frozenset[str] = frozenset(),
) -> tuple[dict[str, HostValue], list[PreparationRun]]:
    """Evaluate each stage or reuse its checked record from the artifact store."""
    values = dict(inputs)
    identities = dict(provenance)
    computations = {item.name: item for item in module.computations}
    declarations = ModuleDeclarations(module)
    runs = []
    for stage in stages:
        step = stage.source
        name = step.binder.name
        computation = computations[stage.entry]
        try:
            arguments = tuple(
                _record_argument(
                    values[parameter.name], parameter.type, declarations, parameter.name
                )
                for parameter in computation.parameters
            )
            key = tagged_digest(
                "experiment-let/v1",
                [
                    engine,
                    stage.digest,
                    [
                        # A checked reader defines its value by its version,
                        # schema, and pinned bytes.
                        identities[dependency]
                        if dependency in checked_inputs
                        else value_digest(argument)
                        for argument, dependency in zip(
                            arguments, stage.arguments, strict=True
                        )
                    ],
                    [identities.get(dependency) for dependency in stage.arguments],
                ],
            )
        except (FitCacheError, ValueError) as error:
            raise _error(file, step, str(error)) from error
        cached = artifacts.get(PREPARATION_NAMESPACE, key)
        if cached is None:
            try:
                aligned = aligned_arguments(module, stage.entry, arguments)
                handlers = foreign_handler_configuration(
                    module, reached=reached_handlers(module, computation.id)
                )
                runtime = (
                    RuntimeConfiguration(
                        selections=(
                            RuntimeSelection(
                                provider="core", options={"handlers": handlers}
                            ),
                        )
                    )
                    if handlers
                    else None
                )
                value = run_named(module, stage.entry, aligned, runtime=runtime).value
                payload = _pack(value)
            except (ExecutionFailure, TypeError, ValueError) as error:
                raise _error(file, step, str(error)) from error
            artifacts.put(PREPARATION_NAMESPACE, key, payload, label=f"let {name}")
        else:
            try:
                value = _unpack(cached)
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
        values[name] = _prepared_argument(
            cast(HostValue, value), computation.type.result, declarations
        )
        identities[name] = key
        runs.append(PreparationRun(entry=name, key=key, reused=cached is not None))
    return values, runs
