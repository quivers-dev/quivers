"""Recorded events lower to lazy density or mass queries on one sampling law."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

from quivers._observation import EVENT_OPTIONS
from quivers.dsl.ast_nodes import ObserveStep, OptionName, OptionNumber
from quivers.dsl.program_templates import static_program_parameters
from quivers.qiec._distribution_axes import distribution_axes
from quivers.qiec.canonical import (
    LOG_WEIGHT,
    sampled_element,
    tensor_shape,
    tensor_type,
)
from quivers.qiec.families import FAMILIES, DistributionFamily
from quivers.qiec.phrases import mention_type, phrase
from quivers.qiec.terms import (
    Comprehension,
    ConditionalValue,
    DistributionValue,
    Gather,
    LiteralValue,
    Local,
    LogDensity,
    LogMass,
    Ordinal,
    PlateShape,
    Value,
    Var,
)
from quivers.qiec.types import BOOL, INT, REAL, fin_extent
from quivers.transpile._pure_calls import replace_locals

if TYPE_CHECKING:
    from quivers.dsl.program_elaboration import _Elaborator, _ProgramState, _Scope


def recorded_density(
    elaborator: _Elaborator,
    distribution: DistributionValue,
    observed: Value,
    step: ObserveStep,
    scope: _Scope,
    state: _ProgramState,
    *,
    families: Mapping[str, DistributionFamily] = FAMILIES,
) -> Value:
    """Retain independent rows while scoring only their active event branch.

    Parameters
    ----------
    elaborator : _Elaborator
        Existing checked program elaborator and primitive constructor.
    distribution : DistributionValue
        Checked response law, before any recording or truncation.
    observed : Value
        Exact outcomes or first censoring endpoints.
    step : ObserveStep
        Source options naming retained response inputs.
    scope : _Scope
        Runtime and static scope at the observation.
    state : _ProgramState
        Shared input-contract and program construction state.
    families : Mapping[str, DistributionFamily]
        The same semantic registry used to check the enclosing program.

    Returns
    -------
    Value
        Unweighted LogWeight scalar or tensor retaining response batch axes.

    Raises
    ------
    QiecDiagnosticError
        If options, response events, carriers, or batch shapes are invalid.
    """
    e = elaborator
    entries = {
        entry.key: entry.value for entry in step.options if entry.key in EVENT_OPTIONS
    }
    response_batch, response_event = distribution_axes(distribution, families=families)
    if not entries:
        return LogDensity(
            sampleable=distribution,
            value=observed,
            origin=distribution.origin,
            batch=response_batch,
        )
    if len(entries) != sum(entry.key in EVENT_OPTIONS for entry in step.options):
        e._fail(step, "observation event options must occur once", code="qiec-program")
    if "cens_upper" in entries and "cens" not in entries:
        e._fail(step, "cens_upper requires a cens status", code="qiec-program")
    if response_event:
        e._fail(
            step, "recorded events require scalar response events", code="qiec-program"
        )
    dimensions = tuple(axis.size for axis in response_batch)
    path = ("programs", state.declaration.name, "sites", step.vars[0], "event")
    values: dict[str, Value] = {}
    for key, option in entries.items():
        carrier = INT if EVENT_OPTIONS[key][1] == "Int" else REAL
        expected = tensor_type(carrier, dimensions) if dimensions else carrier
        if isinstance(option, OptionNumber):
            number = option.value
            if carrier == INT:
                if number not in {-1, 0, 1, 2}:
                    e._fail(
                        step,
                        "cens requires integer codes -1, 0, 1, or 2",
                        code="qiec-program",
                    )
                number = int(number)
            elif math.isnan(number):
                e._fail(step, f"{key} requires non-NaN endpoints", code="qiec-program")
            if carrier == REAL and math.isinf(number):
                negative = e._primitive(
                    "log_probability",
                    (LiteralValue(value=0.0, type=REAL),),
                    step,
                    (*path, key, "negative-infinity"),
                )
                values[key] = (
                    negative
                    if number < 0
                    else e._primitive(
                        "neg_real", (negative,), step, (*path, key, "positive-infinity")
                    )
                )
            else:
                values[key] = LiteralValue(
                    value=number if carrier == INT else float(number), type=carrier
                )
        elif isinstance(option, OptionName) and option.value not in {"true", "false"}:
            local = scope.lookup(option.value)
            if local is None:
                static_names = {
                    str(parameter.name)
                    for parameter in static_program_parameters(state.declaration)
                }
                if option.value in e._program_objects or option.value in static_names:
                    e._fail(
                        step,
                        f"{key} requires a runtime value; {option.value!r} is static",
                        code="qiec-program",
                    )
                local = e._declare_parameter(
                    option.value,
                    e._pinned_types.get(option.value, expected),
                    "data",
                    scope,
                    state,
                    step,
                    axes=tuple(axis.name for axis in response_batch),
                )
            if local.type not in (carrier, expected):
                e._fail(
                    step,
                    phrase(
                        f"{key} requires ",
                        mention_type(carrier),
                        " or ",
                        mention_type(expected),
                        ", got ",
                        mention_type(local.type),
                    ),
                    code="qiec-program",
                    expected=expected,
                    actual=local.type,
                )
            values[key] = Var(local=local)
        else:
            e._fail(
                step,
                f"{key} requires a runtime value name or number",
                code="qiec-program",
            )

    indices = tuple(
        Local(name=f"__event_row_{index}", type=INT) for index in range(len(dimensions))
    )
    scalar_scope = scope.with_(
        locals={**scope.locals, **{index.name: index for index in indices}}
    )

    def scalar(value: Value, intrinsic: int = 0, consumed: int = 0) -> Value:
        """Select one response row while preserving intrinsic coordinates.

        Parameters
        ----------
        value : Value
            Checked argument or compositional distribution.
        intrinsic, consumed : int
            Intrinsic parameter rank and enclosing axes already selected.

        Returns
        -------
        Value
            Row-selected value with its intrinsic coordinates intact.
        """
        if isinstance(value, Comprehension):
            # A measure constructor retains explicit enclosing replication as
            # a comprehension. Discharge that binder before selecting any
            # remaining base batch coordinates; its Sampleable tensor type
            # alone does not distinguish those coordinates from events.
            if consumed >= len(indices) or value.extent != dimensions[consumed]:
                e._fail(
                    step,
                    "event measure has incompatible enclosing batch axes",
                    code="qiec-program",
                )
            body = replace_locals(
                value.body, {value.binder: Var(local=indices[consumed])}
            )
            return scalar(body, intrinsic, consumed + 1)
        if isinstance(value, DistributionValue):
            record = families[value.name]
            ranks = {parameter.name: parameter.rank for parameter in record.parameters}
            arguments = tuple(
                (name, scalar(argument, ranks.get(name, 0), consumed))
                for name, argument in value.arguments
            )
            # Nested constructions keep intrinsic component/event axes; only
            # the enclosing response replication is discharged here.
            batch = tuple(
                axis for axis in value.plate.batch if axis not in response_batch
            )
            provisional = value.with_(
                arguments=arguments,
                plate=PlateShape(batch=batch, event=value.plate.event),
            )
            return provisional.with_(
                result_type=e._plated_type(provisional, scalar_scope, step)
            )
        actual = e._value_type(value, scalar_scope.context(), step)
        shape = tensor_shape(actual)
        if shape is None:
            return value
        element, sizes = shape
        count = max(0, len(sizes) - intrinsic)
        if count > len(indices):
            e._fail(
                step,
                "event parameters introduce undeclared response batch axes",
                code="qiec-program",
            )
        result = value
        for index in indices[len(indices) - count :]:
            sizes = sizes[1:]
            result = Gather(
                value=result,
                index=Var(local=index),
                result_type=tensor_type(element, sizes) if sizes else element,
            )
        return result

    base = scalar(distribution)
    assert isinstance(base, DistributionValue)
    point = scalar(observed)
    rows = {name: scalar(value) for name, value in values.items()}
    sampled = sampled_element(base.result_type)
    assert sampled is not None

    def restrict(
        law: DistributionValue, low: Value, high: Value, *, closed: bool = True
    ) -> DistributionValue:
        """Construct a checked interval restriction using the caller's registry.

        Parameters
        ----------
        law : DistributionValue
            Scalar sampling law.
        low, high : Value
            Interval endpoints.
        closed : bool
            Whether the lower endpoint belongs to the recorded event.

        Returns
        -------
        DistributionValue
            Unnormalized restricted law with an inclusive upper endpoint.
        """
        record = families["Restrict"]
        return DistributionValue(
            family=record.id,
            name=record.name,
            arguments=(
                ("base", law),
                ("low", low),
                ("high", high),
                ("lower_closed", LiteralValue(value=closed, type=BOOL)),
                ("upper_closed", LiteralValue(value=True, type=BOOL)),
            ),
            result_type=law.result_type,
            origin=distribution.origin,
        )

    # Canonical JSON carries finite literals. Infinite endpoints are values
    # of existing closed primitives, rather than nonportable JSON numbers.
    negative = e._primitive(
        "log_probability",
        (LiteralValue(value=0.0, type=REAL),),
        step,
        (*path, "negative-infinity"),
    )
    infinity = e._primitive("neg_real", (negative,), step, (*path, "positive-infinity"))
    if "trunc_lower" in rows or "trunc_upper" in rows:
        restricted = restrict(
            base, rows.get("trunc_lower", negative), rows.get("trunc_upper", infinity)
        )
        record = families["Normalize"]
        base = DistributionValue(
            family=record.id,
            name=record.name,
            arguments=(("base", restricted),),
            result_type=base.result_type,
            origin=distribution.origin,
        )
    result: Value = LogDensity(sampleable=base, value=point, origin=distribution.origin)
    if "cens" in rows:
        status = e._primitive(
            "observation_status", (rows["cens"],), step, (*path, "status")
        )
        # Categorical observations are class elements. Only the bounds of
        # a censoring event use their numerical positions.
        coordinate = point
        if fin_extent(sampled) is not None:
            coordinate = Ordinal(value=point, axis=sampled, result_type=INT)
        endpoint = (
            e._primitive(
                "bool_to_real" if sampled == BOOL else "int_to_real",
                (coordinate,),
                step,
                (*path, "endpoint"),
            )
            if sampled in (BOOL, INT) or fin_extent(sampled) is not None
            else point
        )
        upper = e._primitive(
            "interval_upper",
            (endpoint, rows["cens_upper"])
            if "cens_upper" in rows
            else (infinity, LiteralValue(value=0.0, type=REAL)),
            step,
            (*path, "upper"),
        )

        def mass(low: Value, high: Value, *, closed: bool = True) -> Value:
            """Query one recorded interval without sampling a latent outcome.

            Parameters
            ----------
            low, high : Value
                Event endpoints.
            closed : bool
                Whether the lower endpoint belongs to the event.

            Returns
            -------
            Value
                Canonical LogMass query over the restricted sampling law.
            """
            return LogMass(
                sampleable=restrict(base, low, high, closed=closed),
                origin=distribution.origin,
            )

        result = ConditionalValue(
            condition=e._primitive(
                "eq_int",
                (status, LiteralValue(value=0, type=INT)),
                step,
                (*path, "exact"),
            ),
            then=result,
            otherwise=ConditionalValue(
                condition=e._primitive(
                    "eq_int",
                    (status, LiteralValue(value=-1, type=INT)),
                    step,
                    (*path, "left"),
                ),
                then=mass(negative, endpoint),
                otherwise=ConditionalValue(
                    condition=e._primitive(
                        "eq_int",
                        (status, LiteralValue(value=1, type=INT)),
                        step,
                        (*path, "right"),
                    ),
                    then=mass(endpoint, infinity, closed=False),
                    otherwise=mass(endpoint, upper, closed=False),
                    result_type=LOG_WEIGHT,
                ),
                result_type=LOG_WEIGHT,
            ),
            result_type=LOG_WEIGHT,
        )
    for position in reversed(range(len(indices))):
        result = Comprehension(
            binder=indices[position],
            extent=dimensions[position],
            body=result,
            result_type=tensor_type(LOG_WEIGHT, dimensions[position:]),
        )
    return result
