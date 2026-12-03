"""Project scalar Normal interval measures into Stan's numeric vocabulary."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import inf

from quivers.dsl.ast_nodes.let_expressions import (
    LetExprBinOp,
    LetExprCall,
    LetExprNode,
)
from quivers.qiec.canonical import sampled_element
from quivers.qiec.families import FAMILIES
from quivers.qiec.primitives import primitive
from quivers.qiec.terms import (
    Comprehension,
    DistributionValue,
    Gather,
    LiteralValue,
    Local,
    LogDensity,
    LogMass,
    PrimitiveApplication,
    Value,
    Var,
)
from quivers.qiec.types import REAL
from quivers.transpile._api import UnsupportedConstruct


STAN_NORMAL_INTERVAL_MASS = "qvr_normal_interval_log_mass"
STAN_NORMAL_INTERVAL_DENSITY = "qvr_normal_interval_log_density"
STAN_NORMALIZED_MASS = "qvr_normalized_log_mass"
STAN_INTERVAL_HELPERS = frozenset(
    {STAN_NORMAL_INTERVAL_MASS, STAN_NORMAL_INTERVAL_DENSITY}
)

_LOWER = LiteralValue(value=-inf, type=REAL)
_UPPER = LiteralValue(value=inf, type=REAL)


@dataclass(frozen=True, slots=True)
class _NormalInterval:
    base: DistributionValue
    low: Value = _LOWER
    high: Value = _UPPER
    normalizer: tuple[Value, Value] | None = None
    endpoint_policies: tuple[tuple[Value, Value], ...] = ()
    restricted: bool = False


def _tighten(
    bound: Value,
    other: Value,
    infinite: LiteralValue,
    operation: str,
    origin: DistributionValue,
) -> Value:
    if bound == infinite:
        return other
    if other == infinite:
        return bound
    if isinstance(bound, LiteralValue) and isinstance(other, LiteralValue):
        if isinstance(bound.value, int | float) and isinstance(
            other.value, int | float
        ):
            combine = max if operation == "max_real" else min
            return LiteralValue(value=combine(bound.value, other.value), type=REAL)
    return PrimitiveApplication(
        primitive=primitive(operation).id,
        name=operation,
        arguments=(bound, other),
        result_type=REAL,
        origin=origin.origin,
    )


def _interval(value: Value) -> _NormalInterval | None:
    if not (
        isinstance(value, DistributionValue)
        and value.plate.empty
        and sampled_element(value.result_type) == REAL
    ):
        return None
    if value.name == "Normal":
        return _NormalInterval(base=value)
    arguments = dict(value.arguments)
    if value.name == "TruncatedNormal":
        low, high = arguments.pop("low"), arguments.pop("high")
        base = value.with_(
            family=FAMILIES["Normal"].id,
            name="Normal",
            arguments=tuple(arguments.items()),
        )
        return _NormalInterval(
            base=base, low=low, high=high, normalizer=(low, high), restricted=True
        )
    if value.name not in {"Restrict", "Normalize", "Truncated"}:
        return None
    base = _interval(arguments["base"])
    if base is None:
        return None
    if value.name == "Normalize":
        return _NormalInterval(
            base=base.base,
            low=base.low,
            high=base.high,
            normalizer=(base.low, base.high),
            endpoint_policies=base.endpoint_policies,
            restricted=base.restricted,
        )
    low = _tighten(base.low, arguments.get("low", _LOWER), _LOWER, "max_real", value)
    high = _tighten(base.high, arguments.get("high", _UPPER), _UPPER, "min_real", value)
    policies = base.endpoint_policies + tuple(
        (arguments[bound], arguments[policy])
        for bound, policy in (("low", "lower_closed"), ("high", "upper_closed"))
        if bound in arguments
        and policy in arguments
        and not (
            isinstance(arguments[policy], LiteralValue)
            and arguments[policy].value is True
        )
    )
    return _NormalInterval(
        base=base.base,
        low=low,
        high=high,
        normalizer=(low, high) if value.name == "Truncated" else base.normalizer,
        endpoint_policies=policies,
        restricted=True,
    )


def lower_normalized_interval(
    distribution: DistributionValue, site: str
) -> DistributionValue:
    """Lower a closed normalized Normal restriction to a native family.

    The returned value keeps the base parameters and both checked bounds.
    Other measure constructions retain the standard target diagnostic.
    """
    if distribution.name not in {"Normalize", "Truncated"}:
        return distribution
    value: Value = distribution
    coordinates: list[Local] = []
    if distribution.name == "Normalize" and distribution.plate.batch:
        # Draw syntax normalizes an independent product of coordinate
        # laws. A scalar draw consumes the same parameter at each row.
        value = dict(distribution.arguments)["base"]
        for axis in distribution.plate.batch:
            if not isinstance(value, Comprehension) or value.extent != axis.size:
                return distribution
            coordinates.append(value.binder)
            value = value.body
    interval = _interval(value)
    if interval is None:
        return distribution
    if interval.endpoint_policies:
        origin = distribution.origin
        path = f"{origin.file or '<source>'}:{origin.line}:{origin.column}"
        raise UnsupportedConstruct(
            "qvr-stan",
            [
                f"truncated:open-endpoint: {path}: draw at {site!r} requires "
                "closed endpoints; scalar log_prob can score an open endpoint"
            ],
        )
    family = "TruncatedNormal" if interval.restricted else "Normal"
    arguments = interval.base.arguments
    if interval.restricted:
        arguments += (("low", interval.low), ("high", interval.high))
    if coordinates:
        rows: list[tuple[str, Value]] = []
        for name, parameter in arguments:
            bound = _whole_parameter(parameter, coordinates)
            if bound is None:
                return distribution
            rows.append((name, bound))
        arguments = tuple(rows)
    return distribution.with_(
        family=FAMILIES[family].id,
        name=family,
        arguments=arguments,
    )


def _whole_parameter(value: Value, coordinates: list[Local]) -> Value | None:
    """Recover the array whose leading axes the product indexes in order."""
    indices: list[Local] = []
    while isinstance(value, Gather) and isinstance(value.index, Var):
        indices.append(value.index.local)
        value = value.value
    if indices:
        if isinstance(value, Var) and indices[::-1] == coordinates[: len(indices)]:
            return value
        return None
    if isinstance(value, LiteralValue) or (
        isinstance(value, Var) and value.local not in coordinates
    ):
        return value
    return None


def normal_interval_query(
    value: LogMass | LogDensity, render: Callable[[Value], LetExprNode]
) -> LetExprNode | None:
    """Lower a scalar Normal measure query, preserving nested normalizers."""
    interval = _interval(value.sampleable)
    if interval is None or value.batch:
        return None
    parameters = dict(interval.base.arguments)
    fixed = (render(parameters["loc"]), render(parameters["scale"]))
    bounds = (render(interval.low), render(interval.high))
    if isinstance(value, LogMass):
        raw = LetExprCall(func=STAN_NORMAL_INTERVAL_MASS, args=(*fixed, *bounds))
    else:
        point = render(value.value)
        raw = LetExprCall(
            func=STAN_NORMAL_INTERVAL_DENSITY, args=(point, *fixed, *bounds)
        )
        for bound, closed in interval.endpoint_policies:
            allowed = LetExprBinOp(
                op="||",
                left=render(closed),
                right=LetExprBinOp(op="!=", left=point, right=render(bound)),
            )
            raw = LetExprCall(
                func="select",
                args=(allowed, raw, LetExprCall(func="negative_infinity", args=())),
            )
    if interval.normalizer is None:
        return raw
    normalizer = LetExprCall(
        func=STAN_NORMAL_INTERVAL_MASS,
        args=(*fixed, *(render(bound) for bound in interval.normalizer)),
    )
    return LetExprCall(func=STAN_NORMALIZED_MASS, args=(raw, normalizer))
