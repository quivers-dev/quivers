"""Retained batch/event proofs of compositional distribution values."""

from collections.abc import Mapping

from quivers._independent import independent_axes
from quivers.qiec.canonical import sampled_element, tensor_shape
from quivers.qiec.families import FAMILIES, DistributionFamily
from quivers.qiec.terms import (
    Comprehension,
    DistributionValue,
    LiteralValue,
    PlateAxis,
    PlateShape,
    TensorValue,
    Value,
    Var,
)



NATIVE_EVENT_PREFIX = "__native_event_"
"""The name prefix of the event axes a family's own value contributes."""


def native_event_rank(plate: PlateShape) -> int:
    """Count the event axes of a plate that the family's own value contributes.

    Parameters
    ----------
    plate : PlateShape
        A site's plate, as `distribution_axes` builds it.

    Returns
    -------
    int
        The number of trailing event axes that are the family's own
        rather than independent axes the program states.
    """
    return sum(axis.name.startswith(NATIVE_EVENT_PREFIX) for axis in plate.event)

def distribution_axes(
    value: Value,
    *,
    families: Mapping[str, DistributionFamily] | None = None,
) -> tuple[tuple[PlateAxis, ...], tuple[PlateAxis, ...]]:
    """Read independent batch axes separately from sampled tensor coordinates.

    Parameters
    ----------
    value : Value
        A checked distribution construction or a tensor of constructions.
    families : Mapping[str, DistributionFamily] or None
        The caller's checked semantic registry, defaulting to the builtin registry.

    Returns
    -------
    tuple[tuple[PlateAxis, ...], tuple[PlateAxis, ...]]
        Batch and event axes. A typed sampleable reference without a batch
        proof retains its tensor coordinates as event axes.

    Raises
    ------
    TypeError, ValueError
        If Independent's count is not static or consumes unavailable axes.
    """
    registry = FAMILIES if families is None else families
    if isinstance(value, Comprehension):
        # The enclosing construction's explicit plate owns this tensor axis.
        return distribution_axes(value.body, families=registry)
    if isinstance(value, TensorValue) and value.items:
        axes = distribution_axes(value.items[0], families=registry)
        if any(
            distribution_axes(item, families=registry) != axes
            for item in value.items[1:]
        ):
            raise ValueError(
                "component distributions have incompatible batch/event axes"
            )
        return axes
    if isinstance(value, DistributionValue):
        record = registry[value.name]
        arguments = dict(value.arguments)
        if record.compositional:
            base = arguments.get("base", arguments.get("component"))
            if base is not None:
                batch, event = distribution_axes(base, families=registry)
                if value.name == "Independent":
                    count = arguments.get("reinterpreted_batch_ndims")
                    if not isinstance(count, LiteralValue):
                        raise ValueError(
                            "Independent requires a static integer reinterpreted_batch_ndims"
                        )
                    batch, event = independent_axes(batch, event, count.value)
                if any(
                    parameter.constraint == "bijection"
                    for parameter in record.parameters
                ):
                    # A pushforward keeps its base's batch, and its event
                    # is the image of the bijection, which the checked
                    # value type records after the plate and batch axes.
                    batch = (*value.plate.batch, *batch)
                    sampled = sampled_element(value.result_type)
                    shape = tensor_shape(sampled) if sampled is not None else None
                    dimensions = shape[1] if shape is not None else ()
                    image = dimensions[len(batch) + len(value.plate.event) :]
                    return batch, (
                        *value.plate.event,
                        *(
                            PlateAxis(name=f"{NATIVE_EVENT_PREFIX}{i}", size=dim)
                            for i, dim in enumerate(image)
                        ),
                    )
                return (*value.plate.batch, *batch), (*value.plate.event, *event)
        sampled = sampled_element(value.result_type)
        shape = tensor_shape(sampled) if sampled is not None else None
        dimensions = shape[1] if shape is not None else ()
        natural = dimensions[len(value.plate.batch) + len(value.plate.event) :]
        return value.plate.batch, (
            *value.plate.event,
            *(
                PlateAxis(name=f"{NATIVE_EVENT_PREFIX}{i}", size=dim)
                for i, dim in enumerate(natural)
            ),
        )
    if isinstance(value, Var):
        sampled = sampled_element(value.local.type)
        shape = tensor_shape(sampled) if sampled is not None else None
        if shape is not None:
            return (), tuple(
                PlateAxis(name=f"__reference_event_{i}", size=dim)
                for i, dim in enumerate(shape[1])
            )
    return (), ()
