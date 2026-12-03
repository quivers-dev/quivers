"""The index map a transpiled program's arrays are laid out by.

Every transpile target reads tensors positionally: axis names stop at the
first-order boundary ([`erase_axes`][quivers.qiec.axes.erase_axes]). An array
whose type has axes named by finite types is laid out in the canonical order
that type fixes ([`canonical_dimensions`][quivers.qiec.axes.canonical_dimensions]),
and the index map records that order: for each program and computation
parameter of tensor type, its axes in layout order, each with its name, its
extent, and its coordinate labels in position order. A caller lays data out
for a target by the map, and reads a target's results back by it.

``qvr transpile --index-map FILE`` writes the map as JSON beside the
transpiled program.
"""

from __future__ import annotations

import json

import didactic.api as dx

from quivers.qiec.axis_data import ModuleDeclarations, axis_coordinates
from quivers.qiec.module import QiecModule
from quivers.qiec.types import render_static


class IndexedAxis(dx.Model):
    """One axis of a parameter's array, in layout order.

    Parameters
    ----------
    name : str
        The axis's name: the finite type's rendering, or ``Fin n``.
    extent : int or None
        Its extent, when the type fixes it.
    coordinates : tuple[str, ...]
        The coordinate label at each position, when the extent is fixed.
    named : bool
        Whether a finite type names the axis.
    """

    name: str
    extent: int | None
    coordinates: tuple[str, ...] = ()
    named: bool = False


class IndexedParameter(dx.Model):
    """The layout of one tensor-typed parameter.

    Parameters
    ----------
    entry : str
        The program or computation the parameter belongs to.
    parameter : str
        The parameter's name.
    type : str
        Its type, as source spells it.
    axes : tuple[IndexedAxis, ...]
        Its axes, outermost first.
    """

    entry: str
    parameter: str
    type: str
    axes: tuple[IndexedAxis, ...]


class IndexMap(dx.Model):
    """The layout of every tensor-typed parameter of a module.

    Parameters
    ----------
    parameters : tuple[IndexedParameter, ...]
        One record per tensor-typed parameter of each program and
        computation, in declaration order.
    """

    parameters: tuple[IndexedParameter, ...] = ()

    def to_json(self) -> str:
        """The map as JSON text.

        Returns
        -------
        str
            ``{"parameters": [{"entry", "parameter", "type", "axes"}, ...]}``
            with every axis as ``{"name", "extent", "coordinates", "named"}``.
        """
        return json.dumps(
            {
                "parameters": [
                    {
                        "entry": item.entry,
                        "parameter": item.parameter,
                        "type": item.type,
                        "axes": [
                            {
                                "name": axis.name,
                                "extent": axis.extent,
                                "coordinates": list(axis.coordinates),
                                "named": axis.named,
                            }
                            for axis in item.axes
                        ],
                    }
                    for item in self.parameters
                ]
            },
            indent=2,
        )


def index_map(module: QiecModule) -> IndexMap:
    """The index map of a checked module's tensor-typed parameters.

    Parameters
    ----------
    module : QiecModule
        The checked module, before the first-order boundary erases its
        axis names.

    Returns
    -------
    IndexMap
        The layout of every tensor-typed program and computation parameter.
    """
    declarations = ModuleDeclarations(module)
    found: list[IndexedParameter] = []
    typed = [
        (entry.name, parameter.name, parameter.type)
        for entry in module.entries
        for parameter in entry.parameters
    ] + [
        (computation.name, parameter.name, parameter.type)
        for computation in module.computations
        if not computation.name.startswith("__")
        for parameter in computation.parameters
    ]
    for entry, name, type_ in typed:
        axes = axis_coordinates(type_, declarations)
        if not axes:
            continue
        found.append(
            IndexedParameter(
                entry=entry,
                parameter=name,
                type=render_static(type_),
                axes=tuple(
                    IndexedAxis(
                        name=axis.name,
                        extent=axis.extent,
                        coordinates=axis.coordinates,
                        named=axis.named,
                    )
                    for axis in axes
                ),
            )
        )
    return IndexMap(parameters=tuple(found))


__all__ = ["IndexMap", "IndexedAxis", "IndexedParameter", "index_map"]
