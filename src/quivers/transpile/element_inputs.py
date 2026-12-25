"""Elements of finite types as inputs of a transpiled program.

A transpiled program holds an element of a finite type as its position, an
integer from zero in the canonical order of the type
([`axis_elements`][quivers.qiec.axes.axis_elements]), on every target: a
target whose arrays start at one adds one where it indexes. ``Bool`` is a
Boolean, and a product is an array of its components, each held so.

[`encode_inputs`][quivers.transpile.element_inputs.encode_inputs] turns the
values the reference machine takes into the ones a target takes, and
[`element_leaves`][quivers.transpile.element_inputs.element_leaves] gives the
range of each position, which the emitted program declares or checks.
"""

from __future__ import annotations

from collections.abc import Mapping

import didactic.api as dx

from quivers.qiec.axes import element_ordinal, product_components
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.entries import HostValue
from quivers.qiec.erasure import FiniteLayout, module_layout
from quivers.qiec.checking import KernelRegistry
from quivers.qiec.evaluator import element_tree
from quivers.qiec.host_values import typed_host_value
from quivers.qiec.module import QiecModule, declaration_registry
from quivers.qiec.names import source_spelling
from quivers.qiec.programs import ProgramEntry
from quivers.qiec.types import TypeExpr, fin_extent, render_static


class ElementLeaf(dx.Model):
    """One position inside a program parameter's value.

    Parameters
    ----------
    path : tuple[int, ...]
        The product components that lead to it, outermost first; empty when
        the parameter, or each entry of a tensor parameter, is the position.
    type : str
        The finite type, as source spells it.
    size : int or None
        The number of its elements, or ``None`` when the program leaves the
        extent open.
    """

    path: tuple[int, ...]
    type: str
    size: int | None


def _element(type_: TypeExpr) -> tuple[TypeExpr, int]:
    """The element type of a parameter's type, and the number of its axes.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    tuple[TypeExpr, int]
        The entries' type and the rank of a tensor type; the type itself and
        zero for any other.
    """
    shape = tensor_shape(type_)
    return (type_, 0) if shape is None else (shape[0], len(shape[1]))


def _leaves(
    type_: TypeExpr, layout: FiniteLayout, path: tuple[int, ...]
) -> tuple[ElementLeaf, ...]:
    """The positions inside an element of a type.

    Parameters
    ----------
    type_ : TypeExpr
        The type.
    layout : FiniteLayout
        How the module's elements are held.
    path : tuple[int, ...]
        The components that lead to the element.

    Returns
    -------
    tuple[ElementLeaf, ...]
        One leaf per position.
    """
    if layout.held_as_ordinal(type_):
        return (
            ElementLeaf(
                path=path,
                type=render_static(type_, source_spelling),
                size=layout.size(type_),
            ),
        )
    return tuple(
        leaf
        for index, component in enumerate(product_components(type_) or ())
        for leaf in _leaves(component, layout, (*path, index))
    )


def element_leaves(
    module: QiecModule, program: str
) -> dict[str, tuple[ElementLeaf, ...]]:
    """The positions a program's parameters hold.

    Parameters
    ----------
    module : QiecModule
        The checked module, before the first-order boundary erases its
        finite types.
    program : str
        The program's name.

    Returns
    -------
    dict[str, tuple[ElementLeaf, ...]]
        The positions of each parameter that holds one, by its name.
    """
    layout = module_layout(module)
    found = {
        parameter.name: _leaves(_element(parameter.type)[0], layout, ())
        for entry in module.entries
        if entry.name == program
        for parameter in entry.parameters
    }
    return {name: leaves for name, leaves in found.items() if leaves}


def _entry(module: QiecModule, program: str | None) -> ProgramEntry:
    """The program whose inputs are encoded.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    program : str or None
        The program's name, or ``None`` for the module's only program.

    Returns
    -------
    ProgramEntry
        Its entry point.

    Raises
    ------
    ValueError
        If no program has the name, or none is named and there is not
        exactly one.
    """
    entries = [
        entry for entry in module.entries if program is None or entry.name == program
    ]
    if len(entries) != 1:
        declared = ", ".join(sorted(entry.name for entry in module.entries)) or "none"
        wanted = "one program" if program is None else f"a program named {program!r}"
        raise ValueError(
            f"the module does not declare {wanted}; it declares {declared}"
        )
    return entries[0]


def _held(
    type_: TypeExpr,
    rank: int,
    value: HostValue,
    layout: FiniteLayout,
    registry: KernelRegistry,
) -> HostValue:
    """A machine value as a target holds it.

    Parameters
    ----------
    type_ : TypeExpr
        The element type.
    rank : int
        The number of axes still above the elements.
    value : HostValue
        The value.
    layout : FiniteLayout
        How the module's elements are held.
    registry : KernelRegistry
        The module's declarations.

    Returns
    -------
    HostValue
        An integer for a position, a tuple for a product or an axis whose
        entries hold positions, and any other value as it was.
    """
    if not _leaves(type_, layout, ()):
        return value
    if fin_extent(type_) is not None:
        return value
    if rank:
        assert isinstance(value, tuple), "an axis of elements is held as its entries"
        return tuple(_held(type_, rank - 1, item, layout, registry) for item in value)
    if layout.held_as_ordinal(type_):
        return element_ordinal(type_, element_tree(type_, value, registry), registry)
    components = product_components(type_)
    assert components is not None and isinstance(value, tuple)
    return tuple(
        _held(component, 0, item, layout, registry)
        for component, item in zip(components, value, strict=True)
    )


def encode_inputs(
    module: QiecModule,
    values: Mapping[str, HostValue],
    *,
    program: str | None = None,
) -> dict[str, HostValue]:
    """The inputs of a transpiled program, from the reference machine's.

    Parameters
    ----------
    module : QiecModule
        The checked module the program was transpiled from.
    values : Mapping[str, HostValue]
        The program's inputs by name, each in any form a run of the program
        takes: a constructor value or its JSON form, a tuple for a product, a
        position.
    program : str or None
        The program's name; it may be left out when the module has one.

    Returns
    -------
    dict[str, HostValue]
        The same inputs with each element of a finite type as its position.

    Raises
    ------
    ValueError
        If the program is not one the module declares, or a value is not one
        of its parameter's type (`HostValueError`, naming where).
    KeyError
        If a name is not a parameter of the program.
    """
    entry = _entry(module, program)
    types = {parameter.name: parameter.type for parameter in entry.parameters}
    unknown = sorted(set(values) - set(types))
    if unknown:
        raise KeyError(f"{entry.name!r} has no parameter {', '.join(unknown)}")
    layout = module_layout(module)
    registry = declaration_registry(module)
    out: dict[str, HostValue] = {}
    for name, value in values.items():
        element, rank = _element(types[name])
        if _leaves(element, layout, ()):
            value = _held(
                element,
                rank,
                typed_host_value(registry, types[name], value, name),
                layout,
                registry,
            )
        out[name] = value
    return out


__all__ = ["ElementLeaf", "element_leaves", "encode_inputs"]
