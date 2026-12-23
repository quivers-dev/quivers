"""Where a program writes tensor axes, and which types those axes are.

A tensor's layout is the order of its axes, and source fixes that order in
two forms: a written tensor type (``Real[Subject, Item]``, ``(E)[A, B]``),
whose axes are in the order written, and a tabulation (``for s : Subject,
i : Item. e``), whose axes are its binders' in the order written. A tool
that reasons about layouts, such as a migration between releases whose
layout rules differ, needs the type each written axis denotes: a name may
be an object, an index sort, a record, an alias of ``Fin n``, or an
abstract family of a functor parameter, and a functor body written once
denotes different axes at each of its instances.

`tensor_sites` answers that from an interpreted module graph without
checking any computation body. It declares the program's data layer
(families, index sorts, records, effects), then elaborates each written
axis of every tensor type and tabulation in the scope of its declaration's
static binders. Each site is located in the file that wrote it through the
graph's source map, so a functor body's site is reported once per instance
of the functor in the run-time program, and once, at its parameters'
abstract types, in the checking program.

Every site with two or more axes is reported: a site whose axes are all
written ``Fin n`` at an instance may be written with names in the functor
body the instance copies.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.dsl import ast_nodes as surface
from quivers.dsl.ast_nodes.axes import (
    LetAxisBinder,
    LetExprTabulation,
    QiecFinType,
    QiecTensorType,
)
from quivers.dsl.modules.interpret import FlatProgram
from quivers.dsl.qiec_lowering import _Elaborator, prepared_source
from quivers.dsl._scoped_interpretations import declare_scoped_types
from quivers.qiec.kinds import Telescope
from quivers.qiec.types import IndexTerm

SiteForm = Literal["type", "tabulation"]
"""A written tensor type, or a tabulation's binders."""


class TensorSite(dx.Model):
    """One written list of tensor axes, and the axes it denotes.

    Parameters
    ----------
    file : str
        The label of the file that writes the site, as the module graph's
        source map records it.
    line : int
        The site's 1-based line in that file.
    column : int
        The site's 0-based column.
    form : {"type", "tabulation"}
        A written tensor type, or a tabulation.
    declaration : str
        The name, in the interpreted program, of the declaration holding
        the site; a functor body's site has one declaration per instance.
    written : tuple[bool, ...]
        For each axis in written order, whether it is written ``Fin n``.
    dimensions : tuple[IndexTerm, ...]
        The axes the site denotes, in written order.
    """

    file: str
    line: int
    column: int
    form: SiteForm
    declaration: str
    written: tuple[bool, ...]
    dimensions: tuple[IndexTerm, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )


def _axes_of(
    elaborator: _Elaborator,
    node: QiecTensorType | surface.QiecTypeApplication,
    scope: Telescope,
) -> tuple[surface.QiecTypeExpr, ...]:
    """The written axes of a tensor type; none for another application.

    An application whose arguments include an index literal is not a list
    of axes, so it has none here; the compiler judges what it is.
    """
    if isinstance(node, QiecTensorType):
        return node.axes
    if (
        node.static_arguments
        and not node.indices
        and elaborator._saturated_type_name(node.constructor, scope, None)
    ):
        axes = tuple(
            argument
            for argument in node.static_arguments
            if not isinstance(argument, surface.QiecIndexLiteral)
        )
        return axes if len(axes) == len(node.static_arguments) else ()
    return ()


def _declared_name(statement: surface.Statement) -> str:
    """The name a declaration declares, or its kind for an unnamed one."""
    if "name" in type(statement).__field_specs__:
        return str(getattr(statement, "name"))
    return type(statement).__name__


def _children(node: dx.Model) -> Iterator[dx.Model]:
    """The model-valued fields of a syntax node, in field order."""
    for name in type(node).__field_specs__:
        value = getattr(node, name)
        pending = [value]
        while pending:
            item = pending.pop(0)
            if isinstance(item, dx.Model):
                yield item
            elif isinstance(item, tuple | list):
                pending[:0] = list(item)


def _telescope(elaborator: _Elaborator, statement: surface.Statement) -> Telescope:
    """The static binders in scope throughout a declaration."""
    if isinstance(statement, surface.QiecComputationDecl):
        return elaborator._computation_telescope(statement)
    binders = getattr(statement, "binders", None)
    if isinstance(binders, tuple) and all(
        isinstance(binder, surface.QiecBinder) for binder in binders
    ):
        return elaborator._lower_telescope(binders)
    return ()


def tensor_sites(
    flat: FlatProgram,
    *,
    module_name: str,
    file_path: str,
    checking: bool = False,
) -> tuple[TensorSite, ...]:
    """Every site of an interpreted program whose layout depends on its axes.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    module_name : str
        The name its identities derive from.
    file_path : str
        The root file, recorded on diagnostics.
    checking : bool
        Read the checking program, where a functor's body is written once
        at its parameters' abstract types, instead of the run-time program,
        where it is written once per instance. A program with no functor
        parameter has one program, read either way.

    Returns
    -------
    tuple[TensorSite, ...]
        The sites with two or more axes, in the order the program
        declares them; a site the
        source map does not place in a file is omitted, since no file
        writes it.

    Raises
    ------
    QiecDiagnosticError
        If a declaration of the data layer, or a written axis, is
        rejected.
    """
    module = flat.checking if checking and flat.checking is not None else flat.module
    source, _expansion = prepared_source(
        module, module_name=module_name, file_path=file_path
    )
    elaborator = _Elaborator(source)
    elaborator.declare_data_layer()
    declare_scoped_types(elaborator)
    elaborator._declare_records()
    found: list[TensorSite] = []

    def record(
        statement: surface.Statement,
        line: int,
        col: int,
        form: SiteForm,
        axes: tuple[surface.QiecTypeExpr, ...],
        scope: Telescope,
    ) -> None:
        written = tuple(isinstance(axis, QiecFinType) for axis in axes)
        if len(axes) < 2:
            return
        location = flat.source_map.locate(line, col)
        if location is None:
            return
        found.append(
            TensorSite(
                file=location.file,
                line=location.line,
                column=col,
                form=form,
                declaration=_declared_name(statement),
                written=written,
                dimensions=tuple(
                    elaborator._axis_dimension(axis, scope, None) for axis in axes
                ),
            )
        )

    for statement in elaborator.statements:
        scope = _telescope(elaborator, statement)
        pending: list[dx.Model] = [statement]
        while pending:
            node = pending.pop(0)
            if isinstance(node, LetExprTabulation):
                binders: tuple[LetAxisBinder, ...] = node.binders
                record(
                    statement,
                    node.line,
                    node.col,
                    "tabulation",
                    tuple(binder.axis for binder in binders),
                    scope,
                )
            elif isinstance(node, QiecTensorType | surface.QiecTypeApplication):
                record(
                    statement,
                    node.line,
                    node.col,
                    "type",
                    _axes_of(elaborator, node, scope),
                    scope,
                )
            pending[:0] = list(_children(node))
    return tuple(found)


__all__ = ["SiteForm", "TensorSite", "tensor_sites"]
