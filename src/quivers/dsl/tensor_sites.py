"""Where a program writes tensor axes, and which types those axes are.

A tensor's layout is the order of its axes, and source fixes that order in
three forms: a written tensor type (``Real[Subject, Item]``, ``(E)[A, B]``),
whose axes are in the order written, a tabulation (``for s : Subject,
i : Item. e``), whose axes are its binders' in the order written, and an
indexed weight of a relation (``weight=emit[x, y]``), whose field is laid
out over its indices' domains in the order written. A tool
that reasons about layouts, such as a migration between releases whose
layout rules differ, needs the type each written axis denotes: a name may
be an object, an index sort, a record, an alias of ``Fin n``, or an
abstract family of a functor parameter, and a functor body written once
denotes different axes at each of its instances.

`tensor_sites` answers that from an interpreted module graph without
checking any computation body. It declares the program's data layer
(families, index sorts, records, effects), then elaborates each written
axis of every tensor type and tabulation in the scope of its declaration's
static binders, and reads the domain of each index of a relation's
weights as the relation's check reads it. Each site is located in the file that wrote it through the
graph's source map, so a functor body's site is reported once per instance
of the functor in the run-time program, and once, at its parameters'
abstract types, in the checking program.

Every site with two or more axes is reported: a site whose axes are all
written ``Fin n`` at an instance may be written with names in the functor
body the instance copies.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal, Protocol

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.dsl import ast_nodes as surface
from quivers.dsl.ast_nodes.axes import (
    LetAxisBinder,
    LetExprTabulation,
    QiecFinType,
    QiecTensorType,
)
from quivers.dsl.ast_nodes.qiec import (
    QiecRelationArc,
    QiecRelationBinder,
    QiecRelationDecl,
    QiecRelationItem,
    QiecRelationMark,
    QiecRelationSchema,
)
from quivers.dsl.modules.interpret import FlatProgram
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import _Elaborator, kept_or_prepared_source
from quivers.dsl._abstract_relation_primitives import _Domain, _SchemaChecker
from quivers.dsl._relation_expansion import RelationExpansionError
from quivers.dsl._scoped_interpretations import declare_scoped_types
from quivers.qiec.kinds import Telescope
from quivers.qiec.types import IndexTerm

SiteForm = Literal["type", "tabulation", "weight"]
"""A written tensor type, a tabulation's binders, or a relation weight's
indices."""


class TensorSite(ValueModel):
    """One written list of tensor axes, and the axes it denotes.

    Parameters
    ----------
    file : str
        The label of the file that writes the site, as the module graph's
        source map records it.
    line : int
        The site's 1-based line in that file; for a weight, the line of
        the arc or boundary entry whose weight it is.
    column : int
        The site's 0-based column; for a weight, its entry's.
    form : {"type", "tabulation", "weight"}
        A written tensor type, a tabulation, or a relation weight.
    declaration : str
        The name, in the interpreted program, of the declaration holding
        the site; a functor body's site has one declaration per instance.
    written : tuple[bool, ...]
        For each axis in written order, whether it is written ``Fin n``,
        or for a weight, whether its index ranges over integers.
    dimensions : tuple[IndexTerm, ...]
        The axes the site denotes, in written order.
    """

    file: str
    line: int
    column: int
    form: SiteForm
    declaration: str
    written: tuple[bool, ...]
    dimensions: tuple[IndexTerm, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _Recorder(Protocol):
    """Records one site of a declaration."""

    def __call__(
        self,
        statement: surface.Statement,
        line: int,
        col: int,
        form: SiteForm,
        axes: tuple[surface.QiecTypeExpr, ...],
        scope: Telescope,
    ) -> None:
        """Record the site written at a line and column.

        Parameters
        ----------
        statement : surface.Statement
            The declaration that writes it.
        line : int
            Its line in the interpreted program.
        col : int
            Its column.
        form : SiteForm
            How it fixes its axes.
        axes : tuple[surface.QiecTypeExpr, ...]
            Its written axes.
        scope : Telescope
            The static binders its axes are elaborated in.
        """
        ...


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


def _scoped_roots(
    elaborator: _Elaborator, statement: surface.Statement
) -> Iterator[tuple[dx.Model, Telescope]]:
    """The parts of a declaration, each with the static binders in its scope.

    A family's header and record body are in the scope of its parameters,
    and each constructor is in the scope of the family's parameters and
    its own binders, as the family's declaration lowers them. Any other
    declaration is one part, in the scope of its own binders.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, its data layer declared.
    statement : surface.Statement
        A declaration of the program.

    Returns
    -------
    Iterator[tuple[dx.Model, Telescope]]
        Each part and its scope; a family's constructors follow its header.

    Raises
    ------
    QiecDiagnosticError
        If a binder of the declaration is malformed or its sort is unknown.
    """
    if not isinstance(statement, surface.QiecFamilyDecl):
        yield statement, _telescope(elaborator, statement)
        return
    parameters = elaborator.families[statement.name].parameters
    yield statement, parameters
    for constructor in statement.constructors:
        yield (
            constructor,
            (
                *parameters,
                *elaborator._lower_telescope(constructor.binders),
            ),
        )


class _BinderDomains(_SchemaChecker):
    """The relation check's reading of schema binder domains and dimensions.

    A binder's domain and an axis's dimension read the module's objects and
    nothing of the relation's tapes, so the reading holds for a relation over
    numbered alphabets, which the schema check of abstract alphabets does not
    take.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, its data layer declared.
    declaration : QiecRelationDecl
        The relation.
    """

    def __init__(self, elaborator: _Elaborator, declaration: QiecRelationDecl) -> None:
        self.elaborator = elaborator
        self.declaration = declaration


def _weight_dimensions(
    checker: _BinderDomains,
    item: QiecRelationArc | QiecRelationMark,
    env: dict[str, _Domain],
) -> tuple[tuple[bool, ...], tuple[IndexTerm, ...]] | None:
    """The axes an entry's indexed weight is laid out over, in written order.

    Parameters
    ----------
    checker : _BinderDomains
        The relation's reading of each domain.
    item : QiecRelationArc or QiecRelationMark
        An entry of the relation.
    env : dict[str, _Domain]
        The schema variables in scope, by name.

    Returns
    -------
    tuple of (tuple[bool, ...], tuple[IndexTerm, ...]) or None
        Whether each index ranges over integers, and its dimension; None
        for a constant weight, a weight with fewer than two indices, or an
        index that is not a schema variable in scope, which the relation's
        check refuses.
    """
    weight = item.weight
    if weight.constant is not None or len(weight.indices) < 2:
        return None
    domains: list[_Domain] = []
    for term in weight.indices:
        if term.form != "name" or term.value or term.name not in env:
            return None
        domains.append(env[term.name])
    return (
        tuple(isinstance(domain, range) for domain in domains),
        tuple(checker.dimension(domain) for domain in domains),
    )


def _relation_weights(
    elaborator: _Elaborator, declaration: QiecRelationDecl
) -> Iterator[
    tuple[QiecRelationArc | QiecRelationMark, tuple[bool, ...], tuple[IndexTerm, ...]]
]:
    """Each entry of a relation whose weight has two or more indices.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, its data layer declared.
    declaration : QiecRelationDecl
        The relation.

    Yields
    ------
    tuple
        The entry, whether each index of its weight ranges over integers,
        and the dimension of each, in written order.

    Raises
    ------
    QiecDiagnosticError
        If a binder's domain does not resolve, as the
        relation's check refuses it.
    """
    try:
        checker = _BinderDomains(elaborator, declaration)
        pending: list[tuple[QiecRelationItem, dict[str, _Domain]]] = [
            (item, {}) for item in declaration.body
        ]
        while pending:
            item, env = pending.pop(0)
            if isinstance(item, QiecRelationSchema):
                local = dict(env)
                binder: QiecRelationBinder
                for binder in item.binders:
                    local[binder.name] = checker.domain(binder)
                pending[:0] = [(child, local) for child in item.body]
            elif isinstance(item, QiecRelationArc | QiecRelationMark):
                read = _weight_dimensions(checker, item, env)
                if read is not None:
                    yield item, read[0], read[1]
    except RelationExpansionError as error:
        raise QiecDiagnosticError(
            str(error),
            code="qiec-relation-declaration",
            file=elaborator.source.file_path,
            line=error.line or declaration.line,
            column=error.col if error.line else declaration.col,
        ) from error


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
        If a declaration of the data layer, a written axis, or a domain a
        relation's schema variable ranges over is rejected.
    """
    module = flat.checking if checking and flat.checking is not None else flat.module
    source = kept_or_prepared_source(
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
        if isinstance(statement, QiecRelationDecl):
            for item, integers, dimensions in _relation_weights(elaborator, statement):
                location = flat.source_map.locate(item.line, item.col)
                if location is None:
                    continue
                found.append(
                    TensorSite(
                        file=location.file,
                        line=location.line,
                        column=item.col,
                        form="weight",
                        declaration=statement.name,
                        written=integers,
                        dimensions=dimensions,
                    )
                )
            continue
        for root, scope in _scoped_roots(elaborator, statement):
            _walk(elaborator, statement, root, scope, record)
    return tuple(found)


def _walk(
    elaborator: _Elaborator,
    statement: surface.Statement,
    root: dx.Model,
    scope: Telescope,
    record: _Recorder,
) -> None:
    """Record every tensor type and tabulation below one part of a declaration.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, its data layer declared.
    statement : surface.Statement
        The declaration the part belongs to.
    root : dx.Model
        The part.
    scope : Telescope
        The static binders in the part's scope.
    record : _Recorder
        Called with each site found.

    Raises
    ------
    QiecDiagnosticError
        If a written axis does not elaborate.
    """
    pending: list[dx.Model] = [root]
    while pending:
        node = pending.pop(0)
        if node is not root and isinstance(node, surface.QiecFamilyConstructor):
            continue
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


__all__ = ["SiteForm", "TensorSite", "tensor_sites"]
