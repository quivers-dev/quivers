"""How a tensor comprehension is evaluated on whole tensors.

A comprehension ``for i : Fin I, j : Fin J. body`` denotes the table of
its body at every index. The machine evaluates the body once, mapped over
the indices (`quivers._positions.map_positions`), rather than once per
entry. Two rewrites of the body, each exact for a pure body, shape that
evaluation.

Hoisting a table. A comprehension inside the body whose free locals are
the enclosing indices and values already in scope is itself a table over
the enclosing indices it reads and its own. It is evaluated once, before
the enclosing one, and the body reads its entry by those indices
(`hoist_tables`). A ``let`` of the body that the inner comprehension
reads is substituted into it first, and only a comprehension the body
evaluates whenever it is evaluated is hoisted: none inside a function, a
fold, or the arm of a conditional, each of which may not run at an index.

Slicing a selection. A selection ``x[i, j]`` of a tensor in scope by
distinct indices of the table reads, at each index, one slice of ``x``.
It is rewritten to a name for that slice (`slice_selections`), which the
evaluation binds to ``x`` itself mapped along the axes the indices
select. Such a selection is a view of ``x``, so a table such as ``x[c,
n] * tapers[k, n]`` allocates nothing but its own entries.
"""

from __future__ import annotations

from collections.abc import Callable

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.qiec._models import QiecModel
from quivers.qiec.elimination import free_locals, nodes, substitute_locals
from quivers.qiec.numbers import number_kind
from quivers.qiec.primitives import PRIMITIVES
from quivers.qiec.terms import (
    Comprehension,
    ConditionalValue,
    DistributionValue,
    FieldProjection,
    Gather,
    IndexFold,
    IndexScan,
    Lambda,
    LetBinding,
    LetValue,
    LiteralValue,
    Local,
    PrimitiveApplication,
    Value,
    Var,
)
from quivers.qiec.types import BOOL, INT, REAL

__all__: list[str] = []


_DEFERRED = (Lambda, IndexFold, IndexScan, Comprehension)
"""The terms whose parts may not be evaluated when the term is."""


_SCALAR_FIELDS = frozenset((REAL, INT, BOOL))
_POINTWISE_CAPABILITIES = frozenset(
    ("arithmetic", "comparison", "boolean", "conversion")
)


def total_pointwise_scalar(term: Value, indices: frozenset[Local]) -> bool:
    """Whether a scalar expression reads broadcast views of its operands.

    Parameters
    ----------
    term : Value
        A table's body after rewriting direct selections to names.
    indices : frozenset[Local]
        The table's indices, available as broadcast integer arrays.

    Returns
    -------
    bool
        Whether the body is total pointwise arithmetic or logic over
        scalar names, literals, and the table's own indices.
    """
    if isinstance(term, Var):
        return term.local in indices or term.local.type in _SCALAR_FIELDS
    if isinstance(term, LiteralValue):
        return term.type in _SCALAR_FIELDS
    if isinstance(term, FieldProjection):
        record = term.record
        while isinstance(record, FieldProjection):
            record = record.record
        return (
            term.result_type in _SCALAR_FIELDS
            and isinstance(record, Var)
            and record.local not in indices
        )
    if not isinstance(term, PrimitiveApplication):
        return False
    signature = PRIMITIVES.get(term.name)
    return (
        signature is not None
        and signature.total
        and signature.capability in _POINTWISE_CAPABILITIES
        and signature.result in _SCALAR_FIELDS
        and all(parameter in _SCALAR_FIELDS for parameter in signature.parameters)
        and all(total_pointwise_scalar(arg, indices) for arg in term.arguments)
    )


class HoistedTable(ValueModel):
    """A comprehension of a body evaluated as a table of its own.

    Parameters
    ----------
    local : Local
        The name the body reads the table through.
    indices : tuple[Local, ...]
        The enclosing indices the comprehension reads, outermost first;
        the table's leading axes.
    table : Comprehension
        The comprehension, with every ``let`` of the body it reads
        substituted.
    """

    local: Local = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    indices: tuple[Local, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    table: Comprehension = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class SlicedSelection(ValueModel):
    """A selection of a tensor in scope by indices of the table.

    Parameters
    ----------
    local : Local
        The name the body reads the selection through.
    source : Value
        The tensor selected from, which reads no index of the table.
    indices : tuple[Local, ...]
        The indices selecting its leading axes, in order, each once.
    """

    local: Local = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    source: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    indices: tuple[Local, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def comprehension_axes(
    value: Comprehension,
) -> tuple[tuple[Comprehension, ...], Value]:
    """The comprehensions directly nested in one, and their common body.

    Parameters
    ----------
    value : Comprehension
        The outermost comprehension.

    Returns
    -------
    tuple[tuple[Comprehension, ...], Value]
        The comprehensions, outermost first, and the body of the
        innermost.
    """
    axes: list[Comprehension] = [value]
    body = value.body
    while isinstance(body, Comprehension):
        axes.append(body)
        body = body.body
    return tuple(axes), body


def reads(term: object) -> frozenset[Local]:
    """The locals a term reads that it does not bind.

    Parameters
    ----------
    term : object
        A value.

    Returns
    -------
    frozenset[Local]
        Its free locals; the binders of a fold or scan in it are bound.
    """
    folded: set[Local] = set()
    for node in nodes(term):
        if isinstance(node, IndexFold | IndexScan):
            folded.update(node.binders)
    return frozenset(free_locals(term)) - folded


def builds_distributions(term: Value) -> bool:
    """Whether a value builds a distribution anywhere in it.

    Parameters
    ----------
    term : Value
        The value.

    Returns
    -------
    bool
        ``True`` when a `DistributionValue` occurs in it.
    """
    return any(isinstance(node, DistributionValue) for node in nodes(term))


def has_conditional(term: Value) -> bool:
    """Whether a value selects between two values anywhere in it.

    Parameters
    ----------
    term : Value
        The value.

    Returns
    -------
    bool
        ``True`` when a `ConditionalValue` occurs in it.
    """
    return any(isinstance(node, ConditionalValue) for node in nodes(term))


def _rebuilt(node: QiecModel, visit: Callable[[object], object]) -> QiecModel:
    """A record over its visited parts, the record itself when none changed.

    Parameters
    ----------
    node : QiecModel
        The record.
    visit : Callable[[object], object]
        The rewrite of each part.

    Returns
    -------
    QiecModel
        The rebuilt record.
    """
    changed: dict[str, object] = {}
    for name in type(node).__field_specs__:
        part = getattr(node, name)
        if not isinstance(part, QiecModel | tuple):
            continue
        visited = visit(part)
        if visited is not part:
            changed[name] = visited
    return node.with_(**changed) if changed else node


def _parts(item: object, visit: Callable[[object], object]) -> object:
    """A tuple of parts, each visited, the tuple itself when none changed.

    Parameters
    ----------
    item : object
        The tuple, or a single part.
    visit : Callable[[object], object]
        The rewrite of each part.

    Returns
    -------
    object
        The rewritten tuple or part.
    """
    if not isinstance(item, tuple):
        return visit(item)
    visited = tuple(visit(part) for part in item)
    if all(new is old for new, old in zip(visited, item, strict=True)):
        return item
    return visited


def hoist_tables(
    body: Value,
    indices: tuple[Local, ...],
    in_scope: Callable[[Local], bool],
) -> tuple[Value, tuple[HoistedTable, ...]]:
    """Rewrite the comprehensions of a body that are tables of their own.

    Parameters
    ----------
    body : Value
        The body of a table.
    indices : tuple[Local, ...]
        The table's indices, outermost first.
    in_scope : Callable[[Local], bool]
        Whether a local is bound where the table is evaluated.

    Returns
    -------
    tuple[Value, tuple[HoistedTable, ...]]
        The body, each hoisted comprehension replaced by the selection of
        its table by the indices it reads, and the tables in the order
        they are to be evaluated, each of which may read the ones before.
    """
    tables: list[HoistedTable] = []
    readable = set(indices)

    def hoisted(
        node: Comprehension,
        lets: tuple[LetBinding, ...],
        contains: Callable[[Local], bool],
    ) -> Value:
        """A comprehension, replaced by its table's entry when it is one.

        Parameters
        ----------
        node : Comprehension
            The comprehension.
        lets : tuple[LetBinding, ...]
            The ``let`` bindings of the body in scope where it occurs,
            outermost first.
        contains : Callable[[Local], bool]
            Whether a local is bound in the surrounding scope.

        Returns
        -------
        Value
            The selection of its table, or the comprehension.
        """
        candidate: Value = node
        for binding in reversed(lets):
            if binding.binder in reads(candidate):
                candidate = substitute_locals(  # type: ignore[arg-type]
                    candidate, {binding.binder: binding.value}
                )
        if not isinstance(candidate, Comprehension):
            return node
        free = reads(candidate)
        if not all(local in readable or contains(local) for local in free):
            return node
        read = tuple(index for index in indices if index in free)
        local = Local(
            name=f"%table.{len(tables)}.{node.binder.name}", type=node.result_type
        )
        tables.append(HoistedTable(local=local, indices=read, table=candidate))
        readable.add(local)
        selected: Value = Var(local=local)
        for index in read:
            selected = Gather(
                value=selected, index=Var(local=index), result_type=node.result_type
            )
        return selected

    def visit(
        node: object, lets: tuple[LetBinding, ...], contains: Callable[[Local], bool]
    ) -> object:
        """Rewrite a part of the body.

        Parameters
        ----------
        node : object
            The part.
        lets : tuple[LetBinding, ...]
            The ``let`` bindings in scope, outermost first.
        contains : Callable[[Local], bool]
            Whether a local is bound in the surrounding scope.

        Returns
        -------
        object
            The rewritten part.
        """
        if isinstance(node, Comprehension):
            return hoisted(node, lets, contains)
        if isinstance(node, _DEFERRED):
            return node
        if isinstance(node, ConditionalValue):
            condition = visit(node.condition, lets, contains)
            if condition is node.condition:
                return node
            return node.with_(condition=condition)
        if isinstance(node, LetValue):
            bindings: list[LetBinding] = []
            scope = lets
            for binding in node.bindings:
                value = visit(binding.value, scope, contains)
                rebound = (
                    binding if value is binding.value else binding.with_(value=value)
                )
                bindings.append(rebound)
                scope = (*scope, rebound)
            rest = visit(node.body, scope, contains)
            if rest is node.body and all(
                new is old for new, old in zip(bindings, node.bindings, strict=True)
            ):
                return node
            return node.with_(bindings=tuple(bindings), body=rest)
        if isinstance(node, tuple):
            return _parts(node, lambda part: visit(part, lets, contains))
        if isinstance(node, QiecModel):
            return _rebuilt(node, lambda part: visit(part, lets, contains))
        return node

    # Pass scope membership as an argument so the recursive visitor's closure
    # cannot retain the evaluator's tensors until cyclic GC runs.
    rewritten = visit(body, (), in_scope)
    return rewritten, tuple(tables)  # type: ignore[return-value]


def slice_selections(
    body: Value,
    indices: tuple[Local, ...],
    in_scope: Callable[[Local], bool],
) -> tuple[Value, tuple[SlicedSelection, ...]]:
    """Rewrite the selections of tensors in scope by indices of a table.

    Parameters
    ----------
    body : Value
        The body of a table.
    indices : tuple[Local, ...]
        The table's indices.
    in_scope : Callable[[Local], bool]
        Whether a local is bound where the table is evaluated.

    Returns
    -------
    tuple[Value, tuple[SlicedSelection, ...]]
        The body, each longest selection of a tensor in scope by distinct
        indices of the table replaced by a name for it, and the
        selections the rewritten body reads.
    """
    index_set = frozenset(indices)
    selections: dict[Local, SlicedSelection] = {}

    def visit(node: object, contains: Callable[[Local], bool]) -> object:
        """Rewrite a part of the body.

        Parameters
        ----------
        node : object
            The part.
        contains : Callable[[Local], bool]
            Whether a local is bound in the surrounding scope.

        Returns
        -------
        object
            The rewritten part.
        """
        if isinstance(node, _DEFERRED):
            return node
        if isinstance(node, Gather):
            source = visit(node.value, contains)
            index = node.index
            if (
                isinstance(index, Var)
                and index.local in index_set
                and number_kind(node.result_type) is not None
            ):
                extended = _extended(source, index.local, contains)
                if extended is not None:
                    local = Local(
                        name=f"%slice.{len(selections)}", type=node.result_type
                    )
                    selections[local] = SlicedSelection(
                        local=local, source=extended[0], indices=extended[1]
                    )
                    return Var(local=local)
            rewritten = visit(index, contains)
            if source is node.value and rewritten is index:
                return node
            return node.with_(value=source, index=rewritten)
        if isinstance(node, tuple):
            return _parts(node, lambda part: visit(part, contains))
        if isinstance(node, QiecModel):
            return _rebuilt(node, lambda part: visit(part, contains))
        return node

    def _extended(
        source: object, index: Local, contains: Callable[[Local], bool]
    ) -> tuple[Value, tuple[Local, ...]] | None:
        """The selection a source and one more index make, if it is one.

        Parameters
        ----------
        source : object
            The rewritten source of the selection.
        index : Local
            The index selecting from it.
        contains : Callable[[Local], bool]
            Whether a local is bound in the surrounding scope.

        Returns
        -------
        tuple[Value, tuple[Local, ...]] | None
            The tensor in scope and the indices selecting it, or ``None``
            when the source reads an index of the table or a local not in
            scope, or the index already selects from it.
        """
        if isinstance(source, Var) and source.local in selections:
            known = selections[source.local]
            if index in known.indices:
                return None
            return known.source, (*known.indices, index)
        if not isinstance(source, QiecModel):
            return None
        free = reads(source)
        if free & index_set or not all(contains(local) for local in free):
            return None
        return source, (index,)  # type: ignore[return-value]

    rewritten = visit(body, in_scope)
    read = reads(rewritten)
    return rewritten, tuple(  # type: ignore[return-value]
        selection for local, selection in selections.items() if local in read
    )
