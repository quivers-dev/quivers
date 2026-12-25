"""Elaboration of typed holes into the checked core.

A value hole ``?x`` elaborates to the core term
[`HoleValue`][quivers.qiec.terms.HoleValue] at its goal type: the type
written after it (``?x : T``) or, bidirectionally, the type the position it
stands in expects. A hole with neither has no goal, and is refused with the
annotation to write. A type hole ``?A`` elaborates to the opaque family
``?A`` with no constructors (one per name per module), so the checker treats
it as an unknown type distinct from every other type.

In the flat program static interpretation builds, the holes of an imported
module are named by their module (``lib:x``), as its declarations are, so
two modules' holes are never filled, or unified, by coincidence of names.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING

import didactic.api as dx

from quivers._values import HeldValue
from quivers.dsl import ast_nodes as surface
from quivers.dsl.ast_nodes.holes import LetExprHole, QiecTypeHole
from quivers.dsl.ast_nodes.qiec import QiecTypeExpr
from quivers.qiec.checking import CheckContext
from quivers.qiec.declarations import FamilyDecl
from quivers.qiec.holes import type_hole_name
from quivers.qiec.identifiers import FamilyId
from quivers.qiec.names import MODULE_SEPARATOR, module_qualified, split_module
from quivers.qiec.terms import HoleValue, Value
from quivers.qiec.types import StaticArgument, TypeExpr
from quivers.qiec.kinds import Telescope
from quivers.qiec.phrases import mention_static, phrase

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


type _HoleNode = LetExprHole | QiecTypeHole
"""A typed hole of the surface syntax."""


def surface_holes(node: HeldValue) -> Iterator[_HoleNode]:
    """Every typed hole of a surface node, in source order.

    Parameters
    ----------
    node : HeldValue
        A surface node, a tuple of them, or a leaf.

    Yields
    ------
    LetExprHole or QiecTypeHole
        Each hole, outermost first.
    """
    pending: list[HeldValue] = [node]
    while pending:
        item = pending.pop()
        if isinstance(item, LetExprHole | QiecTypeHole):
            yield item
        if isinstance(item, tuple):
            pending.extend(reversed(item))
        elif isinstance(item, dx.Model):
            pending.extend(
                reversed([getattr(item, name) for name in type(item).__field_specs__])
            )


def _qualified(node: HeldValue, prefix: str) -> HeldValue:
    """Name every hole of a node by the module it belongs to.

    Parameters
    ----------
    node : HeldValue
        A surface node of an imported module's declaration.
    prefix : str
        The module path its declarations are qualified by.

    Returns
    -------
    HeldValue
        The node, rebuilt where a hole was renamed and otherwise itself.
    """
    if isinstance(node, LetExprHole | QiecTypeHole):
        renamed = (
            node.name
            if MODULE_SEPARATOR in node.name
            else module_qualified(prefix, node.name)
        )
        if isinstance(node, LetExprHole) and node.type_expr is not None:
            qualified = _qualified(node.type_expr, prefix)
            assert isinstance(qualified, QiecTypeExpr)
            return node.with_(name=renamed, type_expr=qualified)
        return node.with_(name=renamed)
    if isinstance(node, tuple):
        items = tuple(_qualified(item, prefix) for item in node)
        return node if all(a is b for a, b in zip(items, node)) else items
    if isinstance(node, dx.Model):
        changed = {}
        for name in type(node).__field_specs__:
            value = getattr(node, name)
            rewritten = _qualified(value, prefix)
            if rewritten is not value:
                changed[name] = rewritten
        return node.with_(**changed) if changed else node
    return node


def qualify_holes(module: surface.Module) -> surface.Module:
    """Name the holes of imported modules' declarations by their module.

    A declaration of an imported module is named ``path:name`` in the flat
    program; its holes become ``path:x`` and ``path:?A`` in the same way,
    and a root module's holes keep their names.

    Parameters
    ----------
    module : surface.Module
        The flat program.

    Returns
    -------
    surface.Module
        The program with every imported hole qualified; the module itself
        when nothing changes.
    """
    statements = []
    changed = False
    for statement in module.statements:
        name = getattr(statement, "name", None)
        prefix = split_module(name)[0] if isinstance(name, str) else None
        rewritten = statement if prefix is None else _qualified(statement, prefix)
        changed = changed or rewritten is not statement
        statements.append(rewritten)
    return module.with_(statements=tuple(statements)) if changed else module


class _HoleElaboration:
    """Elaborator mixin for typed holes."""

    def _declare_type_holes(self: _Elaborator) -> None:
        """Declare the opaque family of every type hole of the source.

        Every type hole of one name denotes one unknown type, so each
        distinct name declares one family, with no binders and no
        constructors.

        Raises
        ------
        QiecDiagnosticError
            If a type hole's family name is already declared, which no
            source declaration can cause.
        """
        for statement in self.statements:
            for hole in surface_holes(statement):
                if not isinstance(hole, QiecTypeHole):
                    continue
                module_path, local = split_module(hole.name)
                name = (
                    type_hole_name(local)
                    if module_path is None
                    else module_qualified(module_path, type_hole_name(local))
                )
                if name in self.families:
                    continue
                self.families[name] = FamilyDecl(
                    id=FamilyId.owned(self.source.module_name, name, "family", name),
                    name=name,
                    parameters=(),
                    indices=(),
                    constructors=(),
                    closed=False,
                )

    def _lower_type_hole(
        self: _Elaborator,
        authored: QiecTypeHole,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> TypeExpr:
        """Lower ``?A`` to the type of its opaque family.

        Parameters
        ----------
        authored : QiecTypeHole
            The type hole.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        TypeExpr
            The family's type.
        """
        module_path, local = split_module(authored.name)
        name = (
            type_hole_name(local)
            if module_path is None
            else module_qualified(module_path, type_hole_name(local))
        )
        return self._lower_type(
            surface.QiecTypeName(name=name, line=authored.line, col=authored.col),
            scope,
            static_bindings,
        )

    def _lower_hole_value(
        self: _Elaborator,
        authored: LetExprHole,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
    ) -> Value:
        """Lower ``?x`` or ``?x : T`` to a hole at its goal type.

        Parameters
        ----------
        authored : LetExprHole
            The hole.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the position, which identifies the hole.
        expected : TypeExpr or None
            The type the position expects, when it fixes one.

        Returns
        -------
        Value
            The hole term.

        Raises
        ------
        QiecDiagnosticError
            With code ``qiec-hole-goal`` if neither an annotation nor the
            position fixes the hole's type, or if the annotation differs
            from the expected type.
        """
        goal = (
            None
            if authored.type_expr is None
            else self._lower_type(authored.type_expr, scope, static_bindings)
        )
        if goal is None:
            if expected is None:
                self._fail(
                    authored,
                    f"the goal type of ?{authored.name} is not fixed by its "
                    f"position; write ?{authored.name} : T",
                    code="qiec-hole-goal",
                )
            goal = expected
        elif expected is not None and goal != expected:
            self._fail(
                authored,
                phrase(
                    f"?{authored.name} is annotated ",
                    mention_static(goal),
                    ", but its position expects ",
                    mention_static(expected),
                ),
                code="qiec-hole-goal",
            )
        return HoleValue(
            name=authored.name,
            type=goal,
            origin=self._origin(authored, path, "hole"),
        )


__all__ = ["qualify_holes", "surface_holes"]
