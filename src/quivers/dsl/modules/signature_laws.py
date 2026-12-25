"""The laws of a signature, with what the names they write denote.

A law's sides, guard and tolerance are value expressions in the signature's
scope: a call applies a computation or a constructor, and a bare name that
no declaration in scope has is a variable of the law. A `SignatureLawText`
is a law as written with each name it reads from the scope and what that
name is; every other free name of the law is a variable.

A law without a guard and a tolerance whose sides apply only the
signature's own computations to variables is an equation of the signature's
theory, and `theory_equation` gives it as one. A conditional law and a law
within a tolerance are no equations: neither is ever given to a theory,
and `implies` never takes either for an equality of the same sides.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from typing import Literal

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    LetExprCall,
    LetExprLiteral,
    LetExprNode,
    LetExprVar,
    QiecConstructorValue,
)
from quivers.dsl.ast_nodes.module_language import LawDecl
from quivers.dsl.ast_nodes.structural import EquationDecl
from quivers.dsl.let_expr_traversal import (
    free_let_names,
    map_let_expr,
    substitute_let_expr,
)
from quivers.qiec._json import JsonValue
from quivers.structural.patterns import PatternSyntax

type LawNameRole = Literal["computation", "constructor"]
"""What a name a law reads from its scope is, as a value."""


class LawName(dx.Model):
    """A name a law reads from the signature's scope.

    Attributes
    ----------
    name : str
        The name as the law writes it: ``plus``, ``Base.rate``, ``L.Nil``.
    value : str
        What realizes it, in the program the law is read for.
    role : {"computation", "constructor"}
        Whether it is a computation or a data constructor.
    """

    name: str
    value: str
    role: LawNameRole


class SignatureLawText(dx.Model):
    """A law and the names it reads from the signature's scope.

    Attributes
    ----------
    law : LawDecl
        The law, as written.
    names : tuple[LawName, ...]
        Each name of a declaration in scope that the law writes.
    """

    law: LawDecl
    names: tuple[LawName, ...] = ()

    def parts(self) -> tuple[LetExprNode, ...]:
        """The law's expressions.

        Returns
        -------
        tuple[LetExprNode, ...]
            Its sides, then its guard and its tolerance when it has them.
        """
        return (
            self.law.left,
            self.law.right,
            *(
                part
                for part in (self.law.guard, self.law.tolerance)
                if part is not None
            ),
        )

    def variables(self) -> tuple[str, ...]:
        """The law's variables.

        Returns
        -------
        tuple[str, ...]
            Every name it reads free that is no declaration in scope, by
            first occurrence, a field ``p.l`` reading ``p``.
        """
        known = {item.name for item in self.names}
        found: dict[str, None] = {}
        for part in self.parts():
            for name in free_let_names(part):
                if name not in known:
                    found[name.partition(".")[0]] = None
        return tuple(found)


def renamed(
    term: LetExprNode, names: Mapping[str, str], variables: Mapping[str, str]
) -> LetExprNode:
    """A law's expression with its names replaced.

    Parameters
    ----------
    term : LetExprNode
        The expression.
    names : Mapping[str, str]
        The replacement of each name read from the scope, as a value and as
        the head of a call.
    variables : Mapping[str, str]
        The replacement of each variable.

    Returns
    -------
    LetExprNode
        The expression; a name a binder inside it binds is kept.
    """
    substituted = substitute_let_expr(
        term,
        {
            name: LetExprVar(name=value)
            for name, value in (*names.items(), *variables.items())
        },
        callees=names,
    )

    def head(node: LetExprNode) -> LetExprNode:
        if isinstance(node, QiecConstructorValue) and node.constructor in names:
            return node.with_(constructor=names[node.constructor])
        return node

    return map_let_expr(substituted, head)


def _without_location(value: JsonValue) -> JsonValue:
    """Serialized syntax without its source locations.

    Parameters
    ----------
    value : JsonValue
        The serialized node.

    Returns
    -------
    JsonValue
        The node with every ``line`` and ``col`` dropped.
    """
    if isinstance(value, dict):
        return {
            key: _without_location(item)
            for key, item in value.items()
            if key not in ("line", "col")
        }
    if isinstance(value, list):
        return [_without_location(item) for item in value]
    return value


class _Reading(dx.Model):
    """A law as comparable text, read in one direction.

    Each name read from the scope is replaced by what realizes it and each
    variable by its position of first occurrence, so equal texts state one
    expression up to the names of the law's variables.

    Attributes
    ----------
    left, right : str
        The sides.
    guard : str | None
        The guard, or ``None``.
    tolerance : str | None
        The tolerance, or ``None`` for an equality.
    bound : float | None
        The tolerance's value when it is a literal, which is a number that
        is not negative; ``None`` for any other tolerance and for none.
    """

    left: str
    right: str
    guard: str | None = None
    tolerance: str | None = None
    bound: float | None = None


def _reading(text: SignatureLawText) -> _Reading:
    """A law read as written.

    Parameters
    ----------
    text : SignatureLawText
        The law.

    Returns
    -------
    _Reading
        Its comparable text.
    """
    names = {item.name: item.value for item in text.names}
    variables = {name: f"#{index}" for index, name in enumerate(text.variables())}

    def key(part: LetExprNode) -> str:
        return json.dumps(
            _without_location(
                json.loads(renamed(part, names, variables).model_dump_json())
            ),
            sort_keys=True,
        )

    law = text.law
    return _Reading(
        left=key(law.left),
        right=key(law.right),
        guard=None if law.guard is None else key(law.guard),
        tolerance=None if law.tolerance is None else key(law.tolerance),
        bound=(
            float(law.tolerance.value)
            if isinstance(law.tolerance, LetExprLiteral)
            else None
        ),
    )


def implies(stated: SignatureLawText, owed: SignatureLawText) -> bool:
    """Whether a law establishes another by its form alone.

    The two relate the same sides, up to the names of their variables and
    the direction they are written in, and the first is at least as strong:

    * it holds wherever the second is claimed, since it has no guard or the
      same one;
    * its sides are at least as close. An equality implies closeness within
      any number that is not negative, and closeness within ``s`` implies
      closeness within ``t`` for ``s <= t``. The order of two tolerances is
      read from literals, so a tolerance that is another expression is
      implied by the same expression alone.

    An equality is thus never implied by a law within a tolerance, nor a
    law by the same law under a guard.

    Parameters
    ----------
    stated : SignatureLawText
        The law known to hold.
    owed : SignatureLawText
        The law to establish.

    Returns
    -------
    bool
        Whether ``stated`` establishes ``owed``.
    """
    law = stated.law
    flipped = stated.with_(law=law.with_(left=law.right, right=law.left))
    wanted = _reading(owed)
    for known in (_reading(stated), _reading(flipped)):
        if (known.left, known.right) != (wanted.left, wanted.right):
            continue
        if known.guard is not None and known.guard != wanted.guard:
            continue
        if known.tolerance == wanted.tolerance:
            return True
        if wanted.bound is None:
            continue
        if known.tolerance is None or (
            known.bound is not None and known.bound <= wanted.bound
        ):
            return True
    return False


def _variables(term: PatternSyntax) -> frozenset[str]:
    """The variables of a term of positional applications.

    Parameters
    ----------
    term : PatternSyntax
        The term.

    Returns
    -------
    frozenset[str]
        Their names.
    """
    if term.kind == "name":
        return frozenset({term.name})
    return frozenset().union(*(_variables(item) for item in term.args))


def theory_equation(
    text: SignatureLawText, operations: Collection[str]
) -> EquationDecl | None:
    """A law as an equation of its signature's theory, when it is one.

    Parameters
    ----------
    text : SignatureLawText
        The law.
    operations : Collection[str]
        The computations of the signature and of its nested modules, as a
        law writes them.

    Returns
    -------
    EquationDecl | None
        The equation when the law has no guard and no tolerance and its
        sides apply operations, by position, to variables and to such
        applications, the left side an application that has every
        variable of the right;
        ``None`` for any other law, which no theory states.
    """
    law = text.law
    if law.guard is not None or law.tolerance is not None:
        return None
    known = {item.name for item in text.names}

    def term(node: LetExprNode) -> PatternSyntax | None:
        if isinstance(node, LetExprVar):
            if node.name in known or "." in node.name:
                return None
            return PatternSyntax(
                kind="name", name=node.name, line=node.line, col=node.col
            )
        if (
            isinstance(node, LetExprCall)
            and node.func in operations
            and not any(node.arg_names)
        ):
            arguments = [term(argument) for argument in node.args]
            found = tuple(item for item in arguments if item is not None)
            if len(found) != len(arguments):
                return None
            return PatternSyntax(
                kind="apply", name=node.func, args=found, line=node.line, col=node.col
            )
        return None

    left, right = term(law.left), term(law.right)
    if left is None or right is None or left.kind == "name":
        return None
    if not _variables(right) <= _variables(left):
        return None
    return EquationDecl(
        name=law.name, left=left, right=right, line=law.line, col=law.col
    )


__all__ = [
    "LawName",
    "LawNameRole",
    "SignatureLawText",
    "implies",
    "renamed",
    "theory_equation",
]
