"""Categories, items, and meanings as first-order terms.

A deduction writes its categories and items as object expressions
(``Fwd(S, NP)``, ``S \\ NP``, ``span(I, J, X, F)``) and its lexical
meanings as let expressions (``Lam(x, App(dog, x))``). Expansion reasons
about both as first-order terms over the deduction's atoms: a name that is
not an atom is a variable. This module converts between the source forms
and `Term`, and implements the operations expansion needs on terms:
substitution, matching, unification, depth, and renaming.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal

import didactic.api as dx

from quivers.dsl.ast_nodes.deduction_parts import LABEL_SEPARATOR
from quivers.dsl.ast_nodes import (
    LetExprCall,
    LetExprLiteral,
    LetExprNode,
    LetExprString,
    LetExprVar,
    ObjectEffectApply,
    ObjectExpr,
    ObjectSlash,
    TypeName,
)
from quivers.dsl.ast_nodes.objects import ObjectFeatures
from quivers.dsl.lexical.errors import LexicalError


class Term(dx.TaggedUnion, discriminator="kind"):
    """A first-order term over a deduction's atoms."""


class Variable(Term):
    """A variable.

    Parameters
    ----------
    name
        The variable's name.
    """

    name: str
    kind: Literal["variable"] = "variable"


class Node(Term):
    """An atom, an application, a slash, or an atom at feature values.

    Parameters
    ----------
    head
        The atom, the applied symbol, the slash (``/`` or ``\\``), or the
        featured atom.
    args
        The arguments; empty for an atom.
    form
        How the source spells it: ``atom``, ``apply``, ``slash``,
        ``features``, ``integer``, or ``string``.
    """

    head: str
    args: tuple[Term, ...] = ()
    form: Literal["atom", "apply", "slash", "features", "integer", "string"] = "atom"
    kind: Literal["node"] = "node"


def atom(name: str) -> Node:
    """The atom of a name.

    Parameters
    ----------
    name : str
        The atom.

    Returns
    -------
    Node
        The atom as a term.
    """
    return Node(head=name)


def apply(head: str, *args: Term) -> Node:
    """Apply a symbol.

    Parameters
    ----------
    head : str
        The symbol.
    *args : Term
        Its arguments.

    Returns
    -------
    Node
        The application.
    """
    return Node(head=head, args=args, form="apply")


def from_object(
    expr: ObjectExpr, is_atom: Callable[[str], bool], *, owner: str
) -> Term:
    """Read an object expression as a term.

    Parameters
    ----------
    expr : ObjectExpr
        A category or an item.
    is_atom : Callable[[str], bool]
        Whether a bare name is an atom rather than a variable.
    owner : str
        What the expression belongs to, for diagnostics.

    Returns
    -------
    Term
        The term.

    Raises
    ------
    LexicalError
        If the expression is not a category: a product, a coproduct, a
        space, or a schema spine.
    """
    if isinstance(expr, TypeName):
        if expr.name.isdigit():
            return Node(head=expr.name, form="integer")
        if is_atom(expr.name) or LABEL_SEPARATOR in expr.name:
            return atom(expr.name)
        return Variable(name=expr.name)
    if isinstance(expr, ObjectEffectApply):
        return Node(
            head=expr.effect,
            args=tuple(from_object(a, is_atom, owner=owner) for a in expr.args),
            form="apply",
        )
    if isinstance(expr, ObjectSlash):
        return Node(
            head=expr.direction,
            args=(
                from_object(expr.result, is_atom, owner=owner),
                from_object(expr.argument, is_atom, owner=owner),
            ),
            form="slash",
        )
    if isinstance(expr, ObjectFeatures):
        return Node(
            head=expr.atom,
            args=tuple(from_object(a, is_atom, owner=owner) for a in expr.features),
            form="features",
        )
    raise LexicalError(
        f"{owner}: a {type(expr).__name__} is not a category",
        _line(expr),
        _col(expr),
    )


def to_object(term: Term, line: int = 0, col: int = 0) -> ObjectExpr:
    """Write a term as an object expression.

    Parameters
    ----------
    term : Term
        The term.
    line : int
        The line the expression carries.
    col : int
        The column the expression carries.

    Returns
    -------
    ObjectExpr
        The expression.

    Raises
    ------
    LexicalError
        If the term is a string, which no category spells.
    """
    if isinstance(term, Variable):
        return TypeName(name=term.name, line=line, col=col)
    assert isinstance(term, Node)
    if term.form in ("atom", "integer"):
        return TypeName(name=term.head, line=line, col=col)
    if term.form == "slash":
        result, argument = term.args
        assert term.head in ("/", "\\")
        return ObjectSlash(
            result=to_object(result, line, col),
            argument=to_object(argument, line, col),
            direction="/" if term.head == "/" else "\\",
            line=line,
            col=col,
        )
    if term.form == "features":
        return ObjectFeatures(
            atom=term.head,
            features=tuple(to_object(a, line, col) for a in term.args),
            line=line,
            col=col,
        )
    if term.form == "string":
        raise LexicalError(f"the string {term.head!r} is not a category", line, col)
    return ObjectEffectApply(
        effect=term.head,
        args=tuple(to_object(a, line, col) for a in term.args),
        line=line,
        col=col,
    )


def from_meaning(
    node: LetExprNode,
    *,
    owner: str,
    variables: frozenset[str] = frozenset(),
) -> Term:
    """Read a lexical meaning as a term.

    A name is a variable when it is one of ``variables`` (a template's
    parameter, a category variable); every other name is a constant: an
    atom, or a name a binder binds.

    Parameters
    ----------
    node : LetExprNode
        The meaning.
    owner : str
        What the meaning belongs to, for diagnostics.
    variables : frozenset[str]
        The names that are variables.

    Returns
    -------
    Term
        The term.

    Raises
    ------
    LexicalError
        If the meaning holds something other than constructor
        applications, names, integers, and strings.
    """
    if isinstance(node, LetExprVar):
        if node.name in variables:
            return Variable(name=node.name)
        return atom(node.name)
    if isinstance(node, LetExprCall):
        if node.arg_names and any(node.arg_names):
            raise LexicalError(
                f"{owner}: a meaning applies {node.func!r} to positional arguments",
                node.line,
                node.col,
            )
        return Node(
            head=node.func,
            args=tuple(
                from_meaning(a, owner=owner, variables=variables) for a in node.args
            ),
            form="apply",
        )
    if isinstance(node, LetExprLiteral) and node.integral:
        return Node(head=str(int(node.value)), form="integer")
    if isinstance(node, LetExprString):
        return Node(head=node.value, form="string")
    raise LexicalError(
        f"{owner}: a meaning is a term of constructors, names, and integers, "
        f"not a {type(node).__name__}",
        _line(node),
        _col(node),
    )


def to_meaning(term: Term, line: int = 0, col: int = 0) -> LetExprNode:
    """Write a term as a lexical meaning.

    Parameters
    ----------
    term : Term
        The term.
    line : int
        The line the expression carries.
    col : int
        The column the expression carries.

    Returns
    -------
    LetExprNode
        The meaning.
    """
    if isinstance(term, Variable):
        return LetExprVar(name=term.name, line=line, col=col)
    assert isinstance(term, Node)
    if term.form == "integer":
        return LetExprLiteral(value=int(term.head), integral=True, line=line, col=col)
    if term.form == "string":
        return LetExprString(value=term.head, line=line, col=col)
    if not term.args and term.form != "apply":
        return LetExprVar(name=term.head, line=line, col=col)
    return LetExprCall(
        func=term.head,
        args=tuple(to_meaning(a, line, col) for a in term.args),
        line=line,
        col=col,
    )


def substitute(term: Term, mapping: Mapping[str, Term]) -> Term:
    """Replace variables by terms.

    Parameters
    ----------
    term : Term
        The term.
    mapping : Mapping[str, Term]
        The replacement of each variable; others stay.

    Returns
    -------
    Term
        The term after replacement.
    """
    if isinstance(term, Variable):
        return mapping.get(term.name, term)
    assert isinstance(term, Node)
    if not term.args:
        return term
    return term.with_(args=tuple(substitute(a, mapping) for a in term.args))


def variables_of(term: Term) -> tuple[str, ...]:
    """The variables of a term, in order of first occurrence.

    Parameters
    ----------
    term : Term
        The term.

    Returns
    -------
    tuple[str, ...]
        The variables.
    """
    found: dict[str, None] = {}

    def visit(t: Term) -> None:
        if isinstance(t, Variable):
            found.setdefault(t.name, None)
            return
        assert isinstance(t, Node)
        for a in t.args:
            visit(a)

    visit(term)
    return tuple(found)


def depth(term: Term) -> int:
    """The constructor depth of a term: an atom or a variable is 0.

    Parameters
    ----------
    term : Term
        The term.

    Returns
    -------
    int
        The depth.
    """
    if isinstance(term, Variable):
        return 0
    assert isinstance(term, Node)
    if not term.args:
        return 0
    return 1 + max(depth(a) for a in term.args)


def match(
    pattern: Term, term: Term, bindings: Mapping[str, Term] | None = None
) -> dict[str, Term] | None:
    """Match a pattern against a term, binding the pattern's variables.

    The term's own variables are constants to the match.

    Parameters
    ----------
    pattern : Term
        The pattern.
    term : Term
        The term.
    bindings : Mapping[str, Term] | None
        Bindings that must hold.

    Returns
    -------
    dict[str, Term] | None
        The bindings, or None when the term is no instance.
    """
    result = dict(bindings or {})

    def visit(p: Term, t: Term) -> bool:
        if isinstance(p, Variable):
            bound = result.get(p.name)
            if bound is None:
                result[p.name] = t
                return True
            return bound == t
        assert isinstance(p, Node)
        if not isinstance(t, Node):
            return False
        if p.head != t.head or p.form != t.form or len(p.args) != len(t.args):
            return False
        return all(visit(a, b) for a, b in zip(p.args, t.args, strict=True))

    return result if visit(pattern, term) else None


def unify(left: Term, right: Term) -> dict[str, Term] | None:
    """A most general unifier of two terms, with the occurs check.

    Parameters
    ----------
    left : Term
        One term.
    right : Term
        The other; its variables are distinct from the first's when the
        caller renamed them apart.

    Returns
    -------
    dict[str, Term] | None
        The unifier, fully applied, or None when the terms do not unify.
    """
    solution: dict[str, Term] = {}

    def walk(t: Term) -> Term:
        while isinstance(t, Variable) and t.name in solution:
            t = solution[t.name]
        return t

    def occurs(name: str, t: Term) -> bool:
        t = walk(t)
        if isinstance(t, Variable):
            return t.name == name
        assert isinstance(t, Node)
        return any(occurs(name, a) for a in t.args)

    def visit(a: Term, b: Term) -> bool:
        a, b = walk(a), walk(b)
        if isinstance(a, Variable) and isinstance(b, Variable) and a.name == b.name:
            return True
        if isinstance(a, Variable):
            if occurs(a.name, b):
                return False
            solution[a.name] = b
            return True
        if isinstance(b, Variable):
            return visit(b, a)
        assert isinstance(a, Node) and isinstance(b, Node)
        if a.head != b.head or a.form != b.form or len(a.args) != len(b.args):
            return False
        return all(visit(x, y) for x, y in zip(a.args, b.args, strict=True))

    if not visit(left, right):
        return None

    def resolve(t: Term) -> Term:
        t = walk(t)
        if isinstance(t, Variable):
            return t
        assert isinstance(t, Node)
        if not t.args:
            return t
        return t.with_(args=tuple(resolve(a) for a in t.args))

    return {name: resolve(value) for name, value in solution.items()}


def rename(term: Term, suffix: str) -> Term:
    """Rename every variable apart by a suffix.

    Parameters
    ----------
    term : Term
        The term.
    suffix : str
        Appended to each variable's name.

    Returns
    -------
    Term
        The renamed term.
    """
    return substitute(
        term, {name: Variable(name=name + suffix) for name in variables_of(term)}
    )


def render(term: Term) -> str:
    """Spell a term as source writes it.

    Parameters
    ----------
    term : Term
        The term.

    Returns
    -------
    str
        The spelling.
    """
    if isinstance(term, Variable):
        return term.name
    assert isinstance(term, Node)
    if term.form == "string":
        return f'"{term.head}"'
    if not term.args:
        return term.head
    if term.form == "slash":
        left, right = term.args
        return f"({render(left)} {term.head} {render(right)})"
    if term.form == "features":
        return f"{term.head}[{', '.join(render(a) for a in term.args)}]"
    return f"{term.head}({', '.join(render(a) for a in term.args)})"


def _line(expr: ObjectExpr | LetExprNode) -> int:
    """The line of an object expression.

    Parameters
    ----------
    expr : ObjectExpr | LetExprNode
        The expression.

    Returns
    -------
    int
        Its line, 0 when it records none.
    """
    value = getattr(expr, "line", 0)
    return value if isinstance(value, int) else 0


def _col(expr: ObjectExpr | LetExprNode) -> int:
    """The column of an object expression.

    Parameters
    ----------
    expr : ObjectExpr | LetExprNode
        The expression.

    Returns
    -------
    int
        Its column, 0 when it records none.
    """
    value = getattr(expr, "col", 0)
    return value if isinstance(value, int) else 0


__all__ = [
    "Node",
    "Term",
    "Variable",
    "apply",
    "atom",
    "depth",
    "from_meaning",
    "from_object",
    "match",
    "rename",
    "render",
    "substitute",
    "to_meaning",
    "to_object",
    "unify",
    "variables_of",
]
