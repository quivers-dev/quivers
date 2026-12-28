"""Restrict a rule schema's instances by the terms its variables take.

A constraint of a ``rules`` line, or of ``extends S[...]``, may compare a
pattern variable of the schema with a term, as ``rules apply[e in {Fwd}]
where Y == NP`` does. At one assignment of the schema's parameters such a
constraint is a disjunction of sets of equations between terms
(`restricted`). Each set that has a solution gives one instance of the
schema: the rule with the most general unifier of its equations substituted
(`solve`), so the instance matches exactly the items the schema's rule
matches at values that satisfy the equations.

The equations are solved by first-order unification with an occurs check
over the free algebra of the deduction's terms, whose positions are the
terms ``n`` and ``N + n``. A negated equation has no most general solution
and no pattern states it, so it is refused; a rule's ``when`` condition
decides it on each match.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from itertools import product

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.dsl.ast_nodes import (
    LetExprBinOp,
    LetExprBool,
    LetExprCall,
    LetExprLiteral,
    LetExprNode,
    LetExprString,
    LetExprUnaryOp,
    LetExprVar,
    ObjectCoproduct,
    ObjectEffectApply,
    ObjectExpr,
    ObjectFeatures,
    ObjectNegated,
    ObjectOffset,
    ObjectProduct,
    ObjectScope,
    ObjectSlash,
    ObjectText,
    TypeName,
)
from quivers.dsl.emit import _emit_let_expr, _emit_object_expr
from quivers.dsl.deduction_schemata import (
    IndexValueNameError,
    SchemaError,
    SchemaValue,
    condition_names,
    evaluate_condition,
    render_value,
)

type Substitution = Mapping[str, ObjectExpr]
"""The term each solved variable stands for."""


class TermEquation(ValueModel):
    """An equation between two terms of a schema's variables.

    Parameters
    ----------
    left, right
        The sides, in the syntax of patterns.
    """

    left: ObjectExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    right: ObjectExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


type Alternative = tuple[TermEquation, ...]
"""Equations that hold together; one of a constraint's disjuncts."""


class SequenceLength(dx.Model):
    """A variable sequence of a schema and its length in an instance.

    Parameters
    ----------
    name
        The sequence: ``Z`` at length 2 has the names ``Z_1`` and ``Z_2``.
    length
        The number of its variables.
    """

    name: str
    length: int


class FixedVariable(dx.Model):
    """A variable of an instance that no term can replace.

    Parameters
    ----------
    name
        The variable.
    reason
        Why, as a relative clause of a refusal.
    """

    name: str
    reason: str


class TermScope(dx.Model):
    """What a constraint's names stand for beside the schema's parameters.

    Parameters
    ----------
    variables
        The pattern variables of the instance the constraint restricts, in
        the order the instance binds them.
    sequences
        The variable sequences of the schema, at the instance's lengths.
    fixed
        The variables no term can replace.
    constants
        The names read as constants where the constraint is written, each
        with the spelling an instance writes it by; a name has several when
        it is a constructor of several types.
    """

    variables: tuple[str, ...] = ()
    sequences: tuple[SequenceLength, ...] = ()
    fixed: tuple[FixedVariable, ...] = ()
    constants: dict[str, tuple[str, ...]] = dx.field(default_factory=dict)

    def absent(self, name: str) -> bool:
        """Whether a name is one of a sequence past its length here.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        bool
            Whether only a longer instance of the schema has the variable.
        """
        sequence, _, position = name.rpartition("_")
        return position.isdigit() and any(
            sequence == known.name and int(position) > known.length
            for known in self.sequences
        )


def restricted(
    node: LetExprNode,
    environment: Mapping[str, SchemaValue],
    values: frozenset[str],
    scope: TermScope,
    where: tuple[str, int, int],
) -> tuple[Alternative, ...]:
    """A condition at one assignment, as alternative sets of equations.

    Parameters
    ----------
    node : LetExprNode
        The condition.
    environment : Mapping[str, SchemaValue]
        The parameters' values.
    values : frozenset[str]
        The index values in scope.
    scope : TermScope
        The instance's variables and the symbols in scope.
    where : tuple[str, int, int]
        The schema's name and the constraint's location, for refusals.

    Returns
    -------
    tuple[Alternative, ...]
        The disjuncts. A condition on parameters alone is one empty
        alternative when it holds and none when it does not.

    Raises
    ------
    SchemaError
        If the condition is ill-formed (`evaluate_condition`), names
        something not in scope, names an index value that is also a
        variable of the schema, compares terms by anything but ``==``, or
        negates such a comparison.
    """
    schema, line, col = where

    def fail(message: str) -> SchemaError:
        return SchemaError(f"rules {schema}: {message}", line, col)

    def variable(name: str) -> bool:
        return name in scope.variables or scope.absent(name)

    if not compares_terms(node, variable):
        verdict = evaluate_condition(node, environment, values, where)
        if not isinstance(verdict, bool):
            raise fail(f"a constraint is {render_value(verdict)!r}, not a condition")
        return ((),) if verdict else ()
    if isinstance(node, LetExprBinOp) and node.op in ("&&", "||"):
        left, right = (
            restricted(side, environment, values, scope, where)
            for side in (node.left, node.right)
        )
        if node.op == "||":
            return (*left, *right)
        return tuple((*one, *other) for one, other in product(left, right))
    for name in sorted(condition_names(node) & values):
        if name in scope.variables:
            raise IndexValueNameError(
                f"rules {schema}: {name!r} is an index value and a variable of the "
                f"schema's patterns, so `{_emit_let_expr(node)}` does not say which "
                "it means; rename the variable, or declare the name as an atom of "
                "the deduction that writes the schema",
                line,
                col,
                name,
            )
    if isinstance(node, LetExprBinOp) and node.op == "==":
        names = condition_names(node)
        for closed in scope.fixed:
            if closed.name in names:
                raise fail(
                    f"`{_emit_let_expr(node)}` restricts {closed.name!r}, "
                    f"{closed.reason}"
                )
        if any(scope.absent(name) for name in names):
            return ()
        return (
            (
                TermEquation(
                    left=_term(node.left, environment, values, scope, schema, fail),
                    right=_term(node.right, environment, values, scope, schema, fail),
                ),
            ),
        )
    negated = isinstance(node, LetExprBinOp) and node.op == "!="
    if negated or isinstance(node, LetExprUnaryOp) and node.op == "not":
        raise fail(
            f"`{_emit_let_expr(node)}` excludes a term, which no pattern states; "
            f"write it in the schema's `when` condition, which is decided on "
            "each match"
        )
    raise fail(
        f"`{_emit_let_expr(node)}` is no condition on a term; a constraint compares "
        "a variable of the schema with a term by `==`"
    )


def conjuncts(node: LetExprNode) -> tuple[LetExprNode, ...]:
    """The conditions a condition joins with ``&&``.

    Parameters
    ----------
    node : LetExprNode
        The condition.

    Returns
    -------
    tuple[LetExprNode, ...]
        Its conjuncts from left to right, none of them a conjunction.
    """
    if isinstance(node, LetExprBinOp) and node.op == "&&":
        return (*conjuncts(node.left), *conjuncts(node.right))
    return (node,)


def compares_terms(node: LetExprNode, variable: Callable[[str], bool]) -> bool:
    """Whether a condition is on terms rather than on parameters alone.

    Parameters
    ----------
    node : LetExprNode
        The condition.
    variable : Callable[[str], bool]
        Whether a name is a pattern variable of the schema.

    Returns
    -------
    bool
        Whether it mentions a variable, an application, or a string. A
        condition on symbols alone is left to `evaluate_condition`.
    """
    pending = [node]
    while pending:
        item = pending.pop()
        if isinstance(item, LetExprCall | LetExprString):
            return True
        if isinstance(item, LetExprVar) and variable(item.name):
            return True
        if isinstance(item, LetExprBinOp):
            pending.extend((item.left, item.right))
        elif isinstance(item, LetExprUnaryOp):
            pending.append(item.operand)
    return False


def _term(
    node: LetExprNode,
    environment: Mapping[str, SchemaValue],
    values: frozenset[str],
    scope: TermScope,
    schema: str,
    fail: Callable[[str], SchemaError],
) -> ObjectExpr:
    """One side of an equation, as a term of the schema's patterns.

    Parameters
    ----------
    node : LetExprNode
        The side.
    environment : Mapping[str, SchemaValue]
        The parameters' values.
    values : frozenset[str]
        The index values in scope.
    scope : TermScope
        The instance's variables and the symbols in scope.
    schema : str
        The schema's name, for a refusal.
    fail : Callable[[str], SchemaError]
        Makes a refusal located at the constraint.

    Returns
    -------
    ObjectExpr
        The term, with each parameter replaced by its value.

    Raises
    ------
    SchemaError
        If a name has no meaning there or two, or the side is no term.
    """
    line, col = getattr(node, "line", 0), getattr(node, "col", 0)

    def named(name: str) -> str:
        """The name a parameter, a value, a symbol or a variable stands for."""
        if name in environment:
            return render_value(environment[name])
        if name in scope.variables and name in scope.constants:
            raise fail(
                f"{name!r} is a variable of the schema and a symbol in scope at the "
                "constraint, so the constraint does not say which it means; rename "
                "one of them"
            )
        if name in scope.constants:
            meaning, *others = scope.constants[name]
            if others:
                raise fail(
                    f"{name!r} is a constructor of several types; write "
                    f"{' or '.join((meaning, *others))}"
                )
            return meaning
        if name in scope.variables or name in values:
            return name
        raise fail(
            f"{name!r} is no parameter or variable of the schema {schema!r}, and "
            "no symbol in scope"
        )

    if isinstance(node, LetExprVar):
        return TypeName(name=named(node.name), line=line, col=col)
    if isinstance(node, LetExprLiteral) and node.integral and node.value >= 0:
        return TypeName(name=str(int(node.value)), line=line, col=col)
    if isinstance(node, LetExprString):
        return ObjectText(value=node.value, line=line, col=col)
    if isinstance(node, LetExprBool):
        return TypeName(name=str(node.value).lower(), line=line, col=col)
    if isinstance(node, LetExprCall):
        return ObjectEffectApply(
            effect=named(node.func),
            args=tuple(
                _term(argument, environment, values, scope, schema, fail)
                for argument in node.args
            ),
            line=line,
            col=col,
        )
    if isinstance(node, LetExprBinOp) and node.op == "+":
        left = _term(node.left, environment, values, scope, schema, fail)
        right = _term(node.right, environment, values, scope, schema, fail)
        number = _number(right)
        if number is not None:
            return _shifted(left, number, fail, node)
    raise fail(
        f"`{_emit_let_expr(node)}` is no term; a term is a variable, a symbol, a "
        "symbol applied to terms, a number, a string, or a position `N + 1`"
    )


def _shifted(
    term: ObjectExpr,
    offset: int,
    fail: Callable[[str], SchemaError],
    node: LetExprNode,
) -> ObjectExpr:
    """A position a number of steps past another.

    Parameters
    ----------
    term : ObjectExpr
        The position.
    offset : int
        The number of steps, zero or more.
    fail : Callable[[str], SchemaError]
        Makes a refusal located at the constraint.
    node : LetExprNode
        The written sum, for the refusal.

    Returns
    -------
    ObjectExpr
        The numeral, or the variable with its offset.

    Raises
    ------
    SchemaError
        If the term is no position.
    """
    shifted = _advanced(term, offset)
    if shifted is None:
        raise fail(f"`{_emit_let_expr(node)}` adds a number to a term that is none")
    return shifted


def _advanced(term: ObjectExpr, offset: int) -> ObjectExpr | None:
    """A position moved by an offset, or ``None`` if the term is no position."""
    number = _number(term)
    if number is not None:
        return TypeName(name=str(number + offset))
    position = _position(term)
    if position is None:
        return None
    variable, known = position
    if known + offset == 0:
        return TypeName(name=variable)
    return ObjectOffset(variable=variable, offset=known + offset)


def _number(term: ObjectExpr) -> int | None:
    """The numeral a term is, or ``None``."""
    if isinstance(term, TypeName) and term.name.isdigit():
        return int(term.name)
    return None


def _position(term: ObjectExpr) -> tuple[str, int] | None:
    """The variable and offset of a term ``N`` or ``N + n``, or ``None``."""
    if isinstance(term, ObjectOffset):
        return term.variable, term.offset
    if isinstance(term, TypeName) and not term.name.isdigit():
        return term.name, 0
    return None


def solve(
    equations: Sequence[TermEquation], variables: Sequence[str]
) -> dict[str, ObjectExpr] | None:
    """The most general unifier of some equations.

    Parameters
    ----------
    equations : Sequence[TermEquation]
        The equations.
    variables : Sequence[str]
        The variables, in the order the instance binds them; every other
        name is a constant. Of two variables an equation makes equal, the
        later one is replaced.

    Returns
    -------
    dict[str, ObjectExpr] or None
        The term of each solved variable, in the variables' order and with
        no solved variable in it, or ``None`` when no values satisfy the
        equations.
    """
    order = {name: position for position, name in enumerate(variables)}
    found: dict[str, ObjectExpr] = {}

    def bind(name: str, term: ObjectExpr) -> bool:
        """Solve one variable, unless the term contains it."""
        if name in _variables_of(term, order):
            return False
        for solved, value in found.items():
            found[solved] = substituted(value, {name: term})
        found[name] = term
        return True

    pending = [(equation.left, equation.right) for equation in reversed(equations)]
    while pending:
        left, right = (substituted(side, found) for side in pending.pop())
        if _emit_object_expr(left) == _emit_object_expr(right):
            continue
        one, two = (
            position if position is not None and position[0] in order else None
            for position in (_position(left), _position(right))
        )
        if one is not None and two is not None:
            if one[0] == two[0]:
                return None
            # The equation N + m = M + n solves the variable with the smaller
            # offset, and the later of two with equal offsets.
            if (one[1], -order[one[0]]) > (two[1], -order[two[0]]):
                one, two = two, one
            value = _advanced(TypeName(name=two[0]), two[1] - one[1])
        elif one is not None or two is not None:
            known, term = (one, right) if one is not None else (two, left)
            assert known is not None
            one = known
            if known[1]:
                number = _number(term)
                if number is None or number < known[1]:
                    return None
                value = TypeName(name=str(number - known[1]))
            else:
                value = term
        elif (
            isinstance(left, ObjectEffectApply)
            and isinstance(right, ObjectEffectApply)
            and left.effect == right.effect
            and len(left.args) == len(right.args)
        ):
            pending.extend(zip(reversed(left.args), reversed(right.args), strict=True))
            continue
        else:
            return None
        assert value is not None
        if not bind(one[0], value):
            return None
    return {name: found[name] for name in variables if name in found}


def _variables_of(term: ObjectExpr, variables: Mapping[str, int]) -> frozenset[str]:
    """The variables a term of an equation contains."""
    if isinstance(term, ObjectEffectApply):
        return frozenset().union(
            *(_variables_of(item, variables) for item in term.args)
        )
    position = _position(term)
    if position is not None and position[0] in variables:
        return frozenset({position[0]})
    return frozenset()


def substituted(term: ObjectExpr, solution: Substitution) -> ObjectExpr:
    """A pattern with its solved variables replaced.

    Parameters
    ----------
    term : ObjectExpr
        The pattern, or an equation's term.
    solution : Substitution
        The term of each solved variable. None of the variables is bound by
        a scope of the pattern or instantiated there at terms, and no scope
        of the pattern binds a name of a term.

    Returns
    -------
    ObjectExpr
        The pattern at the solution.

    Raises
    ------
    SchemaError
        If a position becomes a term that is none.
    """

    def under(items: Sequence[ObjectExpr]) -> tuple[ObjectExpr, ...]:
        return tuple(substituted(item, solution) for item in items)

    if isinstance(term, ObjectEffectApply):
        return term.with_(args=under(term.args))
    if isinstance(term, ObjectProduct | ObjectCoproduct):
        return term.with_(components=under(term.components))
    if isinstance(term, ObjectSlash):
        result, argument = under((term.result, term.argument))
        return term.with_(result=result, argument=argument)
    if isinstance(term, ObjectNegated):
        return term.with_(value=substituted(term.value, solution))
    if isinstance(term, ObjectFeatures):
        return term.with_(features=under(term.features))
    if isinstance(term, ObjectScope):
        return term.with_(body=substituted(term.body, solution))
    if isinstance(term, ObjectOffset) and term.variable in solution:
        value = solution[term.variable]
        moved = _advanced(value, term.offset)
        if moved is None:
            raise SchemaError(
                f"`{_emit_object_expr(term)}` is a position, and a constraint makes "
                f"{term.variable!r} the term `{_emit_object_expr(value)}`",
                getattr(value, "line", 0),
                getattr(value, "col", 0),
            )
        return moved
    if isinstance(term, TypeName):
        return solution.get(term.name, term)
    return term


_UNNAMEABLE = re.compile(r"\W+")
"""What a name cannot hold."""


def restriction_name(solution: Substitution) -> str:
    """The part of an instance's name that states its solved variables.

    A term is written as the name of a generated instance writes an atom
    with its slots: its symbols from left to right, joined by underscores, a
    constructor by its own name without its type's.

    Parameters
    ----------
    solution : Substitution
        The term of each solved variable, in the order of the variables.

    Returns
    -------
    str
        ``Y_Fwd_b_c`` for ``Y == Fwd(b, c)``; each variable follows the
        last one's term.
    """

    def local(name: str) -> str:
        return name.rpartition(".")[2]

    def symbols(term: ObjectExpr) -> tuple[str, ...]:
        if isinstance(term, ObjectEffectApply):
            return (
                local(term.effect),
                *(name for item in term.args for name in symbols(item)),
            )
        if isinstance(term, TypeName):
            return (local(term.name),)
        if isinstance(term, ObjectOffset):
            return (term.variable, str(term.offset))
        if isinstance(term, ObjectText):
            return (term.value,)
        raise AssertionError(f"no term of a constraint: {term}")

    names = (
        name
        for variable, term in solution.items()
        for name in (variable, *symbols(term))
    )
    return "_".join(_UNNAMEABLE.sub("_", name).strip("_") or "_" for name in names)


__all__ = [
    "Alternative",
    "FixedVariable",
    "SequenceLength",
    "Substitution",
    "TermEquation",
    "TermScope",
    "compares_terms",
    "conjuncts",
    "restricted",
    "restriction_name",
    "solve",
    "substituted",
]
