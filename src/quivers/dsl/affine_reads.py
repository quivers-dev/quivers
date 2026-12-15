"""Decide whether a let expression is affine in a set of variables.

The Gaussian message algebra of a marginalized chain needs the location of
the transition to be an affine function of the previous state, and the
location of every observation an affine function of the next state. This
module decides that from the syntax of the let expressions involved, with a
sound and incomplete set of rules:

* a literal, and a name that reads none of the variables (through any chain
  of lets), is *constant*;
* a variable is *affine*;
* sums, differences, and negations of affine and constant terms are affine;
* a product is affine when one factor is constant, and a quotient when its
  divisor is constant;
* ``matmul(a, b)`` is affine when one operand is constant;
* the linear operations of :data:`LINEAR_OPERATIONS` (``sum``, ``concat``,
  ``transpose``, ...) and indexing at constant indices keep affinity, and so
  does a comprehension whose body is affine;
* ``select(c, a, b)`` with a constant condition is affine;
* a call of a function the caller declares affine (a learned linear map)
  is affine in its arguments.

Anything else that reads a variable is an *obstacle*, reported with the
form and its line so the refusal can name it. An expression the rules
accept is affine; the runtime then reads its coefficients off its values at
zero and at the unit vectors, which determine an affine map exactly.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    LetExprBinOp,
    LetExprBool,
    LetExprCall,
    LetExprFactor,
    LetExprIndex,
    LetExprList,
    LetExprLiteral,
    LetExprNode,
    LetExprString,
    LetExprTuple,
    LetExprUnaryOp,
    LetExprUnit,
    LetExprVar,
)
from quivers.dsl.let_expr_traversal import free_let_names

type Affinity = Literal["constant", "affine"]
"""How an expression depends on the variables: not at all, or affinely."""

#: Operations linear in every argument, applied to one tensor or several.
LINEAR_OPERATIONS: frozenset[str] = frozenset(
    {
        "sum",
        "mean",
        "cumsum",
        "concat",
        "transpose",
        "adjoint",
        "diagonal",
        "diag",
        "trace",
    }
)

#: Operations linear in their first argument, the others being constant.
LINEAR_IN_FIRST: frozenset[str] = frozenset({"slice"})


class AffineObstacle(dx.Model):
    """Why an expression is not affine in the variables.

    Parameters
    ----------
    form : str
        The offending form, as the source spells its head.
    line : int
        Its line, or zero when unknown.
    """

    form: str
    line: int = 0

    def describe(self) -> str:
        """The obstacle as a clause of a diagnostic.

        Returns
        -------
        str
            ``"<form> at line <n>"``, or the form alone at line zero.
        """
        return f"{self.form} at line {self.line}" if self.line else self.form


class AffineReading(dx.Model):
    """The verdict on one expression.

    Parameters
    ----------
    affinity : Affinity | None
        ``"constant"`` or ``"affine"``, or ``None`` when an obstacle was
        found.
    obstacle : AffineObstacle | None
        The first form that breaks affinity, when there is one.
    """

    affinity: Literal["constant", "affine"] | None = None
    obstacle: AffineObstacle | None = None


class _Obstacle(Exception):
    """Carries an obstacle out of the recursive walk."""

    def __init__(self, obstacle: AffineObstacle) -> None:
        super().__init__(obstacle.describe())
        self.obstacle = obstacle


def affinity(
    expression: LetExprNode,
    variables: frozenset[str],
    lets: Mapping[str, LetExprNode],
    affine_calls: Callable[[str], bool] = lambda _name: False,
) -> AffineReading:
    """Classify an expression as constant, affine, or neither in variables.

    Parameters
    ----------
    expression : LetExprNode
        The expression.
    variables : frozenset[str]
        The names it must be affine in, jointly.
    lets : Mapping[str, LetExprNode]
        The let bindings in scope, by name; a name bound here is read
        through its expression.
    affine_calls : Callable[[str], bool]
        Whether a called name is a function affine in its arguments.

    Returns
    -------
    AffineReading
        The affinity, or the first obstacle.
    """
    walker = _Walker(variables, lets, affine_calls)
    try:
        return AffineReading(affinity=walker.classify(expression, frozenset()))
    except _Obstacle as found:
        return AffineReading(obstacle=found.obstacle)


def reads_any(
    expression: LetExprNode,
    variables: frozenset[str],
    lets: Mapping[str, LetExprNode],
) -> bool:
    """Whether an expression reads a variable, directly or through lets.

    Parameters
    ----------
    expression : LetExprNode
        The expression.
    variables : frozenset[str]
        The variables.
    lets : Mapping[str, LetExprNode]
        The let bindings in scope, by name.

    Returns
    -------
    bool
        ``True`` when a variable is among the names it reads.
    """
    return bool(_closure(expression, lets, frozenset()) & variables)


def _closure(
    expression: LetExprNode, lets: Mapping[str, LetExprNode], seen: frozenset[str]
) -> frozenset[str]:
    """Every name an expression reads, through the lets it reads.

    Parameters
    ----------
    expression : LetExprNode
        The expression.
    lets : Mapping[str, LetExprNode]
        The let bindings in scope.
    seen : frozenset[str]
        The lets already expanded on this path.

    Returns
    -------
    frozenset[str]
        The names read, lets included.
    """
    names = frozenset(free_let_names(expression))
    found = set(names)
    for name in names:
        if name in lets and name not in seen:
            found |= _closure(lets[name], lets, seen | {name})
    return frozenset(found)


class _Walker:
    """The recursive classification of one query."""

    def __init__(
        self,
        variables: frozenset[str],
        lets: Mapping[str, LetExprNode],
        affine_calls: Callable[[str], bool],
    ) -> None:
        self._variables = variables
        self._lets = lets
        self._affine_calls = affine_calls
        self._memo: dict[str, Affinity] = {}

    def _depends(self, expression: LetExprNode, bound: frozenset[str]) -> bool:
        names = _closure(expression, self._lets, frozenset()) - bound
        return bool(names & self._variables)

    def _fail(self, form: str, expression: LetExprNode) -> _Obstacle:
        return _Obstacle(
            AffineObstacle(form=form, line=int(getattr(expression, "line", 0) or 0))
        )

    def classify(self, expression: LetExprNode, bound: frozenset[str]) -> Affinity:
        """Classify one expression.

        Parameters
        ----------
        expression : LetExprNode
            The expression.
        bound : frozenset[str]
            Names bound by enclosing comprehensions, which are constant.

        Returns
        -------
        Affinity
            Its affinity.

        Raises
        ------
        _Obstacle
            When a form breaks affinity.
        """
        if not self._depends(expression, bound):
            return "constant"
        if isinstance(expression, LetExprVar):
            if expression.name in bound:
                return "constant"
            if expression.name in self._variables:
                return "affine"
            if expression.name not in self._memo:
                self._memo[expression.name] = self.classify(
                    self._lets[expression.name], frozenset()
                )
            return self._memo[expression.name]
        if isinstance(expression, LetExprUnaryOp):
            if expression.op == "-":
                return self.classify(expression.operand, bound)
            raise self._fail(f"`{expression.op}`", expression)
        if isinstance(expression, LetExprBinOp):
            return self._binary(expression, bound)
        if isinstance(expression, LetExprIndex):
            for index in expression.indices:
                if self._depends(index, bound):
                    raise self._fail("an index that reads the state", expression)
            return self.classify(expression.array, bound)
        if isinstance(expression, LetExprTuple | LetExprList):
            for item in expression.items:
                self.classify(item, bound)
            return "affine"
        if isinstance(expression, LetExprFactor):
            inner = bound | {binder.var for binder in expression.binders}
            for part in (
                (expression.body,) if expression.body is not None else ()
            ) + tuple(case.value for case in expression.cases):
                self.classify(part, inner)
            return "affine"
        if isinstance(expression, LetExprCall):
            return self._call(expression, bound)
        if isinstance(
            expression, LetExprLiteral | LetExprBool | LetExprString | LetExprUnit
        ):
            return "constant"
        raise self._fail(f"a {expression.kind} form", expression)

    def _binary(self, expression: LetExprBinOp, bound: frozenset[str]) -> Affinity:
        left = self.classify(expression.left, bound)
        right = self.classify(expression.right, bound)
        if expression.op in ("+", "-"):
            return "affine"
        if expression.op == "*":
            if left == "constant" or right == "constant":
                return "affine"
            raise self._fail("a product of two terms that read the state", expression)
        if expression.op == "/":
            if right == "constant":
                return "affine"
            raise self._fail("a quotient by a term that reads the state", expression)
        raise self._fail(f"`{expression.op}`", expression)

    def _call(self, expression: LetExprCall, bound: frozenset[str]) -> Affinity:
        name = expression.func
        kinds = [self.classify(argument, bound) for argument in expression.args]
        if name == "matmul" and len(kinds) == 2:
            if "constant" in kinds:
                return "affine"
            raise self._fail("`matmul` of two operands that read the state", expression)
        if name in LINEAR_OPERATIONS:
            return "affine"
        if name in LINEAR_IN_FIRST:
            if all(kind == "constant" for kind in kinds[1:]):
                return "affine"
            raise self._fail(f"`{name}` with bounds that read the state", expression)
        if name == "select" and len(kinds) == 3:
            if kinds[0] == "constant":
                return "affine"
            raise self._fail("`select` on a condition that reads the state", expression)
        if self._affine_calls(name):
            return "affine"
        raise self._fail(f"`{name}(...)`", expression)


__all__ = [
    "LINEAR_IN_FIRST",
    "LINEAR_OPERATIONS",
    "AffineObstacle",
    "AffineReading",
    "affinity",
    "reads_any",
]
