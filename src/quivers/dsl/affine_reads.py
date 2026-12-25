"""Decide whether a let expression is affine in a set of variables.

The Gaussian message algebra of a marginalized chain needs the location of
the transition to be an affine function of the previous state, and the
location of every observation an affine function of the next state. This
module decides that from the syntax of the expressions involved, with a
sound and incomplete set of rules:

* a literal, and a name that reads none of the variables (through any chain
  of bindings), is *constant*;
* a variable is *affine*;
* sums, differences, and negations of affine and constant terms are affine;
* a product is affine when one factor is constant, and a quotient when its
  divisor is constant;
* the operations of :data:`BILINEAR_OPERATIONS` (``matmul``, ``outer``, ...)
  are affine when one operand is constant;
* the linear operations of :data:`LINEAR_OPERATIONS` (``sum``, ``concat``,
  ``transpose``, ...) and indexing at constant indices keep affinity;
* a tabulation ``for i : I. body`` is affine when ``body`` is, the binder
  being constant: the coefficients may depend on the position, as they do
  in a shift ``previous[max(int(i) - 1, 0)]``. A ``sum over`` or ``mean
  over`` keeps affinity in the same way;
* tuples and records are affine when every component is;
* ``select(c, a, b)`` with a constant condition is affine;
* a call of a function the caller declares affine (a learned linear map)
  is affine in its arguments;
* a call of a pure computation is read through its body, its parameters
  bound to the arguments: a ``return``, a binding, and an ``if`` or a
  ``case`` on a constant keep affinity.

Anything else that reads a variable is an *obstacle*, reported with the
form as the source writes it, its line, and the computation it lies in, so
the refusal can name it. An expression the rules accept is affine; the
runtime then reads its coefficients off its values at zero and at the unit
vectors, which determine an affine map exactly.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Literal, Protocol

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    LetExprBinOp,
    LetExprCall,
    LetExprFactor,
    LetExprIndex,
    LetExprLambda,
    LetExprList,
    LetExprNode,
    LetExprProjection,
    LetExprRecord,
    LetExprReduction,
    LetExprTabulation,
    LetExprTuple,
    LetExprUnaryOp,
    LetExprVar,
    QiecAnnotatedValue,
    QiecBindComputation,
    QiecCallComputation,
    QiecCaseComputation,
    QiecComputation,
    QiecComputationDecl,
    QiecConstructorValue,
    QiecIfComputation,
    QiecPatternBind,
    QiecPatternBinding,
    QiecPureBinding,
    QiecReturnComputation,
    QiecSequenceComputation,
)
from quivers.dsl.emit import let_expr_to_source
from quivers.dsl.let_expr_traversal import free_let_names, pattern_bound_names
from quivers.dsl.pure_builtins import PURE_BUILTINS

type Affinity = Literal["constant", "affine"]
"""How an expression depends on the variables: not at all, or affinely."""

type Bound = LetExprNode | QiecCallComputation
"""What a binding step gives its name: an expression, or a call's result."""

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
LINEAR_IN_FIRST: frozenset[str] = frozenset({"slice", "flip", "flatten", "unflatten"})

#: Operations linear in each of their two operands while the other is held.
BILINEAR_OPERATIONS: frozenset[str] = frozenset({"matmul", "outer", "kron"})

#: Reductions over named axes that are linear in the term they reduce.
LINEAR_REDUCTIONS: frozenset[str] = frozenset({"sum", "mean"})


class AffineObstacle(dx.Model):
    """Why an expression is not affine in the variables.

    Parameters
    ----------
    form : str
        The offending form, as the source writes it.
    line : int
        Its line, or zero when unknown.
    computation : str | None
        The computation whose body holds the form, or ``None`` when the
        expression itself does.
    called_at : int
        The line the expression calls that computation at, or zero.
    """

    form: str
    line: int = 0
    computation: str | None = None
    called_at: int = 0

    def describe(self) -> str:
        """The obstacle as a clause of a diagnostic.

        Returns
        -------
        str
            ``"<form> at line <n>"``, or the form alone at line zero,
            followed by the computation it lies in and the line of the
            call, when the form is not the expression's own.
        """
        where = f"{self.form} at line {self.line}" if self.line else self.form
        if self.computation is None:
            return where
        called = f", called at line {self.called_at}" if self.called_at else ""
        return f"{where} of `{self.computation}`{called},"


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
    bindings: Mapping[str, Bound],
    affine_calls: Callable[[str], bool] = lambda _name: False,
    computations: Mapping[str, QiecComputationDecl] | None = None,
) -> AffineReading:
    """Classify an expression as constant, affine, or neither in variables.

    Parameters
    ----------
    expression : LetExprNode
        The expression.
    variables : frozenset[str]
        The names it must be affine in, jointly.
    bindings : Mapping[str, Bound]
        The let and call bindings in scope, by name; a name bound here is
        read through what it is bound to.
    affine_calls : Callable[[str], bool]
        Whether a called name is a function affine in its arguments.
    computations : Mapping[str, QiecComputationDecl] | None
        The computations a call may name, by name; a call of a pure one is
        read through its body.

    Returns
    -------
    AffineReading
        The affinity, or the first obstacle.
    """
    walker = _Walker(affine_calls, computations or {})
    try:
        return AffineReading(
            affinity=walker.classify(expression, _outer(walker, variables, bindings))
        )
    except _Obstacle as found:
        return AffineReading(obstacle=found.obstacle)


def reads_any(
    expression: LetExprNode,
    variables: frozenset[str],
    bindings: Mapping[str, Bound],
) -> bool:
    """Whether an expression reads a variable, directly or through bindings.

    Parameters
    ----------
    expression : LetExprNode
        The expression.
    variables : frozenset[str]
        The variables.
    bindings : Mapping[str, Bound]
        The let and call bindings in scope, by name.

    Returns
    -------
    bool
        ``True`` when a variable is among the names it reads. A call reads
        what its arguments read.
    """
    walker = _Walker(lambda _name: False, {})
    return walker.reads(expression, _outer(walker, variables, bindings))


class _Name(Protocol):
    """What a scope knows of one name."""

    def reads(self) -> bool:
        """Whether the name's value depends on a variable."""
        ...

    def affinity(self) -> Affinity:
        """The affinity of the name's value, or an obstacle raised."""
        ...

    def function(self) -> tuple[LetExprLambda, _Scope] | None:
        """The lambda the name is bound to, with the scope it reads."""
        ...


type _Scope = Mapping[str, _Name]
"""The names in scope. A name that is absent is constant."""


class _Known:
    """A name whose dependence on the variables is known outright."""

    def __init__(self, known: Affinity) -> None:
        self._known: Affinity = known

    def reads(self) -> bool:
        """Whether the name's value depends on a variable."""
        return self._known == "affine"

    def affinity(self) -> Affinity:
        """The name's affinity."""
        return self._known

    def function(self) -> None:
        """No lambda: the name holds a value."""
        return None


class _Held:
    """A name bound to an expression or a computation, read when asked.

    A binding nothing reads never raises its obstacle, and one read twice
    is classified once. An obstacle in the bound value is reported where
    the value is written, which for a call's argument is the caller.
    """

    def __init__(
        self, walker: _Walker, value: LetExprNode | QiecComputation, scope: _Scope
    ) -> None:
        self._walker = walker
        self._value = value
        self._scope = scope
        self._entered = walker.entered
        self._reads: bool | None = None
        self._affinity: Affinity | None = None

    def reads(self) -> bool:
        """Whether the bound value depends on a variable."""
        if self._reads is None:
            self._reads = (
                self._walker.reads(self._value, self._scope)
                if isinstance(self._value, LetExprNode)
                else self._walker.computation_reads(self._value, self._scope)
            )
        return self._reads

    def affinity(self) -> Affinity:
        """The affinity of the bound value.

        Raises
        ------
        _Obstacle
            When a form of the value breaks affinity.
        """
        if self._affinity is None:
            reading, self._walker.entered = self._walker.entered, self._entered
            try:
                self._affinity = (
                    self._walker.classify(self._value, self._scope)
                    if isinstance(self._value, LetExprNode)
                    else self._walker.computation(self._value, self._scope)
                )
            finally:
                self._walker.entered = reading
        return self._affinity

    def function(self) -> tuple[LetExprLambda, _Scope] | None:
        """The lambda the name is bound to, with the scope it reads."""
        if isinstance(self._value, LetExprLambda):
            return self._value, self._scope
        return None


def _outer(
    walker: _Walker, variables: frozenset[str], bindings: Mapping[str, Bound]
) -> _Scope:
    """The scope of an expression whose names are the bindings and variables.

    Parameters
    ----------
    walker : _Walker
        The walk the bindings are read by.
    variables : frozenset[str]
        The variables.
    bindings : Mapping[str, Bound]
        The bindings, each reading the others.

    Returns
    -------
    _Scope
        Each variable as affine, and each binding as what it holds.
    """
    scope: dict[str, _Name] = {}
    for name, value in bindings.items():
        scope[name] = _Held(walker, value, scope)
    for name in variables:
        scope[name] = _Known("affine")
    return scope


def _head(name: str) -> str:
    """The local a possibly dotted name reads a field of."""
    return name.partition(".")[0]


class _Walker:
    """The recursive classification of one query."""

    def __init__(
        self,
        affine_calls: Callable[[str], bool],
        computations: Mapping[str, QiecComputationDecl],
    ) -> None:
        self._affine_calls = affine_calls
        self._computations = computations
        # The computations being read, outermost first, each with the line
        # of the call that entered it.
        self.entered: tuple[tuple[str, int], ...] = ()

    def reads(self, expression: LetExprNode, scope: _Scope) -> bool:
        """Whether an expression depends on a variable.

        Parameters
        ----------
        expression : LetExprNode
            The expression.
        scope : _Scope
            The names in scope.

        Returns
        -------
        bool
            ``True`` when a name it reads, a function it applies included,
            depends on one.
        """
        return any(
            _head(name) in scope and scope[_head(name)].reads()
            for name in free_let_names(expression, include_callees=True)
        )

    def computation_reads(self, computation: QiecComputation, scope: _Scope) -> bool:
        """Whether a computation depends on a variable.

        Parameters
        ----------
        computation : QiecComputation
            The computation.
        scope : _Scope
            The names in scope.

        Returns
        -------
        bool
            ``True`` when a call's argument depends on one, or when the
            classification of any other computation is not ``"constant"``.
        """
        if isinstance(computation, QiecCallComputation):
            return any(self.reads(item, scope) for item in computation.arguments)
        try:
            return self.computation(computation, scope) != "constant"
        except _Obstacle:
            return True

    def _fail(self, form: str, node: LetExprNode | QiecComputation) -> _Obstacle:
        line = int(getattr(node, "line", 0) or 0)
        if not self.entered:
            return _Obstacle(AffineObstacle(form=form, line=line))
        return _Obstacle(
            AffineObstacle(
                form=form,
                line=line,
                computation=self.entered[-1][0],
                called_at=self.entered[0][1],
            )
        )

    def _every(self, parts: Iterable[LetExprNode], scope: _Scope) -> Affinity:
        """Affine, once every part is constant or affine."""
        for part in parts:
            self.classify(part, scope)
        return "affine"

    def classify(self, expression: LetExprNode, scope: _Scope) -> Affinity:
        """Classify one expression.

        Parameters
        ----------
        expression : LetExprNode
            The expression.
        scope : _Scope
            The names in scope.

        Returns
        -------
        Affinity
            Its affinity.

        Raises
        ------
        _Obstacle
            When a form breaks affinity.
        """
        if not self.reads(expression, scope):
            return "constant"
        if isinstance(expression, LetExprVar):
            return scope[_head(expression.name)].affinity()
        if isinstance(expression, LetExprUnaryOp) and expression.op == "-":
            return self.classify(expression.operand, scope)
        if isinstance(expression, LetExprBinOp):
            return self._binary(expression, scope)
        if isinstance(expression, LetExprIndex):
            if any(self.reads(index, scope) for index in expression.indices):
                raise self._fail("an index that reads the state", expression)
            return self.classify(expression.array, scope)
        if isinstance(expression, LetExprTuple | LetExprList):
            return self._every(expression.items, scope)
        if isinstance(expression, LetExprRecord):
            return self._every(
                (
                    *(field.value for field in expression.fields),
                    *(() if expression.base is None else (expression.base,)),
                ),
                scope,
            )
        if isinstance(expression, LetExprProjection):
            return self.classify(expression.record, scope)
        if isinstance(expression, QiecAnnotatedValue):
            return self.classify(expression.value, scope)
        if isinstance(expression, LetExprFactor):
            return self._every(
                (
                    *(() if expression.body is None else (expression.body,)),
                    *(case.value for case in expression.cases),
                ),
                _constant(scope, (binder.var for binder in expression.binders)),
            )
        if isinstance(expression, LetExprTabulation):
            return self.classify(
                expression.body,
                _constant(scope, (binder.name for binder in expression.binders)),
            )
        if (
            isinstance(expression, LetExprReduction)
            and expression.operator in LINEAR_REDUCTIONS
        ):
            return self.classify(
                expression.body,
                _constant(scope, (binder.name for binder in expression.binders)),
            )
        if isinstance(expression, LetExprCall):
            return self._call(
                expression.func,
                expression.args,
                expression.arg_names,
                expression,
                scope,
            )
        if isinstance(expression, QiecConstructorValue):
            return self._call(
                expression.constructor,
                expression.fields,
                expression.field_names,
                expression,
                scope,
            )
        raise self._fail(f"`{let_expr_to_source(expression)}`", expression)

    def _binary(self, expression: LetExprBinOp, scope: _Scope) -> Affinity:
        left = self.classify(expression.left, scope)
        right = self.classify(expression.right, scope)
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

    def _call(
        self,
        name: str,
        arguments: tuple[LetExprNode, ...],
        argument_names: tuple[str, ...],
        node: LetExprNode | QiecCallComputation,
        scope: _Scope,
    ) -> Affinity:
        """Classify a call that depends on a variable.

        A name is resolved as elaboration resolves it: to a local function
        first, then to a builtin, then to a learned function or a
        computation of the module.

        Parameters
        ----------
        name : str
            The called name.
        arguments : tuple[LetExprNode, ...]
            The arguments, as written.
        argument_names : tuple[str, ...]
            The parameter each argument names, empty for a positional one,
            or the empty tuple when every argument is positional.
        node : LetExprNode | QiecCallComputation
            The call.
        scope : _Scope
            The names in scope.

        Returns
        -------
        Affinity
            Its affinity.

        Raises
        ------
        _Obstacle
            When the function is not known to be affine in the arguments
            that depend on a variable.
        """
        if name in scope:
            held = scope[name].function()
            if held is None or len(arguments) != 1:
                raise self._fail(f"`{name}(...)`", node)
            function, inner = held
            return self.classify(
                function.body,
                {**inner, function.param: _Held(self, arguments[0], scope)},
            )
        if name in PURE_BUILTINS:
            return self._builtin(name, arguments, node, scope)
        if self._affine_calls(name):
            return self._every(arguments, scope)
        declaration = self._computations.get(name)
        if declaration is None:
            raise self._fail(f"`{name}(...)`", node)
        effects = declaration.effects
        if effects.entries or effects.tail is not None:
            raise self._fail(f"`{name}(...)`, which performs an effect,", node)
        if any(entered == name for entered, _ in self.entered):
            raise self._fail(f"the recursive call `{name}(...)`", node)
        parameters = tuple(item.name for item in declaration.parameters)
        labels = argument_names or ("",) * len(arguments)
        free = iter(
            parameter for parameter in parameters if parameter not in set(labels)
        )
        bound: dict[str, _Name] = {}
        for label, argument in zip(labels, arguments, strict=True):
            parameter = label or next(free, None)
            if parameter is None:
                raise self._fail(f"`{name}(...)`", node)
            bound[parameter] = _Held(self, argument, scope)
        outside = self.entered
        self.entered = (*outside, (name, int(getattr(node, "line", 0) or 0)))
        try:
            return self.computation(declaration.body, bound)
        finally:
            self.entered = outside

    def _builtin(
        self,
        name: str,
        arguments: tuple[LetExprNode, ...],
        node: LetExprNode | QiecCallComputation,
        scope: _Scope,
    ) -> Affinity:
        """Classify a builtin's application by its declared linearity.

        Parameters
        ----------
        name : str
            The builtin.
        arguments : tuple[LetExprNode, ...]
            Its arguments.
        node : LetExprNode | QiecCallComputation
            The application.
        scope : _Scope
            The names in scope.

        Returns
        -------
        Affinity
            Its affinity.

        Raises
        ------
        _Obstacle
            When the builtin is not linear in the arguments that depend on
            a variable.
        """
        if name in LINEAR_OPERATIONS:
            return self._every(arguments, scope)
        if name in BILINEAR_OPERATIONS and len(arguments) == 2:
            if "constant" in [self.classify(item, scope) for item in arguments]:
                return "affine"
            raise self._fail(f"`{name}` of two operands that read the state", node)
        if name in LINEAR_IN_FIRST:
            if any(self.reads(item, scope) for item in arguments[1:]):
                raise self._fail(
                    f"`{name}` with an argument after its first that reads the state",
                    node,
                )
            return self.classify(arguments[0], scope)
        if name == "select" and len(arguments) == 3:
            if self.reads(arguments[0], scope):
                raise self._fail("`select` on a condition that reads the state", node)
            return self._every(arguments[1:], scope)
        raise self._fail(f"`{name}(...)`", node)

    def computation(self, computation: QiecComputation, scope: _Scope) -> Affinity:
        """Classify the result of a pure computation.

        Parameters
        ----------
        computation : QiecComputation
            The computation.
        scope : _Scope
            The names in scope.

        Returns
        -------
        Affinity
            The affinity of its result.

        Raises
        ------
        _Obstacle
            When a form of it breaks affinity, or it is none of a
            ``return``, a binding, a call, or a branch on a constant.
        """
        if isinstance(computation, QiecReturnComputation):
            return self.classify(computation.value, scope)
        if isinstance(computation, QiecPureBinding):
            held = _Held(self, computation.value, scope)
            return self.computation(
                computation.then, {**scope, computation.binder.name: held}
            )
        if isinstance(computation, QiecBindComputation):
            held = _Held(self, computation.first, scope)
            return self.computation(
                computation.then, {**scope, computation.binder.name: held}
            )
        if isinstance(computation, QiecPatternBinding | QiecPatternBind):
            held = _Held(
                self,
                computation.value
                if isinstance(computation, QiecPatternBinding)
                else computation.first,
                scope,
            )
            names = (item.name for item in pattern_bound_names(computation.pattern))
            return self.computation(
                computation.then, {**scope, **dict.fromkeys(names, held)}
            )
        if isinstance(computation, QiecSequenceComputation):
            return self.computation(computation.then, scope)
        if isinstance(computation, QiecCallComputation):
            if not self.computation_reads(computation, scope):
                return "constant"
            return self._call(
                computation.callee, computation.arguments, (), computation, scope
            )
        if isinstance(computation, QiecIfComputation):
            if self.reads(computation.condition, scope):
                raise self._fail(
                    "an `if` on a condition that reads the state", computation
                )
            return _joined(
                self.computation(branch, scope)
                for branch in (computation.then, computation.otherwise)
            )
        if isinstance(computation, QiecCaseComputation):
            if self.reads(computation.scrutinee, scope):
                raise self._fail(
                    "a `case` on a value that reads the state", computation
                )
            found: list[Affinity] = []
            for branch in computation.branches:
                inner = _constant(
                    scope, (item.name for item in pattern_bound_names(branch.pattern))
                )
                if branch.guard is not None and self.reads(branch.guard, inner):
                    raise self._fail("a guard that reads the state", computation)
                found.append(self.computation(branch.body, inner))
            return _joined(found)
        raise self._fail("a computation that is not pure let arithmetic", computation)


def _constant(scope: _Scope, names: Iterable[str]) -> _Scope:
    """A scope with some names bound to values that read no variable."""
    return {**scope, **{name: _Known("constant") for name in names}}


def _joined(branches: Iterable[Affinity]) -> Affinity:
    """The affinity of a branch chosen by a constant: affine if one is."""
    return "affine" if "affine" in tuple(branches) else "constant"


__all__: list[str] = []
