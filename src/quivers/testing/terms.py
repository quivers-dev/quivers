"""Evaluating test terms against a checked module.

A test term is a let expression evaluated on the host:

* a numeric literal is exact: an integer literal is an ``int``, a decimal
  literal the rational it spells (``0.25`` is ``1/4``);
* ``+``, ``-`` and ``*`` keep integers integral, and ``/`` is exact
  division, so ``1/4`` is the rational one quarter;
* comparisons, ``&&``, ``||`` and ``not`` are the host's;
* ``xs[i]`` and ``xs[i, j]`` read an entry of a tuple or tensor;
* a name is a ``let`` binding or a property's variable, and otherwise a
  constructor without fields;
* a call ``f(...)`` runs ``f`` on the reference machine when ``f`` is a
  computation or program of the module, and builds a data value when ``f``
  is a constructor. Arguments are positional or named; a named argument
  whose name is a static binder of the computation instantiates it;
* ``f[S, ...](...)`` instantiates ``f``'s static binders in order: a
  computation's or program's telescope, or a constructor's family's
  parameters, which state the type of the value it builds.

Each argument is checked against the type it is passed at, which is how a
nullary constructor of a parameterized family, or an integer passed as a
real, gets its type. A run evaluates in the test's number domain: exactly,
over the rationals, unless the test declares floating numbers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
import hashlib
import math
import operator


import didactic.api as dx


from quivers.dsl.ast_nodes.module import Module
from quivers.dsl.ast_nodes.qiec import QiecConstructorValue
from quivers.dsl.ast_nodes.let_expressions import (
    LetExprBinOp,
    LetExprBool,
    LetExprCall,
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
from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, HeldValue, ValueModel
from quivers.dsl._row_elaboration import function_domain, match_static
from quivers.dsl.emit import _emit_let_expr, static_argument_to_source
from quivers.dsl.let_expr_traversal import free_let_names
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import _Elaborator
from quivers.dsl.term_elaboration import checked_elaborator, elaborated_value
from quivers.qiec._judgment_query import stated_contexts
from quivers.qiec.axes import product_components
from quivers.qiec.canonical import tensor_shape, tensor_type
from quivers.qiec.checking import CheckContext
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.distributions import seed_reference_rng
from quivers.qiec.entries import HostValue, entry_points, invoke_entry, run_drawing
from quivers.qiec.effects import EffectRow, render_named_static
from quivers.qiec.evaluator import (
    RuntimeClosure,
    RuntimeConstructor,
    RuntimeRecord,
    RuntimeVariant,
)
from quivers.core.exact import InexactOperation, RationalTensor, decimal_fraction
from quivers.qiec.execution import (
    ExecutionFailure,
    RuntimeConfiguration,
    _check_expression,
    _run_selected,
    parse_static_argument,
    parse_static_arguments,
)
from quivers.qiec.identifiers import ComputationId, FamilyId, SourceOrigin
from quivers.qiec.module import NamedComputation, QiecModule, instance_names
from quivers.qiec.names import (
    MEMBER_SEPARATOR,
    ValueReading,
    member_name,
    split_module,
    value_reading,
)
from quivers.qiec.numbers import NumberDomain, machine_value, number_kind
from quivers.dsl.patterns.unification import (
    Solution,
    apply,
    metavariables,
    unify,
    unsolved,
)
from quivers.qiec.substitution import (
    instantiate_telescope,
    substitute_static,
    substitute_type,
)
from quivers.qiec.terms import (
    Call,
    Computation,
    ConstructorValue,
    Lambda,
    Local,
    Projection,
    Return,
    Value,
    Var,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    NAT,
    REAL,
    STRING,
    UNIT,
    IndexLiteral,
    product_type,
    FunctionType,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    fin_extent,
    is_type,
    render_static,
)
from quivers.testing.values import (
    MachineValue,
    TestValue,
    UnreadableValue,
    _machine_held,
    field_value,
    read_value,
)

type Number = Fraction | int | float
"""A number a test computes with."""

type FunctionBody = Callable[
    [tuple[Value, ...]], tuple[Computation, TypeExpr, EffectRow]
]
"""The body of a function a test term names, from the values of its
parameters: the computation, its result type, and its effect row."""


class HeldResult(ValueModel):
    """A run's result as the machine holds it, with its type.

    Parameters
    ----------
    value
        The result.
    type
        Its type at the run's static arguments.
    """

    value: HeldValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class TermError(ValueError):
    """A test term that cannot be evaluated, located at its source.

    Parameters
    ----------
    message : str
        What is wrong.
    line : int
        The 1-based source line, or 0 when unknown.
    col : int
        The 0-based source column.
    code : str
        The checker's diagnostic code, when the checker refuses the term;
        ``""`` for any other refusal.
    """

    def __init__(
        self, message: str, line: int = 0, col: int = 0, code: str = ""
    ) -> None:
        location = f"line {line}, col {col}: " if line else ""
        super().__init__(location + (f"[{code}] " if code else "") + message)
        self.message = message
        self.code = code
        self.line = line
        self.col = col


class RunSettings(dx.Model):
    """How a test runs the module's entry points.

    Parameters
    ----------
    numbers
        The number domain of every run.
    fuel
        The step budget of each run.
    seed
        The seed of the reference generator for each run of a program and
        each call of a computation that draws.
    """

    numbers: NumberDomain
    fuel: int
    seed: int


_ARITHMETIC = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
}

_ORDER = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def _number(value: TestValue, term: LetExprBinOp) -> Number:
    """A value as a number, for an arithmetic or ordering operator.

    Parameters
    ----------
    value : TestValue
        The operand.
    term : LetExprBinOp
        The operation, for the diagnostic.

    Returns
    -------
    Number
        The operand.

    Raises
    ------
    TermError
        If the operand is not a number.
    """
    if isinstance(value, bool) or not isinstance(value, Fraction | float | int):
        raise TermError(
            f"`{term.op}` applies to numbers, not {_describe_value(value)}",
            term.line,
            term.col,
        )
    return value


def _describe_value(value: TestValue) -> str:
    """What kind of value a test value is, for a diagnostic.

    Parameters
    ----------
    value : TestValue
        The value.

    Returns
    -------
    str
        ``a number``, ``a truth value``, ``a string``, ``a data value``,
        ``a record``, ``a variant``, or ``a tuple or tensor of n entries``, which a test
        reads alike.
    """
    if isinstance(value, bool):
        return "a truth value"
    if isinstance(value, Fraction | float | int):
        return "a number"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, tuple):
        return (
            f"a tuple or tensor of {len(value)} entr{'y' if len(value) == 1 else 'ies'}"
        )
    if isinstance(value, RuntimeConstructor):
        return "a data value"
    if isinstance(value, RuntimeRecord):
        return "a record"
    if isinstance(value, RuntimeVariant):
        return "a variant"
    return f"a {type(value).__name__}"


def _structure_mismatch(left: TestValue, right: TestValue) -> str | None:
    """Where two compared values differ in kind, a number against a tensor.

    Parameters
    ----------
    left : TestValue
        One value.
    right : TestValue
        The other.

    Returns
    -------
    str | None
        ``"<left kind> with <right kind>"`` at the first entry where one
        side is a number and the other a tuple or tensor, entries of tuples
        of one length compared in order; ``None`` when there is none.
    """
    if isinstance(left, tuple) and isinstance(right, tuple):
        if len(left) != len(right):
            return None
        for a, b in zip(left, right, strict=True):
            found = _structure_mismatch(a, b)
            if found is not None:
                return found
        return None
    if isinstance(left, tuple) != isinstance(right, tuple) and (
        _is_number(left) or _is_number(right)
    ):
        return f"{_describe_value(left)} with {_describe_value(right)}"
    return None


def type_argument(argument: StaticArgument) -> TypeExpr | None:
    """A static argument that is a type, as a type.

    Parameters
    ----------
    argument : StaticArgument
        A type, row, index, or effect.

    Returns
    -------
    TypeExpr | None
        The argument when it is a type; ``None`` otherwise.
    """
    if is_type(argument):
        return argument
    return None


def _host_value(value: TestValue, term: LetExprNode) -> HostValue:
    """A test value as a program run takes it: host data with float reals.

    Parameters
    ----------
    value : TestValue
        The value.
    term : LetExprNode
        The argument, for the diagnostic.

    Returns
    -------
    HostValue
        The value with fractions as floats.

    Raises
    ------
    TermError
        If the value is a data value, which a program's data never is.
    """
    if isinstance(value, Fraction):
        return float(value)
    if isinstance(value, tuple):
        return tuple(_host_value(item, term) for item in value)
    if isinstance(value, RuntimeConstructor):
        raise TermError(
            "a program's data are numbers, strings, and tensors, not data values",
            getattr(term, "line", 0),
            getattr(term, "col", 0),
        )
    return value


def _is_number(value: TestValue) -> bool:
    """Whether a value is a number (and not a truth value).

    Parameters
    ----------
    value : TestValue
        The value.

    Returns
    -------
    bool
        ``True`` for an ``int`` that is not a ``bool``, a fraction, or a
        float.
    """
    return isinstance(value, Fraction | float) or (
        isinstance(value, int) and not isinstance(value, bool)
    )


type Typed = tuple[TestValue, TypeExpr | None]
"""A test value with its type, when the term that gave it states one."""


def _number_type(value: TestValue) -> TypeExpr | None:
    """The type the test language gives a number it computes.

    The term language's arithmetic keeps integers integral and divides in
    the rationals, so an integer result is an ``Int`` and a rational or a
    float one a ``Real``.

    Parameters
    ----------
    value : TestValue
        The result of an arithmetic operation.

    Returns
    -------
    TypeExpr | None
        ``Int``, ``Real``, or ``Bool`` for a comparison; ``None`` for any
        other value.
    """
    if isinstance(value, bool):
        return BOOL
    if isinstance(value, int):
        return INT
    if isinstance(value, Fraction | float):
        return REAL
    return None


def _computed_type(value: TestValue, expected: TypeExpr | None) -> TypeExpr | None:
    """The type of a number the test computes, read where it is passed.

    Parameters
    ----------
    value : TestValue
        The result of a test's own arithmetic, comparison or connective.
    expected : TypeExpr | None
        The type it is passed at, where known.

    Returns
    -------
    TypeExpr | None
        ``expected`` when it is a type of numbers that holds the value, and
        the type the value has by itself otherwise.
    """
    if (
        expected is None
        or tensor_shape(expected) is not None
        or isinstance(value, bool)
        or not isinstance(value, int | Fraction | float)
    ):
        return _number_type(value)
    extent = fin_extent(expected)
    if extent is not None:
        return (
            expected
            if isinstance(extent, IndexLiteral)
            and isinstance(extent.value, int)
            and value == int(value)
            and 0 <= value < extent.value
            else _number_type(value)
        )
    kind = number_kind(expected)
    if kind == "real" or kind == "integer" and value == int(value):
        return expected
    return _number_type(value)


def _entry_type(type_: TypeExpr | None, index: int) -> TypeExpr | None:
    """The type of an entry of a tuple or of a tensor's leading axis.

    Parameters
    ----------
    type_ : TypeExpr | None
        The type of the value indexed, where known.
    index : int
        The entry's position.

    Returns
    -------
    TypeExpr | None
        The component's type, or a tensor of the remaining axes; ``None``
        when ``type_`` is unknown.
    """
    if type_ is None:
        return None
    components = product_components(type_)
    if components is not None:
        return components[index]
    shape = tensor_shape(type_)
    if shape is None or not shape[1]:
        return None
    element, axes = shape
    return tensor_type(element, axes[1:]) if len(axes) > 1 else element


def _list_type(types: Sequence[TypeExpr | None]) -> TypeExpr | None:
    """The type of a list literal whose entries have the given types.

    Parameters
    ----------
    types : Sequence[TypeExpr | None]
        The entries' types.

    Returns
    -------
    TypeExpr | None
        A tensor with one more leading axis than its entries, when every
        entry has one type; ``None`` otherwise.
    """
    if not types or any(item is None or item != types[0] for item in types):
        return None
    entry = types[0]
    assert entry is not None
    extent = IndexLiteral(value=len(types), sort=NAT)
    split = tensor_shape(entry)
    if split is None:
        return tensor_type(entry, (extent,))
    element, axes = split
    return tensor_type(element, (extent, *axes))


def _read_names(term: LetExprNode) -> frozenset[str]:
    """The names a term reads, a projection ``r.f`` reading ``r``.

    Parameters
    ----------
    term : LetExprNode
        The term.

    Returns
    -------
    frozenset[str]
        The head of every free name the term writes, callees included.

    Raises
    ------
    TermError
        If the term holds a form the traversal does not read, as a form not
        supported in a property.
    """
    try:
        names = free_let_names(term, include_callees=True)
    except TypeError as error:
        raise TermError(
            f"{_form(term)} is not supported in a property: {error}",
            getattr(term, "line", 0),
            getattr(term, "col", 0),
        ) from error
    return frozenset(name.partition(".")[0] for name in names)


def _form(term: LetExprNode) -> str:
    """How a refusal names the form of a term.

    Parameters
    ----------
    term : LetExprNode
        The term.

    Returns
    -------
    str
        ``the projection `r.f```, ``the call `f(...)```, or ``the
        expression `...```, spelled as the source writes it.
    """
    spelled = _emit_let_expr(term)
    if isinstance(term, LetExprVar):
        return f"the projection `{spelled}`"
    if isinstance(term, LetExprCall):
        return f"the call `{spelled}`"
    return f"the expression `{spelled}`"


class TermEvaluator:
    """Evaluate test terms against one checked module.

    A term the evaluator does not read itself (a projection ``r.f``, a call
    of a builtin such as ``sum``, or any other form a definition body takes)
    is elaborated by the module's checker in a context of the names in
    scope, each at its type, and run on the reference machine in the test's
    number domain. A name's type is the one its binding states: a property
    variable's declared type (`declare`), the result type of the computation
    a ``let`` calls, the type the checker gives an elaborated term, or the
    type a literal, a list or a tuple of typed parts writes.

    Parameters
    ----------
    module : QiecModule
        The checked module whose entry points and constructors terms name.
    settings : RunSettings
        The number domain, step budget and seed of each run.
    syntax : Module | None
        The source the module was checked from, which the checker reads an
        elaborated term against; a term that needs the checker is refused
        when ``None``, as it is for a law's generated cases, which name no
        such term.
    file_path : str
        The source file, for diagnostics.
    """

    def __init__(
        self,
        module: QiecModule,
        settings: RunSettings,
        *,
        syntax: Module | None = None,
        file_path: str = "<test>",
    ) -> None:
        self.module = module
        self.settings = settings
        self.syntax = syntax
        self.file_path = file_path
        self.types: dict[str, TypeExpr] = {}
        self._elaborator: _Elaborator | None = None
        self._elaborations: dict[str, tuple[QiecModule, NamedComputation]] = {}
        self._applications: dict[str, ConstructorValue] = {}
        self.computations: dict[str, NamedComputation] = {
            computation.name: computation for computation in module.computations
        }
        self._contexts = stated_contexts(module.computations)
        self.programs: frozenset[str] = frozenset(
            point.name for point in entry_points(module) if point.kind == "program"
        )
        self.families: dict[FamilyId, FamilyDecl] = {
            family.id: family for family in module.families
        }
        # A constructor by its name and through its family, `Formula.Atom`
        # or `lib:Formula.Atom`, as program code names it.
        self.constructors: dict[str, ConstructorDecl] = {
            constructor.name: constructor for constructor in module.constructors
        }
        for constructor in module.constructors:
            family = self.families.get(constructor.family)
            local = split_module(constructor.name)[1]
            # a generated constructor is already named below its parent
            if family is not None and MEMBER_SEPARATOR not in local:
                spelled = member_name(family.name, local)
                self.constructors.setdefault(spelled, constructor)

    def _written(self, type_: TypeExpr) -> str:
        """A type as a message about a test writes it.

        Parameters
        ----------
        type_ : TypeExpr
            The type.

        Returns
        -------
        str
            The type, each instance in a function's row by its source name.
        """
        return render_named_static(type_, instance_names(self.module))

    # ------------------------------------------------------------------
    # terms
    # ------------------------------------------------------------------

    def declare(self, types: Mapping[str, TypeExpr]) -> None:
        """State the types of a property's variables.

        Parameters
        ----------
        types : Mapping[str, TypeExpr]
            Each variable's declared type.
        """
        self.types.update(types)

    def bind(
        self, name: str, term: LetExprNode, scope: Mapping[str, TestValue]
    ) -> TestValue:
        """Evaluate the term a ``let`` binds, keeping the type it states.

        Parameters
        ----------
        name : str
            The bound name.
        term : LetExprNode
            The term.
        scope : Mapping[str, TestValue]
            The values of the names bound so far.

        Returns
        -------
        TestValue
            The value.

        Raises
        ------
        TermError
            If the term is not a test term, names nothing, or a run fails.
        """
        value, type_ = self.typed(term, scope)
        if type_ is None:
            self.types.pop(name, None)
        else:
            self.types[name] = type_
        return value

    def evaluate(
        self,
        term: LetExprNode,
        scope: Mapping[str, TestValue],
        expected: TypeExpr | None = None,
    ) -> TestValue:
        """Evaluate one term.

        Parameters
        ----------
        term : LetExprNode
            The term.
        scope : Mapping[str, TestValue]
            The values of the names bound so far.
        expected : TypeExpr | None
            The type the value is passed at, when it is an argument.

        Returns
        -------
        TestValue
            The value.

        Raises
        ------
        TermError
            If the term is not a test term, names nothing, or a run fails.
        """
        return self.typed(term, scope, expected)[0]

    def typed(
        self,
        term: LetExprNode,
        scope: Mapping[str, TestValue],
        expected: TypeExpr | None = None,
    ) -> Typed:
        """Evaluate one term, with the type it states.

        Parameters
        ----------
        term : LetExprNode
            The term.
        scope : Mapping[str, TestValue]
            The values of the names bound so far.
        expected : TypeExpr | None
            The type the value is passed at, when it is an argument.

        Returns
        -------
        Typed
            The value, and its type when the term states one.

        Raises
        ------
        TermError
            If the term is not a test term, names nothing, or a run fails.
        """
        if isinstance(term, LetExprLiteral):
            if term.integral:
                return int(term.value), INT
            return decimal_fraction(float(term.value)), REAL
        if isinstance(term, LetExprBool):
            return term.value, BOOL
        if isinstance(term, LetExprString):
            return term.value, STRING
        if isinstance(term, LetExprUnit):
            return (), UNIT
        if isinstance(term, LetExprTuple | LetExprList):
            components = self._component_types(expected, len(term.items))
            parts = tuple(
                self.typed(item, scope, component)
                for item, component in zip(term.items, components, strict=True)
            )
            value = tuple(part[0] for part in parts)
            types = tuple(part[1] for part in parts)
            if isinstance(term, LetExprList):
                return value, _list_type(types)
            known = tuple(item for item in types if item is not None)
            return value, (
                product_type(*known)
                if len(known) == len(types) and len(types) > 1
                else None
            )
        if isinstance(term, LetExprVar):
            if term.name in scope:
                return scope[term.name], self.types.get(term.name)
            if term.name in self.constructors:
                value = self._construct(term.name, (), (), expected, scope, term)
                return value, self._data_type(value)
            if "." in term.name and term.name.split(".", 1)[0] in scope:
                return self._elaborated(term, scope, self.types)
            raise TermError(
                f"{term.name!r} names no binding or constructor", term.line, term.col
            )
        if isinstance(term, LetExprUnaryOp):
            operand = self.evaluate(term.operand, scope)
            if term.op == "not":
                if not isinstance(operand, bool):
                    raise TermError(
                        "`not` applies to a truth value", term.line, term.col
                    )
                return not operand, BOOL
            if isinstance(operand, bool) or not isinstance(
                operand, Fraction | float | int
            ):
                raise TermError("`-` applies to a number", term.line, term.col)
            return -operand, _number_type(-operand)
        if isinstance(term, LetExprBinOp):
            result = self._binary(term, scope)
            return result, _number_type(result)
        if isinstance(term, LetExprIndex):
            return self._entry(term, scope)
        if isinstance(term, LetExprCall):
            stated = self._contexts.get((term.func, len(term.args)))
            if stated is not None:
                term = term.with_(func=stated)
            if term.func in self.programs or self._reading(term.func) is not None:
                return self._call_typed(term, scope, expected)
            return self._applied_builtin(term, scope)
        if isinstance(term, QiecConstructorValue):
            return self._applied_typed(term, scope, expected)
        return self._elaborated(term, scope, self.types)

    def _applied_builtin(
        self, term: LetExprCall, scope: Mapping[str, TestValue]
    ) -> Typed:
        """A call of a name that is no computation, program or constructor.

        Its arguments are test terms, evaluated as everywhere in a test, so
        ``1/10`` is the rational it spells; the call itself, with each
        argument a name at the type the argument states, is the checker's
        to resolve, as a builtin such as ``sum`` or a refusal.

        Parameters
        ----------
        term : LetExprCall
            The call.
        scope : Mapping[str, TestValue]
            The bindings.

        Returns
        -------
        Typed
            The value and the type the checker gives it.

        Raises
        ------
        TermError
            If an argument's type is unknown, as a form not supported in a
            property, or as `_elaborated` raises.
        """
        arguments: list[LetExprNode] = []
        extended: dict[str, TestValue] = {}
        types = dict(self.types)
        for position, argument in enumerate(term.args):
            value, type_ = self.typed(argument, scope)
            if type_ is None:
                raise TermError(
                    f"{_form(term)} passes `{_emit_let_expr(argument)}`, whose "
                    "type the test does not know, and is not supported in a "
                    "property; bind it to a computation's result or a typed "
                    "variable",
                    term.line,
                    term.col,
                )
            name = f"__argument_{position}"
            extended[name] = value
            types[name] = type_
            arguments.append(LetExprVar(name=name, line=term.line, col=term.col))
        return self._elaborated(
            term.with_(args=tuple(arguments)), extended, types, shown=term
        )

    def _data_type(self, value: TestValue) -> TypeExpr | None:
        """The type of a data value, which carries it.

        Parameters
        ----------
        value : TestValue
            The value.

        Returns
        -------
        TypeExpr | None
            The family type a data value was built at; ``None`` for any
            other value.
        """
        return value.result_type if isinstance(value, RuntimeConstructor) else None

    def _checker(self, form: str, line: int, col: int) -> _Elaborator:
        """The module's checker, which reads terms beside its declarations.

        Parameters
        ----------
        form : str
            The term it is to read, for the refusal.
        line, col : int
            The term's position.

        Returns
        -------
        _Elaborator
            The module's elaborator, one for every term of this evaluator.

        Raises
        ------
        TermError
            If the module was given without its source.
        """
        if self.syntax is None:
            raise TermError(
                f"{form} is not supported here: the module was given "
                "without the source its checker reads a term against",
                line,
                col,
            )
        if self._elaborator is None:
            self._elaborator = checked_elaborator(
                self.module, self.syntax, self.file_path
            )
        return self._elaborator

    def _elaborated(
        self,
        term: LetExprNode,
        scope: Mapping[str, TestValue],
        types: Mapping[str, TypeExpr],
        shown: LetExprNode | None = None,
    ) -> Typed:
        """Evaluate a term the checker types and the reference machine runs.

        The term is elaborated by the module's checker in a context of the
        names it reads, each at its type, as a pure computation of them,
        and run in the test's number domain.

        Parameters
        ----------
        term : LetExprNode
            The term.
        scope : Mapping[str, TestValue]
            The values of the names bound so far.
        types : Mapping[str, TypeExpr]
            The types their bindings state.
        shown : LetExprNode | None
            The term as the test writes it, for diagnostics; ``term`` when
            ``None``.

        Returns
        -------
        Typed
            The value and the type the checker gives it.

        Raises
        ------
        TermError
            If the checker refuses the term, with its message; if the term
            reads a name whose type no binding states, performs effects, or
            returns a value a test cannot read, as a form not supported in a
            property; or if the run fails.
        """
        line, col = getattr(term, "line", 0), getattr(term, "col", 0)
        form = _form(term if shown is None else shown)
        read = _read_names(term)
        locals_: list[Local] = []
        for name in scope:
            if name not in read:
                continue
            type_ = types.get(name)
            if type_ is None:
                type_ = self._data_type(scope[name])
            if type_ is None:
                raise TermError(
                    f"{form} reads {name!r}, whose binding states no "
                    "type, and is not supported in a property; bind it to a "
                    "computation's result or a typed variable",
                    line,
                    col,
                )
            locals_.append(Local(name=name, type=type_))
        key = hashlib.sha256(
            "\n".join(
                (
                    _emit_let_expr(term),
                    f"{line}:{col}",
                    *(f"{item.name}:{render_static(item.type)}" for item in locals_),
                )
            ).encode()
        ).hexdigest()
        cached = self._elaborations.get(key)
        if cached is None:
            try:
                named = elaborated_value(
                    self._checker(form, line, col),
                    term,
                    tuple(locals_),
                    "test-term",
                    key,
                )
            except QiecDiagnosticError as error:
                raise TermError(
                    error.message, error.line or line, error.column, error.code
                ) from error
            if named.type.effects.entries or named.type.effects.tail is not None:
                raise TermError(
                    f"{form} performs effects, and is not supported in a "
                    "property; perform it in a computation of the module and "
                    "call that",
                    line,
                    col,
                )
            # Keep a checked first-order value beside the module. It
            # adds no calls and has no handlers to attach. Other forms
            # still run as declarations in a checked extension.
            owner = self.module
            if not _check_expression(owner, named):
                owner = owner.with_(computations=(*owner.computations, named))
            cached = (owner, named)
            self._elaborations[key] = cached
        extended, named = cached
        arguments = tuple(
            self.machine_argument(scope[local.name], local.type, term)
            for local in named.parameters
        )
        try:
            if extended is self.module:
                result = _run_selected(
                    extended,
                    named,
                    arguments,
                    config=RuntimeConfiguration(),
                    fuel=self.settings.fuel,
                    numbers=self.settings.numbers,
                )
            else:
                result, _ = run_drawing(
                    extended,
                    named.name,
                    arguments,
                    record_trace=False,
                    fuel=self.settings.fuel,
                    numbers=self.settings.numbers,
                )
        except ExecutionFailure as failure:
            raise TermError(
                f"{form} failed: {failure.diagnostic.message}", line, col
            ) from failure
        try:
            value = read_value(_machine_held(result.value))
        except UnreadableValue as error:
            raise TermError(
                f"{form} gives a value a test cannot read, and is not "
                f"supported in a property: {error}",
                line,
                col,
            ) from error
        return value, named.type.result

    def _applied(
        self,
        term: QiecConstructorValue,
        scope: Mapping[str, TestValue],
        expected: TypeExpr | None,
    ) -> TestValue:
        """Apply a name to static arguments in brackets, then to its values.

        ``f[S, ...](args)`` is the call ``f(args)`` with ``f``'s static
        binders instantiated in order: a computation's or program's
        telescope, or a constructor's family's parameters, which state the
        type of the value the constructor builds.

        Parameters
        ----------
        term : QiecConstructorValue
            The application.
        scope : Mapping[str, TestValue]
            The bindings.
        expected : TypeExpr | None
            The type the value is passed at.

        Returns
        -------
        TestValue
            The run's result or the data value.

        Raises
        ------
        TermError
            If the name is neither an entry point nor a constructor, the
            number of static arguments is not its number of binders, a
            static argument does not parse at its binder, or a constructor's
            stated type is not the type it is passed at.
        """
        name = term.constructor
        texts = tuple(static_argument_to_source(a) for a in term.static_arguments)
        constructor = self.constructors.get(name)
        computation = self.computations.get(name)
        if constructor is not None:
            family = self.families[constructor.family]
            binders = (*family.parameters, *constructor.telescope)
        elif computation is not None:
            binders = computation.telescope
        else:
            raise TermError(
                f"{name!r} is not a computation, program, or constructor of the module",
                term.line,
                term.col,
            )
        if len(texts) != len(binders):
            raise TermError(
                f"{name!r} takes {len(binders)} static argument(s), got {len(texts)}",
                term.line,
                term.col,
            )
        if constructor is None:
            call = LetExprCall(
                func=name, args=term.fields, line=term.line, col=term.col
            )
            assignments = tuple(
                f"{binder.name}={text}"
                for binder, text in zip(binders, texts, strict=True)
            )
            return self._call(call, scope, expected, assignments)
        try:
            arguments = tuple(
                parse_static_argument(self.module, binder, text)
                for binder, text in zip(binders, texts, strict=True)
            )
        except ExecutionFailure as failure:
            raise TermError(
                failure.diagnostic.message, term.line, term.col
            ) from failure
        return self._construct(
            name, term.fields, (), expected, scope, term, statics=arguments
        )

    def _entry(self, term: LetExprIndex, scope: Mapping[str, TestValue]) -> Typed:
        """An entry of a tuple or tensor, ``xs[i]`` or ``xs[i, j]``.

        Parameters
        ----------
        term : LetExprIndex
            The indexing.
        scope : Mapping[str, TestValue]
            The bindings.

        Returns
        -------
        Typed
            The entry, one index per axis read in order, and its type when
            the value indexed has a known one.

        Raises
        ------
        TermError
            If a value indexed is not a tuple or tensor, an index is not an
            integer, or an index is outside the entries.
        """
        value, type_ = self.typed(term.array, scope)
        for index_term in term.indices:
            index = self.evaluate(index_term, scope)
            if not isinstance(value, tuple):
                raise TermError(
                    f"indexing reads an entry of a tuple or tensor, not of "
                    f"{_describe_value(value)}",
                    term.line,
                    term.col,
                )
            if isinstance(index, bool) or not isinstance(index, int):
                raise TermError(
                    f"an index is an integer, not {_describe_value(index)}",
                    term.line,
                    term.col,
                )
            if not 0 <= index < len(value):
                raise TermError(
                    f"index {index} is outside {_describe_value(value)}",
                    term.line,
                    term.col,
                )
            value = value[index]
            type_ = _entry_type(type_, index)
        return value, type_ or self._data_type(value) or _number_type(value)

    def _component_types(
        self, expected: TypeExpr | None, count: int
    ) -> tuple[TypeExpr | None, ...]:
        """The types of a tuple's or tensor's components, where known.

        Parameters
        ----------
        expected : TypeExpr | None
            The tuple's type.
        count : int
            The number of components.

        Returns
        -------
        tuple[TypeExpr | None, ...]
            One entry per component.
        """
        if (
            isinstance(expected, TypeApplication)
            and expected.constructor.name.startswith("Product")
            and len(expected.arguments) == count
        ):
            return tuple(type_argument(argument) for argument in expected.arguments)
        return (None,) * count

    def _binary(self, term: LetExprBinOp, scope: Mapping[str, TestValue]) -> TestValue:
        """Evaluate a binary operation.

        Parameters
        ----------
        term : LetExprBinOp
            The operation.
        scope : Mapping[str, TestValue]
            The bindings.

        Returns
        -------
        TestValue
            The result.

        Raises
        ------
        TermError
            If the operands do not fit the operator.
        """
        if term.op in ("&&", "||"):
            left = self.evaluate(term.left, scope)
            if not isinstance(left, bool):
                raise TermError(
                    f"`{term.op}` applies to truth values", term.line, term.col
                )
            if (term.op == "&&" and not left) or (term.op == "||" and left):
                return left
            right = self.evaluate(term.right, scope)
            if not isinstance(right, bool):
                raise TermError(
                    f"`{term.op}` applies to truth values", term.line, term.col
                )
            return right
        left, right = self.operands(term, scope)
        if term.op in ("==", "!="):
            mismatch = _structure_mismatch(left, right)
            if mismatch is not None:
                raise TermError(f"`{term.op}` compares {mismatch}", term.line, term.col)
            equal = values_equal(left, right)
            return equal if term.op == "==" else not equal
        first = _number(left, term)
        second = _number(right, term)
        if term.op in _ORDER:
            return _ORDER[term.op](first, second)
        if self.settings.numbers.is_exact and any(
            isinstance(x, float) and math.isinf(x) for x in (first, second)
        ):
            # The machine returns its endpoints as host floats. Send them
            # back through the same arithmetic for an expectation's terms.
            operation = {**_ARITHMETIC, "/": operator.truediv, "%": operator.mod}.get(
                term.op
            )
            if operation is not None:
                try:
                    result = operation(RationalTensor(first), RationalTensor(second))
                except InexactOperation as error:
                    raise TermError(str(error), term.line, term.col) from error
                if isinstance(result, RationalTensor):
                    scalar = result.exact()
                    if isinstance(scalar, Fraction | float):
                        return scalar
                raise TermError("expected an exact scalar", term.line, term.col)
        if term.op in _ARITHMETIC:
            return _ARITHMETIC[term.op](first, second)
        if term.op == "/":
            if second == 0:
                raise TermError("division by zero", term.line, term.col)
            if isinstance(first, float) or isinstance(second, float):
                return first / second
            return Fraction(first) / Fraction(second)
        if term.op == "%":
            if second == 0:
                raise TermError("remainder by zero", term.line, term.col)
            return first % second
        raise TermError(f"unknown operator {term.op!r}", term.line, term.col)

    def operands(
        self, term: LetExprBinOp, scope: Mapping[str, TestValue]
    ) -> tuple[TestValue, TestValue]:
        """Evaluate the two operands of a binary operation.

        The right operand is read at the type of the left one when the left
        is a data value, so ``reverse(xs) == Cons(2, Cons(1, Nil))`` builds
        the expected list at the type the run returned.

        Parameters
        ----------
        term : LetExprBinOp
            The operation.
        scope : Mapping[str, TestValue]
            The bindings.

        Returns
        -------
        tuple[TestValue, TestValue]
            The left and right values.
        """
        left = self.evaluate(term.left, scope)
        expected = left.result_type if isinstance(left, RuntimeConstructor) else None
        return left, self.evaluate(term.right, scope, expected)

    # ------------------------------------------------------------------
    # calls
    # ------------------------------------------------------------------

    def _reading(self, name: str) -> ValueReading | None:
        """What a module-level name a test term writes as a value denotes.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        ValueReading | None
            ``"constructor"`` or ``"computation"`` as `value_reading` reads
            the module's declarations of the name; ``None`` for neither.
        """
        return value_reading(
            local=False,
            constructor=name in self.constructors,
            computation=name in self.computations,
        )

    def _call_typed(
        self,
        term: LetExprCall,
        scope: Mapping[str, TestValue],
        expected: TypeExpr | None,
        statics: Sequence[str] = (),
    ) -> Typed:
        """Run an entry point or build a data value, with its type.

        Parameters
        ----------
        term : LetExprCall
            The call.
        scope : Mapping[str, TestValue]
            The bindings.
        expected : TypeExpr | None
            The type the value is passed at.
        statics : Sequence[str]
            Static arguments given in brackets, as ``NAME=TERM`` text.

        Returns
        -------
        Typed
            The run's result at the computation's result type, or a data
            value at its family type; a program's result is typed when it is
            a data value, which carries its type.

        Raises
        ------
        TermError
            If the name is neither an entry point nor a constructor, or the
            run fails.
        """
        if term.func not in self.programs and self._reading(term.func) == "computation":
            computation = self.computations[term.func]
            names = term.arg_names or ("",) * len(term.args)
            held = self._run_held(computation, term, names, scope, statics)
            try:
                value = read_value(_machine_held(held.value))
            except UnreadableValue as error:
                raise TermError(
                    f"{computation.name!r} returns a value a test cannot read: {error}",
                    term.line,
                    term.col,
                ) from error
            return value, held.type
        value = self._call(term, scope, expected, statics)
        return value, self._data_type(value)

    def _applied_typed(
        self,
        term: QiecConstructorValue,
        scope: Mapping[str, TestValue],
        expected: TypeExpr | None,
    ) -> Typed:
        """A bracketed application, with its type.

        Parameters
        ----------
        term : QiecConstructorValue
            The application.
        scope : Mapping[str, TestValue]
            The bindings.
        expected : TypeExpr | None
            The type the value is passed at.

        Returns
        -------
        Typed
            The value, at the type its data value carries or the type a
            computation's run returns.

        Raises
        ------
        TermError
            As `_applied` raises.
        """
        if term.constructor in self.constructors:
            value = self._applied(term, scope, expected)
            return value, self._data_type(value)
        computation = self.computations.get(term.constructor)
        if computation is None:
            return self._applied(term, scope, expected), None
        texts = tuple(static_argument_to_source(a) for a in term.static_arguments)
        if len(texts) != len(computation.telescope):
            return self._applied(term, scope, expected), None
        call = LetExprCall(
            func=term.constructor, args=term.fields, line=term.line, col=term.col
        )
        assignments = tuple(
            f"{binder.name}={text}"
            for binder, text in zip(computation.telescope, texts, strict=True)
        )
        return self._call_typed(call, scope, expected, assignments)

    def _call(
        self,
        term: LetExprCall,
        scope: Mapping[str, TestValue],
        expected: TypeExpr | None,
        statics: Sequence[str] = (),
    ) -> TestValue:
        """Run an entry point or build a data value.

        Parameters
        ----------
        term : LetExprCall
            The call.
        scope : Mapping[str, TestValue]
            The bindings.
        expected : TypeExpr | None
            The type the value is passed at.
        statics : Sequence[str]
            Static arguments given in brackets, as ``NAME=TERM`` text.

        Returns
        -------
        TestValue
            The run's result or the data value.

        Raises
        ------
        TermError
            If the name is neither an entry point nor a constructor, or the
            run fails.
        """
        names = term.arg_names or ("",) * len(term.args)
        if term.func in self.programs:
            return self._run_program(term, names, scope, statics)
        reading = self._reading(term.func)
        if reading == "computation":
            return self._run(self.computations[term.func], term, names, scope, statics)
        if reading == "constructor":
            return self._construct(term.func, term.args, names, expected, scope, term)
        raise TermError(
            f"{term.func!r} is not a computation, program, or constructor of the module",
            term.line,
            term.col,
        )

    def _run(
        self,
        computation: NamedComputation,
        term: LetExprCall,
        names: Sequence[str],
        scope: Mapping[str, TestValue],
        statics: Sequence[str] = (),
    ) -> TestValue:
        """Run one computation on the reference machine.

        Parameters
        ----------
        computation : NamedComputation
            The computation.
        term : LetExprCall
            The call, for its arguments and location.
        names : Sequence[str]
            The argument names, ``""`` for a positional argument.
        scope : Mapping[str, TestValue]
            The bindings.
        statics : Sequence[str]
            Static arguments given in brackets, as ``NAME=TERM`` text.

        Returns
        -------
        TestValue
            The result at the host boundary.

        Raises
        ------
        TermError
            If an argument is missing, repeated, or unknown, or the run
            fails.
        """
        held = self._run_held(computation, term, names, scope, statics)
        try:
            return read_value(_machine_held(held.value))
        except UnreadableValue as error:
            raise TermError(
                f"{computation.name!r} returns a value a test cannot read: {error}",
                term.line,
                term.col,
            ) from error

    def _run_held(
        self,
        computation: NamedComputation,
        term: LetExprCall,
        names: Sequence[str],
        scope: Mapping[str, TestValue],
        bracketed: Sequence[str] = (),
    ) -> HeldResult:
        """Run one computation and keep its result as the machine holds it.

        Parameters
        ----------
        computation : NamedComputation
            The computation.
        term : LetExprCall
            The call, for its arguments and location.
        names : Sequence[str]
            The argument names, ``""`` for a positional argument.
        scope : Mapping[str, TestValue]
            The bindings.
        bracketed : Sequence[str]
            Static arguments given in brackets, as ``NAME=TERM`` text.

        Returns
        -------
        HeldResult
            The result and its type at the call's static arguments.

        Raises
        ------
        TermError
            If an argument is missing, repeated, or unknown, or the run
            fails.
        """
        statics = {binder.name for binder in computation.telescope}
        parameters = [local.name for local in computation.parameters]
        static_text: list[str] = list(bracketed)
        given: dict[str, LetExprNode] = {}
        position = 0
        for name, argument in zip(names, term.args, strict=True):
            if name and name in statics:
                static_text.append(f"{name}={_static_text(argument)}")
                continue
            if not name:
                if position >= len(parameters):
                    raise TermError(
                        f"{computation.name!r} takes {len(parameters)} value arguments",
                        term.line,
                        term.col,
                    )
                name = parameters[position]
                position += 1
            if name not in parameters:
                raise TermError(
                    f"{computation.name!r} has no parameter {name!r}",
                    term.line,
                    term.col,
                )
            if name in given:
                raise TermError(
                    f"argument {name!r} is given twice", term.line, term.col
                )
            given[name] = argument
        missing = [name for name in parameters if name not in given]
        if missing:
            raise TermError(
                f"{computation.name!r} is missing argument(s) {', '.join(missing)}",
                term.line,
                term.col,
            )
        try:
            static_arguments = (
                parse_static_arguments(
                    self.module, computation.name, tuple(static_text)
                )
                if static_text or computation.telescope
                else ()
            )
        except ExecutionFailure as failure:
            raise TermError(
                failure.diagnostic.message, term.line, term.col
            ) from failure
        substitution = instantiate_telescope(computation.telescope, static_arguments)
        arguments: list[MachineValue | RuntimeClosure] = []
        for local in computation.parameters:
            parameter_type = substitute_type(local.type, substitution)
            if isinstance(parameter_type, FunctionType):
                arguments.append(
                    self.function(given[local.name], parameter_type, scope)
                )
                continue
            value = self.evaluate(given[local.name], scope, parameter_type)
            arguments.append(self.machine_argument(value, parameter_type, term))
        # A run of a computation draws as an entry does: the `Random`
        # instances it leaves open are served from the test's seed, as a
        # program's draws are.
        seed_reference_rng(self.settings.seed)
        try:
            result, _ = run_drawing(
                self.module,
                computation.name,
                tuple(arguments),
                static_arguments=static_arguments,
                record_trace=False,
                fuel=self.settings.fuel,
                numbers=self.settings.numbers,
            )
        except ExecutionFailure as failure:
            raise TermError(
                f"run of {computation.name!r} failed: {failure.diagnostic.message}",
                term.line,
                term.col,
            ) from failure
        return HeldResult(
            value=result.value,
            type=substitute_type(computation.type.result, substitution),
        )

    def function(
        self,
        term: LetExprNode,
        expected: FunctionType,
        scope: Mapping[str, TestValue],
    ) -> RuntimeClosure:
        """A computation or constructor passed where a function is expected.

        The name of a computation is a function value: applying it calls the
        computation with the argument, or with the argument's components
        when the computation takes several values. A computation with static
        arguments is used at the instance the expected function type fixes,
        as the elaborator reads a named computation used as a value. The
        name of a constructor stands for the function that applies it to its
        fields, at the family type the expected result fixes. A call of a
        computation that returns a function is run, and its result is the
        function.

        Parameters
        ----------
        term : LetExprNode
            The argument: the name of a computation or a constructor, or a
            call that returns a function.
        expected : FunctionType
            The function type of the parameter it is passed to.
        scope : Mapping[str, TestValue]
            The bindings, for a call's arguments.

        Returns
        -------
        RuntimeClosure
            The function, closed over nothing.

        Raises
        ------
        TermError
            If the term names neither a computation nor a constructor, or
            the expected type does not determine its static arguments or is
            not its type.
        """
        if (
            isinstance(term, LetExprCall)
            and term.func not in self.programs
            and self._reading(term.func) == "computation"
        ):
            return self._returned_function(term, expected, scope)
        reading = self._reading(term.name) if isinstance(term, LetExprVar) else None
        if isinstance(term, LetExprVar) and reading == "computation":
            parameters, body = self._computation_function(term, expected)
        elif isinstance(term, LetExprVar) and reading == "constructor":
            parameters, body = self._constructor_function(term, expected)
        else:
            raise TermError(
                "a function argument names a computation or a constructor of the module",
                getattr(term, "line", 0),
                getattr(term, "col", 0),
            )
        argument = Local(name="__test_argument", type=function_domain(parameters))
        values: tuple[Value, ...] = (
            (Var(local=argument),)
            if len(parameters) == 1
            else tuple(
                Projection(
                    value=Var(local=argument), position=position, result_type=type_
                )
                for position, type_ in enumerate(parameters)
            )
        )
        computation, result, effects = body(values)
        return RuntimeClosure(
            function=Lambda(
                code=ComputationId.owned(
                    self.module.module, term.name, "test-function", term.name
                ),
                name=term.name,
                parameter=argument,
                body=computation,
                result_type=FunctionType(
                    parameter=argument.type, result=result, effects=effects
                ),
                origin=self._origin(term),
            ),
            environment={},
        )

    def _returned_function(
        self,
        term: LetExprCall,
        expected: FunctionType,
        scope: Mapping[str, TestValue],
    ) -> RuntimeClosure:
        """The function a call of a computation returns.

        Parameters
        ----------
        term : LetExprCall
            The call.
        expected : FunctionType
            The function type it is passed at.
        scope : Mapping[str, TestValue]
            The bindings.

        Returns
        -------
        RuntimeClosure
            The returned function.

        Raises
        ------
        TermError
            If the run fails or returns no function of the expected type.
        """
        names = term.arg_names or ("",) * len(term.args)
        held = self._run_held(self.computations[term.func], term, names, scope)
        if not isinstance(held.value, RuntimeClosure):
            raise TermError(
                f"{term.func!r} returns no function, where a function of type "
                f"{self._written(expected)} is expected",
                term.line,
                term.col,
            )
        if not _function_fits(held.type, expected):
            raise TermError(
                f"{term.func!r} returns a function of type {self._written(held.type)}, "
                f"where one of type {self._written(expected)} is expected",
                term.line,
                term.col,
            )
        return held.value

    def _origin(self, term: LetExprVar) -> SourceOrigin:
        """The source origin of a function a test term names.

        Parameters
        ----------
        term : LetExprVar
            The name.

        Returns
        -------
        SourceOrigin
            Its origin, at the term's position.
        """
        return SourceOrigin(
            module=self.module.module,
            structural_path=("test-function", term.name),
            role="function",
            source_protocol="qvr-test",
            line=term.line,
            column=term.col,
        )

    def _computation_function(
        self, term: LetExprVar, expected: FunctionType
    ) -> tuple[tuple[TypeExpr, ...], FunctionBody]:
        """The parameters and body of a computation used as a function.

        Parameters
        ----------
        term : LetExprVar
            The computation's name.
        expected : FunctionType
            The function type it is passed at.

        Returns
        -------
        tuple[tuple[TypeExpr, ...], FunctionBody]
            The computation's parameter types at the expected instance, and
            the body that calls it with the argument values.

        Raises
        ------
        TermError
            If the computation does not have the expected type, or the type
            does not determine its static arguments.
        """
        computation = self.computations[term.name]
        declared = tuple(local.type for local in computation.parameters)
        binders = frozenset(binder.name for binder in computation.telescope)
        solved: dict[str, StaticArgument] = {}
        if not (
            match_static(function_domain(declared), expected.parameter, binders, solved)
            and match_static(computation.type.result, expected.result, binders, solved)
        ):
            raise TermError(
                f"computation {term.name!r} is not a function of type "
                f"{self._written(expected)}",
                term.line,
                term.col,
            )
        missing = [
            binder.name for binder in computation.telescope if binder.name not in solved
        ]
        if missing:
            raise TermError(
                f"the function type {self._written(expected)} does not determine "
                f"{', '.join(missing)} of computation {term.name!r}",
                term.line,
                term.col,
            )
        statics = tuple(solved[binder.name] for binder in computation.telescope)
        substitution = instantiate_telescope(computation.telescope, statics)
        parameters = tuple(substitute_type(type_, substitution) for type_ in declared)
        result = substitute_type(computation.type.result, substitution)
        effects = computation.type.effects
        if not _function_fits(
            FunctionType(
                parameter=function_domain(parameters), result=result, effects=effects
            ),
            expected,
        ):
            raise TermError(
                f"computation {term.name!r} performs effects a function of type "
                f"{self._written(expected)} may not",
                term.line,
                term.col,
            )
        origin = self._origin(term)

        def body(values: tuple[Value, ...]) -> tuple[Computation, TypeExpr, EffectRow]:
            call = Call(
                callee=computation.id,
                name=computation.name,
                static_arguments=statics,
                arguments=values,
                result_type=result,
                effects=effects,
                origin=origin,
            )
            return call, result, effects

        return parameters, body

    def _constructor_function(
        self, term: LetExprVar, expected: FunctionType
    ) -> tuple[tuple[TypeExpr, ...], FunctionBody]:
        """The parameters and body of a constructor used as a function.

        Parameters
        ----------
        term : LetExprVar
            The constructor's name.
        expected : FunctionType
            The function type it is passed at; its result fixes the family's
            parameters.

        Returns
        -------
        tuple[tuple[TypeExpr, ...], FunctionBody]
            The constructor's field types, and the body that builds the
            value from the argument values.

        Raises
        ------
        TermError
            If the constructor has static binders of its own, or its fields
            are not the expected function's parameter.
        """
        constructor = self.constructors[term.name]
        if constructor.telescope:
            raise TermError(
                f"constructor {term.name!r} has static binders of its own, which a "
                "test term cannot instantiate",
                term.line,
                term.col,
            )
        family = self.families[constructor.family]
        result_type = self.family_type(family, expected.result, term.line, term.col)
        substitution = instantiate_telescope(
            family.type_constructor.telescope, result_type.arguments
        )
        parameters = tuple(
            substitute_type(field.type, substitution) for field in constructor.fields
        )
        if function_domain(parameters) != expected.parameter:
            raise TermError(
                f"constructor {term.name!r} is not a function of type "
                f"{self._written(expected)}",
                term.line,
                term.col,
            )

        def body(values: tuple[Value, ...]) -> tuple[Computation, TypeExpr, EffectRow]:
            value = ConstructorValue(
                constructor=constructor.id,
                static_arguments=result_type.arguments,
                fields=values,
                result_type=result_type,
            )
            return Return(value=value), result_type, EffectRow()

        return parameters, body

    def _run_program(
        self,
        term: LetExprCall,
        names: Sequence[str],
        scope: Mapping[str, TestValue],
        statics: Sequence[str] = (),
    ) -> TestValue:
        """Run one program on the reference machine, with the test's seed.

        Parameters
        ----------
        term : LetExprCall
            The call; positional arguments are the program's parameters in
            order, named ones its data by name.
        names : Sequence[str]
            The argument names.
        scope : Mapping[str, TestValue]
            The bindings.
        statics : Sequence[str]
            Static arguments given in brackets, as ``NAME=TERM`` text.

        Returns
        -------
        TestValue
            The program's returned value.

        Raises
        ------
        TermError
            If the test is exact, which a program's draws and densities are
            not, or the run fails.
        """
        if self.settings.numbers.is_exact:
            raise TermError(
                f"program {term.func!r} draws and scores in floating point; a test "
                "that runs it declares [numbers=float64]",
                term.line,
                term.col,
            )
        positional: list[HostValue] = []
        data: dict[str, HostValue] = {}
        for name, argument in zip(names, term.args, strict=True):
            value = _host_value(self.evaluate(argument, scope), argument)
            if name:
                data[name] = value
            else:
                positional.append(value)
        try:
            run = invoke_entry(
                self.module,
                term.func,
                tuple(positional),
                data=data,
                static_arguments=tuple(statics),
                record_trace=False,
                fuel=self.settings.fuel,
                seed=self.settings.seed,
            )
        except ExecutionFailure as failure:
            raise TermError(
                f"run of {term.func!r} failed: {failure.diagnostic.message}",
                term.line,
                term.col,
            ) from failure
        return read_value(_machine_held(run.value))

    def _host_argument(self, value: TestValue) -> TestValue:
        """A test value as a floating run takes it.

        Parameters
        ----------
        value : TestValue
            The value.

        Returns
        -------
        TestValue
            Fractions read as floats, recursively.
        """
        if isinstance(value, Fraction):
            return float(value)
        if isinstance(value, tuple):
            return tuple(self._host_argument(item) for item in value)
        return value

    def machine_argument(
        self, value: TestValue, type_: TypeExpr, term: LetExprNode | None
    ) -> MachineValue:
        """A test value as a run of the test's domain takes it at a type.

        Parameters
        ----------
        value : TestValue
            The value.
        type_ : TypeExpr
            The parameter's type.
        term : LetExprNode | None
            The argument, for the diagnostic's location; ``None`` for a
            generated value.

        Returns
        -------
        MachineValue
            The value: an integer for an ``Int``, a fraction for a real of
            an exact run, a float for a real of a floating one, and the
            machine's unit for each part of type ``Unit``.

        Raises
        ------
        TermError
            If a rational that is not an integer is passed as an ``Int``.
        """
        kind = number_kind(type_)
        if kind == "integer" and isinstance(value, Fraction):
            if value.denominator != 1:
                raise TermError(
                    f"the rational {value} is passed as an Int",
                    getattr(term, "line", 0),
                    getattr(term, "col", 0),
                )
            return int(value)
        if kind == "real" and not self.settings.numbers.is_exact:
            return self._host_argument(value)
        return _machine_units(value, type_)

    # ------------------------------------------------------------------
    # data values
    # ------------------------------------------------------------------

    def _construct(
        self,
        name: str,
        arguments: Sequence[LetExprNode],
        names: Sequence[str],
        expected: TypeExpr | None,
        scope: Mapping[str, TestValue],
        term: LetExprVar | LetExprCall | QiecConstructorValue,
        statics: Sequence[StaticArgument] = (),
    ) -> RuntimeConstructor:
        """Build a data value, checked as a definition's body is.

        The module's checker reads the application, each argument as what it
        states (`_stated`), against the type it is passed at. It gives the
        value's static arguments and type, or the refusal a definition gets.

        Parameters
        ----------
        name : str
            The constructor's name.
        arguments : Sequence[LetExprNode]
            Its field terms.
        names : Sequence[str]
            The field names given, ``""`` for a positional field.
        expected : TypeExpr | None
            The type the value is passed at, or ``None`` where it is passed
            at none.
        scope : Mapping[str, TestValue]
            The bindings.
        term : LetExprVar | LetExprCall | QiecConstructorValue
            The application.
        statics : Sequence[StaticArgument]
            The static arguments given in brackets, one per binder, or none.

        Returns
        -------
        RuntimeConstructor
            The value.

        Raises
        ------
        TermError
            If the arguments do not match the constructor's fields, an
            argument states no type, or the checker refuses the application,
            with its message, code and position.
        """
        line, col = term.line, term.col
        constructor = self.constructors[name]
        fields = [field.name for field in constructor.fields]
        given: dict[str, LetExprNode] = {}
        for index, (field_name, argument) in enumerate(
            zip(names or ("",) * len(arguments), arguments, strict=True)
        ):
            key = field_name or (fields[index] if index < len(fields) else "")
            if key not in fields:
                raise TermError(
                    f"constructor {name!r} takes the fields {', '.join(fields) or 'none'}",
                    line,
                    col,
                )
            if key in given:
                raise TermError(f"field {key!r} is given twice", line, col)
            given[key] = argument
        if set(given) != set(fields):
            raise TermError(
                f"constructor {name!r} takes the fields {', '.join(fields) or 'none'}",
                line,
                col,
            )
        locals_: list[Local] = []
        values: list[TestValue] = []
        stated: list[LetExprNode] = []
        for field, type_ in zip(
            constructor.fields,
            self._field_types(constructor, expected, statics),
            strict=True,
        ):
            value, argument = self._stated(given[field.name], scope, type_, locals_)
            values.append(value)
            stated.append(argument)
        checked = self._checked_application(
            term.with_(fields=tuple(stated), field_names=())
            if isinstance(term, QiecConstructorValue)
            else term.with_(args=tuple(stated), arg_names=())
            if isinstance(term, LetExprCall)
            else term,
            tuple(locals_),
            expected,
        )
        family = self.families[constructor.family]
        substitution = instantiate_telescope(
            (*family.parameters, *constructor.telescope), checked.static_arguments
        )
        return RuntimeConstructor(
            constructor=constructor.id,
            static_arguments=checked.static_arguments,
            fields=tuple(
                self.machine_field(
                    value,
                    substitute_type(field.type, substitution),
                    given[field.name],
                )
                for field, value in zip(constructor.fields, values, strict=True)
            ),
            result_type=checked.result_type,
        )

    def _field_types(
        self,
        constructor: ConstructorDecl,
        expected: TypeExpr | None,
        statics: Sequence[StaticArgument],
    ) -> tuple[TypeExpr | None, ...]:
        """The types a constructor's fields are read at, where known.

        Parameters
        ----------
        constructor : ConstructorDecl
            The constructor.
        expected : TypeExpr | None
            The type its value is passed at.
        statics : Sequence[StaticArgument]
            The static arguments given in brackets, one per binder, or none.

        Returns
        -------
        tuple[TypeExpr | None, ...]
            Each field's type, at the static arguments given or, for the
            others, the ones ``expected`` fixes; ``None`` for a field whose
            type neither fixes.
        """
        family = self.families[constructor.family]
        binders = (*family.parameters, *constructor.telescope)
        metas = metavariables(binders, f"{constructor.name}.")
        substitution = instantiate_telescope(binders, metas)
        built = TypeApplication(
            constructor=family.type_constructor,
            arguments=(
                *metas[: len(family.parameters)],
                *(
                    substitute_static(index, substitution)
                    for index in constructor.result_indices
                ),
            ),
        )
        solution: Solution = {}
        if expected is not None and not unify(built, expected, solution):
            solution = {}
        for meta, value in zip(metas, statics, strict=False):
            (meta_name,) = unsolved(meta)
            solution[meta_name] = value
        types: list[TypeExpr | None] = []
        for field in constructor.fields:
            type_ = apply(substitute_type(field.type, substitution), solution)
            types.append(type_ if is_type(type_) and not unsolved(type_) else None)
        return tuple(types)

    def _stated(
        self,
        term: LetExprNode,
        scope: Mapping[str, TestValue],
        expected: TypeExpr | None,
        locals_: list[Local],
    ) -> tuple[TestValue, LetExprNode]:
        """An argument's value, and the argument as the checker is given it.

        A literal is given as written, a negative number included where it is
        passed at its own type, and a tuple or list by its parts. Any
        other term is a name at the type it states: its declared type, or
        the result type of its call. A test computes with exact numbers, so
        a sum or a quotient is a number of the type it is passed at, where
        that type holds it.

        Parameters
        ----------
        term : LetExprNode
            The argument.
        scope : Mapping[str, TestValue]
            The bindings.
        expected : TypeExpr | None
            The type it is passed at, where known.
        locals_ : list[Local]
            The names given to the checker so far, which a term that is no
            literal extends.

        Returns
        -------
        tuple[TestValue, LetExprNode]
            The value, and the term to check.

        Raises
        ------
        TermError
            If the term states no type, or as `typed` raises.
        """
        if isinstance(term, LetExprLiteral | LetExprBool | LetExprString | LetExprUnit):
            return self.evaluate(term, scope, expected), term
        if (
            isinstance(term, LetExprUnaryOp)
            and term.op == "-"
            and isinstance(term.operand, LetExprLiteral)
        ):
            value, own = self.typed(term, scope)
            if expected is None or _computed_type(value, expected) == own:
                return value, term
        if isinstance(term, LetExprTuple | LetExprList):
            parts = tuple(
                self._stated(item, scope, component, locals_)
                for item, component in zip(
                    term.items,
                    self._component_types(expected, len(term.items)),
                    strict=True,
                )
            )
            return (
                tuple(value for value, _ in parts),
                term.with_(items=tuple(item for _, item in parts)),
            )
        value, type_ = self.typed(term, scope, expected)
        if isinstance(term, LetExprUnaryOp | LetExprBinOp):
            type_ = _computed_type(value, expected)
        if type_ is None:
            type_ = self._data_type(value) or _number_type(value)
        line, col = getattr(term, "line", 0), getattr(term, "col", 0)
        if type_ is None:
            raise TermError(
                f"`{_emit_let_expr(term)}` is passed to a constructor, and the "
                "test does not know its type; bind it to a computation's result "
                "or a typed variable",
                line,
                col,
            )
        name = f"__argument_{len(locals_)}"
        locals_.append(Local(name=name, type=type_))
        return value, LetExprVar(name=name, line=line, col=col)

    def _checked_application(
        self,
        term: LetExprVar | LetExprCall | QiecConstructorValue,
        locals_: tuple[Local, ...],
        expected: TypeExpr | None,
    ) -> ConstructorValue:
        """The module's checker's reading of a constructor application.

        Parameters
        ----------
        term : LetExprVar | LetExprCall | QiecConstructorValue
            The application, its arguments as `_stated` gives them.
        locals_ : tuple[Local, ...]
            The names its arguments read.
        expected : TypeExpr | None
            The type it is passed at.

        Returns
        -------
        ConstructorValue
            The application, with its static arguments and type.

        Raises
        ------
        TermError
            If the checker refuses the application.
        """
        key = "\n".join(
            (
                _emit_let_expr(term),
                f"{term.line}:{term.col}",
                "" if expected is None else render_static(expected),
                *(f"{item.name}:{render_static(item.type)}" for item in locals_),
            )
        )
        checked = self._applications.get(key)
        if checked is not None:
            return checked
        elaborator = self._checker(_form(term), term.line, term.col)
        try:
            value = elaborator._lower_value(
                term,
                (),
                CheckContext(locals=locals_),
                None,
                ("test-term", key),
                expected,
            )
        except QiecDiagnosticError as error:
            raise TermError(
                error.message, error.line or term.line, error.column, error.code
            ) from error
        assert isinstance(value, ConstructorValue)
        self._applications[key] = value
        return value

    def machine_field(
        self, value: TestValue, type_: TypeExpr, term: LetExprNode | None
    ) -> MachineValue:
        """A field value as the machine holds it in a data value.

        Parameters
        ----------
        value : TestValue
            The value.
        type_ : TypeExpr
            The field's type.
        term : LetExprNode | None
            The field term, for diagnostics; ``None`` for a generated value.

        Returns
        -------
        MachineValue
            The value converted by the field's type into the run's numbers.
        """
        converted = self.machine_argument(value, type_, term)
        return _machine_held(machine_value(type_, converted, self.settings.numbers))

    def family_type(
        self,
        family: FamilyDecl,
        expected: TypeExpr | None,
        line: int = 0,
        col: int = 0,
    ) -> TypeApplication:
        """The type of a family's value, at the expected instance.

        Parameters
        ----------
        family : FamilyDecl
            The family.
        expected : TypeExpr | None
            The type the value is passed at.
        line : int
            The source line, for diagnostics.
        col : int
            The source column, for diagnostics.

        Returns
        -------
        TypeApplication
            ``expected`` when it is an instance of the family, the family's
            type when it has no parameters or indices.

        Raises
        ------
        TermError
            If the family has parameters or indices and no instance of it
            is expected, or another type is.
        """
        constructor = family.type_constructor
        if (
            isinstance(expected, TypeApplication)
            and expected.constructor == constructor
        ):
            return expected
        if expected is not None and expected not in (BOOL, INT, STRING, UNIT):
            raise TermError(
                f"a value of {family.name!r} is passed where {self._written(expected)} is expected",
                line,
                col,
            )
        if constructor.telescope:
            raise TermError(
                f"a value of {family.name!r} needs the type it is passed at, since the "
                "family has static parameters; pass it as an argument or bind it "
                "with a property variable of that type",
                line,
                col,
            )
        return TypeApplication(constructor=constructor)


def _function_fits(actual: TypeExpr, expected: FunctionType) -> bool:
    """Whether a function value may be passed where a function type is expected.

    Parameters
    ----------
    actual : TypeExpr
        The value's type.
    expected : FunctionType
        The parameter's type.

    Returns
    -------
    bool
        True when the types agree on argument and result, and every effect
        the function performs is one the expected row allows: an open row
        allows any.
    """
    if not isinstance(actual, FunctionType):
        return False
    if (actual.parameter, actual.result) != (expected.parameter, expected.result):
        return False
    if expected.effects.tail is not None:
        return True
    return set(actual.effects.entries) <= set(expected.effects.entries)


def _render(type_: TypeExpr) -> str:
    """A type's display text.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    str
        Its constructor's name, or its representation.
    """
    if isinstance(type_, TypeApplication):
        return type_.constructor.name
    return repr(type_)


def _static_text(term: LetExprNode) -> str:
    """A static argument written as a term, as ``NAME=TERM`` text takes it.

    Parameters
    ----------
    term : LetExprNode
        A name, an integer literal, an application of a name, a family
        applied to static arguments in brackets, or a product of types.

    Returns
    -------
    str
        The term's text.

    Raises
    ------
    TermError
        If the term is no static term.
    """
    if isinstance(term, LetExprVar):
        return term.name
    if isinstance(term, LetExprLiteral) and term.integral:
        return str(int(term.value))
    if isinstance(term, LetExprCall):
        return f"{term.func}({', '.join(_static_text(item) for item in term.args)})"
    if isinstance(term, LetExprBinOp) and term.op == "*":
        return f"({_static_text(term.left)}) * ({_static_text(term.right)})"
    if isinstance(term, LetExprIndex) and isinstance(term.array, LetExprVar):
        arguments = ", ".join(_static_text(item) for item in term.indices)
        return f"{term.array.name}[{arguments}]"
    raise TermError(
        "a static argument is a type, an index, or an application of one",
        getattr(term, "line", 0),
        getattr(term, "col", 0),
    )


def _machine_units(value: TestValue, type_: TypeExpr) -> MachineValue:
    """A test value with each part of type ``Unit`` in the machine's form.

    A test holds the unit value as the empty tuple, which is also a tensor
    with no entries, so only the type tells the two apart. A data value or a
    record already holds its fields in the machine's form
    (`TermEvaluator.machine_field`).

    Parameters
    ----------
    value : TestValue
        The value.
    type_ : TypeExpr
        Its type.

    Returns
    -------
    MachineValue
        ``None`` at ``Unit``, a product's components and a tensor's entries
        converted at their own types, and any other value itself.
    """
    if type_ == UNIT:
        return None if value == () else value
    if not isinstance(value, tuple):
        return value
    shape = tensor_shape(type_)
    if shape is not None and shape[1]:
        element, axes = shape
        inner = tensor_type(element, axes[1:]) if len(axes) > 1 else element
        return tuple(_machine_units(item, inner) for item in value)
    if isinstance(type_, TypeApplication) and len(type_.arguments) == len(value):
        parts = [type_argument(argument) for argument in type_.arguments]
        return tuple(
            item if part is None else _machine_units(item, part)
            for item, part in zip(value, parts, strict=True)
        )
    return value


def values_equal(left: TestValue, right: TestValue) -> bool:
    """Structural equality of two test values.

    Parameters
    ----------
    left : TestValue
        One value.
    right : TestValue
        The other.

    Returns
    -------
    bool
        Numbers by exact value, tuples componentwise, data values by
        constructor and fields, records by labels and fields, variants by
        alternative and what they carry, anything else by ``==``.
    """
    if isinstance(left, RuntimeVariant) and isinstance(right, RuntimeVariant):
        return left.label == right.label and values_equal(
            field_value(left.payload), field_value(right.payload)
        )
    if isinstance(left, RuntimeRecord) or isinstance(right, RuntimeRecord):
        return (
            isinstance(left, RuntimeRecord)
            and isinstance(right, RuntimeRecord)
            and left.labels == right.labels
            and all(
                values_equal(field_value(a), field_value(b))
                for a, b in zip(left.values, right.values, strict=True)
            )
        )
    if isinstance(left, RuntimeConstructor) and isinstance(right, RuntimeConstructor):
        if left.constructor != right.constructor or len(left.fields) != len(
            right.fields
        ):
            return False
        return all(
            values_equal(read_value(_machine_held(a)), read_value(_machine_held(b)))
            for a, b in zip(left.fields, right.fields, strict=True)
        )
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(
            values_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    return left == right


def values_within(
    left: TestValue, right: TestValue, tolerance: Fraction | float
) -> bool:
    """Equality up to an absolute tolerance, componentwise.

    Parameters
    ----------
    left : TestValue
        One value.
    right : TestValue
        The other.
    tolerance : Fraction | float
        The largest admitted absolute difference.

    Returns
    -------
    bool
        Whether every pair of numbers differs by at most ``tolerance`` and
        everything else is equal.
    """
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(
            values_within(a, b, tolerance) for a, b in zip(left, right, strict=True)
        )
    numbers = (Fraction, float, int)
    if (
        isinstance(left, numbers)
        and isinstance(right, numbers)
        and not isinstance(left, bool)
        and not isinstance(right, bool)
    ):
        return abs(float(left) - float(right)) <= float(tolerance)
    return values_equal(left, right)


__all__ = [
    "RunSettings",
    "TermError",
    "TermEvaluator",
    "values_equal",
]
