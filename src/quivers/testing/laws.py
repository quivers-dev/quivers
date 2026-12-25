"""Signature laws tested at an instance, at generated values.

A law of a signature whose carriers cannot all be listed, or whose
operations are generic over static binders, is tested in each module that
matches the signature, as an implementation of an abstract data type is
tested against the axioms of its specification (Gannon, McMullin and
Hamlet 1981): both sides run on values of the law's variables and must be
equal.

`law_at_instance` types the law at the instance and tests it:

* each application in the law is the computation that realizes its
  operation, and its static binders are solved by first-order matching of
  its parameter and result types against the types of its arguments, of
  the parameter it fills, and of the other side;
* a ``Nat`` binder the matching leaves open is instantiated at each of
  `LAW_SIZES`, so the law is tested at every combination of sizes of its
  free binders; an instantiation at which the law is not well typed is
  skipped;
* each variable ranges over the values `generator_for` gives a property
  variable of its type: every assignment when all are finite and there
  are at most `LAW_LIMIT`, otherwise assignments drawn from `LAW_SEED`
  (Claessen and Hughes 2000), divided over the instantiations;
* both sides run on the reference machine in exact numbers, and their
  values are compared structurally; a failing assignment is shrunk.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from fractions import Fraction
from itertools import product
import random
import re

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, HeldValue, ValueModel
from quivers.dsl._row_elaboration import match_static
from quivers.dsl.ast_nodes import (
    LetExprBinOp,
    LetExprBool,
    LetExprCall,
    LetExprCaseValue,
    LetExprFactor,
    LetExprLambda,
    LetExprList,
    LetExprLiteral,
    LetExprNode,
    LetExprReduction,
    LetExprString,
    LetExprTabulation,
    LetExprTuple,
    LetExprUnaryOp,
    LetExprUnit,
    LetExprVar,
    Module,
    QiecConstructorValue,
    QiecStaticArgument,
)
from quivers.dsl.emit import _emit_let_expr, static_argument_to_source
from quivers.dsl.let_expr_traversal import map_let_expr
from quivers.dsl.modules.signature_laws import SignatureLawText, renamed
from quivers.dsl.patterns.statics import variable_for
from quivers.core.exact import InexactOperation
from quivers.qiec.canonical import tensor_shape, tensor_type
from quivers.qiec.evaluator import KernelFailure, RuntimeConstructor
from quivers.qiec.execution import (
    ExecutionFailure,
    parse_static_argument,
    run_named,
)
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.program_runtime import computation_runtime
from quivers.qiec.kinds import IndexBinder, NatSort, Telescope
from quivers.qiec.substitution import instantiate_telescope, substitute_type
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    STRING,
    UNIT,
    FunctionType,
    IndexLiteral,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    product_type,
    render_static,
)
from quivers.testing.generators import GenerationError, Generator, generator_for
from quivers.testing.terms import (
    _ARITHMETIC,
    RunSettings,
    TermError,
    TermEvaluator,
    _list_type,
    values_equal,
    values_within,
)
from quivers.testing.values import (
    TestValue,
    UnreadableValue,
    _machine_held,
    canonical,
    read_value,
    render,
)

LAW_SEED = 0
"""The seed of the values a law is tested at."""

LAW_CASES = 100
"""The assignments drawn for a law, divided over its instantiations."""

LAW_MIN_CASES = 10
"""The fewest assignments drawn at one instantiation."""

LAW_SIZE = 20
"""The largest size a drawn value has; sizes grow from 1 to it."""

LAW_SIZES = (1, 2, 3)
"""The sizes each free ``Nat`` binder of a law is instantiated at."""

LAW_LIMIT = 10_000
"""The most assignments enumerated when every variable is finite."""

LAW_FUEL = 1_000_000
"""The machine steps one run of an application may take."""

LAW_DISCARDS = 10
"""The assignments drawn for each one a law's guard must admit, at most."""

LAW_SHRINKS = 1_000
"""The most candidates shrinking a counterexample tries."""


class LawUntestable(ValueError):
    """A law that cannot be tested at the instance, with the reason.

    Parameters
    ----------
    reason : str
        Why, as a clause completing "the law cannot be checked: ...".
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class LawFailure(ValueError):
    """A law that fails at the instance, with the assignment and both sides.

    Parameters
    ----------
    message : str
        The failure, naming the instantiation, the assignment and the
        values of both sides (or the run that failed).
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class LawTest(dx.Model):
    """How a law was tested at an instance.

    Attributes
    ----------
    cases : int
        The assignments both sides were evaluated at, over all
        instantiations.
    exhaustive : bool
        Whether every instantiation was checked at every assignment.
    seed : int
        The seed of the drawn values.
    instantiations : tuple[str, ...]
        Each instantiation of the law's free static binders, such as
        ``State=1, Input=2``; ``()`` for a law without free binders.
    """

    cases: int
    exhaustive: bool
    seed: int
    instantiations: tuple[str, ...] = ()


class _Callable(ValueModel):
    """What a law applies, a computation or a data constructor.

    Attributes
    ----------
    written : str
        Its name as the law writes it.
    computation : NamedComputation | None
        The computation, or ``None`` for a constructor.
    constructor : str
        The constructor's name in the module; empty for a computation.
    telescope : Telescope
        Its static binders: a computation's, or a constructor's family's
        parameters and then its own.
    parameters : tuple[tuple[str, TypeExpr], ...]
        Its value parameters or fields, each with its type.
    result : TypeExpr
        The type of its result.
    """

    written: str
    computation: NamedComputation | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    constructor: str = ""
    telescope: Telescope = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    parameters: tuple[tuple[str, TypeExpr], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    result: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _Application(ValueModel):
    """One application of a law.

    Attributes
    ----------
    applied : _Callable
        What it applies.
    arguments : tuple[LetExprNode, ...]
        Its arguments, one per parameter in the parameters' order, each
        application inside them replaced by its reference.
    statics : tuple[StaticArgument, ...] | None
        The static arguments the law gives in brackets, or ``None``.
    """

    applied: _Callable = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arguments: tuple[LetExprNode, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    statics: tuple[StaticArgument, ...] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )


class _Instance(ValueModel):
    """One typing of a law at the instance.

    Attributes
    ----------
    statics : tuple[tuple[StaticArgument, ...], ...]
        Each application's static arguments, in telescope order.
    parameters : tuple[tuple[TypeExpr, ...], ...]
        The types each application's arguments are passed at.
    results : tuple[TypeExpr, ...]
        The type of each application's result.
    types : dict[str, TypeExpr]
        Each variable's type.
    label : str
        The choices of free binders that give this typing, for reports.
    """

    statics: tuple[tuple[StaticArgument, ...], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    parameters: tuple[tuple[TypeExpr, ...], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    results: tuple[TypeExpr, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    types: dict[str, TypeExpr] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    label: str = ""


class _IllTyped(ValueError):
    """A typing constraint of a law that its applications cannot meet."""


_REFERENCE = "#"
"""The first character of a reference, which begins no name of a source."""

_BINDING = (
    LetExprLambda,
    LetExprFactor,
    LetExprTabulation,
    LetExprReduction,
    LetExprCaseValue,
)
"""Expressions that bind names in their bodies."""


def _reference(term: LetExprNode) -> int | None:
    """The application a term refers to, if it is a reference.

    Parameters
    ----------
    term : LetExprNode
        A term of a law read by `_LawTerms`.

    Returns
    -------
    int | None
        The application's index.
    """
    if isinstance(term, LetExprVar) and term.name.startswith(_REFERENCE):
        return int(term.name.removeprefix(_REFERENCE))
    return None


def _constructor_callable(
    written: str, name: str, evaluator: TermEvaluator
) -> _Callable:
    """A data constructor as what a law applies.

    Parameters
    ----------
    written : str
        Its name as the law writes it.
    name : str
        Its name in the module.
    evaluator : TermEvaluator
        The module's constructors and families.

    Returns
    -------
    _Callable
        The constructor, building its family's type.
    """
    constructor = evaluator.constructors[name]
    family = evaluator.families[constructor.family]
    return _Callable(
        written=written,
        constructor=name,
        telescope=(*family.parameters, *constructor.telescope),
        parameters=tuple((item.name, item.type) for item in constructor.fields),
        result=TypeApplication(
            constructor=family.type_constructor,
            arguments=(
                *(variable_for(binder) for binder in family.parameters),
                *constructor.result_indices,
            ),
        ),
    )


class _LawTerms:
    """A law's expressions with its applications listed.

    Every application of a computation of the module or of a data
    constructor is replaced by a reference ``#i`` to its entry in
    ``applications``, in preorder of the sides, the guard and the
    tolerance, so an expression that remains is a variable, a reference, or
    a form a test term has over them. An expression that binds names keeps
    the applications inside it, renamed to the module's own names, for the
    module's checker to type and run as a whole.

    Parameters
    ----------
    text : SignatureLawText
        The law, its names realized in the module.
    evaluator : TermEvaluator
        The module's computations and constructors.

    Raises
    ------
    LawUntestable
        If the law applies what is neither a computation of the module nor
        a constructor, performs effects, or gives an application the wrong
        arguments.
    """

    def __init__(self, text: SignatureLawText, evaluator: TermEvaluator) -> None:
        self.text = text
        self.evaluator = evaluator
        self.names = {item.name: item for item in text.names}
        self.variables = text.variables()
        self.applications: list[_Application] = []
        law = text.law
        self.left = self._read(law.left)
        self.right = self._read(law.right)
        self.guard = None if law.guard is None else self._read(law.guard)
        self.tolerance = None if law.tolerance is None else self._read(law.tolerance)

    def _callable(self, written: str) -> _Callable:
        """What a name of the law applies.

        Parameters
        ----------
        written : str
            The name, one of the law's.

        Returns
        -------
        _Callable
            The computation or constructor.

        Raises
        ------
        LawUntestable
            If the computation performs effects or is not one of the
            module's.
        """
        known = self.names[written]
        if known.role == "constructor":
            if known.value not in self.evaluator.constructors:
                raise LawUntestable(
                    f"it applies {written!r}, which the module has no constructor for"
                )
            return _constructor_callable(written, known.value, self.evaluator)
        computation = self.evaluator.computations.get(known.value)
        if computation is None:
            raise LawUntestable(
                f"it applies {written!r}, realized by {known.value!r}, which is not "
                "a computation of the checked module"
            )
        effects = computation.type.effects
        if effects.entries or effects.tail is not None:
            raise LawUntestable(
                f"it applies {written!r}, which performs effects, and a law relates "
                "pure computations"
            )
        return _Callable(
            written=written,
            computation=computation,
            telescope=computation.telescope,
            parameters=tuple((item.name, item.type) for item in computation.parameters),
            result=computation.type.result,
        )

    def _read(self, term: LetExprNode) -> LetExprNode:
        """Read an expression, listing its applications.

        Parameters
        ----------
        term : LetExprNode
            The expression.

        Returns
        -------
        LetExprNode
            The expression over references.
        """
        return map_let_expr(
            term, self._read_node, descend=lambda node: not self._names(node)
        )

    def _names(self, node: LetExprNode) -> bool:
        """Whether an expression applies or names a declaration, or binds names.

        Parameters
        ----------
        node : LetExprNode
            The expression.

        Returns
        -------
        bool
            Whether `_read_node` reads it whole.
        """
        return (
            isinstance(node, _BINDING)
            or (isinstance(node, LetExprVar) and node.name in self.names)
            or (isinstance(node, LetExprCall) and node.func in self.names)
            or (
                isinstance(node, QiecConstructorValue)
                and node.constructor in self.names
            )
        )

    def _read_node(self, node: LetExprNode) -> LetExprNode:
        """Read one expression whose parts are read, or that is read whole.

        Parameters
        ----------
        node : LetExprNode
            The expression.

        Returns
        -------
        LetExprNode
            A reference for an application, the realized name of a
            function, an expression that binds names over the module's own
            names, and any other expression unchanged.
        """
        if isinstance(node, _BINDING):
            return renamed(node, {n: item.value for n, item in self.names.items()}, {})
        if isinstance(node, LetExprVar) and node.name in self.names:
            known = self.names[node.name]
            if known.role == "computation":
                return node.with_(name=known.value)
            return self._applied(node, node.name, (), (), None)
        if isinstance(node, LetExprCall) and node.func in self.names:
            return self._applied(node, node.func, node.args, node.arg_names, None)
        if isinstance(node, QiecConstructorValue) and node.constructor in self.names:
            return self._applied(
                node, node.constructor, node.fields, (), node.static_arguments
            )
        return node

    def _applied(
        self,
        term: LetExprNode,
        written: str,
        arguments: Sequence[LetExprNode],
        names: Sequence[str],
        statics: Sequence[QiecStaticArgument] | None,
    ) -> LetExprNode:
        """List one application.

        Parameters
        ----------
        term : LetExprNode
            The application, for its location.
        written : str
            The name it applies.
        arguments : Sequence[LetExprNode]
            Its value arguments, in the order written.
        names : Sequence[str]
            Their names, ``""`` for a positional one; empty when none is
            named.
        statics : Sequence[QiecStaticArgument] | None
            The static arguments given in brackets, or ``None``.

        Returns
        -------
        LetExprNode
            The reference to it.

        Raises
        ------
        LawUntestable
            If the arguments are not the parameters', by position or name.
        """
        applied = self._callable(written)
        parameters = [name for name, _ in applied.parameters]
        given: dict[str, LetExprNode] = {}
        remaining = iter(parameters)
        for name, argument in zip(
            names or ("",) * len(arguments), arguments, strict=True
        ):
            key = name or next(remaining, "")
            if key not in parameters or key in given:
                break
            given[key] = argument
        if len(given) != len(arguments) or len(given) != len(parameters):
            raise LawUntestable(
                "it is not well typed at the instance: it applies "
                f"{written!r} to {len(arguments)} arguments"
                + (f" named {', '.join(n for n in names if n)}" if any(names) else "")
                + f", and it takes {len(parameters)}"
                + (f" ({', '.join(parameters)})" if parameters else "")
            )
        index = len(self.applications)
        self.applications.append(
            _Application(
                applied=applied,
                arguments=(),
                statics=self._statics(written, applied, statics),
            )
        )
        self.applications[index] = self.applications[index].with_(
            arguments=tuple(self._read(given[name]) for name in parameters)
        )
        return LetExprVar(
            name=f"{_REFERENCE}{index}",
            line=getattr(term, "line", 0),
            col=getattr(term, "col", 0),
        )

    def _statics(
        self,
        written: str,
        applied: _Callable,
        statics: Sequence[QiecStaticArgument] | None,
    ) -> tuple[StaticArgument, ...] | None:
        """The static arguments a law writes in brackets.

        Parameters
        ----------
        written : str
            The name applied.
        applied : _Callable
            What it applies.
        statics : Sequence[QiecStaticArgument] | None
            The arguments as written, or ``None``.

        Returns
        -------
        tuple[StaticArgument, ...] | None
            The arguments at the binders, or ``None`` when none is given.

        Raises
        ------
        LawUntestable
            If there is not one per binder, or one does not read there.
        """
        if statics is None:
            return None
        if len(statics) != len(applied.telescope):
            raise LawUntestable(
                f"it gives {written!r} {len(statics)} static arguments, and it takes "
                f"{len(applied.telescope)}"
            )
        try:
            return tuple(
                parse_static_argument(
                    self.evaluator.module, binder, static_argument_to_source(argument)
                )
                for binder, argument in zip(applied.telescope, statics, strict=True)
            )
        except ExecutionFailure as failure:
            raise LawUntestable(
                f"a static argument of {written!r} does not read at its binder "
                f"({failure.diagnostic.message})"
            ) from failure

    def shown(self, message: str) -> str:
        """A message with each reference written as the law writes it.

        Parameters
        ----------
        message : str
            A message that may mention references.

        Returns
        -------
        str
            The message over the law's own applications.
        """

        def written(index: int) -> str:
            application = self.applications[index]
            arguments = ", ".join(
                self.shown(_emit_let_expr(item)) for item in application.arguments
            )
            name = application.applied.written
            if application.applied.constructor and not application.arguments:
                return name
            return f"{name}({arguments})"

        return re.sub(
            rf"{_REFERENCE}(\d+)", lambda found: written(int(found[1])), message
        )


class _Typing:
    """The typing of a law's applications at the instance.

    An application's type comes from its computation or constructor, a
    variable's from the parameter it fills or from the other side, and a
    list's or a tuple's from its entries. Any other expression takes the
    type its operands give where they give one, and constrains nothing it
    does not determine; evaluating it checks the rest.

    Parameters
    ----------
    terms : _LawTerms
        The law's terms.
    """

    def __init__(self, terms: _LawTerms) -> None:
        self.terms = terms
        self.applications = terms.applications
        self.binders = [
            frozenset(binder.name for binder in item.applied.telescope)
            for item in self.applications
        ]

    def _closed(self, index: int, solved: list[dict[str, StaticArgument]]) -> bool:
        """Whether every static binder of an application is solved.

        Parameters
        ----------
        index : int
            The application.
        solved : list[dict[str, StaticArgument]]
            Each application's solutions.

        Returns
        -------
        bool
            Whether it is closed.
        """
        return self.binders[index] <= solved[index].keys()

    def _at(
        self, type_: TypeExpr, index: int, solved: list[dict[str, StaticArgument]]
    ) -> TypeExpr:
        """A type of an application's signature at its solutions.

        Parameters
        ----------
        type_ : TypeExpr
            A parameter or result type of what the application applies.
        index : int
            The application.
        solved : list[dict[str, StaticArgument]]
            Each application's solutions.

        Returns
        -------
        TypeExpr
            The type at the application's static arguments when every binder
            is solved, and as declared otherwise.

        Raises
        ------
        _IllTyped
            If a solution is of the wrong kind for its binder.
        """
        telescope = self.applications[index].applied.telescope
        if not self._closed(index, solved):
            return type_
        try:
            substitution = instantiate_telescope(
                telescope, tuple(solved[index][binder.name] for binder in telescope)
            )
        except (TypeError, ValueError) as error:
            raise _IllTyped(
                f"its application of {self._name(index)!r} has static "
                f"arguments of the wrong kind ({error})"
            ) from error
        return substitute_type(type_, substitution)

    def _name(self, index: int) -> str:
        """What an application applies, as the law writes it.

        Parameters
        ----------
        index : int
            The application.

        Returns
        -------
        str
            The name.
        """
        return self.applications[index].applied.written

    def _type_of(
        self,
        term: LetExprNode,
        solved: list[dict[str, StaticArgument]],
        types: dict[str, TypeExpr],
    ) -> TypeExpr | None:
        """The closed type of a term, when it is known.

        Parameters
        ----------
        term : LetExprNode
            The term.
        solved : list[dict[str, StaticArgument]]
            Each application's solutions.
        types : dict[str, TypeExpr]
            Each variable's type found so far.

        Returns
        -------
        TypeExpr | None
            The type, or ``None`` when nothing solved so far fixes it.
        """
        index = _reference(term)
        if index is not None:
            if not self._closed(index, solved):
                return None
            return self._at(self.applications[index].applied.result, index, solved)
        if isinstance(term, LetExprVar):
            return types.get(term.name)
        if isinstance(term, LetExprLiteral):
            # An integer literal is a real where a real is expected.
            return None if term.integral else REAL
        if isinstance(term, LetExprBool):
            return BOOL
        if isinstance(term, LetExprString):
            return STRING
        if isinstance(term, LetExprUnit):
            return UNIT
        if isinstance(term, LetExprUnaryOp):
            return (
                BOOL if term.op == "not" else self._type_of(term.operand, solved, types)
            )
        if isinstance(term, LetExprList | LetExprTuple):
            parts = [self._type_of(item, solved, types) for item in term.items]
            known = tuple(item for item in parts if item is not None)
            if len(known) != len(parts):
                return None
            if isinstance(term, LetExprList):
                return _list_type(parts)
            return product_type(*known) if len(known) > 1 else None
        if isinstance(term, LetExprBinOp):
            if term.op not in _ARITHMETIC:
                return BOOL
            left = self._type_of(term.left, solved, types)
            right = self._type_of(term.right, solved, types)
            tensors = [
                item
                for item in (left, right)
                if item is not None and tensor_shape(item) is not None
            ]
            if tensors:
                return tensors[0]
            if REAL in (left, right):
                return REAL
            return left if left == right and term.op != "/" else None
        return None

    def _meet(
        self,
        term: LetExprNode,
        expected: TypeExpr,
        solved: list[dict[str, StaticArgument]],
        types: dict[str, TypeExpr],
    ) -> None:
        """Require a term to have a closed type.

        Parameters
        ----------
        term : LetExprNode
            The term.
        expected : TypeExpr
            The closed type it must have.
        solved : list[dict[str, StaticArgument]]
            Each application's solutions, extended in place.
        types : dict[str, TypeExpr]
            Each variable's type, extended in place.

        Raises
        ------
        _IllTyped
            If the term has another type.
        """
        index = _reference(term)
        if index is not None:
            result = self.applications[index].applied.result
            if not match_static(result, expected, self.binders[index], solved[index]):
                raise _IllTyped(
                    f"its application of {self._name(index)!r} returns "
                    f"{render_static(self._at(result, index, solved))} "
                    f"where {render_static(expected)} is required"
                )
            return
        if isinstance(term, LetExprVar):
            if term.name not in self.terms.variables:
                return
            known = types.setdefault(term.name, expected)
            if known != expected:
                raise _IllTyped(
                    f"its variable {term.name!r} stands for both {render_static(known)} "
                    f"and {render_static(expected)}"
                )
            return
        if isinstance(term, LetExprList):
            shape = tensor_shape(expected)
            if shape is not None:
                element, axes = shape
                entry = tensor_type(element, axes[1:]) if len(axes) > 1 else element
                for item in term.items:
                    self._meet(item, entry, solved, types)
            return
        actual = (
            INT
            if isinstance(term, LetExprLiteral) and term.integral and expected != REAL
            else self._type_of(term, solved, types)
        )
        if actual is None or actual == expected:
            return
        if not isinstance(term, LetExprBinOp | LetExprUnaryOp):
            raise _IllTyped(
                f"its term `{self.terms.shown(_emit_let_expr(term))}` has type "
                f"{render_static(actual)} where {render_static(expected)} is required"
            )

    def solve(
        self, fixed: Mapping[int, Mapping[str, StaticArgument]]
    ) -> tuple[list[dict[str, StaticArgument]], dict[str, TypeExpr]]:
        """Propagate types through the law until nothing more is solved.

        Parameters
        ----------
        fixed : Mapping[int, Mapping[str, StaticArgument]]
            The binders chosen so far, by application.

        Returns
        -------
        tuple[list[dict[str, StaticArgument]], dict[str, TypeExpr]]
            Each application's solved binders and each typed variable's
            type.

        Raises
        ------
        _IllTyped
            If the law's applications cannot be typed together.
        """
        solved = [
            {
                **(
                    {}
                    if item.statics is None
                    else {
                        binder.name: argument
                        for binder, argument in zip(
                            item.applied.telescope, item.statics, strict=True
                        )
                    }
                ),
                **fixed.get(index, {}),
            }
            for index, item in enumerate(self.applications)
        ]
        types: dict[str, TypeExpr] = {}
        while True:
            before = (sum(len(item) for item in solved), len(types))
            for index, item in enumerate(self.applications):
                for (name, declared), argument in zip(
                    item.applied.parameters, item.arguments, strict=True
                ):
                    actual = self._type_of(argument, solved, types)
                    if actual is not None:
                        if not match_static(
                            declared, actual, self.binders[index], solved[index]
                        ):
                            required = render_static(self._at(declared, index, solved))
                            if (
                                isinstance(argument, LetExprVar)
                                and argument.name in self.terms.variables
                            ):
                                raise _IllTyped(
                                    f"its variable {argument.name!r} stands for both "
                                    f"{render_static(actual)} and {required}"
                                )
                            raise _IllTyped(
                                f"its application of {self._name(index)!r} takes "
                                f"{required} for {name!r}, given "
                                f"{render_static(actual)}"
                            )
                    elif self._closed(index, solved):
                        self._meet(
                            argument,
                            self._at(declared, index, solved),
                            solved,
                            types,
                        )
            sides = (self.terms.left, self.terms.right)
            left, right = (self._type_of(side, solved, types) for side in sides)
            if left is not None and right is not None:
                if left != right:
                    raise _IllTyped(
                        f"its left side has type {render_static(left)} and its right "
                        f"side {render_static(right)}"
                    )
            elif left is not None:
                self._meet(sides[1], left, solved, types)
            elif right is not None:
                self._meet(sides[0], right, solved, types)
            if (sum(len(item) for item in solved), len(types)) == before:
                return solved, types

    def instances(self) -> list[_Instance]:
        """Every typing of the law at the instance, at sizes of free binders.

        Returns
        -------
        list[_Instance]
            The typings, in order of the sizes chosen.

        Raises
        ------
        LawUntestable
            If a free binder is not a ``Nat``, a variable is no argument of
            an operation, or no choice of sizes types the law.
        """
        found: list[_Instance] = []
        refusals: list[str] = []

        def search(
            fixed: dict[int, dict[str, StaticArgument]], choices: tuple[str, ...]
        ) -> None:
            try:
                solved, types = self.solve(fixed)
            except _IllTyped as error:
                refusals.append(str(error))
                return
            for index, item in enumerate(self.applications):
                for binder in item.applied.telescope:
                    if binder.name in solved[index]:
                        continue
                    if not isinstance(binder, IndexBinder) or not isinstance(
                        binder.sort, NatSort
                    ):
                        raise LawUntestable(
                            f"it applies {self._name(index)!r}, whose static "
                            f"binder {binder.name} the law's types leave open, and "
                            "which is not a natural number, so no size instantiates it"
                        )
                    for size in LAW_SIZES:
                        chosen = {key: dict(value) for key, value in fixed.items()}
                        chosen.setdefault(index, {})[binder.name] = IndexLiteral(
                            value=size, sort=binder.sort
                        )
                        search(chosen, (*choices, f"{binder.name}={size}"))
                    return
            missing = [name for name in self.terms.variables if name not in types]
            if missing:
                raise LawUntestable(
                    f"its variable {missing[0]!r} is no argument of any operation, so "
                    "it has no type at the instance"
                )
            found.append(
                _Instance(
                    statics=tuple(
                        tuple(
                            solved[index][binder.name]
                            for binder in item.applied.telescope
                        )
                        for index, item in enumerate(self.applications)
                    ),
                    parameters=tuple(
                        tuple(
                            self._at(type_, index, solved)
                            for _, type_ in item.applied.parameters
                        )
                        for index, item in enumerate(self.applications)
                    ),
                    results=tuple(
                        self._at(item.applied.result, index, solved)
                        for index, item in enumerate(self.applications)
                    ),
                    types=types,
                    label=", ".join(choices),
                )
            )

        search({}, ())
        if not found:
            if len(refusals) == 1:
                raise LawUntestable(
                    f"it is not well typed at the instance: {refusals[0]}"
                )
            sizes = ", ".join(str(size) for size in LAW_SIZES)
            raise LawUntestable(
                f"no instantiation of its static binders at the sizes {sizes} types "
                f"it at the instance ({refusals[0]})"
            )
        return found


class _Assignment(Mapping[str, TestValue]):
    """The value of each variable and of each application of a law.

    An application is run when its value is first read, so one that a guard
    or a connective excludes is never run.

    Parameters
    ----------
    evaluation : _Evaluation
        The instantiation's evaluation.
    values : Mapping[str, TestValue]
        The variables' values.
    """

    def __init__(
        self, evaluation: _Evaluation, values: Mapping[str, TestValue]
    ) -> None:
        self.evaluation = evaluation
        self.known = dict(values)
        self.held: dict[int, HeldValue] = {}

    def __getitem__(self, name: str) -> TestValue:
        if name not in self.known and name.startswith(_REFERENCE):
            index = int(name.removeprefix(_REFERENCE))
            self.known[name] = read_value(
                _machine_held(self.evaluation.applied(index, self))
            )
        return self.known[name]

    def __iter__(self) -> Iterator[str]:
        yield from self.evaluation.typing.terms.variables
        for index in range(len(self.evaluation.typing.applications)):
            yield f"{_REFERENCE}{index}"

    def __len__(self) -> int:
        return len(self.evaluation.typing.terms.variables) + len(
            self.evaluation.typing.applications
        )

    def __contains__(self, name: object) -> bool:
        return name in set(self)


class _Evaluation:
    """A law evaluated at assignments of one instantiation.

    Parameters
    ----------
    typing : _Typing
        The law's typing.
    instance : _Instance
        The instantiation.
    evaluator : TermEvaluator
        The run settings, and the reading of every expression that is no
        application.
    """

    def __init__(
        self, typing: _Typing, instance: _Instance, evaluator: TermEvaluator
    ) -> None:
        self.typing = typing
        self.instance = instance
        self.evaluator = evaluator
        evaluator.types = {
            **instance.types,
            **{
                f"{_REFERENCE}{index}": type_
                for index, type_ in enumerate(instance.results)
            },
        }

    def held(
        self, term: LetExprNode, expected: TypeExpr, assignment: _Assignment
    ) -> HeldValue:
        """Evaluate an argument to the value the machine holds.

        Parameters
        ----------
        term : LetExprNode
            The argument.
        expected : TypeExpr
            The type it is passed at.
        assignment : _Assignment
            The values of the variables and applications.

        Returns
        -------
        HeldValue
            An application's result as its run returned it, a function, or
            the argument's value in the run's numbers.

        Raises
        ------
        ExecutionFailure
            If a run fails.
        TermError
            If the argument does not evaluate at the type.
        """
        index = _reference(term)
        if index is not None:
            return self.applied(index, assignment)
        if (
            isinstance(expected, FunctionType)
            and isinstance(term, LetExprVar)
            and term.name not in self.typing.terms.variables
        ):
            return self.evaluator.function(term, expected, assignment)
        return self.evaluator.machine_argument(
            self.evaluator.evaluate(term, assignment, expected), expected, term
        )

    def applied(self, index: int, assignment: _Assignment) -> HeldValue:
        """Run one application, once per assignment.

        Parameters
        ----------
        index : int
            The application.
        assignment : _Assignment
            The values of the variables and applications.

        Returns
        -------
        HeldValue
            The run's result, or the data value a constructor builds.

        Raises
        ------
        ExecutionFailure
            If a run fails.
        TermError
            If an argument does not evaluate at its type.
        """
        if index in assignment.held:
            return assignment.held[index]
        application = self.typing.applications[index]
        types = self.instance.parameters[index]
        computation = application.applied.computation
        if computation is None:
            constructor = self.evaluator.constructors[application.applied.constructor]
            value: HeldValue = RuntimeConstructor(
                constructor=constructor.id,
                static_arguments=self.instance.statics[index],
                fields=tuple(
                    self.evaluator.machine_field(
                        self.evaluator.evaluate(argument, assignment, type_),
                        type_,
                        argument,
                    )
                    for argument, type_ in zip(
                        application.arguments, types, strict=True
                    )
                ),
                result_type=self.instance.results[index],
            )
        else:
            module = self.evaluator.module
            value = run_named(
                module,
                computation.name,
                tuple(
                    self.held(argument, type_, assignment)
                    for argument, type_ in zip(
                        application.arguments, types, strict=True
                    )
                ),
                static_arguments=self.instance.statics[index],
                runtime=computation_runtime(module, computation.name),
                record_trace=False,
                fuel=LAW_FUEL,
                numbers=self.evaluator.settings.numbers,
            ).value
        assignment.held[index] = value
        return value

    def _part(
        self,
        what: str,
        term: LetExprNode,
        assignment: _Assignment,
        expected: TypeExpr | None = None,
    ) -> TestValue:
        """Evaluate one of the law's expressions.

        Parameters
        ----------
        what : str
            What it is: ``left side``, ``guard``.
        term : LetExprNode
            The expression.
        assignment : _Assignment
            The values of the variables and applications.
        expected : TypeExpr | None
            The type it is read at, when another part fixes it.

        Returns
        -------
        TestValue
            Its value.

        Raises
        ------
        LawUntestable
            If the value cannot be read, or has no exact rational value.
        LawFailure
            If the expression has no value, with the run that failed.
        """
        try:
            return self.evaluator.evaluate(term, assignment, expected)
        except (ExecutionFailure, TermError) as failure:
            message = self.typing.terms.shown(
                failure.diagnostic.message
                if isinstance(failure, ExecutionFailure)
                else failure.message
            )
            if _inexact(failure):
                raise LawUntestable(
                    f"its {what} has no exact value: {message}. A law over such a "
                    "function holds up to a tolerance, which the law states after "
                    "its sides, as in `within 1.0e-9`"
                ) from failure
            raise LawFailure(f"the {what} fails: {message}") from failure
        except UnreadableValue as error:
            raise LawUntestable(
                f"its {what} has a value a law cannot compare ({error})"
            ) from error

    def admits(self, assignment: _Assignment) -> bool:
        """Whether the law's guard admits an assignment.

        Parameters
        ----------
        assignment : _Assignment
            The values of the variables and applications.

        Returns
        -------
        bool
            The guard's value, true for a law without one.

        Raises
        ------
        LawUntestable
            If the guard is no truth value.
        LawFailure
            If the guard has no value there.
        """
        guard = self.typing.terms.guard
        if guard is None:
            return True
        value = self._part("guard", guard, assignment)
        if not isinstance(value, bool):
            raise LawUntestable(
                f"its guard is {self.shown(value)}, and a guard is a truth value"
            )
        return value

    def _tolerance(self, assignment: _Assignment) -> Fraction | float | None:
        """The law's tolerance at an assignment.

        Parameters
        ----------
        assignment : _Assignment
            The values of the variables and applications.

        Returns
        -------
        Fraction | float | None
            The tolerance, or ``None`` for an equality.

        Raises
        ------
        LawUntestable
            If it is no number, or is below zero.
        """
        term = self.typing.terms.tolerance
        if term is None:
            return None
        value = self._part("tolerance", term, assignment)
        if (
            isinstance(value, bool)
            or not isinstance(value, Fraction | float | int)
            or not value >= 0
        ):
            raise LawUntestable(
                f"its tolerance is {self.shown(value)}, and a tolerance is a number "
                "that is not below zero"
            )
        return value

    def failure(self, values: Mapping[str, TestValue]) -> str | None:
        """Why the law fails at an assignment, if it does.

        Parameters
        ----------
        values : Mapping[str, TestValue]
            The variables' values.

        Returns
        -------
        str | None
            The reason, or ``None`` when the law holds or its guard
            excludes the assignment.

        Raises
        ------
        LawUntestable
            As `outcome` raises.
        """
        outcome = self.outcome(values)
        return outcome if isinstance(outcome, str) else None

    def outcome(self, values: Mapping[str, TestValue]) -> str | bool:
        """How the law fares at an assignment.

        Parameters
        ----------
        values : Mapping[str, TestValue]
            The variables' values.

        Returns
        -------
        str | bool
            True when the sides are equal, or close within the law's
            tolerance; false when the guard excludes the assignment; and
            the two sides' values, or the run that failed, when the law
            fails.

        Raises
        ------
        LawUntestable
            If a side's value cannot be compared, or a side runs an
            operation with no exact rational evaluation.
        """
        assignment = _Assignment(self, values)
        terms = self.typing.terms
        try:
            if not self.admits(assignment):
                return False
            left = self._part("left side", terms.left, assignment)
            right = self._part(
                "right side",
                terms.right,
                assignment,
                left.result_type if isinstance(left, RuntimeConstructor) else None,
            )
            tolerance = self._tolerance(assignment)
        except LawFailure as failure:
            return failure.message
        if tolerance is None:
            if values_equal(left, right):
                return True
        elif values_within(left, right, tolerance):
            return True
        return (
            f"the left side is {self.shown(left)} and the right side is "
            f"{self.shown(right)}"
            + (
                ""
                if tolerance is None
                else f", which differ by more than {self.shown(tolerance)}"
            )
        )

    def shown(self, value: TestValue) -> str:
        """A value in QVR's surface spelling.

        Parameters
        ----------
        value : TestValue
            The value.

        Returns
        -------
        str
            Its rendering.
        """
        names = {
            constructor.id: constructor.name
            for constructor in self.evaluator.module.constructors
        }
        return render(canonical(value, names))


def _inexact(failure: BaseException) -> bool:
    """Whether a run failed because exact numbers have no value for it.

    Parameters
    ----------
    failure : BaseException
        The run's failure.

    Returns
    -------
    bool
        Whether an operation it ran is refused by exact rational
        arithmetic, or a tensor kernel it ran computes in floating point
        only, anywhere in the failure's chain of causes.
    """
    seen: set[int] = set()
    current: BaseException | None = failure
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, InexactOperation):
            return True
        if isinstance(current, KernelFailure) and current.code.endswith(":exact"):
            return True
        current = current.__cause__ or current.__context__
    return False


def _assignments(
    names: Sequence[str],
    generators: Sequence[Generator],
    count: int,
    source: random.Random,
) -> tuple[Iterator[dict[str, TestValue]], bool]:
    """The assignments a law is evaluated at in one instantiation.

    Parameters
    ----------
    names : Sequence[str]
        The variables.
    generators : Sequence[Generator]
        Their generators.
    count : int
        How many to draw when they are not enumerated.
    source : random.Random
        The seeded source of drawn values.

    Returns
    -------
    tuple[Iterator[dict[str, TestValue]], bool]
        The assignments, and whether they are every assignment.
    """
    counts = [generator.finite() for generator in generators]
    total = 1
    for size in counts:
        total = total * size if size is not None and total is not None else None
    if total is not None and total <= LAW_LIMIT:
        return (
            (
                dict(zip(names, values, strict=True))
                for values in product(
                    *(generator.enumerate() for generator in generators)
                )
            ),
            True,
        )

    def draws() -> Iterator[dict[str, TestValue]]:
        """Draw assignments with growing size.

        Returns
        -------
        Iterator[dict[str, TestValue]]
            The assignments.
        """
        for case in range(count):
            size = 1 + (case * LAW_SIZE) // max(count, 1)
            yield {
                name: generator.sample(source, size)
                for name, generator in zip(names, generators, strict=True)
            }

    return draws(), False


def _shrunk(
    evaluation: _Evaluation,
    names: Sequence[str],
    generators: Sequence[Generator],
    failing: dict[str, TestValue],
    reason: str,
) -> tuple[dict[str, TestValue], str]:
    """Shrink a failing assignment while the law still fails.

    Parameters
    ----------
    evaluation : _Evaluation
        The instantiation's evaluation.
    names : Sequence[str]
        The variables.
    generators : Sequence[Generator]
        Their generators.
    failing : dict[str, TestValue]
        An assignment at which the law fails.
    reason : str
        How it fails there.

    Returns
    -------
    tuple[dict[str, TestValue], str]
        A smaller failing assignment and how the law fails there.
    """
    budget = LAW_SHRINKS
    improved = True
    while improved and budget > 0:
        improved = False
        for name, generator in zip(names, generators, strict=True):
            for candidate in generator.shrink(failing[name]):
                budget -= 1
                trial = {**failing, name: candidate}
                failure = evaluation.failure(trial)
                if failure is not None:
                    failing, reason, improved = trial, failure, True
                    break
                if budget <= 0:
                    break
            if improved or budget <= 0:
                break
    return failing, reason


def law_at_instance(
    module: QiecModule, text: SignatureLawText, *, syntax: Module | None = None
) -> LawTest:
    """Test one law of a signature at a matching module.

    Parameters
    ----------
    module : QiecModule
        The compiled run-time program's checked module.
    text : SignatureLawText
        The law, with what realizes each name it reads from its scope.
    syntax : Module | None
        The source the module was checked from, which types an expression
        of the law that a test term leaves to the checker, such as a call
        of ``sum``; a law with one is refused when ``None``.

    Returns
    -------
    LawTest
        How the law was tested; it held at every assignment it was
        evaluated at.

    Raises
    ------
    LawUntestable
        If the law cannot be tested at the instance: an operation performs
        effects, a free static binder is not a ``Nat``, the law is not well
        typed at any instantiation, a variable's type has no generated
        values, a side's value cannot be compared, or its guard admits no
        assignment that was drawn.
    LawFailure
        If the law fails at an assignment, with the instantiation, the
        shrunk assignment and both sides' values.
    """
    tolerant = text.law.tolerance is not None
    evaluator = TermEvaluator(
        module,
        RunSettings(
            numbers=NumberDomain(real="float64") if tolerant else NumberDomain.exact(),
            fuel=LAW_FUEL,
            seed=LAW_SEED,
        ),
        syntax=syntax,
    )
    terms = _LawTerms(text, evaluator)
    typing = _Typing(terms)
    names = terms.variables
    instances = typing.instances()
    source = random.Random(LAW_SEED)
    per_instance = max(LAW_MIN_CASES, LAW_CASES // len(instances))
    cases = 0
    drawn = 0
    exhaustive = True
    for instance in instances:
        generators: list[Generator] = []
        for name in names:
            type_ = instance.types[name]
            try:
                generators.append(generator_for(type_, evaluator))
            except GenerationError as error:
                raise LawUntestable(
                    f"its variable {name!r} has type {render_static(type_)}, whose "
                    f"values are not generated ({error})"
                ) from error
        evaluation = _Evaluation(typing, instance, evaluator)
        attempts = per_instance * (1 if terms.guard is None else LAW_DISCARDS)
        assignments, complete = _assignments(names, generators, attempts, source)
        exhaustive = exhaustive and complete
        admitted = 0
        for assignment in assignments:
            drawn += 1
            where = f"{instance.label}; " if instance.label else ""
            outcome = evaluation.outcome(assignment)
            if outcome is True:
                admitted += 1
                if admitted == per_instance and not complete:
                    break
                continue
            if outcome is False:
                continue
            assignment, failure = _shrunk(
                evaluation, names, generators, assignment, outcome
            )
            at = where + ", ".join(
                f"{name} = {evaluation.shown(assignment[name])}" for name in names
            )
            raise LawFailure(
                f"fails{f' at {at}' if at else ''} (seed {LAW_SEED}): {failure}"
            )
        cases += admitted
    if not cases and not exhaustive:
        raise LawUntestable(
            f"its guard admits none of the {drawn} assignments drawn, so nothing was "
            "tested; state the law over variables for which the guard holds often"
        )
    return LawTest(
        cases=cases,
        exhaustive=exhaustive,
        seed=LAW_SEED,
        instantiations=tuple(
            instance.label for instance in instances if instance.label
        ),
    )


__all__ = [
    "LAW_CASES",
    "LAW_LIMIT",
    "LAW_SEED",
    "LAW_SIZE",
    "LAW_SIZES",
    "LawFailure",
    "LawTest",
    "LawUntestable",
    "law_at_instance",
]
