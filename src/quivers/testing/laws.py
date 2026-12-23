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
from itertools import product
import random

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, HeldValue, ValueModel
from quivers.dsl._row_elaboration import match_static
from quivers.core.exact import InexactOperation
from quivers.qiec.evaluator import KernelFailure
from quivers.qiec.execution import ExecutionFailure, run_named
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.program_runtime import computation_runtime
from quivers.qiec.kinds import IndexBinder, NatSort
from quivers.qiec.substitution import instantiate_telescope, substitute_type
from quivers.qiec.types import IndexLiteral, StaticArgument, TypeExpr, render_static
from quivers.testing.generators import GenerationError, Generator, generator_for
from quivers.testing.terms import RunSettings, TermError, TermEvaluator, values_equal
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

LAW_SHRINKS = 1_000
"""The most candidates shrinking a counterexample tries."""

type Json = str | int | float | bool | None | list[Json] | dict[str, Json]
"""A law's term in panproto's serialized shape."""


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


class _Instance(ValueModel):
    """One typing of a law at the instance.

    Attributes
    ----------
    statics : tuple[tuple[StaticArgument, ...], ...]
        Each application's static arguments, in telescope order, indexed
        by the application's position in a preorder walk of both sides.
    types : dict[str, TypeExpr]
        Each variable's type.
    label : str
        The choices of free binders that give this typing, for reports.
    """

    statics: tuple[tuple[StaticArgument, ...], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    types: dict[str, TypeExpr] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    label: str = ""


class _IllTyped(ValueError):
    """A typing constraint of a law that its applications cannot meet."""


def _arguments(term: Json) -> tuple[str | None, list[Json]]:
    """A term's operation and arguments, or its variable.

    Parameters
    ----------
    term : Json
        A serialized term.

    Returns
    -------
    tuple[str | None, list[Json]]
        The operation and its arguments for an application; ``None`` and
        no arguments for a variable.

    Raises
    ------
    LawUntestable
        If the term is neither.
    """
    if isinstance(term, dict):
        application = term.get("App")
        if isinstance(application, dict):
            op = application.get("op")
            args = application.get("args")
            if isinstance(op, str) and isinstance(args, list):
                return op, args
        if isinstance(term.get("Var"), str):
            return None, []
    raise LawUntestable(f"its term {term!r} is neither an application nor a variable")


def _variable(term: Json) -> str | None:
    """The variable a term is, if it is one.

    Parameters
    ----------
    term : Json
        A serialized term.

    Returns
    -------
    str | None
        The variable's name, or ``None`` for an application.
    """
    if isinstance(term, dict):
        name = term.get("Var")
        if isinstance(name, str):
            return name
    return None


def _applications(sides: Sequence[Json]) -> list[tuple[str, list[Json]]]:
    """Every application of the law's sides, in preorder.

    Parameters
    ----------
    sides : Sequence[Json]
        The left and right sides.

    Returns
    -------
    list[tuple[str, list[Json]]]
        Each application's operation and arguments; an application's
        position in this list is its index everywhere in this module.
    """
    found: list[tuple[str, list[Json]]] = []

    def walk(term: Json) -> None:
        op, args = _arguments(term)
        if op is None:
            return
        found.append((op, args))
        for argument in args:
            walk(argument)

    for side in sides:
        walk(side)
    return found


def _variables(sides: Sequence[Json]) -> list[str]:
    """The law's variables, in order of first occurrence.

    Parameters
    ----------
    sides : Sequence[Json]
        The left and right sides.

    Returns
    -------
    list[str]
        The variables.
    """
    names: list[str] = []
    stack = list(reversed(sides))
    while stack:
        term = stack.pop()
        name = _variable(term)
        if name is not None:
            if name not in names:
                names.append(name)
            continue
        _, args = _arguments(term)
        stack.extend(reversed(args))
    return names


class _Typing:
    """The typing of a law's applications at the instance.

    Parameters
    ----------
    sides : Sequence[Json]
        The left and right sides.
    computations : Mapping[str, NamedComputation]
        The computation realizing each operation.
    """

    def __init__(
        self, sides: Sequence[Json], computations: Mapping[str, NamedComputation]
    ) -> None:
        self.sides = tuple(sides)
        self.applications = _applications(sides)
        self.computations = [computations[op] for op, _ in self.applications]
        self.binders = [
            frozenset(binder.name for binder in computation.telescope)
            for computation in self.computations
        ]
        # The index of each application node, by the node's identity, so an
        # argument that is an application finds its own index.
        self.index: dict[int, int] = {}
        position = 0
        for side in self.sides:
            position = self._number(side, position)

    def _number(self, term: Json, position: int) -> int:
        """Number the applications of a term in preorder.

        Parameters
        ----------
        term : Json
            The term.
        position : int
            The index of the term's first application.

        Returns
        -------
        int
            The index after its last application.
        """
        op, args = _arguments(term)
        if op is None:
            return position
        self.index[id(term)] = position
        position += 1
        for argument in args:
            position = self._number(argument, position)
        return position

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
            A parameter or result type of the application's computation.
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
        telescope = self.computations[index].telescope
        if not self._closed(index, solved):
            return type_
        try:
            substitution = instantiate_telescope(
                telescope, tuple(solved[index][binder.name] for binder in telescope)
            )
        except (TypeError, ValueError) as error:
            raise _IllTyped(
                f"its application of {self.applications[index][0]!r} has static "
                f"arguments of the wrong kind ({error})"
            ) from error
        return substitute_type(type_, substitution)

    def _type_of(
        self,
        term: Json,
        solved: list[dict[str, StaticArgument]],
        types: dict[str, TypeExpr],
    ) -> TypeExpr | None:
        """The closed type of a term, when it is known.

        Parameters
        ----------
        term : Json
            The term.
        solved : list[dict[str, StaticArgument]]
            Each application's solutions.
        types : dict[str, TypeExpr]
            Each variable's type found so far.

        Returns
        -------
        TypeExpr | None
            A variable's type, or a closed application's result type.
        """
        name = _variable(term)
        if name is not None:
            return types.get(name)
        index = self.index[id(term)]
        if not self._closed(index, solved):
            return None
        return self._at(self.computations[index].type.result, index, solved)

    def _meet(
        self,
        term: Json,
        expected: TypeExpr,
        solved: list[dict[str, StaticArgument]],
        types: dict[str, TypeExpr],
    ) -> None:
        """Require a term to have a closed type.

        Parameters
        ----------
        term : Json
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
        name = _variable(term)
        if name is not None:
            known = types.setdefault(name, expected)
            if known != expected:
                raise _IllTyped(
                    f"its variable {name!r} stands for both {render_static(known)} "
                    f"and {render_static(expected)}"
                )
            return
        index = self.index[id(term)]
        computation = self.computations[index]
        if not match_static(
            computation.type.result, expected, self.binders[index], solved[index]
        ):
            raise _IllTyped(
                f"its application of {self.applications[index][0]!r} returns "
                f"{render_static(self._at(computation.type.result, index, solved))} "
                f"where {render_static(expected)} is required"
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
        solved = [dict(fixed.get(index, {})) for index in range(len(self.applications))]
        types: dict[str, TypeExpr] = {}
        while True:
            before = (sum(len(item) for item in solved), len(types))
            for index, (_, args) in enumerate(self.applications):
                computation = self.computations[index]
                parameters = computation.parameters
                if len(parameters) != len(args):
                    raise _IllTyped(
                        f"it applies {self.applications[index][0]!r} to {len(args)} "
                        f"arguments, and {computation.name!r} takes {len(parameters)}"
                    )
                for parameter, argument in zip(parameters, args, strict=True):
                    actual = self._type_of(argument, solved, types)
                    if actual is not None:
                        if not match_static(
                            parameter.type, actual, self.binders[index], solved[index]
                        ):
                            name = _variable(argument)
                            if name is not None:
                                raise _IllTyped(
                                    f"its variable {name!r} stands for both "
                                    f"{render_static(actual)} and "
                                    f"{render_static(self._at(parameter.type, index, solved))}"
                                )
                            raise _IllTyped(
                                f"its application of {self.applications[index][0]!r} "
                                f"takes {render_static(self._at(parameter.type, index, solved))} "
                                f"for {parameter.name!r}, given "
                                f"{render_static(actual)}"
                            )
                    elif self._closed(index, solved):
                        self._meet(
                            argument,
                            self._at(parameter.type, index, solved),
                            solved,
                            types,
                        )
            left, right = (self._type_of(side, solved, types) for side in self.sides)
            if left is not None and right is not None:
                if left != right:
                    raise _IllTyped(
                        f"its left side has type {render_static(left)} and its right "
                        f"side {render_static(right)}"
                    )
            elif left is not None:
                self._meet(self.sides[1], left, solved, types)
            elif right is not None:
                self._meet(self.sides[0], right, solved, types)
            if (sum(len(item) for item in solved), len(types)) == before:
                return solved, types

    def instances(self, variables: Sequence[str]) -> list[_Instance]:
        """Every typing of the law at the instance, at sizes of free binders.

        Parameters
        ----------
        variables : Sequence[str]
            The law's variables.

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
            for index, computation in enumerate(self.computations):
                for binder in computation.telescope:
                    if binder.name in solved[index]:
                        continue
                    if not isinstance(binder, IndexBinder) or not isinstance(
                        binder.sort, NatSort
                    ):
                        raise LawUntestable(
                            f"it applies {self.applications[index][0]!r}, whose static "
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
            missing = [name for name in variables if name not in types]
            if missing:
                raise LawUntestable(
                    f"its variable {missing[0]!r} is no argument of any operation, so "
                    "it has no type at the instance"
                )
            statics = tuple(
                tuple(solved[index][binder.name] for binder in computation.telescope)
                for index, computation in enumerate(self.computations)
            )
            found.append(
                _Instance(statics=statics, types=types, label=", ".join(choices))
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


class _Evaluation:
    """Both sides of a law evaluated at assignments of one instantiation.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    typing : _Typing
        The law's typing.
    instance : _Instance
        The instantiation.
    evaluator : TermEvaluator
        The run settings, which convert values to the run's numbers.
    """

    def __init__(
        self,
        module: QiecModule,
        typing: _Typing,
        instance: _Instance,
        evaluator: TermEvaluator,
    ) -> None:
        self.module = module
        self.typing = typing
        self.instance = instance
        self.evaluator = evaluator

    def value(self, term: Json, assignment: Mapping[str, TestValue]) -> TestValue:
        """Evaluate one term.

        Parameters
        ----------
        term : Json
            The term.
        assignment : Mapping[str, TestValue]
            The variables' values.

        Returns
        -------
        TestValue
            Its value.

        Raises
        ------
        ExecutionFailure
            If a run fails.
        UnreadableValue
            If a run returns a value a law cannot compare.
        """
        return read_value(_machine_held(self._held(term, assignment)))

    def _held(self, term: Json, assignment: Mapping[str, TestValue]) -> HeldValue:
        """Evaluate one term to the value the machine holds.

        Parameters
        ----------
        term : Json
            The term.
        assignment : Mapping[str, TestValue]
            The variables' values.

        Returns
        -------
        HeldValue
            A variable's value in the run's numbers, or a run's result.

        Raises
        ------
        ExecutionFailure
            If a run fails.
        """
        name = _variable(term)
        if name is not None:
            return self.evaluator.machine_argument(
                assignment[name], self.instance.types[name], None
            )
        index = self.typing.index[id(term)]
        computation = self.typing.computations[index]
        _, args = self.typing.applications[index]
        arguments = tuple(self._held(argument, assignment) for argument in args)
        return run_named(
            self.module,
            computation.name,
            arguments,
            static_arguments=self.instance.statics[index],
            runtime=computation_runtime(self.module, computation.name),
            record_trace=False,
            fuel=LAW_FUEL,
            numbers=self.evaluator.settings.numbers,
        ).value

    def failure(self, assignment: Mapping[str, TestValue]) -> str | None:
        """Why the law fails at an assignment, or ``None`` when it holds.

        Parameters
        ----------
        assignment : Mapping[str, TestValue]
            The variables' values.

        Returns
        -------
        str | None
            The two sides' values, or the run that failed; ``None`` when the
            sides are equal.

        Raises
        ------
        LawUntestable
            If a side's value cannot be compared, or a side runs an
            operation with no exact rational evaluation.
        """
        sides: list[TestValue] = []
        for word, side in zip(("left", "right"), self.typing.sides, strict=True):
            try:
                sides.append(self.value(side, assignment))
            except ExecutionFailure as failure:
                if _inexact(failure):
                    raise LawUntestable(
                        f"its {word} side has no exact value: "
                        f"{failure.diagnostic.message}"
                    ) from failure
                return f"the {word} side fails: {failure.diagnostic.message}"
            except TermError as error:
                return f"the {word} side fails: {error}"
            except UnreadableValue as error:
                raise LawUntestable(
                    f"its {word} side has a value a law cannot compare ({error})"
                ) from error
        left, right = sides
        if values_equal(left, right):
            return None
        return (
            f"the left side is {self.shown(left)} and the right side is "
            f"{self.shown(right)}"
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
            constructor.id: constructor.name for constructor in self.module.constructors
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
    module: QiecModule,
    sides: tuple[Json, Json],
    computations: Mapping[str, NamedComputation],
) -> LawTest:
    """Test one law of a signature at a matching module.

    Parameters
    ----------
    module : QiecModule
        The compiled run-time program's checked module.
    sides : tuple[Json, Json]
        The law's left and right sides, in panproto's serialized shape.
    computations : Mapping[str, NamedComputation]
        The computation realizing each operation the law applies.

    Returns
    -------
    LawTest
        How the law was tested; it held at every assignment.

    Raises
    ------
    LawUntestable
        If the law cannot be tested at the instance: an operation performs
        effects, a free static binder is not a ``Nat``, the law is not well
        typed at any instantiation, a variable's type has no generated
        values, or a side's value cannot be compared.
    LawFailure
        If the law fails at an assignment, with the instantiation, the
        shrunk assignment and both sides' values.
    """
    for op, computation in computations.items():
        effects = computation.type.effects
        if effects.entries or effects.tail is not None:
            raise LawUntestable(
                f"it applies {op!r}, which performs effects, and a law relates "
                "pure computations"
            )
    typing = _Typing(sides, computations)
    names = _variables(sides)
    instances = typing.instances(names)
    evaluator = TermEvaluator(
        module, RunSettings(numbers=NumberDomain.exact(), fuel=LAW_FUEL, seed=LAW_SEED)
    )
    source = random.Random(LAW_SEED)
    per_instance = max(LAW_MIN_CASES, LAW_CASES // len(instances))
    cases = 0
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
        evaluation = _Evaluation(module, typing, instance, evaluator)
        assignments, complete = _assignments(names, generators, per_instance, source)
        exhaustive = exhaustive and complete
        for assignment in assignments:
            cases += 1
            failure = evaluation.failure(assignment)
            if failure is None:
                continue
            assignment, failure = _shrunk(
                evaluation, names, generators, assignment, failure
            )
            at = ", ".join(
                f"{name} = {evaluation.shown(assignment[name])}" for name in names
            )
            where = f"{instance.label}; " if instance.label else ""
            raise LawFailure(f"fails at {where}{at} (seed {LAW_SEED}): {failure}")
    return LawTest(
        cases=cases,
        exhaustive=exhaustive,
        seed=LAW_SEED,
        instantiations=tuple(
            instance.label for instance in instances if instance.label
        ),
    )


__all__ = [
    "Json",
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
