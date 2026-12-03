"""The free instance of a deduction and its specialization along homomorphisms.

The derivations of an item form a set of trees whose leaves are input
occurrences and whose nodes are rule instances. Reading each occurrence
and each rule instance as a variable, the item's value in the *free
commutative semiring* on those variables, the semiring of polynomials
with natural coefficients, is the sum over its derivations of the product
of their variables: the provenance polynomial of Green, Karvounarakis and
Tannen (2007). Every commutative semiring ``K`` receives exactly one
homomorphism from it that sends each variable to a chosen element of
``K``, so the item's value in ``K`` is that homomorphism applied to its
polynomial (Goodman 1999, the derivation forest semiring).

A `FreeChart` is the packed form of these polynomials: the derivation
hypergraph of one run, each item with its incoming edges, each edge a
generator (an input occurrence or a rule at its bindings) and its premise
items. It is computed once, with the Boolean semiring, which recognizes
every item and fires every rule instance exactly once. `specialize`
evaluates it in an instance by dynamic programming in premise order, so
one chart gives the log inside weight, the best derivation, recognition,
the number of derivations, and any other instance; `polynomial` expands an
item's value into the free semiring itself. A `Homomorphism` says where
each generator goes: `homomorphism` of a deduction sends it to its weight
in that deduction's own run in an instance, which makes the specialization
equal to running the deduction in the instance; `product` pairs two
homomorphisms, so the product of two deductions over one hypergraph is
computed in one pass (Cohen, Simmons and Smith 2011); `model_homomorphism`
lands in a finite model of a semiring theory.

A chart whose hypergraph has a cycle has items with infinitely many
derivations. It specializes to an instance whose theory guarantees the
fixpoint, by iterating to it, or under a declared bound on the height of
derivations; otherwise it is refused.

References
----------
Goodman, J. (1999). Semiring parsing. *Computational Linguistics*, 25(4).
[ACL Anthology J99-4004](https://aclanthology.org/J99-4004/)

Green, T. J., Karvounarakis, G., & Tannen, V. (2007). Provenance
semirings. *PODS*. [doi:10.1145/1265530.1265535](https://doi.org/10.1145/1265530.1265535)

Cohen, S. B., Simmons, R. J., & Smith, N. A. (2011). Products of weighted
logic programs. *Theory and Practice of Logic Programming*, 11(2-3).
[doi:10.1017/S1471068410000529](https://doi.org/10.1017/S1471068410000529)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Literal

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, HeldValue, ValueModel
from quivers.dsl.theories import CheckedModel
from quivers.dsl.semirings.instances import SemiringError
from quivers.dsl.semirings.laws import CheckedSemiring
from quivers.gat import Value as FiniteValue
from quivers.stochastic.agenda import DeductionSystem, Item, match
from quivers.stochastic.semiring import BOOLEAN, ChartSemiring, chart_semiring

type Bindings = tuple[tuple[str, HeldValue], ...]
"""A rule instance's variables and their values, sorted by name."""

MAX_MONOMIALS = 100_000
"""The most monomials a polynomial is expanded to."""


class Generator(ValueModel):
    """A variable of the free semiring: an input occurrence or a rule instance.

    Parameters
    ----------
    kind : str
        ``"axiom"`` or ``"rule"``.
    index : int
        The occurrence's position among the run's inputs, or the rule's
        position among the deduction's rules.
    rule : str
        The rule's name; empty for an occurrence.
    bindings : Bindings
        The rule instance's variables; empty for an occurrence.
    """

    kind: Literal["axiom", "rule"]
    index: int
    rule: str = ""
    bindings: Bindings = dx.field(default=(), opaque=True, extras=OPAQUE_BY_IDENTITY)

    @property
    def key(self) -> tuple[str, int, Bindings]:
        """What tells one variable from another.

        Returns
        -------
        tuple
            The kind, the index, and the bindings.
        """
        return (self.kind, self.index, self.bindings)


class FreeEdge(ValueModel):
    """One way an item is derived: a generator and the premises it combines.

    Parameters
    ----------
    generator : Generator
        The input occurrence or rule instance.
    premises : tuple of Item
        The premise items in premise order; none for an occurrence.
    """

    generator: Generator = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    premises: tuple[Item, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class FreeChart(ValueModel):
    """A deduction's chart in the free instance: its derivation hypergraph.

    Parameters
    ----------
    deduction : str
        The deduction's name.
    system : DeductionSystem
        The compiled deduction the chart was computed from.
    items : tuple of Item
        Every derived item, in the order found.
    edges : dict of Item to tuple of FreeEdge
        The edges concluding each item.
    goals : tuple of Item
        The goal items.
    order : tuple of Item or None
        The items with every premise before its conclusions, or ``None``
        when the hypergraph has a cycle.
    axiom_weights : tuple of torch.Tensor
        The weight of each input occurrence in the deduction's own
        semiring, in input order.
    input : HeldValue
        The input the chart was computed from.
    """

    deduction: str
    system: DeductionSystem = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    items: tuple[Item, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    edges: dict[Item, tuple[FreeEdge, ...]] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    goals: tuple[Item, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    order: tuple[Item, ...] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    axiom_weights: tuple[torch.Tensor, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    input: HeldValue = dx.field(default=None, opaque=True, extras=OPAQUE_BY_IDENTITY)

    @property
    def acyclic(self) -> bool:
        """Whether every item has finitely many derivations.

        Returns
        -------
        bool
            True when the hypergraph has no cycle.
        """
        return self.order is not None


class Homomorphism[V](ABC):
    """A semiring and where each generator of a free chart goes in it.

    The values are of any type ``V``; an algebra of
    `quivers.core.algebras` holds tensors, a finite model its elements.
    """

    name: str = ""
    """How diagnostics name the target."""

    convergent: bool = False
    """Whether the target's theory guarantees the fixpoint of a cycle."""

    @abstractmethod
    def zero(self) -> V:
        """The sum over no derivations.

        Returns
        -------
        V
            The additive unit.
        """
        ...

    @abstractmethod
    def plus(self, left: V, right: V) -> V:
        """The sum of two values.

        Parameters
        ----------
        left, right : V
            The values.

        Returns
        -------
        V
            ``left + right``.
        """
        ...

    @abstractmethod
    def times(self, left: V, right: V) -> V:
        """The product of two values.

        Parameters
        ----------
        left, right : V
            The values.

        Returns
        -------
        V
            ``left * right``.
        """
        ...

    @abstractmethod
    def image(self, generator: Generator, chart: FreeChart) -> V:
        """Where a generator goes.

        Parameters
        ----------
        generator : Generator
            The generator.
        chart : FreeChart
            The chart it is a generator of.

        Returns
        -------
        V
            Its image.
        """
        ...

    @abstractmethod
    def same(self, left: V, right: V) -> bool:
        """Whether two values are equal, which decides when iteration stops.

        Parameters
        ----------
        left, right : V
            The values.

        Returns
        -------
        bool
            Their equality.
        """
        ...


def _scope(system: DeductionSystem) -> AbstractContextManager[None]:
    """The production weights a system's rules read, in scope.

    Parameters
    ----------
    system : DeductionSystem
        The compiled deduction.

    Returns
    -------
    AbstractContextManager
        A scope with the system's normalized production table active, or
        an empty one.
    """
    productions = system.productions
    if productions is not None and productions.normalize:
        return productions.active(productions.table())
    return nullcontext()


class AlgebraHomomorphism(Homomorphism[torch.Tensor]):
    """The homomorphism into a chart semiring a deduction's run defines.

    A rule instance goes to the rule's own weight in the semiring, which
    is what the deduction's compiled rule multiplies into every
    conclusion; an input occurrence goes to its weight, which is a log
    weight in a semiring whose elements are log weights and the unit in
    any other, as the deduction's lexicon reads it. Specializing a free
    chart along it therefore equals running the deduction in the semiring.

    Parameters
    ----------
    semiring : ChartSemiring
        The target.
    system : DeductionSystem or None
        The deduction whose weights the generators go to; the chart's own
        deduction when ``None``.
    convergent : bool
        Whether the target's theory guarantees the fixpoint of a cycle.
    name : str
        How diagnostics name the target.
    """

    def __init__(
        self,
        semiring: ChartSemiring,
        system: DeductionSystem | None = None,
        *,
        convergent: bool = False,
        name: str = "",
    ) -> None:
        self.semiring = semiring
        self.system = system
        self.convergent = convergent
        self.name = name or semiring.name

    def zero(self) -> torch.Tensor:
        """The algebra's zero.

        Returns
        -------
        torch.Tensor
            A scalar.
        """
        return self.semiring.zero_like((), torch.empty(0, dtype=torch.float64))

    def plus(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """The algebra's sum.

        Parameters
        ----------
        left, right : torch.Tensor
            The values.

        Returns
        -------
        torch.Tensor
            ``left ⊕ right``.
        """
        return self.semiring.plus_pair(left, right)

    def times(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """The algebra's product.

        Parameters
        ----------
        left, right : torch.Tensor
            The values.

        Returns
        -------
        torch.Tensor
            ``left ⊗ right``.
        """
        return self.semiring.times(left, right)

    def image(self, generator: Generator, chart: FreeChart) -> torch.Tensor:
        """The generator's weight in the deduction's run in the algebra.

        Parameters
        ----------
        generator : Generator
            The generator.
        chart : FreeChart
            The chart.

        Returns
        -------
        torch.Tensor
            Its weight.

        Raises
        ------
        SemiringError
            If an occurrence must be read as a log weight and the chart's
            deduction runs in a semiring whose elements are not.
        """
        system = self.system if self.system is not None else chart.system
        if generator.kind == "rule":
            rule = system.rules[generator.index]
            if rule.weight_fn is None:
                return self.semiring.unit_like((), torch.empty(0))
            with _scope(system):
                return rule.weight_fn(dict(generator.bindings), (), self.semiring)
        if not self.semiring.log_weights:
            return self.semiring.unit_like((), torch.empty(0))
        if not system.semiring.log_weights:
            raise SemiringError(
                f"the inputs of deduction {chart.deduction!r} are weighed in "
                f"{system.semiring.name}, whose elements are not log weights, so "
                f"they have no image in {self.semiring.name}; run the deduction in "
                "a log-weight instance or make it generic",
                0,
                0,
            )
        weights = (
            chart.axiom_weights
            if system is chart.system
            else chart_inputs(system, chart)
        )
        return weights[generator.index]

    def same(self, left: torch.Tensor, right: torch.Tensor) -> bool:
        """Exact equality of two values.

        Parameters
        ----------
        left, right : torch.Tensor
            The values.

        Returns
        -------
        bool
            Whether they are equal.
        """
        return bool(torch.equal(left, right))


class ProductHomomorphism[A, B](Homomorphism[tuple[A, B]]):
    """The pairing of two homomorphisms: a homomorphism into the product.

    Parameters
    ----------
    left : Homomorphism
        The first component.
    right : Homomorphism
        The second component.
    """

    def __init__(self, left: Homomorphism[A], right: Homomorphism[B]) -> None:
        self.left = left
        self.right = right
        self.name = f"{left.name} * {right.name}"
        self.convergent = left.convergent and right.convergent

    def zero(self) -> tuple[A, B]:
        """The pair of zeros.

        Returns
        -------
        tuple
            Each component's zero.
        """
        return (self.left.zero(), self.right.zero())

    def plus(self, left: tuple[A, B], right: tuple[A, B]) -> tuple[A, B]:
        """The componentwise sum.

        Parameters
        ----------
        left, right : tuple
            The pairs.

        Returns
        -------
        tuple
            The pair of sums.
        """
        return (
            self.left.plus(left[0], right[0]),
            self.right.plus(left[1], right[1]),
        )

    def times(self, left: tuple[A, B], right: tuple[A, B]) -> tuple[A, B]:
        """The componentwise product.

        Parameters
        ----------
        left, right : tuple
            The pairs.

        Returns
        -------
        tuple
            The pair of products.
        """
        return (
            self.left.times(left[0], right[0]),
            self.right.times(left[1], right[1]),
        )

    def image(self, generator: Generator, chart: FreeChart) -> tuple[A, B]:
        """The pair of images.

        Parameters
        ----------
        generator : Generator
            The generator.
        chart : FreeChart
            The chart.

        Returns
        -------
        tuple
            Each component's image.
        """
        return (self.left.image(generator, chart), self.right.image(generator, chart))

    def same(self, left: tuple[A, B], right: tuple[A, B]) -> bool:
        """Componentwise equality.

        Parameters
        ----------
        left, right : tuple
            The pairs.

        Returns
        -------
        bool
            Whether both components are equal.
        """
        return self.left.same(left[0], right[0]) and self.right.same(left[1], right[1])


class ModelHomomorphism(Homomorphism[FiniteValue]):
    """The homomorphism into a finite model of a semiring theory.

    Parameters
    ----------
    model : CheckedModel
        A model of a theory that includes ``std.semiring``'s ``Semiring``,
        checked against its laws.
    images : Callable
        Where each generator goes, an element of the model's carrier.
    convergent : bool
        Whether the model's theory guarantees the fixpoint of a cycle.
    """

    def __init__(
        self,
        model: CheckedModel,
        images: Callable[[Generator], FiniteValue],
        *,
        convergent: bool = False,
    ) -> None:
        self.model = model
        self.images = images
        self.convergent = convergent
        self.name = model.name

    def _apply(self, operation: str, *arguments: FiniteValue) -> FiniteValue:
        """Look an operation up in the model's table.

        Parameters
        ----------
        operation : str
            ``zero``, ``plus``, or ``times``.
        *arguments : FiniteValue
            Its arguments.

        Returns
        -------
        FiniteValue
            Its value.
        """
        return self.model.model.lookup(operation, tuple(arguments))

    def zero(self) -> FiniteValue:
        """The model's zero.

        Returns
        -------
        FiniteValue
            ``zero()``.
        """
        return self._apply("zero")

    def plus(self, left: FiniteValue, right: FiniteValue) -> FiniteValue:
        """The model's sum.

        Parameters
        ----------
        left, right : FiniteValue
            The values.

        Returns
        -------
        FiniteValue
            ``plus(left, right)``.
        """
        return self._apply("plus", left, right)

    def times(self, left: FiniteValue, right: FiniteValue) -> FiniteValue:
        """The model's product.

        Parameters
        ----------
        left, right : FiniteValue
            The values.

        Returns
        -------
        FiniteValue
            ``times(left, right)``.
        """
        return self._apply("times", left, right)

    def image(self, generator: Generator, chart: FreeChart) -> FiniteValue:
        """The model element the generator is sent to.

        Parameters
        ----------
        generator : Generator
            The generator.
        chart : FreeChart
            The chart.

        Returns
        -------
        FiniteValue
            Its image.
        """
        return self.images(generator)

    def same(self, left: FiniteValue, right: FiniteValue) -> bool:
        """Equality of two model elements.

        Parameters
        ----------
        left, right : FiniteValue
            The values.

        Returns
        -------
        bool
            Whether they are equal.
        """
        return left == right


def homomorphism(
    target: CheckedSemiring | ChartSemiring, system: DeductionSystem | None = None
) -> AlgebraHomomorphism:
    """The homomorphism into an instance that a deduction's run defines.

    Parameters
    ----------
    target : CheckedSemiring or ChartSemiring
        A checked instance (from `Program.semirings`) or a chart semiring.
    system : DeductionSystem or None
        The deduction whose weights the generators go to; the chart's own
        deduction when ``None``.

    Returns
    -------
    AlgebraHomomorphism
        The homomorphism.
    """
    if isinstance(target, CheckedSemiring):
        return AlgebraHomomorphism(
            chart_semiring(target.kernel.member),
            system,
            convergent=target.convergent,
            name=target.name,
        )
    return AlgebraHomomorphism(target, system)


def product[A, B](
    left: Homomorphism[A], right: Homomorphism[B]
) -> ProductHomomorphism[A, B]:
    """The homomorphism into the product of two targets.

    Parameters
    ----------
    left, right : Homomorphism
        The components.

    Returns
    -------
    ProductHomomorphism
        Their pairing.
    """
    return ProductHomomorphism(left, right)


def chart_inputs(system: DeductionSystem, chart: FreeChart) -> tuple[torch.Tensor, ...]:
    """A deduction's weights of a free chart's input occurrences.

    Parameters
    ----------
    system : DeductionSystem
        The deduction, with the same rules and inputs as the chart's.
    chart : FreeChart
        The chart.

    Returns
    -------
    tuple of torch.Tensor
        The weight of each occurrence in the deduction's semiring.
    """
    return tuple(weight for _, weight in system.axiom_injector(chart.input))


def _bindings(
    system: DeductionSystem, index: int, antecedents: tuple[Item, ...], conclusion: Item
) -> Bindings:
    """The variables of one rule application, read back from its items.

    Parameters
    ----------
    system : DeductionSystem
        The deduction.
    index : int
        The rule's position.
    antecedents : tuple of Item
        Its premise items.
    conclusion : Item
        Its conclusion.

    Returns
    -------
    Bindings
        The rule's variables, sorted by name.
    """
    rule = system.rules[index]
    found: dict[str, HeldValue] | None = {}
    for pattern, item in zip(rule.premises, antecedents, strict=True):
        found = match(pattern, item, found)
        assert found is not None
    found = match(rule.conclusion, conclusion, found)
    assert found is not None
    return tuple(sorted(found.items()))


def _order(
    items: Sequence[Item], edges: Mapping[Item, tuple[FreeEdge, ...]]
) -> tuple[Item, ...] | None:
    """Items with every premise before its conclusions, if there is such an order.

    Parameters
    ----------
    items : Sequence of Item
        The items.
    edges : Mapping of Item to tuple of FreeEdge
        The edges of each item.

    Returns
    -------
    tuple of Item or None
        The order, or ``None`` when the hypergraph has a cycle.
    """
    waiting = {item: 0 for item in items}
    users: dict[Item, list[Item]] = {}
    for item in items:
        for edge in edges.get(item, ()):
            for premise in edge.premises:
                waiting[item] += 1
                users.setdefault(premise, []).append(item)
    ready = deque(item for item in items if waiting[item] == 0)
    found: list[Item] = []
    while ready:
        item = ready.popleft()
        found.append(item)
        for user in users.get(item, ()):
            waiting[user] -= 1
            if waiting[user] == 0:
                ready.append(user)
    return tuple(found) if len(found) == len(items) else None


def free_chart(
    system: DeductionSystem, input_value: HeldValue, *, name: str = ""
) -> FreeChart:
    """Compute a deduction's chart in the free instance.

    Parameters
    ----------
    system : DeductionSystem
        The compiled deduction (`Program.deductions`).
    input_value : HeldValue
        Its input: the tokens of a sentence, or its axioms.
    name : str
        The deduction's name, for diagnostics; the system's by default.

    Returns
    -------
    FreeChart
        The derivation hypergraph, its goals, and the input occurrences'
        weights in the deduction's own semiring.
    """
    injected = system.axiom_injector(input_value)
    unit = BOOLEAN.unit_like((), torch.empty(0))
    recognizer = system.with_(
        semiring=BOOLEAN,
        axiom_injector=lambda value: [(item, unit) for item, _ in injected],
        tolerance=0.0,
    )
    result = recognizer.run(input_value)
    edges: dict[Item, list[FreeEdge]] = {}
    found: list[Item] = []
    seen: set[Item] = set()

    def reach(item: Item) -> None:
        if item not in seen:
            seen.add(item)
            found.append(item)

    for position, item in enumerate(result.axiom_occurrences):
        edges.setdefault(item, []).append(
            FreeEdge(
                generator=Generator(kind="axiom", index=position, bindings=()),
                premises=(),
            )
        )
        reach(item)
    for index, rule_name, antecedents, conclusion in result.applications:
        edges.setdefault(conclusion, []).append(
            FreeEdge(
                generator=Generator(
                    kind="rule",
                    index=index,
                    rule=rule_name,
                    bindings=_bindings(system, index, antecedents, conclusion),
                ),
                premises=antecedents,
            )
        )
        for premise in antecedents:
            reach(premise)
        reach(conclusion)
    frozen = {item: tuple(item_edges) for item, item_edges in edges.items()}
    chart = FreeChart(
        deduction=name or system.name,
        system=system,
        items=tuple(found),
        edges=frozen,
        goals=tuple(item for item, _ in result.goal_items),
        order=_order(found, frozen),
        axiom_weights=tuple(weight for _, weight in injected),
        input=input_value,
    )
    return chart


def _sum[V](values: Sequence[V], target: Homomorphism[V]) -> V:
    """The sum of values in a target, the zero for none.

    Parameters
    ----------
    values : Sequence
        The values.
    target : Homomorphism
        The target.

    Returns
    -------
    V
        Their sum.
    """
    total = target.zero()
    for value in values:
        total = target.plus(total, value)
    return total


def _edge_value[V](
    edge: FreeEdge,
    chart: FreeChart,
    target: Homomorphism[V],
    premises: Mapping[Item, V],
    images: dict[tuple[str, int, Bindings], V],
) -> V:
    """The value of one edge: its premises' product, then its generator.

    Parameters
    ----------
    edge : FreeEdge
        The edge.
    chart : FreeChart
        The chart.
    target : Homomorphism
        The target.
    premises : Mapping of Item to V
        The values of the premises.
    images : dict
        The images computed so far, by generator, extended in place.

    Returns
    -------
    V
        The product, in premise order as the deduction's rules take it.
    """
    key = edge.generator.key
    if key not in images:
        images[key] = target.image(edge.generator, chart)
    value: V | None = None
    for premise in edge.premises:
        value = (
            premises[premise]
            if value is None
            else target.times(value, premises[premise])
        )
    return images[key] if value is None else target.times(value, images[key])


def specialize[V](
    chart: FreeChart, target: Homomorphism[V], *, height: int | None = None
) -> dict[Item, V]:
    """Evaluate a free chart along a homomorphism.

    Parameters
    ----------
    chart : FreeChart
        The chart in the free instance.
    target : Homomorphism
        Where each generator goes, and the semiring it goes to.
    height : int or None
        A bound on the height of the derivations summed, an input having
        height one; required for a cyclic chart in a target whose theory
        does not guarantee the fixpoint.

    Returns
    -------
    dict of Item to V
        Every item's value.

    Raises
    ------
    SemiringError
        If the chart has a cycle, the target guarantees no fixpoint, and no
        height is given; or the iteration to the fixpoint does not settle
        within as many rounds as the chart has items.
    """
    images: dict[tuple[str, int, Bindings], V] = {}
    if height is not None:
        values: dict[Item, V] = {}
        for _ in range(height):
            values = {
                item: _sum(
                    [
                        _edge_value(edge, chart, target, values, images)
                        for edge in chart.edges.get(item, ())
                        if all(premise in values for premise in edge.premises)
                    ],
                    target,
                )
                for item in chart.items
            }
        return values
    if chart.order is not None:
        values = {}
        for item in chart.order:
            values[item] = _sum(
                [
                    _edge_value(edge, chart, target, values, images)
                    for edge in chart.edges.get(item, ())
                ],
                target,
            )
        return values
    if not target.convergent:
        raise SemiringError(
            f"the free chart of deduction {chart.deduction!r} has a cycle, and "
            f"{target.name} guarantees no fixpoint of a cycle; specialize it to an "
            "instance of ClosedSemiring or OmegaContinuousSemiring, or give a "
            "height",
            0,
            0,
        )
    values = {item: target.zero() for item in chart.items}
    for _ in range(len(chart.items) + 1):
        updated = {
            item: _sum(
                [
                    _edge_value(edge, chart, target, values, images)
                    for edge in chart.edges.get(item, ())
                ],
                target,
            )
            for item in chart.items
        }
        if all(target.same(updated[item], values[item]) for item in chart.items):
            return updated
        values = updated
    raise SemiringError(
        f"the free chart of deduction {chart.deduction!r} did not reach its fixpoint "
        f"in {target.name} within {len(chart.items) + 1} rounds",
        0,
        0,
    )


def goal_value[V](
    chart: FreeChart, target: Homomorphism[V], *, height: int | None = None
) -> V:
    """The goal's value along a homomorphism: the sum over the goal items.

    Parameters
    ----------
    chart : FreeChart
        The chart.
    target : Homomorphism
        The target.
    height : int or None
        A bound on the height of derivations, as `specialize` takes it.

    Returns
    -------
    V
        The sum of the goal items' values, the zero without one.
    """
    values = specialize(chart, target, height=height)
    return _sum([values[goal] for goal in chart.goals if goal in values], target)


def same_rules(left: DeductionSystem, right: DeductionSystem) -> str | None:
    """Why two deductions do not share one derivation hypergraph, if they do not.

    Parameters
    ----------
    left, right : DeductionSystem
        The compiled deductions.

    Returns
    -------
    str or None
        The first rule they differ at, or ``None`` when their rules agree
        in name, premises, and conclusion, position by position.
    """
    if len(left.rules) != len(right.rules):
        return f"they have {len(left.rules)} and {len(right.rules)} rules"
    for mine, theirs in zip(left.rules, right.rules, strict=True):
        if (mine.name, mine.premises, mine.conclusion) != (
            theirs.name,
            theirs.premises,
            theirs.conclusion,
        ):
            return f"rule {mine.name!r} differs from rule {theirs.name!r}"
    return None


def joint[A, B](
    left: tuple[DeductionSystem, CheckedSemiring | ChartSemiring],
    right: tuple[DeductionSystem, CheckedSemiring | ChartSemiring],
    input_value: HeldValue,
    *,
    height: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run two deductions over one input in one pass, in the product of their semirings.

    The two deductions must have the same rules and read the same input
    occurrences off the input, so they share one derivation hypergraph;
    each component is weighed by its own deduction, in its own instance.

    Parameters
    ----------
    left, right : tuple
        Each deduction's compiled system and the instance it runs in.
    input_value : HeldValue
        The input.
    height : int or None
        A bound on the height of derivations, as `specialize` takes it.

    Returns
    -------
    tuple of torch.Tensor
        The goal's value in each deduction's instance.

    Raises
    ------
    SemiringError
        If the deductions do not share a derivation hypergraph.
    """
    left_system, left_target = left
    right_system, right_target = right
    reason = same_rules(left_system, right_system)
    if reason is None and [
        item for item, _ in left_system.axiom_injector(input_value)
    ] != [item for item, _ in right_system.axiom_injector(input_value)]:
        reason = "they read different input occurrences off the input"
    if reason is not None:
        raise SemiringError(
            f"deductions {left_system.name!r} and {right_system.name!r} do not share "
            f"one derivation hypergraph: {reason}",
            0,
            0,
        )
    chart = free_chart(left_system, input_value)
    pairing = product(
        homomorphism(left_target, left_system), homomorphism(right_target, right_system)
    )
    return goal_value(chart, pairing, height=height)


type Monomial = tuple[tuple[tuple[str, int, Bindings], int], ...]
"""A product of generators, each with its exponent, sorted."""

type Polynomial = dict[Monomial, int]
"""An element of the free commutative semiring: monomials and coefficients."""


class FreeHomomorphism(Homomorphism[Polynomial]):
    """The identity on the free instance: values are polynomials.

    Parameters
    ----------
    limit : int
        The most monomials a value may have.
    """

    def __init__(self, limit: int = MAX_MONOMIALS) -> None:
        self.limit = limit
        self.name = "the free commutative semiring"

    def zero(self) -> Polynomial:
        """The zero polynomial.

        Returns
        -------
        Polynomial
            No monomials.
        """
        return {}

    def plus(self, left: Polynomial, right: Polynomial) -> Polynomial:
        """The sum of two polynomials.

        Parameters
        ----------
        left, right : Polynomial
            The polynomials.

        Returns
        -------
        Polynomial
            Their sum.
        """
        total = Counter(left)
        total.update(right)
        return self._bounded(dict(total))

    def times(self, left: Polynomial, right: Polynomial) -> Polynomial:
        """The product of two polynomials.

        Parameters
        ----------
        left, right : Polynomial
            The polynomials.

        Returns
        -------
        Polynomial
            Their product.
        """
        total: Counter[Monomial] = Counter()
        for a, x in left.items():
            for b, y in right.items():
                exponents = Counter(dict(a))
                exponents.update(dict(b))
                total[tuple(sorted(exponents.items()))] += x * y
        return self._bounded(dict(total))

    def image(self, generator: Generator, chart: FreeChart) -> Polynomial:
        """The generator as a polynomial.

        Parameters
        ----------
        generator : Generator
            The generator.
        chart : FreeChart
            The chart.

        Returns
        -------
        Polynomial
            The monomial of the generator.
        """
        return {((generator.key, 1),): 1}

    def same(self, left: Polynomial, right: Polynomial) -> bool:
        """Equality of polynomials.

        Parameters
        ----------
        left, right : Polynomial
            The polynomials.

        Returns
        -------
        bool
            Whether they have the same monomials and coefficients.
        """
        return left == right

    def _bounded(self, value: Polynomial) -> Polynomial:
        """Refuse a polynomial with more monomials than the limit.

        Parameters
        ----------
        value : Polynomial
            The polynomial.

        Returns
        -------
        Polynomial
            The polynomial.

        Raises
        ------
        SemiringError
            If it has more monomials than the limit.
        """
        if len(value) > self.limit:
            raise SemiringError(
                f"a provenance polynomial has more than {self.limit} monomials",
                0,
                0,
            )
        return value


def polynomial(
    chart: FreeChart, item: Item, *, limit: int = MAX_MONOMIALS
) -> Polynomial:
    """An item's value in the free commutative semiring.

    Parameters
    ----------
    chart : FreeChart
        An acyclic chart.
    item : Item
        The item.
    limit : int
        The most monomials the polynomial may have.

    Returns
    -------
    Polynomial
        Each monomial (a derivation's generators with their multiplicities)
        with the number of derivations that have it.

    Raises
    ------
    SemiringError
        If the chart has a cycle or the polynomial is larger than the limit.
    """
    if chart.order is None:
        raise SemiringError(
            f"the free chart of deduction {chart.deduction!r} has a cycle, so its "
            "items' polynomials are infinite series",
            0,
            0,
        )
    return specialize(chart, FreeHomomorphism(limit)).get(item, {})


def evaluate[V](value: Polynomial, chart: FreeChart, target: Homomorphism[V]) -> V:
    """Apply a homomorphism to a polynomial.

    Parameters
    ----------
    value : Polynomial
        An element of the free semiring of a chart's generators.
    chart : FreeChart
        The chart whose generators it is over.
    target : Homomorphism
        The homomorphism.

    Returns
    -------
    V
        The sum over monomials of their coefficient times the product of
        their generators' images.
    """
    generators: dict[tuple[str, int, Bindings], Generator] = {
        edge.generator.key: edge.generator
        for item_edges in chart.edges.values()
        for edge in item_edges
    }
    total = target.zero()
    for monomial, coefficient in value.items():
        term: V | None = None
        for key, exponent in monomial:
            image = target.image(generators[key], chart)
            for _ in range(exponent):
                term = image if term is None else target.times(term, image)
        assert term is not None
        for _ in range(coefficient):
            total = target.plus(total, term)
    return total


__all__ = [
    "AlgebraHomomorphism",
    "FreeChart",
    "FreeEdge",
    "FreeHomomorphism",
    "Generator",
    "Homomorphism",
    "MAX_MONOMIALS",
    "ModelHomomorphism",
    "Monomial",
    "Polynomial",
    "ProductHomomorphism",
    "chart_inputs",
    "evaluate",
    "free_chart",
    "goal_value",
    "homomorphism",
    "joint",
    "polynomial",
    "product",
    "same_rules",
    "specialize",
]
