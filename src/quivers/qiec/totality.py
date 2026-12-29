"""Totality of computations: the size-change check.

A computation is *total* when every call of it returns. Quivers decides a
sufficient condition, sound and incomplete, in the style of the
[size-change principle](https://doi.org/10.1145/360204.360210)
[@lee2001sizechange]:

- the computation has an empty effect row, and so does every computation
  it reaches through its calls;
- every computation it reaches has a body the compiler sees, or is an
  abstract computation of a checking program (a member of a module
  parameter), whose totality each instance shows for the member it
  supplies;
- no computation it reaches builds or applies a function value, installs
  a handler, or defines local recursive functions, whose termination the
  check does not follow;
- every cycle of calls among the computations it reaches decreases.

Sizes are those of the structural (subterm) order on constructor values,
which is well founded because a value is a finite tree: a field of a
constructor value is strictly smaller than the value, and so is a
component of a tuple. A call's *size-change graph* relates each parameter
of the caller to each parameter of the callee: the argument passed is
strictly smaller than the caller's parameter (a field bound by a `case` on
it), no larger (the parameter itself), or unrelated (no edge). A parameter
of a product type counts as one parameter for each component, at any
depth, so arguments passed together in a tuple are followed as arguments
passed one by one are. By the size-change principle, an infinite
sequence of calls would make some value descend forever, which no value
can, when every idempotent graph from a computation to itself in the
composition closure of the graphs has a strict edge from a parameter to
itself.

The check reads first-order bodies. In the first-order form of a program
(`quivers.qiec.elimination`) a function value is a constructor of a
generated family whose fields are the values the function captures, and an
application is a `case` on it that calls the body of the function it finds.
A captured value, a function included, is therefore a field, strictly
smaller than the function that captures it, and a cycle of calls through
function values is judged as every other cycle is. The argument needs no
condition on the types of the functions: a run builds each function value
from values it has already built, so such a value is a finite tree also
when a family has a constructor that takes a function of the family
itself.

The graphs are read by an abstract interpretation of each body, so a
decrease that passes through a helper is visible. A call of a computation
outside every cycle is interpreted at its arguments, and a `case` whose
scrutinee is known to be a constructor application selects its branch. A
helper that returns a field of its argument inside a constructor (an
option of the two parts of a slash category, say) therefore yields that
field, strictly smaller than the argument, at the call that unwraps it.
The result of a call that is part of a cycle, of an abstract computation,
of a primitive, or of a loop is unrelated to every parameter, so a
decrease hidden behind a body the compiler does not see is never counted.

What a call outside every cycle may return depends only on its callee and
its abstract arguments, so one check interprets each such pair once. A
computation proved total keeps the proof, with every declaration the
proof read. A later check that finds equal declarations uses it, whichever
module they come from, and one that finds any of them changed proves the
computation again.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping
from itertools import count
from types import MappingProxyType

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, HeldValue, ValueModel
from quivers.qiec.axes import product_components
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.identifiers import ComputationId, ConstructorId
from quivers.qiec.module import NamedComputation, called_computations
from quivers.qiec.terms import (
    ApplyPure,
    Bind,
    Call,
    Case,
    Computation,
    ConstructorValue,
    If,
    Lambda,
    LetValue,
    Local,
    Loop,
    Mask,
    Projection,
    Return,
    SumCase,
    SumInjection,
    Traverse,
    TupleValue,
    Value,
    VariantCase,
    Var,
)
from quivers.qiec.types import TypeExpr


class TotalityError(ValueError):
    """A computation the size-change check does not prove total."""


class Edge(dx.Model):
    """An edge of a size-change graph.

    Parameters
    ----------
    source : int
        A parameter position of the calling computation, each component of
        a parameter of a product type at a position of its own.
    target : int
        A parameter position of the called computation, counted alike.
    strict : bool
        Whether the argument at ``target`` is strictly smaller than the
        caller's parameter at ``source``, rather than no larger.
    """

    source: int
    target: int
    strict: bool


class _Unrelated(ValueModel):
    """A value of no known size relation to the caller's parameters."""


class _Related(ValueModel):
    """A value bounded by some of the caller's parameters.

    Parameters
    ----------
    smaller : frozenset of int
        The positions of the parameters it is strictly smaller than.
    within : frozenset of int
        The positions of the parameters it is no larger than.
    """

    smaller: frozenset[int] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    within: frozenset[int] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _Built(ValueModel):
    """A constructor application whose fields are known abstractly.

    Parameters
    ----------
    constructor : ConstructorId
        The constructor.
    fields : tuple
        The abstract value of each field.
    """

    constructor: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    fields: tuple[_Abstract, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _Tuple(ValueModel):
    """A tuple whose items are known abstractly.

    Parameters
    ----------
    items : tuple
        The abstract value of each item.
    """

    items: tuple[_Abstract, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _Injected(ValueModel):
    """An element of a positional sum whose summand is known.

    Parameters
    ----------
    position : int
        The summand.
    payload : _Abstract
        The abstract value of the element it injects.
    """

    position: int
    payload: _Abstract = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


type _Abstract = _Unrelated | _Related | _Built | _Tuple | _Injected

_UNRELATED = _Unrelated()


type _CallKey = tuple[ComputationId, tuple[_Abstract, ...]]
"""A callee outside every cycle and its abstract arguments."""

type Caller = ComputationId | str
"""What a size-change graph relates: a computation, or a judgment by name."""


class SizeChange(ValueModel):
    """The size-change graph of a sequence of calls.

    Parameters
    ----------
    source : ComputationId or str
        The computation or judgment the sequence starts in.
    target : ComputationId or str
        The one it calls last.
    edges : frozenset of Edge
        The edges; at most one relates a pair of positions, the strict one
        when both hold.
    path : tuple of str
        The computations the sequence passes through, source first and
        target last, for the refusal.
    """

    source: Caller = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    target: Caller = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    edges: frozenset[Edge] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    path: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def then(self, other: SizeChange) -> SizeChange:
        """The graph of this sequence followed by another.

        Parameters
        ----------
        other : SizeChange
            A sequence that starts where this one ends.

        Returns
        -------
        SizeChange
            The composed graph: ``i`` reaches ``k`` through some ``j``,
            strictly when either step is strict.
        """
        composed: dict[tuple[int, int], bool] = {}
        for first in self.edges:
            for second in other.edges:
                if first.target == second.source:
                    key = (first.source, second.target)
                    composed[key] = (
                        composed.get(key, False) or first.strict or second.strict
                    )
        return SizeChange(
            source=self.source,
            target=other.target,
            edges=_edges(composed),
            path=(*self.path, *other.path[1:]),
        )

    @property
    def key(self) -> _GraphKey:
        """The graph without its path, which identifies it in the closure.

        Returns
        -------
        tuple
            The source, the target and the edges.
        """
        return (self.source, self.target, self.edges)

    @property
    def descends(self) -> bool:
        """Whether some parameter strictly decreases into its own position.

        Returns
        -------
        bool
            Whether the graph has a strict edge from a position to itself.
        """
        return any(edge.strict and edge.source == edge.target for edge in self.edges)


type _GraphKey = tuple[Caller, Caller, frozenset[Edge]]


def loops_without_descent(calls: Iterable[SizeChange]) -> tuple[SizeChange, ...]:
    """The idempotent loops of a call graph along which nothing decreases.

    By the size-change principle every sequence of calls is finite when
    there is none.

    Parameters
    ----------
    calls : iterable of SizeChange
        The graph of every call.

    Returns
    -------
    tuple of SizeChange
        Each graph of the composition closure from a node to itself that is
        idempotent and has no strict edge from a position to itself, the
        shortest path first.
    """
    steps = tuple({graph.key: graph for graph in calls}.values())
    closure: dict[_GraphKey, SizeChange] = {graph.key: graph for graph in steps}
    frontier = list(closure.values())
    while frontier:
        newer: list[SizeChange] = []
        for first in frontier:
            for second in steps:
                if second.source != first.target:
                    continue
                composed = first.then(second)
                if composed.key not in closure:
                    closure[composed.key] = composed
                    newer.append(composed)
        frontier = newer
    return tuple(
        graph
        for graph in sorted(
            closure.values(), key=lambda item: (len(item.path), item.path)
        )
        if graph.source == graph.target
        and graph.then(graph).key == graph.key
        and not graph.descends
    )


def _edges(relation: Mapping[tuple[int, int], bool]) -> frozenset[Edge]:
    """The edges of a relation between parameter positions.

    Parameters
    ----------
    relation : Mapping[tuple[int, int], bool]
        Whether each related pair of positions is strict.

    Returns
    -------
    frozenset of Edge
        One edge per pair.
    """
    return frozenset(
        Edge(source=source, target=target, strict=strict)
        for (source, target), strict in relation.items()
    )


def _related(smaller: frozenset[int], within: frozenset[int]) -> _Abstract:
    """The abstract value of a value of unknown shape with these bounds.

    Parameters
    ----------
    smaller : frozenset of int
        The parameters it is strictly smaller than.
    within : frozenset of int
        The parameters it is no larger than.

    Returns
    -------
    _Abstract
        The related value, or the unrelated one when nothing bounds it.
    """
    if not smaller and not within:
        return _UNRELATED
    return _Related(smaller=smaller, within=within)


def _bounds(value: _Abstract) -> tuple[frozenset[int], frozenset[int]]:
    """The size bounds of an abstract value, none unless it is related.

    Parameters
    ----------
    value : _Abstract
        The abstract value.

    Returns
    -------
    tuple of frozenset of int
        The parameters it is strictly smaller than, and those it is no
        larger than. An injection into a sum adds one node to its element,
        so it is no larger than every parameter its element is strictly
        smaller than.
    """
    if isinstance(value, _Injected):
        return frozenset(), _bounds(value.payload)[0]
    if isinstance(value, _Related):
        return value.smaller, value.within
    return frozenset(), frozenset()


def _field_of(value: _Abstract) -> _Abstract:
    """The abstract value of a field of a constructor value of unknown shape.

    Parameters
    ----------
    value : _Abstract
        The scrutinee.

    Returns
    -------
    _Abstract
        A value strictly smaller than every parameter the scrutinee is
        bounded by, since a field is a proper subterm of its value.
    """
    smaller, within = _bounds(value)
    return _related(smaller | within, frozenset())


def _component(value: _Abstract, position: int) -> _Abstract:
    """The abstract value of a component of a tuple, or a field of a record.

    Parameters
    ----------
    value : _Abstract
        The tuple or the record.
    position : int
        The component.

    Returns
    -------
    _Abstract
        The component when the value's parts are known, and otherwise a
        value strictly smaller than every parameter that bounds the whole.
    """
    if isinstance(value, _Tuple):
        return value.items[position]
    if isinstance(value, _Built):
        return value.fields[position]
    return _field_of(value)


def _parameter(type_: TypeExpr, positions: Iterator[int]) -> _Abstract:
    """The abstract value of a parameter at the start of a body.

    Parameters
    ----------
    type_ : TypeExpr
        The parameter's type.
    positions : Iterator[int]
        The positions not yet taken, in order.

    Returns
    -------
    _Abstract
        For a product, the tuple of its components' values, each at
        positions of its own; for any other type, the next position itself.
    """
    components = product_components(type_)
    if components is not None:
        return _Tuple(items=tuple(_parameter(item, positions) for item in components))
    return _Related(smaller=frozenset(), within=frozenset({next(positions)}))


def _spread(value: _Abstract, type_: TypeExpr) -> Iterator[_Abstract]:
    """The parts of an argument, one for each position of its parameter.

    Parameters
    ----------
    value : _Abstract
        The argument.
    type_ : TypeExpr
        The parameter's type.

    Yields
    ------
    _Abstract
        The argument itself, or for a product each component's parts, in
        the order in which `_parameter` numbers the positions.
    """
    components = product_components(type_)
    if components is None:
        yield value
        return
    for position, component in enumerate(components):
        yield from _spread(_component(value, position), component)


def _distinct(values: Iterable[_Abstract]) -> tuple[_Abstract, ...]:
    """The values of several paths, each once.

    Two paths that return one abstract value are continued alike, so the
    continuation is read once for both.

    Parameters
    ----------
    values : iterable of _Abstract
        One value per path.

    Returns
    -------
    tuple of _Abstract
        Each distinct value, in order of first occurrence.
    """
    return tuple(dict.fromkeys(values))


class _Interpreter:
    """The abstract interpretation of the bodies one check reads.

    Parameters
    ----------
    computations : Mapping[ComputationId, NamedComputation]
        Every computation the check may read.
    cyclic : frozenset of ComputationId
        The computations that lie on a cycle of calls; the result of a
        call of one is unrelated.
    abstract : frozenset of ComputationId
        The abstract computations of a checking program; the result of a
        call of one is unrelated.
    """

    def __init__(
        self,
        computations: Mapping[ComputationId, NamedComputation],
        cyclic: frozenset[ComputationId],
        abstract: frozenset[ComputationId],
    ) -> None:
        self.computations = computations
        self.cyclic = cyclic
        self.abstract = abstract
        self.component: frozenset[ComputationId] = frozenset()
        self.caller: NamedComputation | None = None
        self.owner: list[str] = []
        self.calls: list[SizeChange] = []
        self.results: dict[_CallKey, tuple[_Abstract, ...]] = {}

    def size_changes(
        self, component: frozenset[ComputationId]
    ) -> tuple[SizeChange, ...]:
        """The size-change graph of every call within one component.

        Parameters
        ----------
        component : frozenset of ComputationId
            A strongly connected component of the call graph.

        Returns
        -------
        tuple of SizeChange
            The graphs, in the order the bodies make the calls.

        Raises
        ------
        TotalityError
            If a body uses a form whose termination the check does not
            follow.
        """
        self.component = component
        self.calls = []
        for identity in sorted(component, key=str):
            self.interpret(self.computations[identity])
        return tuple(self.calls)

    def interpret(self, caller: NamedComputation) -> None:
        """Record the size-change graph of every call a body makes in the component.

        Parameters
        ----------
        caller : NamedComputation
            A computation of the component, whose parameters are the sizes
            the graphs relate.
        """
        self.caller = caller
        self.owner = [caller.name]
        positions = count()
        self.computation(
            caller.body,
            {
                parameter: _parameter(parameter.type, positions)
                for parameter in caller.parameters
            },
        )

    def value(self, value: Value, env: Mapping[Local, _Abstract]) -> _Abstract:
        """The abstract value of a value.

        Parameters
        ----------
        value : Value
            The value.
        env : Mapping[Local, _Abstract]
            The abstract values of the locals in scope.

        Returns
        -------
        _Abstract
            Its abstract value; unrelated for every value whose size the
            check does not follow, such as a literal or a primitive
            application.
        """
        if isinstance(value, Var):
            return env.get(value.local, _UNRELATED)
        if isinstance(value, ConstructorValue):
            return _Built(
                constructor=value.constructor,
                fields=tuple(self.value(field, env) for field in value.fields),
            )
        if isinstance(value, TupleValue):
            return _Tuple(items=tuple(self.value(item, env) for item in value.items))
        if isinstance(value, SumInjection):
            return _Injected(
                position=value.position, payload=self.value(value.payload, env)
            )
        if isinstance(value, Projection):
            return _component(self.value(value.value, env), value.position)
        if isinstance(value, LetValue):
            inner = dict(env)
            for binding in value.bindings:
                inner[binding.binder] = self.value(binding.value, inner)
            return self.value(value.body, inner)
        return _UNRELATED

    def computation(
        self, term: Computation, env: Mapping[Local, _Abstract]
    ) -> tuple[_Abstract, ...]:
        """The abstract values a computation may return, one per path.

        Parameters
        ----------
        term : Computation
            The computation.
        env : Mapping[Local, _Abstract]
            The abstract values of the locals in scope.

        Returns
        -------
        tuple of _Abstract
            Each distinct value returned along a path through it.

        Raises
        ------
        TotalityError
            If it uses a form whose termination the check does not follow.
        """
        if isinstance(term, Return):
            return (self.value(term.value, env),)
        if isinstance(term, Bind):
            results: list[_Abstract] = []
            for first in self.computation(term.first, env):
                results.extend(self.computation(term.then, {**env, term.binder: first}))
            return _distinct(results)
        if isinstance(term, If):
            return _distinct(
                (
                    *self.computation(term.then, env),
                    *self.computation(term.otherwise, env),
                )
            )
        if isinstance(term, Case):
            scrutinee = self.value(term.scrutinee, env)
            results = []
            for branch in term.branches:
                if isinstance(scrutinee, _Built):
                    if branch.constructor != scrutinee.constructor:
                        continue
                    fields: tuple[_Abstract, ...] = scrutinee.fields
                else:
                    fields = tuple(_field_of(scrutinee) for _ in branch.fields)
                inner = dict(env)
                inner.update(zip(branch.fields, fields, strict=True))
                results.extend(self.computation(branch.body, inner))
            if term.otherwise is not None and not (
                isinstance(scrutinee, _Built) and term.branch(scrutinee.constructor)
            ):
                results.extend(self.computation(term.otherwise, env))
            return _distinct(results)
        if isinstance(term, SumCase):
            scrutinee = self.value(term.scrutinee, env)
            results = []
            for position, summand in enumerate(term.branches):
                if isinstance(scrutinee, _Injected):
                    if position != scrutinee.position:
                        continue
                    payload = scrutinee.payload
                else:
                    payload = _field_of(scrutinee)
                results.extend(
                    self.computation(summand.body, {**env, summand.binder: payload})
                )
            return _distinct(results)
        if isinstance(term, VariantCase):
            payload = _field_of(self.value(term.scrutinee, env))
            results = []
            for alternative in term.branches:
                inner = {**env, alternative.binder: payload}
                results.extend(self.computation(alternative.body, inner))
            return _distinct(results)
        if isinstance(term, Traverse):
            self.computation(term.body, {**env, term.binder: _UNRELATED})
            return (_UNRELATED,)
        if isinstance(term, Loop):
            self.computation(
                term.body, {**env, **dict.fromkeys(term.binders, _UNRELATED)}
            )
            return (_UNRELATED,)
        if isinstance(term, Mask):
            return self.computation(term.body, env)
        if isinstance(term, Call | ApplyPure):
            return self.call(term, env)
        raise TotalityError(
            f"{self.owner[-1]!r} uses {type(term).__name__}, whose termination the "
            "totality check does not follow"
        )

    def call(
        self, term: Call | ApplyPure, env: Mapping[Local, _Abstract]
    ) -> tuple[_Abstract, ...]:
        """Record a call into the component, and interpret any other callee.

        A callee outside every cycle never calls back into the component,
        so interpreting it records nothing and its results are those of
        its first interpretation at the same arguments.

        Parameters
        ----------
        term : Call or ApplyPure
            The call.
        env : Mapping[Local, _Abstract]
            The abstract values of the locals in scope.

        Returns
        -------
        tuple of _Abstract
            The values the callee may return: unrelated for a callee on a
            cycle or an abstract one, and its interpretation at the
            arguments otherwise.
        """
        arguments = tuple(self.value(argument, env) for argument in term.arguments)
        if term.callee in self.component:
            assert self.caller is not None
            self.calls.append(_graph(self.caller, term, self.computations, arguments))
        if term.callee in self.cyclic or term.callee in self.abstract:
            return (_UNRELATED,)
        key = (term.callee, arguments)
        kept = self.results.get(key)
        if kept is not None:
            return kept
        callee = self.computations[term.callee]
        self.owner.append(callee.name)
        try:
            results = self.computation(
                callee.body, dict(zip(callee.parameters, arguments, strict=True))
            )
        finally:
            self.owner.pop()
        self.results[key] = results
        return results


def _callees(computation: NamedComputation) -> frozenset[ComputationId]:
    """The computations a body calls, refusing a function value in it.

    Parameters
    ----------
    computation : NamedComputation
        The computation.

    Returns
    -------
    frozenset of ComputationId
        The callee of every call in its body.

    Raises
    ------
    TotalityError
        If its body builds a function value, whose applications the check
        does not follow.
    """
    pending: list[HeldValue] = [computation.body]
    while pending:
        node = pending.pop()
        if isinstance(node, Lambda):
            raise TotalityError(
                f"{computation.name!r} builds a function value, whose "
                "termination the totality check does not follow"
            )
        if isinstance(node, tuple):
            pending.extend(node)
        elif isinstance(node, dx.Model):
            pending.extend(getattr(node, name) for name in type(node).__field_specs__)
    return called_computations(computation.body)


def _components(
    graph: Mapping[ComputationId, frozenset[ComputationId]],
) -> list[frozenset[ComputationId]]:
    """The strongly connected components of a call graph (Tarjan).

    Parameters
    ----------
    graph : Mapping[ComputationId, frozenset[ComputationId]]
        Each computation's callees.

    Returns
    -------
    list of frozenset of ComputationId
        The components, callees before callers.
    """
    index: dict[ComputationId, int] = {}
    low: dict[ComputationId, int] = {}
    stack: list[ComputationId] = []
    on_stack: set[ComputationId] = set()
    components: list[frozenset[ComputationId]] = []

    def visit(node: ComputationId) -> None:
        """Number a computation and those it reaches, and close its component.

        Parameters
        ----------
        node : ComputationId
            A computation not yet numbered.
        """
        index[node] = low[node] = len(index)
        stack.append(node)
        on_stack.add(node)
        for callee in sorted(graph.get(node, frozenset()), key=str):
            if callee not in graph:
                continue
            if callee not in index:
                visit(callee)
                low[node] = min(low[node], low[callee])
            elif callee in on_stack:
                low[node] = min(low[node], index[callee])
        if low[node] == index[node]:
            component: set[ComputationId] = set()
            while True:
                member = stack.pop()
                on_stack.discard(member)
                component.add(member)
                if member == node:
                    break
            components.append(frozenset(component))

    for node in sorted(graph, key=str):
        if node not in index:
            visit(node)
    return components


def recursive_computations(
    roots: Iterable[NamedComputation],
    computations: Mapping[ComputationId, NamedComputation],
) -> frozenset[ComputationId]:
    """The computations on a cycle of calls that the roots reach.

    Calls are followed through every body in ``computations``; a callee
    with no body there (an abstract computation, or one the caller does
    not see) ends the path.

    Parameters
    ----------
    roots : Iterable[NamedComputation]
        The computations whose calls are followed.
    computations : Mapping[ComputationId, NamedComputation]
        Every computation whose body may be followed, by identity.

    Returns
    -------
    frozenset of ComputationId
        Each reached computation that reaches itself, the roots included.
    """
    known = {**computations, **{root.id: root for root in roots}}
    graph: dict[ComputationId, frozenset[ComputationId]] = {}
    pending = [root.id for root in roots]
    while pending:
        identity = pending.pop()
        if identity in graph or identity not in known:
            continue
        graph[identity] = called_computations(known[identity].body)
        pending.extend(graph[identity])
    return frozenset(
        member
        for component in _components(graph)
        for member in component
        if len(component) > 1 or member in graph[member]
    )


def _graph(
    caller: NamedComputation,
    call: Call | ApplyPure,
    computations: Mapping[ComputationId, NamedComputation],
    arguments: tuple[_Abstract, ...],
) -> SizeChange:
    """The size-change graph of one call.

    Parameters
    ----------
    caller : NamedComputation
        The calling computation.
    call : Call or ApplyPure
        The call.
    computations : Mapping[ComputationId, NamedComputation]
        Every computation, for the callee's name and parameters.
    arguments : tuple of _Abstract
        The abstract value of each argument.

    Returns
    -------
    SizeChange
        The edges from the caller's parameters to the callee's, each
        product counted as its components.
    """
    relation: dict[tuple[int, int], bool] = {}
    parameters = computations[call.callee].parameters
    parts = (
        part
        for parameter, argument in zip(parameters, arguments, strict=True)
        for part in _spread(argument, parameter.type)
    )
    for target, argument in enumerate(parts):
        smaller, within = _bounds(argument)
        for source in within:
            relation[source, target] = False
        for source in smaller:
            relation[source, target] = True
    return SizeChange(
        source=caller.id,
        target=call.callee,
        edges=_edges(relation),
        path=(caller.name, computations[call.callee].name),
    )


_DECLARATIONS: OrderedDict[NamedComputation, NamedComputation] = OrderedDict()
"""One declaration for each value a check has read, the one read last at the end."""

_HELD = 8192
"""How many declarations are held; the one read longest ago goes first."""

_SHARED = "_quivers_shared_declaration"
"""Where a declaration keeps the equal one in `_DECLARATIONS`."""

_PROOF = "_quivers_totality_proof"
"""Where a declaration of `_DECLARATIONS` keeps the proof that it is total."""


def _shared(computation: NamedComputation) -> NamedComputation:
    """The one declaration that stands for every declaration equal to this one.

    Parameters
    ----------
    computation : NamedComputation
        A declaration.

    Returns
    -------
    NamedComputation
        The first equal declaration a check read, or the declaration itself.
        Two declarations are equal when every field is, body included.
        One no longer held is replaced by the next equal one, which has no
        proof yet.
    """
    kept = computation.__dict__.get(_SHARED)
    if isinstance(kept, NamedComputation):
        return kept
    shared = _DECLARATIONS.setdefault(computation, computation)
    _DECLARATIONS.move_to_end(computation)
    if len(_DECLARATIONS) > _HELD:
        _DECLARATIONS.popitem(last=False)
    if shared is not computation:
        computation.__dict__[_SHARED] = shared
    return shared


class _Proof(ValueModel):
    """The proof that a computation is total, with all that it read.

    Parameters
    ----------
    reads : tuple of NamedComputation
        The shared declaration (`_shared`) of the computation and of every
        computation it reaches, up to the abstract ones.
    abstract : frozenset of ComputationId
        The abstract computations they call.
    cyclic : frozenset of ComputationId
        Those of ``reads`` that lie on a cycle of calls.
    """

    reads: tuple[NamedComputation, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    abstract: frozenset[ComputationId] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    cyclic: frozenset[ComputationId] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def holds(
        self,
        computations: Mapping[ComputationId, NamedComputation],
        abstract: frozenset[ComputationId],
    ) -> bool:
        """Whether a check would read what the proof read.

        Parameters
        ----------
        computations : Mapping[ComputationId, NamedComputation]
            The computations of the check, by identity.
        abstract : frozenset of ComputationId
            Those it takes as abstract.

        Returns
        -------
        bool
            True when each declaration read equals the check's and is not
            abstract in it, and each computation taken as abstract is.
        """
        if not self.abstract <= abstract:
            return False
        for read in self.reads:
            held = computations.get(read.id)
            if held is None or read.id in abstract or _shared(held) is not read:
                return False
        return True


class _Proved:
    """The computations one check has shown total.

    Parameters
    ----------
    computations : Mapping[ComputationId, NamedComputation]
        The computations of the check, by identity.
    abstract : frozenset of ComputationId
        Those it takes as abstract.
    """

    def __init__(
        self,
        computations: Mapping[ComputationId, NamedComputation],
        abstract: frozenset[ComputationId],
    ) -> None:
        self.computations = computations
        self.abstract = abstract
        self.total: set[ComputationId] = set()
        self.cyclic: set[ComputationId] = set()

    def reuse(self, computation: NamedComputation) -> bool:
        """Take the proof an equal declaration keeps, when it holds here.

        Parameters
        ----------
        computation : NamedComputation
            A computation of the check.

        Returns
        -------
        bool
            True when there is a proof and it read what this check would.
        """
        proof = _shared(computation).__dict__.get(_PROOF)
        if not isinstance(proof, _Proof) or not proof.holds(
            self.computations, self.abstract
        ):
            return False
        self.total.update(read.id for read in proof.reads)
        self.cyclic.update(proof.cyclic)
        return True

    def keep(self, component: frozenset[ComputationId]) -> None:
        """Keep the proof of a component on each of its declarations.

        Parameters
        ----------
        component : frozenset of ComputationId
            Computations just proved total that call one another, whose other
            callees were proved before.
        """
        reads: dict[ComputationId, NamedComputation] = {}
        assumed: set[ComputationId] = set()
        pending = sorted(component, key=str)
        while pending:
            identity = pending.pop()
            if identity in self.abstract:
                assumed.add(identity)
            elif identity not in reads:
                reads[identity] = _shared(self.computations[identity])
                pending.extend(called_computations(reads[identity].body))
        proof = _Proof(
            reads=tuple(reads.values()),
            abstract=frozenset(assumed),
            cyclic=frozenset(self.cyclic & reads.keys()),
        )
        for identity in component:
            reads[identity].__dict__[_PROOF] = proof
        self.total.update(component)


def prove_total(
    roots: Iterable[NamedComputation],
    computations: Mapping[ComputationId, NamedComputation],
    abstract: frozenset[ComputationId] = frozenset(),
) -> None:
    """Prove that computations are total, or refuse with the reason.

    A computation is not proved again when an equal declaration was proved
    total and everything that proof read is equal here; a refusal is always
    made afresh.

    Parameters
    ----------
    roots : Iterable[NamedComputation]
        The computations to prove total.
    computations : Mapping[ComputationId, NamedComputation]
        Every computation they may reach, by identity.
    abstract : frozenset of ComputationId
        The abstract computations of the checking program the roots are
        checked in, taken as total; empty for every program that is run.

    Raises
    ------
    TotalityError
        Naming a reached computation that performs effects, a call of a
        computation whose body is not known, a form whose termination the
        check does not follow, or a cycle of calls with no decrease and
        the calls it passes through.
    """
    roots = tuple(roots)
    known = MappingProxyType({**computations, **{root.id: root for root in roots}})
    proved = _Proved(known, abstract)
    calls: dict[ComputationId, frozenset[ComputationId]] = {}
    pending = [root.id for root in roots]
    while pending:
        identity = pending.pop()
        if identity in calls or identity in abstract or identity in proved.total:
            continue
        computation = known[identity]
        if proved.reuse(computation):
            continue
        if computation.type.effects != EMPTY_ROW:
            raise TotalityError(
                f"{computation.name!r} performs effects, and a total computation "
                "is pure"
            )
        calls[identity] = _callees(computation)
        for callee in calls[identity]:
            if callee not in known and callee not in abstract:
                raise TotalityError(
                    f"{computation.name!r} calls a computation whose body is not "
                    "known, so its termination cannot be shown"
                )
        pending.extend(calls[identity])
    graph = {item: calls[item] for item in calls if item not in proved.total}
    components = _components(graph)
    proved.cyclic.update(
        member
        for component in components
        for member in component
        if len(component) > 1 or member in graph[member]
    )
    interpreter = _Interpreter(known, frozenset(proved.cyclic), abstract)
    for component in components:
        _prove_decreasing(component, interpreter)
        proved.keep(component)


def _prove_decreasing(
    component: frozenset[ComputationId], interpreter: _Interpreter
) -> None:
    """Prove that every cycle within one component of the call graph decreases.

    A component without a cycle is interpreted as well, so a form the
    check does not follow is refused wherever it is reached.

    Parameters
    ----------
    component : frozenset of ComputationId
        A strongly connected component of the call graph.
    interpreter : _Interpreter
        The interpretation of the bodies the check reads.

    Raises
    ------
    TotalityError
        Naming a form the check does not follow, or a cycle whose
        idempotent size-change graph has no strict self-decrease and the
        calls it passes through.
    """
    for graph in loops_without_descent(interpreter.size_changes(component)):
        raise TotalityError(
            f"calls {graph.path[1]!r} in a cycle with no decrease "
            f"({' -> '.join(graph.path)}): no argument along it is a part of "
            "the value its caller was given"
        )


__all__ = [
    "Edge",
    "SizeChange",
    "TotalityError",
    "loops_without_descent",
    "prove_total",
]
