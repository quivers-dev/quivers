"""Expand a relation declaration into its sparse topology.

A primitive relation is written with integer or named states, labels
that are integers or symbol names, weights that are names, indexed
names, or constants, and schemata (``for x : A when GUARD``) that
repeat their entries for every accepted binding. A table-backed relation
reads its arcs from a file. Expansion turns any of these into the
ordered arcs, initial and final marks, and weight slots that the runtime
evaluates, so the relation the runtime sees is the one a hand-written
declaration with the same arcs in the same order would give.

Arc order is source order with every schema unrolled in place: a
schema's bindings enumerate its binders' domains with the first binder
varying slowest, each domain in its own order (an enumerated object's
symbols as declared, a range ascending), and the schema's entries are
expanded in source order for each binding.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from itertools import product
import math
import re

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    QiecRelationArc,
    QiecRelationBinder,
    QiecRelationDecl,
    QiecRelationGuard,
    QiecRelationGuardAll,
    QiecRelationGuardAny,
    QiecRelationGuardCompare,
    QiecRelationGuardMember,
    QiecRelationGuardNot,
    QiecRelationItem,
    QiecRelationMark,
    QiecRelationSchema,
    QiecRelationStateRef,
    QiecRelationStates,
    QiecRelationTable,
    QiecRelationTerm,
    QiecRelationWeight,
)

type Symbols = tuple[str, ...]
type Value = str | int | tuple[str, ...]
"""A symbol, a finite vector of symbols, or an integer."""
type GuardCall = Callable[[str, tuple[Value, ...]], Value]


_WEIGHT_FIELD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
"""The spelling of a field of a relation's weights record."""


def names_member(weight: str) -> bool:
    """Whether an arc weight names a module member rather than a field.

    A name is a dotted path in every position: one segment names a field
    of the relation's weights record, and a path through a module, such
    as `Q.hit` through a functor parameter, names that module's member.
    Module interpretation resolves the path to the member's flat name,
    which is never a field label.

    Parameters
    ----------
    weight : str
        The weight name, after module interpretation.

    Returns
    -------
    bool
        Whether it names a module member.
    """
    return _WEIGHT_FIELD.fullmatch(weight) is None


class RelationExpansionError(ValueError):
    """A relation declaration that does not expand, located at an entry.

    Parameters
    ----------
    message : str
        What is wrong, naming the culprit.
    line, col : int
        The position of the entry, or 0 when the declaration's own
        position applies.
    """

    def __init__(self, message: str, line: int = 0, col: int = 0) -> None:
        super().__init__(message)
        self.line = line
        self.col = col


class Axis(dx.Model):
    """One axis of an indexed weight: an enumerated object or a range.

    Parameters
    ----------
    label : str
        The object's name or ``low..high``.
    symbols : tuple of str or None
        The object's symbols in order, or None for a range.
    low : int
        The first integer of a range.
    size : int
        The number of entries.
    width : int or None
        The number of symbols per vector when the axis enumerates vectors.
    """

    label: str
    symbols: Symbols | None
    low: int
    size: int
    width: int | None = None

    def contains(self, value: Value) -> bool:
        """Check membership without materializing a vector domain."""
        if self.symbols is None:
            return isinstance(value, int) and self.low <= value < self.low + self.size
        if self.width is not None:
            return (
                isinstance(value, tuple)
                and len(value) == self.width
                and all(x in self.symbols for x in value)
            )
        return isinstance(value, str) and value in self.symbols

    def position(self, value: Value) -> int:
        """The entry of a bound value along this axis."""
        if self.symbols is None:
            assert isinstance(value, int)
            return value - self.low
        if isinstance(value, tuple):
            index = 0
            for item in value:
                index = index * len(self.symbols) + self.symbols.index(item)
            return index
        assert isinstance(value, str)
        return self.symbols.index(value)

    def render(self, value: Value) -> str:
        """The value as written in a slot name."""
        return str(value)


class WeightSlot(dx.Model):
    """One weight slot of the expanded topology.

    Parameters
    ----------
    name : str
        The slot's name: the weight name, ``w[p t]`` for an entry of an
        indexed weight, or ``=0.5`` for a constant.
    field : str or None
        The weights-record field the slot reads, or None for a constant.
    position : tuple of int
        The entry of an indexed field, empty for a scalar.
    constant : float or None
        The constant's value in the relation's algebra.
    member : str or None
        The module member whose value the slot holds, by its flat name,
        or None. A query computes it by calling the member; it is no
        field of the weights record.
    """

    name: str
    field: str | None
    position: tuple[int, ...] = ()
    constant: float | None = None
    member: str | None = None


class WeightField(dx.Model):
    """One field of the weights record: a scalar or an indexed weight.

    Parameters
    ----------
    name : str
        The field's label.
    axes : tuple of Axis
        The axes of an indexed weight, empty for a scalar.
    line, col : int
        The position of its first use, zero when it has none.
    """

    name: str
    axes: tuple[Axis, ...] = ()
    line: int = 0
    col: int = 0

    @property
    def shape(self) -> tuple[int, ...]:
        """The tensor shape of the field, empty for a scalar."""
        return tuple(axis.size for axis in self.axes)

    def same_layout(self, other: WeightField) -> bool:
        """Whether two uses of a name agree on scalar or axes."""
        return [(axis.label, axis.size) for axis in self.axes] == [
            (axis.label, axis.size) for axis in other.axes
        ]


class RelationArc(dx.Model):
    """One arc of an expanded relation.

    Parameters
    ----------
    source, target : int
        The states the arc leaves and enters.
    labels : tuple of int or None
        The symbol it reads on each tape, None for epsilon.
    slot : str
        The name of its weight slot.
    """

    source: int
    target: int
    labels: tuple[int | None, ...]
    slot: str


class RelationMark(dx.Model):
    """An initial or final weight of one state of an expanded relation.

    Parameters
    ----------
    state : int
        The marked state.
    slot : str
        The name of its weight slot.
    """

    state: int
    slot: str


class ExpandedRelation(dx.Model):
    """The topology a relation declaration expands to.

    Parameters
    ----------
    n_states : int
        The number of states.
    state_names : tuple of str
        A readable name for each state, for diagnostics.
    arcs : tuple of RelationArc
        The arcs in expansion order.
    initial, final : tuple of RelationMark
        The marks in expansion order.
    slots : dict
        Each slot by name.
    fields : dict
        Each weights-record field by name.
    digest : str or None
        The BLAKE3 digest of a table-backed relation's file.
    """

    n_states: int
    state_names: tuple[str, ...]
    arcs: tuple[RelationArc, ...]
    initial: tuple[RelationMark, ...]
    final: tuple[RelationMark, ...]
    slots: dict[str, WeightSlot]
    fields: dict[str, WeightField]
    digest: str | None = None

    @property
    def slot_order(self) -> tuple[str, ...]:
        """Slot names in order of first use among initial marks, arcs, final marks."""
        return tuple(
            dict.fromkeys(
                (
                    *(mark.slot for mark in self.initial),
                    *(arc.slot for arc in self.arcs),
                    *(mark.slot for mark in self.final),
                )
            )
        )


def constant_slot(value: float) -> str:
    """The slot name of a constant weight."""
    return f"={value!r}"


class _Builder:
    """The mutable state of one expansion.

    Parameters
    ----------
    declaration : QiecRelationDecl
        The relation being expanded.
    objects : Mapping[str, tuple of str]
        The symbols of every enumerated object of the module, by name.
    alphabets : tuple
        The symbol names of each tape's alphabet, or None for a numbered
        alphabet.
    """

    def __init__(
        self,
        declaration: QiecRelationDecl,
        objects: Mapping[str, Symbols],
        alphabets: tuple[Symbols | None, ...],
        call: GuardCall | None,
    ) -> None:
        self.call = call
        self.declaration = declaration
        self.objects = objects
        self.alphabets = alphabets
        self.states: dict[str, tuple[int, tuple[QiecRelationBinder, ...]]] = {}
        self.state_names: list[str] = []
        self.arcs: list[RelationArc] = []
        self.initial: list[RelationMark] = []
        self.final: list[RelationMark] = []
        self.slots: dict[str, WeightSlot] = {}
        self.fields: dict[str, WeightField] = {}
        self._axes: dict[tuple[str | None, int, int, int | str | None], Axis] = {}

    # -- domains and values ------------------------------------------------

    def axis(self, binder: QiecRelationBinder) -> Axis:
        domain = binder.domain
        unresolved = (
            domain.lower
            or domain.upper
            or (domain.width if isinstance(domain.width, str) else None)
        )
        if unresolved:
            raise RelationExpansionError(
                f"unknown static relation bound {unresolved!r}", binder.line, binder.col
            )
        key = (domain.object, domain.low, domain.high, domain.width)
        if key not in self._axes:
            self._axes[key] = self._axis(binder)
        return self._axes[key]

    def _axis(self, binder: QiecRelationBinder) -> Axis:
        domain = binder.domain
        if domain.object is None:
            if domain.low > domain.high:
                raise RelationExpansionError(
                    f"range {domain.low}..{domain.high} of {binder.name!r} is empty "
                    "in the wrong direction; write the lower bound first",
                    binder.line,
                    binder.col,
                )
            return Axis(
                label=f"{domain.low}..{domain.high}",
                symbols=None,
                low=domain.low,
                size=domain.high - domain.low,
            )
        symbols = self.objects.get(domain.object)
        if symbols is None:
            raise RelationExpansionError(
                f"{binder.name!r} ranges over {domain.object!r}, which is not an "
                "enumerated object of this module",
                binder.line,
                binder.col,
            )
        if isinstance(domain.width, int):
            return Axis(
                label=f"{domain.object}[Fin {domain.width}]",
                symbols=symbols,
                low=0,
                size=len(symbols) ** domain.width,
                width=domain.width,
            )
        return Axis(label=domain.object, symbols=symbols, low=0, size=len(symbols))

    def domain(self, binder: QiecRelationBinder) -> tuple[Axis, tuple[Value, ...]]:
        axis = self.axis(binder)
        values = axis.symbols
        if values is None:
            return axis, tuple(range(axis.low, axis.low + axis.size))
        if axis.width is not None:
            return axis, tuple(product(values, repeat=axis.width))
        return axis, values

    def value(
        self,
        term: QiecRelationTerm,
        env: Mapping[str, Value],
        where: tuple[int, int],
        axes: Mapping[str, Axis],
    ) -> Value:
        if term.form in ("binary", "call", "component", "vector"):
            args = tuple(self.value(arg, env, where, axes) for arg in term.arguments)
            try:
                return self.apply(term, args, env, axes)
            except (ValueError, ArithmeticError) as error:
                context = ", ".join(f"{key}={value!r}" for key, value in env.items())
                raise RelationExpansionError(
                    f"{error} (binding {context})", *where
                ) from error
        if term.form == "integer":
            return term.value
        if term.form == "eps":
            raise RelationExpansionError("eps is not a value here", *where)
        if term.form == "symbol":
            return term.name
        if term.name in env:
            bound = env[term.name]
            if term.value == 0:
                return bound
            if not isinstance(bound, int):
                raise RelationExpansionError(
                    f"{term.name!r} is bound to the symbol {bound!r}; only an "
                    "integer variable takes an offset",
                    *where,
                )
            return bound + term.value
        if term.value != 0:
            raise RelationExpansionError(
                f"{term.name!r} is not a schema variable, so it takes no offset",
                *where,
            )
        return term.name

    def apply(
        self,
        term: QiecRelationTerm,
        args: tuple[Value, ...],
        env: Mapping[str, Value],
        axes: Mapping[str, Axis],
    ) -> Value:
        """Compute a ground schema term, preserving symbol identity."""
        op = term.name
        if term.form == "vector":
            vector = []
            for value in args:
                if not isinstance(value, str):
                    raise ValueError("a relation vector contains alphabet symbols")
                vector.append(value)
            return tuple(vector)
        if term.form == "component":
            values = env.get(op)
            index = args[0]
            if (
                not isinstance(values, tuple)
                or not isinstance(index, int)
                or not 0 <= index < len(values)
            ):
                raise ValueError(f"invalid vector index {op}[{index}]")
            return values[index]
        if term.form == "binary" or op == "pow":
            if (
                len(args) != 2
                or not isinstance(args[0], int)
                or not isinstance(args[1], int)
            ):
                raise ValueError(f"{op} requires two integers")
            x, y = args[0], args[1]
            if op == "+":
                return x + y
            if op == "-":
                return x - y
            if op == "*":
                return x * y
            if op == "/":
                return x // y
            if op == "%":
                return x % y
            if y < 0:
                raise ValueError("a relation exponent must be nonnegative")
            return pow(x, y)
        if op == "int":
            if len(args) == 1:
                if isinstance(args[0], int):
                    return args[0]
                axis = axes.get(term.arguments[0].name)
                if (
                    axis is not None
                    and axis.symbols is not None
                    and isinstance(args[0], str)
                ):
                    return axis.symbols.index(args[0])
            raise ValueError("int requires a bound symbol or integer")
        if args and isinstance(args[0], tuple):
            values = args[0]
            if op == "distinct" and len(args) == 1:
                return int(len(set(values)) == len(values))
            if op == "contains" and len(args) == 2 and isinstance(args[1], str):
                return int(args[1] in values)
            if op == "snoc" and len(args) == 2 and isinstance(args[1], str):
                return (*values, args[1])
            if op == "remove_at" and len(args) == 2 and isinstance(args[1], int):
                i = args[1]
                if not 0 <= i < len(values):
                    raise ValueError(f"invalid removal index {i}")
                return values[:i] + values[i + 1 :]
        if op in ("contains", "distinct", "remove_at", "snoc"):
            raise ValueError(f"invalid vector arguments to {op}")
        if self.call is None:
            raise ValueError(f"unknown relation computation {op!r}")
        return self.call(op, args)

    # -- labels ------------------------------------------------------------

    def label(
        self,
        tape: int,
        term: QiecRelationTerm,
        env: Mapping[str, Value],
        where: tuple[int, int],
        axes: Mapping[str, Axis],
    ) -> int | None:
        if term.form == "eps":
            return None
        if term.form == "integer":
            return term.value
        value = self.value(term, env, where, axes)
        if isinstance(value, tuple):
            raise RelationExpansionError("a label is one symbol, not a vector", *where)
        if isinstance(value, int):
            return value
        symbols = self.alphabets[tape]
        alphabet = self.declaration.tapes[tape].alphabet
        if symbols is None:
            raise RelationExpansionError(
                f"tape {tape} ({alphabet!r}) has numbered symbols, so a label on it "
                f"is an integer, not {value!r}",
                *where,
            )
        try:
            return symbols.index(value)
        except ValueError:
            raise RelationExpansionError(
                f"symbol {value!r} is not in {alphabet!r}, the alphabet of tape {tape}",
                *where,
            ) from None

    # -- states ------------------------------------------------------------

    def declare_states(self, item: QiecRelationStates) -> None:
        where = (item.line, item.col)
        if self.declaration.n_states is not None:
            raise RelationExpansionError(
                f"relation {self.declaration.name!r} numbers its states with "
                f"states={self.declaration.n_states}, so it declares no named states",
                *where,
            )
        for name, binders in zip(item.names, item.binders, strict=True):
            if name in self.states:
                raise RelationExpansionError(
                    f"state {name!r} is declared twice", *where
                )
            seen: set[str] = set()
            for binder in binders:
                if binder.name in seen:
                    raise RelationExpansionError(
                        f"state family {name!r} binds {binder.name!r} twice",
                        binder.line,
                        binder.col,
                    )
                seen.add(binder.name)
            self.states[name] = (len(self.state_names), binders)
            domains = [self.domain(binder)[1] for binder in binders]
            for values in product(*domains):
                rendered = ", ".join(map(str, values))
                self.state_names.append(f"{name}[{rendered}]" if binders else name)

    def state(
        self,
        ref: QiecRelationStateRef,
        env: Mapping[str, Value],
        where: tuple[int, int],
        axes: Mapping[str, Axis],
    ) -> int:
        if ref.number is not None:
            if self.declaration.n_states is None:
                raise RelationExpansionError(
                    f"state {ref.number} is a number, and relation "
                    f"{self.declaration.name!r} names its states; declare "
                    "states=N in its header to number them",
                    *where,
                )
            return ref.number
        if self.declaration.n_states is not None:
            raise RelationExpansionError(
                f"relation {self.declaration.name!r} numbers its states with "
                f"states={self.declaration.n_states}; {ref.name!r} is not a state",
                *where,
            )
        entry = self.states.get(ref.name)
        if entry is None:
            raise RelationExpansionError(f"unknown state {ref.name!r}", *where)
        base, binders = entry
        if len(ref.indices) != len(binders):
            raise RelationExpansionError(
                f"state {ref.name!r} takes {len(binders)} "
                f"ind{'ex' if len(binders) == 1 else 'ices'}, "
                f"and {len(ref.indices)} {'is' if len(ref.indices) == 1 else 'are'} given",
                *where,
            )
        offset = 0
        for binder, term in zip(binders, ref.indices, strict=True):
            axis = self.axis(binder)
            value = self.value(term, env, where, axes)
            if not axis.contains(value):
                shown = f"{value!r}" if isinstance(value, str) else str(value)
                raise RelationExpansionError(
                    f"index {shown} of state {ref.name!r} is outside {axis.label}; "
                    "restrict the schema with a `when` guard",
                    *where,
                )
            offset = offset * axis.size + axis.position(value)
        return base + offset

    # -- weights -----------------------------------------------------------

    def weight(
        self,
        weight: QiecRelationWeight,
        env: Mapping[str, Value],
        where: tuple[int, int],
        binders: Mapping[str, Axis],
    ) -> str:
        if weight.constant is not None:
            value = float(weight.constant)
            if not math.isfinite(value):
                raise RelationExpansionError(
                    f"constant weight {weight.constant} is not finite", *where
                )
            if self.declaration.algebra == "markov" and value < 0:
                raise RelationExpansionError(
                    f"constant weight {weight.constant} of a Markov relation is "
                    "negative; a Markov weight is a nonnegative real",
                    *where,
                )
            name = constant_slot(value)
            if name not in self.slots:
                self.slots[name] = WeightSlot(name=name, field=None, constant=value)
            return name
        axes = self.weight_axes(weight, binders, where)
        if names_member(weight.name):
            self.slots.setdefault(
                weight.name,
                WeightSlot(name=weight.name, field=None, member=weight.name),
            )
            return weight.name
        values = tuple(env[term.name] for term in weight.indices)
        if not axes:
            name = weight.name
            position: tuple[int, ...] = ()
        else:
            name = f"{weight.name}[{' '.join(map(str, values))}]"
            position = tuple(
                axis.position(value) for axis, value in zip(axes, values, strict=True)
            )
        if name not in self.slots:
            self.slots[name] = WeightSlot(
                name=name, field=weight.name, position=position
            )
        return name

    def weight_axes(
        self,
        weight: QiecRelationWeight,
        binders: Mapping[str, Axis],
        where: tuple[int, int],
    ) -> tuple[Axis, ...]:
        if names_member(weight.name):
            if weight.indices:
                raise RelationExpansionError(
                    "a weight that names a module member is that member's "
                    "value, a scalar; write the entry inside the member, or "
                    "name a field of the relation's weights record",
                    *where,
                )
            return ()
        axes: list[Axis] = []
        for term in weight.indices:
            if term.form != "name" or term.value != 0 or term.name not in binders:
                raise RelationExpansionError(
                    f"an index of weight {weight.name!r} is a schema variable, "
                    "whose domain is the axis of that index",
                    *where,
                )
            axes.append(binders[term.name])
        used = WeightField(
            name=weight.name, axes=tuple(axes), line=where[0], col=where[1]
        )
        known = self.fields.setdefault(weight.name, used)
        if not known.same_layout(used):
            raise RelationExpansionError(
                f"weight {weight.name!r} is {_layout(used)} here and "
                f"{_layout(known)} at line {known.line}",
                *where,
            )
        return used.axes

    def declare_weights(self, item: QiecRelationItem, axes: Mapping[str, Axis]) -> None:
        """Record the weight layout even when a guard leaves no arcs."""
        if isinstance(item, QiecRelationSchema):
            inner = dict(axes)
            for binder in item.binders:
                if binder.name in inner:
                    raise RelationExpansionError(
                        f"{binder.name!r} is already bound by an enclosing schema",
                        binder.line,
                        binder.col,
                    )
                inner[binder.name] = self.axis(binder)
            for entry in item.body:
                self.declare_weights(entry, inner)
        elif isinstance(item, QiecRelationArc | QiecRelationMark):
            if item.weight.constant is None:
                self.weight_axes(item.weight, axes, (item.line, item.col))

    # -- guards ------------------------------------------------------------

    def holds(
        self,
        guard: QiecRelationGuard,
        env: Mapping[str, Value],
        axes: Mapping[str, Axis],
    ) -> bool:
        if isinstance(guard, QiecRelationGuardAny):
            return self.holds(guard.left, env, axes) or self.holds(
                guard.right, env, axes
            )
        if isinstance(guard, QiecRelationGuardAll):
            return self.holds(guard.left, env, axes) and self.holds(
                guard.right, env, axes
            )
        if isinstance(guard, QiecRelationGuardNot):
            return not self.holds(guard.operand, env, axes)
        if isinstance(guard, QiecRelationGuardMember):
            where = (guard.line, guard.col)
            element = self.value(guard.element, env, where, axes)
            members = self.objects.get(guard.object)
            if members is None:
                raise RelationExpansionError(
                    f"{guard.object!r} is not an enumerated object of this module",
                    *where,
                )
            if isinstance(element, int):
                raise RelationExpansionError(
                    f"membership in {guard.object!r} tests a symbol, not the "
                    f"integer {element}",
                    *where,
                )
            if isinstance(element, tuple):
                raise RelationExpansionError(
                    "alphabet membership tests a single symbol", *where
                )
            return element in members
        assert isinstance(guard, QiecRelationGuardCompare)
        where = (guard.line, guard.col)
        left = self.value(guard.left, env, where, axes)
        right = self.value(guard.right, env, where, axes)
        if isinstance(left, tuple) != isinstance(right, tuple):
            raise RelationExpansionError(
                "a vector compares with another vector", *where
            )
        if isinstance(left, int) != isinstance(right, int):
            raise RelationExpansionError(
                f"{guard.operator} compares the symbol "
                f"{left if isinstance(left, str) else right!r} with the integer "
                f"{left if isinstance(left, int) else right}",
                *where,
            )
        if guard.operator == "==":
            return left == right
        if guard.operator == "!=":
            return left != right
        if not isinstance(left, int) or not isinstance(right, int):
            raise RelationExpansionError(
                f"{guard.operator} orders integers; symbols compare with == and !=",
                *where,
            )
        compare: dict[str, Callable[[int, int], bool]] = {
            "<": lambda a, b: a < b,
            "<=": lambda a, b: a <= b,
            ">": lambda a, b: a > b,
            ">=": lambda a, b: a >= b,
        }
        return compare[guard.operator](left, right)

    # -- entries -----------------------------------------------------------

    def bindings(
        self,
        schema: QiecRelationSchema,
        env: Mapping[str, Value],
        axes: Mapping[str, Axis],
    ) -> Iterator[tuple[dict[str, Value], dict[str, Axis]]]:
        domains: list[tuple[QiecRelationBinder, Axis, tuple[Value, ...]]] = []
        for binder in schema.binders:
            if binder.name in env or any(
                binder.name == other.name for other, _, _ in domains
            ):
                raise RelationExpansionError(
                    f"{binder.name!r} is already bound by an enclosing schema",
                    binder.line,
                    binder.col,
                )
            axis, values = self.domain(binder)
            domains.append((binder, axis, values))
        inner = {**axes, **{binder.name: axis for binder, axis, _ in domains}}
        for values in product(*(values for _, _, values in domains)):
            local = dict(env)
            local.update(
                (binder.name, value)
                for (binder, _, _), value in zip(domains, values, strict=True)
            )
            if schema.guard is None or self.holds(schema.guard, local, inner):
                yield local, inner

    def item(
        self,
        item: QiecRelationItem,
        env: Mapping[str, Value],
        axes: Mapping[str, Axis],
    ) -> None:
        if isinstance(item, QiecRelationArc):
            where = (item.line, item.col)
            if len(item.labels) != len(self.declaration.tapes):
                raise RelationExpansionError(
                    f"arc has {len(item.labels)} label(s) and relation "
                    f"{self.declaration.name!r} has {len(self.declaration.tapes)} tape(s)",
                    *where,
                )
            self.arcs.append(
                RelationArc(
                    source=self.state(item.source, env, where, axes),
                    target=self.state(item.target, env, where, axes),
                    labels=tuple(
                        self.label(tape, term, env, where, axes)
                        for tape, term in enumerate(item.labels)
                    ),
                    slot=self.weight(item.weight, env, where, axes),
                )
            )
            return
        if isinstance(item, QiecRelationMark):
            where = (item.line, item.col)
            marks = self.initial if item.boundary == "initial" else self.final
            marks.append(
                RelationMark(
                    state=self.state(item.state, env, where, axes),
                    slot=self.weight(item.weight, env, where, axes),
                )
            )
            return
        if isinstance(item, QiecRelationSchema):
            for local, inner in self.bindings(item, env, axes):
                for entry in item.body:
                    self.item(entry, local, inner)
            return
        if isinstance(item, QiecRelationTable):
            raise RelationExpansionError(
                f'an {item.form} clause reads a file; write `from "PATH"` after '
                "the relation's options",
                item.line,
                item.col,
            )
        raise AssertionError(f"unexpected relation entry {type(item).__name__}")


def _layout(field: WeightField) -> str:
    if not field.axes:
        return "a scalar"
    return "indexed by " + ", ".join(axis.label for axis in field.axes)


def expand_relation(
    declaration: QiecRelationDecl,
    objects: Mapping[str, Symbols],
    alphabets: tuple[Symbols | None, ...],
    call: GuardCall | None = None,
) -> ExpandedRelation:
    """Expand a hand-written relation declaration.

    Parameters
    ----------
    declaration : QiecRelationDecl
        The declaration.
    objects : Mapping[str, tuple of str]
        The symbols of every enumerated object of the module, by name.
    alphabets : tuple
        The symbol names of each tape's alphabet, or None for a numbered
        alphabet.
    call : GuardCall or None
        Evaluate a checked computation on bound schema values.

    Returns
    -------
    ExpandedRelation
        The arcs, marks, and weight slots in expansion order.

    Raises
    ------
    RelationExpansionError
        Located at the entry that does not expand.
    """
    builder = _Builder(declaration, objects, alphabets, call)
    for item in declaration.body:
        if isinstance(item, QiecRelationStates):
            builder.declare_states(item)
    if declaration.n_states is None and not builder.state_names:
        raise RelationExpansionError(
            f"relation {declaration.name!r} declares no states; declare them "
            "with `state NAME` or number them with states=N in its header"
        )
    for item in declaration.body:
        builder.declare_weights(item, {})
        if not isinstance(item, QiecRelationStates):
            builder.item(item, {}, {})
    n_states = declaration.n_states
    if n_states is None:
        n_states = len(builder.state_names)
        names = tuple(builder.state_names)
    else:
        names = tuple(map(str, range(n_states)))
    return ExpandedRelation(
        n_states=n_states,
        state_names=names,
        arcs=tuple(builder.arcs),
        initial=tuple(builder.initial),
        final=tuple(builder.final),
        slots=dict(builder.slots),
        fields=dict(builder.fields),
    )


__all__ = [
    "Axis",
    "ExpandedRelation",
    "RelationArc",
    "RelationExpansionError",
    "RelationMark",
    "WeightField",
    "WeightSlot",
    "constant_slot",
    "expand_relation",
]
