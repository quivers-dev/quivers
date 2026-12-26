"""Check the state, label, and weight types of an unspecialized relation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, NoReturn

from quivers.core.algebras import LOG_PROB, MARKOV
from quivers.dsl._relation_calls import schema_callee
from quivers.dsl._relation_expansion import RelationExpansionError
from quivers.dsl._symbol_families import enumerated_object, symbol_family
from quivers.dsl.ast_nodes import (
    ObjectDecl,
    QiecRelationArc,
    QiecRelationBinder,
    QiecRelationDecl,
    QiecRelationDomain,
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
    QiecRelationTerm,
    QiecRelationWeight,
    QiecTypeName,
    TypeAbstractAlphabet,
    TypeEnumSet,
)
from quivers.qiec._relation_operations import _RelationInterface
from quivers.qiec.axes import axis_extent
from quivers.qiec.canonical import LOG_WEIGHT, tensor_type
from quivers.qiec.kinds import NAT
from quivers.qiec.types import (
    REAL,
    IndexLiteral,
    IndexTerm,
    RecordType,
    RowField,
    TypeApplication,
    TypeExpr,
    TypeRow,
)

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


class _ComputedInteger:
    """An integer whose bounds are checked once the alphabet is concrete."""


type _Domain = str | range | QiecRelationDomain
type _Term = str | int | QiecRelationDomain | _ComputedInteger | tuple[str, ...]


class _SchemaChecker:
    """Check each schema using its binders' domains before any enumeration."""

    def __init__(self, elaborator: _Elaborator, declaration: QiecRelationDecl) -> None:
        self.elaborator = elaborator
        self.declaration = declaration
        self.tapes = tuple(
            self.alphabet(tape.alphabet, declaration) for tape in declaration.tapes
        )
        self.alphabets = {
            name: statement.init
            for statement in elaborator.source.syntax.statements
            if isinstance(statement, ObjectDecl)
            and isinstance(statement.init, TypeEnumSet | TypeAbstractAlphabet)
            for name in statement.names
        }
        self.states: dict[str, tuple[_Domain, ...]] = {}
        self.fields: dict[str, TypeExpr] = {}
        self.weight_domains: dict[str, tuple[_Domain, ...]] = {}

    @staticmethod
    def fail(where: object, message: str) -> NoReturn:
        raise RelationExpansionError(
            message, getattr(where, "line", 0), getattr(where, "col", 0)
        )

    def alphabet(self, name: str, where: object) -> str:
        root = enumerated_object(self.elaborator, name)
        if root is None:
            raise RelationExpansionError(
                f"{name!r} is not an enumerated alphabet",
                getattr(where, "line", 0),
                getattr(where, "col", 0),
            )
        return root

    def domain(self, binder: QiecRelationBinder) -> _Domain:
        domain = binder.domain
        if domain.object is not None:
            root = self.alphabet(domain.object, binder)
            if domain.width is not None:
                return domain.with_(object=root)
            return root
        if domain.low > domain.high:
            self.fail(binder, f"range of {binder.name!r} has its lower bound last")
        return range(domain.low, domain.high)

    def term(
        self, term: QiecRelationTerm, env: Mapping[str, _Domain], where: object
    ) -> _Term:
        if term.form == "eps":
            self.fail(where, "eps is not a value here")
        if term.form == "integer":
            return term.value
        if term.form == "component":
            vector = env.get(term.name)
            index = self.term(term.arguments[0], env, where)
            if not isinstance(vector, QiecRelationDomain) or not self.numeric(index):
                self.fail(
                    where, f"expected a vector and an integer index for {term.name!r}"
                )
            if (
                isinstance(index, int)
                and isinstance(vector.width, int)
                and not 0 <= index < vector.width
            ):
                self.fail(where, f"invalid vector index {term.name}[{index}]")
            return QiecRelationDomain(object=vector.object)
        if term.form in ("call", "binary", "vector"):
            args = tuple(self.term(arg, env, where) for arg in term.arguments)
            if term.form == "vector":
                elements: list[str] = []
                for arg in args:
                    if not isinstance(arg, str):
                        self.fail(where, "a literal vector needs alphabet symbols")
                    elements.append(arg)
                return tuple(elements)
            if term.form == "binary" or term.name == "pow":
                if len(args) != 2 or not all(self.numeric(x) for x in args):
                    self.fail(where, f"{term.name} requires two integers")
                return _ComputedInteger()
            if term.name == "int":
                if len(args) != 1:
                    self.fail(where, "int requires a bound symbol or integer")
                return _ComputedInteger()
            if term.name in ("distinct", "contains", "snoc", "remove_at"):
                if (
                    not args
                    or not isinstance(args[0], QiecRelationDomain)
                    or not isinstance(args[0].width, int)
                ):
                    self.fail(where, f"{term.name} requires a bound vector")
                vector = args[0]
                width = vector.width
                assert isinstance(width, int)
                if len(args) != (1 if term.name == "distinct" else 2):
                    self.fail(where, f"wrong number of arguments to {term.name}")
                if term.name == "remove_at":
                    if not self.numeric(args[1]) or width < 1:
                        self.fail(
                            where, "remove_at needs a nonempty vector and an integer"
                        )
                    return vector.with_(width=width - 1)
                if term.name in ("snoc", "contains") and self.numeric(args[1]):
                    self.fail(where, f"{term.name} takes a vector and a symbol")
                if term.name == "snoc":
                    return vector.with_(width=width + 1)
                return _ComputedInteger()
            try:
                callee = schema_callee(
                    self.elaborator.source.syntax, term.name, len(args)
                )
            except ValueError as error:
                self.fail(where, str(error))
            result = callee.result_type
            if not isinstance(result, QiecTypeName):
                self.fail(where, f"{term.name} must return an integer or a symbol")
            if result.name in ("Int", "Bool"):
                return _ComputedInteger()
            return QiecRelationDomain(object=self.alphabet(result.name, where))
        bound = env.get(term.name) if term.form == "name" else None
        if isinstance(bound, range):
            return QiecRelationDomain(
                low=bound.start + term.value, high=bound.stop + term.value
            )
        if term.value:
            self.fail(where, f"only an integer variable takes an offset: {term.name!r}")
        if isinstance(bound, str):
            return QiecRelationDomain(object=bound)
        if isinstance(bound, QiecRelationDomain):
            return bound
        return term.name

    def numeric(self, term: _Term) -> bool:
        return isinstance(term, int | _ComputedInteger) or (
            isinstance(term, QiecRelationDomain) and term.object is None
        )

    def within(self, value: _Term, domain: _Domain) -> bool:
        if isinstance(domain, QiecRelationDomain):
            if isinstance(value, tuple) and domain.object is not None:
                return len(value) == domain.width and all(
                    self.within(x, domain.object) for x in value
                )
            return (
                isinstance(value, QiecRelationDomain)
                and value.object == domain.object
                and value.width == domain.width
            )
        if (
            isinstance(value, tuple)
            or isinstance(value, QiecRelationDomain)
            and value.width is not None
        ):
            return False
        if isinstance(value, _ComputedInteger):
            return isinstance(domain, range)
        if isinstance(domain, range):
            if isinstance(value, int):
                return value in domain
            if isinstance(value, QiecRelationDomain) and value.object is None:
                return value.low >= domain.start and value.high <= domain.stop
            return False
        symbols = self.alphabets[domain]
        if isinstance(value, QiecRelationDomain) and value.object == domain:
            return True
        if isinstance(symbols, TypeAbstractAlphabet):
            return False
        if isinstance(value, QiecRelationDomain):
            if value.object is None:
                return value.low >= 0 and value.high <= len(symbols.elements)
            other = self.alphabets[value.object]
            return isinstance(other, TypeEnumSet) and set(other.elements) <= set(
                symbols.elements
            )
        if isinstance(value, int):
            return 0 <= value < len(symbols.elements)
        return value in symbols.elements

    def guard(self, guard: QiecRelationGuard, env: Mapping[str, _Domain]) -> None:
        if isinstance(guard, QiecRelationGuardAny | QiecRelationGuardAll):
            self.guard(guard.left, env)
            self.guard(guard.right, env)
        elif isinstance(guard, QiecRelationGuardNot):
            self.guard(guard.operand, env)
        elif isinstance(guard, QiecRelationGuardMember):
            self.alphabet(guard.object, guard)
            if self.numeric(self.term(guard.element, env, guard)):
                self.fail(guard, "alphabet membership tests a symbol, not an integer")
        else:
            assert isinstance(guard, QiecRelationGuardCompare)
            left = self.numeric(self.term(guard.left, env, guard))
            right = self.numeric(self.term(guard.right, env, guard))
            if left != right:
                self.fail(guard, f"{guard.operator} compares a symbol with an integer")
            if not left and guard.operator not in ("==", "!="):
                self.fail(
                    guard,
                    f"{guard.operator} orders integers; symbols compare with == and !=",
                )

    def state(
        self, ref: QiecRelationStateRef, env: Mapping[str, _Domain], where: object
    ) -> None:
        count = self.declaration.n_states
        if ref.number is not None:
            if count is None or not 0 <= ref.number < count:
                self.fail(where, f"unknown numbered state {ref.number}")
            return
        domains = self.states.get(ref.name)
        if domains is None:
            self.fail(where, f"unknown named state {ref.name!r}")
        if len(ref.indices) != len(domains):
            self.fail(where, f"state {ref.name!r} takes {len(domains)} indices")
        for term, domain in zip(ref.indices, domains):
            if not self.within(self.term(term, env, where), domain):
                self.fail(
                    where, f"an index of state {ref.name!r} is outside {domain!r}"
                )

    def dimension(self, domain: _Domain) -> IndexTerm:
        if isinstance(domain, range):
            return IndexLiteral(value=len(domain), sort=NAT)
        if isinstance(domain, QiecRelationDomain):
            self.fail(
                self.declaration, "a vector-indexed weight needs a concrete alphabet"
            )
        family = symbol_family(self.elaborator, domain)
        assert family is not None
        type_ = TypeApplication(constructor=family.type_constructor)
        return axis_extent(type_, self.elaborator.registry).with_(label=domain)

    def weight(
        self, weight: QiecRelationWeight, env: Mapping[str, _Domain], where: object
    ) -> None:
        if weight.constant is not None:
            value = float(weight.constant)
            if not math.isfinite(value):
                self.fail(where, f"constant weight {weight.constant} is not finite")
            if self.declaration.algebra == "markov" and value < 0:
                self.fail(where, "a Markov weight is a nonnegative real")
            return
        domains: list[_Domain] = []
        for term in weight.indices:
            if term.form != "name" or term.value or term.name not in env:
                self.fail(
                    where, f"each index of weight {weight.name!r} is a schema variable"
                )
            domains.append(env[term.name])
        carrier = REAL if self.declaration.algebra == "markov" else LOG_WEIGHT
        axes = tuple(domains)
        if self.weight_domains.setdefault(weight.name, axes) != axes:
            self.fail(where, f"weight {weight.name!r} has incompatible index domains")
        dimensions = tuple(self.dimension(axis) for axis in axes)
        self.fields[weight.name] = tensor_type(carrier, dimensions) if axes else carrier

    def entry(self, item: QiecRelationItem, env: Mapping[str, _Domain]) -> None:
        if isinstance(item, QiecRelationArc):
            self.state(item.source, env, item)
            self.state(item.target, env, item)
            if len(item.labels) != len(self.tapes):
                self.fail(item, f"arc takes {len(self.tapes)} tape labels")
            for label, tape in zip(item.labels, self.tapes):
                if label.form != "eps" and not self.within(
                    self.term(label, env, item), tape
                ):
                    self.fail(item, f"label must be a symbol of tape alphabet {tape!r}")
            self.weight(item.weight, env, item)
        elif isinstance(item, QiecRelationMark):
            self.state(item.state, env, item)
            self.weight(item.weight, env, item)
        elif isinstance(item, QiecRelationSchema):
            local = dict(env)
            for binder in item.binders:
                if binder.name in local:
                    self.fail(binder, f"{binder.name!r} is already a schema variable")
                local[binder.name] = self.domain(binder)
            if item.guard is not None:
                self.guard(item.guard, local)
            for entry in item.body:
                self.entry(entry, local)
        else:
            self.fail(item, "this relation entry cannot use an abstract alphabet")

    def check(self) -> tuple[_RelationInterface[str], RecordType]:
        declaration = self.declaration
        directions = tuple(tape.direction for tape in declaration.tapes)
        inputs = directions.count("input")
        if not directions or directions != ("input",) * inputs + ("output",) * (
            len(directions) - inputs
        ):
            self.fail(declaration, "input relation tapes must precede output tapes")
        if declaration.source is not None:
            self.fail(declaration, "a file relation needs concrete tape alphabets")
        for item in declaration.body:
            if not isinstance(item, QiecRelationStates):
                continue
            if declaration.n_states is not None:
                self.fail(
                    item, "a relation with numbered states declares no named states"
                )
            for name, binders in zip(item.names, item.binders, strict=True):
                if name in self.states:
                    self.fail(item, f"state {name!r} is declared twice")
                if len({binder.name for binder in binders}) != len(binders):
                    self.fail(item, f"state family {name!r} binds a name twice")
                self.states[name] = tuple(self.domain(binder) for binder in binders)
        if not self.states and (declaration.n_states or 0) < 1:
            self.fail(declaration, "the relation declares no states")
        for item in declaration.body:
            if not isinstance(item, QiecRelationStates):
                self.entry(item, {})
        algebra = MARKOV if declaration.algebra == "markov" else LOG_PROB
        return _RelationInterface(self.tapes, inputs, algebra), RecordType(
            row=TypeRow(
                fields=tuple(
                    RowField(label=name, type=field)
                    for name, field in self.fields.items()
                )
            )
        )


def check_abstract_primitive(
    elaborator: _Elaborator, declaration: QiecRelationDecl
) -> tuple[_RelationInterface[str], RecordType]:
    """Return the primitive's interface after checking its schemas symbolically."""
    return _SchemaChecker(elaborator, declaration).check()
