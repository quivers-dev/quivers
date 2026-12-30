"""Elaborate authored sparse topology without binding runtime weights."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field as dataclass_field
from functools import cache
from graphlib import CycleError
import re
from typing import Literal, cast

import didactic.api as dx
from didactic.types._typing import FieldValue

from quivers.core.algebras import LOG_PROB, MARKOV
from quivers.core.objects import FinSet, StringSet
from quivers.core.relations import Arc, Boundary, RelationTopology
from quivers.dsl.ast_nodes import (
    Module,
    QiecRelationBinder,
    QiecRelationDomain,
    QiecRelationTerm,
    QiecRelationComposeDecl,
    QiecRelationDecl,
    QiecRelationTransformDecl,
)
from quivers.dsl.ast_nodes.declarations import ObjectDecl, TypeEnumSet, TypeFromExpr
from quivers.dsl.ast_nodes.objects import DiscreteConstructor, TypeName
from quivers.dsl._relation_calls import SchemaCalls
from quivers.dsl._relation_expansion import (
    ExpandedRelation,
    RelationExpansionError,
    WeightField,
    WeightSlot,
    expand_relation,
)
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec._relation_layout import relation_layout
from quivers.qiec._relation_operations import _UnaryOperation
from quivers.qiec.contracts import ParameterId
from quivers.qiec.relation_cascades import RelationCascadeSpec, RelationCascadeStep
from quivers.qiec.relation_composition import ComposedRelationSpec
from quivers.qiec.relation_transforms import (
    BinaryRelationTransformSpec,
    UnaryRelationTransformSpec,
)
from quivers.qiec.relations import RationalRelationSpec


type AuthoredRelationSpec = (
    RationalRelationSpec
    | ComposedRelationSpec
    | UnaryRelationTransformSpec
    | BinaryRelationTransformSpec
    | RelationCascadeSpec
)
type _Declaration = (
    QiecRelationDecl | QiecRelationComposeDecl | QiecRelationTransformDecl
)


def _with_lifted(statements: Iterable[object]) -> Iterator[object]:
    # the recipes a declaration lifts from its operands come before it, so
    # each name is declared before it is read
    for statement in statements:
        if isinstance(statement, QiecRelationComposeDecl | QiecRelationTransformDecl):
            yield from statement.nested
        yield statement


def relation_declarations(
    statements: Iterable[object], *, lifted: bool = True
) -> dict[str, _Declaration]:
    """The relation declarations of a module by name.

    Parameters
    ----------
    statements : Iterable[object]
        The module's statements.
    lifted : bool
        Whether to include the recipes lifted from nested operands
        (``R/k``), which only their declaration reaches.

    Returns
    -------
    dict[str, _Declaration]
        Every primitive, composition, and transformation, in source order
        with each declaration's lifted recipes before it.
    """
    return {
        statement.name: statement
        for statement in (_with_lifted(statements) if lifted else statements)
        if isinstance(
            statement,
            QiecRelationDecl | QiecRelationComposeDecl | QiecRelationTransformDecl,
        )
    }


def specialize_relations(syntax: Module, file_path: str = "<source>") -> Module:
    """Instantiate static relation families before any topology is elaborated.

    Families themselves do not introduce states or weight slots. The
    substituted body is an ordinary declaration, so both abstract-module
    checking and concrete expansion see the same tapes, binders and arcs.

    Parameters
    ----------
    syntax : Module
        The flattened program.
    file_path : str
        The file to name in a diagnostic.

    Returns
    -------
    Module
        The program with each application replaced by its instance.

    Raises
    ------
    QiecDiagnosticError
        For an unknown family, nonliteral application, or unresolved bound.
    """
    if not any(
        isinstance(x, QiecRelationDecl) and (x.template or x.parameters)
        for x in syntax.statements
    ):
        return syntax

    def error(decl: QiecRelationDecl, message: str) -> QiecDiagnosticError:
        return QiecDiagnosticError(
            message,
            code="qiec-relation-declaration",
            file=file_path,
            line=decl.line,
            column=decl.col,
        )

    families: dict[str, QiecRelationDecl] = {}
    seen: set[str] = set()
    results = []
    for decl in syntax.statements:
        if not isinstance(decl, QiecRelationDecl):
            results.append(decl)
            continue
        if decl.name in seen:
            raise error(decl, f"duplicate authored relation {decl.name!r}")
        seen.add(decl.name)
        if decl.parameters:
            families[decl.name] = decl
        elif decl.template is None:
            results.append(decl)
        else:
            family = families.get(decl.template)
            if family is None:
                raise error(decl, f"unknown relation family {decl.template!r}")
            if len(decl.actuals) != len(family.parameters):
                raise error(
                    decl,
                    f"relation {family.name!r} takes {len(family.parameters)} static argument(s)",
                )
            sizes: dict[str, int] = {}
            for param, actual in zip(family.parameters, decl.actuals, strict=True):
                if not isinstance(actual, int):
                    raise error(
                        decl,
                        f"relation {family.name!r} requires a literal Nat for {param!r}, got {actual!r}",
                    )
                sizes[param] = actual
            try:
                body = _substitute_relation(family.body, sizes)
            except ValueError as exc:
                raise error(decl, str(exc)) from exc
            results.append(
                family.with_(
                    name=decl.name,
                    parameters=(),
                    body=body,
                    line=decl.line,
                    col=decl.col,
                    docs=decl.docs,
                )
            )
    return syntax.with_(statements=tuple(results))


def _substitute_relation(node: FieldValue, sizes: dict[str, int]) -> FieldValue:
    """Replace only static occurrences, leaving labels and field names alone."""
    if isinstance(node, QiecRelationBinder) and node.name in sizes:
        raise ValueError(f"relation binder {node.name!r} shadows its static parameter")
    if isinstance(node, QiecRelationDomain):

        def bound(key: str | None, default: int) -> int:
            if key is None:
                return default
            if key not in sizes:
                raise ValueError(f"unknown static relation bound {key!r}")
            return sizes[key]

        return node.with_(
            lower=None,
            upper=None,
            low=bound(node.lower, node.low),
            high=bound(node.upper, node.high),
            width=bound(node.width, 0) if isinstance(node.width, str) else node.width,
        )
    if (
        isinstance(node, QiecRelationTerm)
        and node.form == "name"
        and node.name in sizes
    ):
        return QiecRelationTerm(form="integer", value=sizes[node.name] + node.value)
    if isinstance(node, tuple):
        return tuple(_substitute_relation(x, sizes) for x in node)
    if isinstance(node, dx.Model):
        return node.with_(
            **{
                field: _substitute_relation(getattr(node, field), sizes)
                for field in type(node).__field_specs__
            }
        )
    return node


def _alphabet(
    name: str, objects: dict[str, ObjectDecl]
) -> tuple[FinSet, tuple[str, ...] | None]:
    visited: set[str] = set()
    original = name
    while name in objects and name not in visited:
        visited.add(name)
        init = objects[name].init
        if isinstance(init, TypeEnumSet):
            symbols = init.elements
            if len(set(symbols)) != len(symbols):
                repeated = next(item for item in symbols if symbols.count(item) > 1)
                raise ValueError(
                    f"relation alphabet {name!r} repeats a symbol: {repeated!r}"
                )
            for symbol in symbols:
                if not symbol or any(character.isspace() for character in symbol):
                    raise ValueError(
                        f"relation alphabet {name!r} has the symbol {symbol!r}; a "
                        "symbol is nonempty and has no whitespace, since words "
                        "separate symbols by spaces"
                    )
            return FinSet(name=name, cardinality=len(symbols)), symbols
        if not isinstance(init, TypeFromExpr):
            break
        expr = init.expr
        if isinstance(expr, TypeName):
            if expr.name.isdecimal():
                return FinSet(name=name, cardinality=int(expr.name)), None
            name = expr.name
            continue
        if (
            isinstance(expr, DiscreteConstructor)
            and expr.constructor == "FinSet"
            and not expr.kwargs
            and len(expr.args) == 1
            and expr.args[0].isdecimal()
        ):
            return FinSet(name=name, cardinality=int(expr.args[0])), None
        break
    raise ValueError(f"relation tape {original!r} requires a declared finite alphabet")


def symbol_alphabets(syntax: Module) -> dict[str, tuple[str, ...]]:
    """Read the symbol names of every enumerated object, by object name.

    Parameters
    ----------
    syntax : Module
        The parsed module.

    Returns
    -------
    dict[str, tuple[str, ...]]
        The symbols of each enumerated object, in declaration order, which
        is the order of their arc labels.
    """
    return {
        name: statement.init.elements
        for statement in syntax.statements
        if isinstance(statement, ObjectDecl) and isinstance(statement.init, TypeEnumSet)
        for name in statement.names
    }


def _expansion(
    declaration: QiecRelationDecl,
    objects: dict[str, ObjectDecl],
    symbols: dict[str, tuple[str, ...]],
    file_path: str,
    read_tables: bool,
    calls: SchemaCalls,
) -> ExpandedRelation:
    count = sum(tape.direction == "input" for tape in declaration.tapes)
    order = tuple(tape.direction for tape in declaration.tapes)
    if order != ("input",) * count + ("output",) * (len(order) - count):
        raise ValueError("input relation tapes must precede output tapes")
    alphabets = tuple(
        _alphabet(tape.alphabet, objects)[1] for tape in declaration.tapes
    )
    if declaration.source is not None:
        from quivers.dsl._relation_tables import expand_table, table_layout

        if not read_tables:
            return table_layout(declaration)
        return expand_table(declaration, alphabets, file_path)
    calls.validate(declaration)
    return expand_relation(declaration, symbols, alphabets, calls)


def _specification(
    declaration: QiecRelationDecl,
    expanded: ExpandedRelation,
    objects: dict[str, ObjectDecl],
    module_name: str,
) -> RationalRelationSpec:
    tapes = tuple(
        StringSet(alphabet=_alphabet(tape.alphabet, objects)[0])
        for tape in declaration.tapes
    )
    count = sum(tape.direction == "input" for tape in declaration.tapes)
    slots = expanded.slot_order
    positions = {name: index for index, name in enumerate(slots)}
    topology = RelationTopology(
        tapes=tapes,
        input_tapes=count,
        n_states=expanded.n_states,
        arcs=tuple(
            Arc(
                source=arc.source,
                target=arc.target,
                labels=arc.labels,
                weight=positions[arc.slot],
            )
            for arc in expanded.arcs
        ),
        initial=tuple(
            Boundary(state=mark.state, weight=positions[mark.slot])
            for mark in expanded.initial
        ),
        final=tuple(
            Boundary(state=mark.state, weight=positions[mark.slot])
            for mark in expanded.final
        ),
        weight_names=slots,
    )
    algebra = MARKOV if declaration.algebra == "markov" else LOG_PROB
    identities = tuple(
        _slot_identity(module_name, expanded.slots.get(name), name) for name in slots
    )
    # a constant is held by the specification itself, so it is not a field
    # of the weights record any query takes
    constants = tuple(
        float(slot.constant)
        if (slot := expanded.slots.get(name)) is not None and slot.constant is not None
        else None
        for name in slots
    )
    return RationalRelationSpec.of(topology, algebra, identities, constants)


def _slot_identity(module_name: str, slot: WeightSlot | None, name: str) -> ParameterId:
    # a scalar weight keeps the identity it has always had; an entry of an
    # indexed weight is named by its entry; a constant is shared by value
    if slot is not None and slot.constant is not None:
        return ParameterId.owned(module_name, name, "relation_constant", name)
    return ParameterId.owned(module_name, name, "relation_weights", name)


def _transform_spec(
    declaration: QiecRelationTransformDecl,
    source: RationalRelationSpec,
    other: RationalRelationSpec | None,
) -> UnaryRelationTransformSpec | BinaryRelationTransformSpec:
    if other is None:
        return UnaryRelationTransformSpec(
            source=source,
            operation=cast(_UnaryOperation, declaration.operation),
            positions=declaration.positions,
            word=declaration.word,
        )
    return BinaryRelationTransformSpec(
        left=source,
        right=other,
        operation=cast(
            Literal["union", "concatenate", "intersect", "join"], declaration.operation
        ),
        shared_tapes=(
            cast(tuple[int, int], declaration.positions)
            if declaration.operation == "join"
            else None
        ),
        keep_shared=declaration.keep_shared,
    )


def _operands(declaration: _Declaration) -> tuple[str, ...]:
    if isinstance(declaration, QiecRelationDecl):
        return ()
    if isinstance(declaration, QiecRelationComposeDecl):
        return declaration.left, declaration.right
    if declaration.other is None:
        return (declaration.source,)
    return declaration.source, declaration.other


type _ScopedRelation = tuple[str, tuple[str, ...]]


def _scoped_relation(
    name: str, scope: tuple[str, ...], declarations: Mapping[str, _Declaration]
) -> _ScopedRelation:
    """Read an instance as its source under an extended weight scope."""
    while isinstance(declaration := declarations[name], QiecRelationTransformDecl):
        if declaration.operation != "instantiate":
            break

        assert declaration.namespace is not None
        scope = (*scope, declaration.namespace)
        name = declaration.source

    return name, scope


def _scoped_operands(
    declaration: _Declaration,
    scope: tuple[str, ...],
    declarations: Mapping[str, _Declaration],
) -> tuple[_ScopedRelation, ...]:
    """Resolve each operand in the same weight scope as the operation."""
    return tuple(
        _scoped_relation(operand, scope, declarations)
        for operand in _operands(declaration)
    )


def _weight_namespace(declaration: QiecRelationTransformDecl) -> str:
    """Read the single-identifier scope an instantiation declares."""
    namespace = declaration.namespace
    if namespace is None or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", namespace):
        raise ValueError(f"weight namespace {namespace!r} requires a single identifier")
    return namespace


def _scoped_field(name: str, scope: tuple[str, ...]) -> str:
    """The name of a live weight field and its entries under a scope."""
    return "_".join((*scope, name))


def _register_weight_origin(
    origins: dict[str, tuple[str, ...]], label: str, origin: tuple[str, ...]
) -> None:
    """Require every flattened field label to denote one original weight."""
    previous = origins.setdefault(label, origin)
    if previous != origin:
        raise ValueError(
            f"weight namespace collision for {label!r}: "
            f"{'.'.join(origin)!r} and {'.'.join(previous)!r}"
        )


def _scoped_slot(slot: WeightSlot, scope: tuple[str, ...]) -> WeightSlot:
    """Rename a live slot's name and field, keeping its entry and axis order."""
    if slot.field is None or not scope:
        return slot

    return slot.with_(
        name=_scoped_field(slot.name, scope),
        field=_scoped_field(slot.field, scope),
    )


def _cascade(
    root: str,
    declarations: Mapping[str, _Declaration],
    primitive: Callable[[str, tuple[str, ...]], RationalRelationSpec],
) -> RelationCascadeSpec:
    # postorder following ordered operands makes the reachable wire independent
    # of unrelated declarations and of source order for forward references
    pending = [(_scoped_relation(root, (), declarations), False)]
    indices: dict[_ScopedRelation, int] = {}
    steps = []
    while pending:
        key, expanded = pending.pop()
        if key in indices:
            continue

        name, scope = key
        declaration = declarations[name]
        inputs = _scoped_operands(declaration, scope, declarations)
        if not expanded:
            pending.append((key, True))
            pending.extend((item, False) for item in reversed(inputs))
            continue

        indices[key] = len(steps)
        operands = tuple(indices[item] for item in inputs)
        step_name = "/".join((name, "weights", *scope)) if scope else name
        if isinstance(declaration, QiecRelationDecl):
            step = RelationCascadeStep(name=step_name, primitive=primitive(name, scope))
        elif isinstance(declaration, QiecRelationComposeDecl):
            step = RelationCascadeStep(
                name=step_name, operation="compose", operands=operands
            )
        else:
            assert declaration.operation != "instantiate"
            step = RelationCascadeStep(
                name=step_name,
                operation=declaration.operation,
                operands=operands,
                positions=declaration.positions,
                word=declaration.word,
                keep_shared=declaration.keep_shared,
            )

        steps.append(step)

    return RelationCascadeSpec(steps=tuple(steps))


def _layout_text(field: WeightField) -> str:
    if not field.axes:
        return "a scalar"
    return "indexed by " + ", ".join(axis.label for axis in field.axes)


def _cause(error: TypeError | ValueError | dx.ValidationError) -> str:
    """The reason a relation specification was refused.

    Parameters
    ----------
    error : TypeError | ValueError | dx.ValidationError
        The refusal. A validation error reports each failed check of the
        specification it could not build.

    Returns
    -------
    str
        The failed checks' own messages, each prefixed by the field it
        concerns when it concerns one, one per line.
    """
    if not isinstance(error, dx.ValidationError):
        return str(error)
    return "\n".join(
        f"{'.'.join(str(part) for part in entry.loc)}: {entry.msg}"
        if entry.loc
        else entry.msg
        for entry in error.entries
    )


def dependencies_first(
    dependencies: Mapping[str, tuple[str, ...]],
) -> tuple[str, ...]:
    """The relations in source order, each after the operands it reaches.

    A relation is built once its operands are, and otherwise in the order
    it is declared, so the first refusal is the earliest declaration whose
    own construction fails.

    Parameters
    ----------
    dependencies : Mapping[str, tuple[str, ...]]
        Each relation's operands, in source order; every operand is a key.

    Returns
    -------
    tuple[str, ...]
        Every relation once.

    Raises
    ------
    CycleError
        If a relation reaches itself; its second argument is the cycle.
    """
    order: dict[str, None] = {}
    active: list[str] = []

    def visit(name: str) -> None:
        if name in order:
            return
        if name in active:
            cycle = [*active[active.index(name) :], name]
            raise CycleError("cyclic authored relation", cycle)
        active.append(name)
        for operand in dependencies[name]:
            visit(operand)
        active.pop()
        order[name] = None

    for name in dependencies:
        visit(name)
    return tuple(order)


def authored_relation_specs(
    syntax: Module,
    module_name: str,
    file_path: str,
    expansions: dict[str, ExpandedRelation] | None = None,
    read_tables: bool = True,
    refused: dict[str, QiecDiagnosticError] | None = None,
) -> dict[str, AuthoredRelationSpec]:
    """Build checked primitive and derived relation specifications from source.

    A relation whose own construction fails is refused; one that reaches a
    refused relation is not built, since its operand's refusal is the
    cause. Of several refusals the earliest declaration's is the one
    reported.

    Parameters
    ----------
    syntax : Module
        The parsed module.
    module_name : str
        The module's name, which weight identities derive from.
    file_path : str
        The module's file, for diagnostics and for the tables of
        table-backed relations, which are read relative to it.
    expansions : dict or None
        When given, receives each primitive relation's expansion by name.
    read_tables : bool
        Whether to read the files of table-backed relations. Tooling that
        needs only each relation's tapes passes False, which gives a
        table-backed relation its declared tapes and no arcs.
    refused : dict or None
        When given, receives each refused relation's diagnostic by name, in
        declaration order, in place of raising the first; the relations
        built are returned.

    Returns
    -------
    dict
        Each relation's specification, in declaration order; without
        ``refused``, every relation's.

    Raises
    ------
    QiecDiagnosticError
        For a duplicate, unknown, or cyclic relation, and, without
        ``refused``, the earliest declaration's refusal.
    """
    syntax = specialize_relations(syntax, file_path)
    if expansions is None:
        expansions = {}
    objects = {
        name: statement
        for statement in syntax.statements
        if isinstance(statement, ObjectDecl)
        for name in statement.names
    }

    def diagnostic(declaration: _Declaration, message: str) -> QiecDiagnosticError:
        return QiecDiagnosticError(
            message,
            code="qiec-relation-declaration",
            file=file_path,
            line=declaration.line,
            column=declaration.col,
        )

    declarations: dict[str, _Declaration] = {}
    lifted = set(relation_declarations(syntax.statements)) - set(
        relation_declarations(syntax.statements, lifted=False)
    )
    primitive: dict[str, RationalRelationSpec] = {}
    found: dict[str, QiecDiagnosticError] = {}
    symbols = symbol_alphabets(syntax)
    layouts: dict[str, tuple[str, WeightField]] = {}
    calls = SchemaCalls(syntax, file_path)
    for declaration in _with_lifted(syntax.statements):
        if isinstance(
            declaration,
            QiecRelationDecl | QiecRelationComposeDecl | QiecRelationTransformDecl,
        ):
            if declaration.name in declarations:
                raise diagnostic(
                    declaration, f"duplicate authored relation {declaration.name!r}"
                )
            declarations[declaration.name] = declaration

        if (
            isinstance(declaration, QiecRelationTransformDecl)
            and declaration.operation == "instantiate"
        ):
            try:
                _weight_namespace(declaration)
            except ValueError as error:
                found[declaration.name] = diagnostic(declaration, str(error))
                continue

        if isinstance(declaration, QiecRelationDecl):
            try:
                expanded = _expansion(
                    declaration, objects, symbols, file_path, read_tables, calls
                )
                built = _specification(declaration, expanded, objects, module_name)
            except RelationExpansionError as error:
                found[declaration.name] = QiecDiagnosticError(
                    str(error),
                    code="qiec-relation-declaration",
                    file=file_path,
                    line=error.line or declaration.line,
                    column=error.col if error.line else declaration.col,
                )
                continue
            except (TypeError, ValueError, dx.ValidationError) as error:
                found[declaration.name] = diagnostic(declaration, _cause(error))
                continue
            clash = next(
                (
                    (name, used, layouts[name])
                    for name, used in expanded.fields.items()
                    if name in layouts and not layouts[name][1].same_layout(used)
                ),
                None,
            )
            if clash is not None:
                name, used, (owner, known) = clash
                found[declaration.name] = QiecDiagnosticError(
                    f"weight {name!r} has one layout per module; it is "
                    f"{_layout_text(used)} in relation {declaration.name!r} and "
                    f"{_layout_text(known)} in relation {owner!r}",
                    code="qiec-relation-declaration",
                    file=file_path,
                    line=used.line or declaration.line,
                    column=used.col if used.line else declaration.col,
                )
                continue
            primitive[declaration.name] = built
            expansions[declaration.name] = expanded
            for name, used in expanded.fields.items():
                layouts.setdefault(name, (declaration.name, used))

    dependencies = {
        name: _operands(declaration) for name, declaration in declarations.items()
    }
    for name, operands in dependencies.items():
        for operand in operands:
            if operand not in declarations:
                raise diagnostic(
                    declarations[name], f"unknown authored relation {operand!r}"
                )
    try:
        order = dependencies_first(dependencies)
    except CycleError as error:
        names = tuple(cast(list[str], error.args[1]))
        raise diagnostic(
            declarations[names[0]], f"cyclic authored relation: {' -> '.join(names)}"
        ) from error

    origins = dict[str, tuple[str, ...]]((name, (name,)) for name in layouts)

    @cache
    def scoped_primitive(name: str, scope: tuple[str, ...]) -> RationalRelationSpec:
        leaf = primitive[name]
        if not scope:
            return leaf

        expanded = expansions[name]
        for field in expanded.fields:
            label = _scoped_field(field, scope)
            _register_weight_origin(origins, label, (*scope, field))

        slots = tuple(
            _scoped_slot(expanded.slots[name], scope) for name in leaf.weight_names
        )
        return leaf.with_(
            weight_names=tuple(slot.name for slot in slots),
            weight_parameters=tuple(
                _slot_identity(module_name, slot, slot.name) for slot in slots
            ),
        )

    result: dict[str, AuthoredRelationSpec] = {}
    blocked = set(found)
    for name in order:
        declaration = declarations[name]
        if name in blocked or any(operand in blocked for operand in dependencies[name]):
            blocked.add(name)
            continue
        if isinstance(declaration, QiecRelationDecl):
            result[name] = primitive[name]
            continue
        operands = dependencies[name]
        try:
            if (
                isinstance(declaration, QiecRelationTransformDecl)
                and declaration.operation == "instantiate"
            ) or any(operand not in primitive for operand in operands):
                result[name] = _cascade(name, declarations, scoped_primitive)
                continue
            source = primitive[operands[0]]
            if isinstance(declaration, QiecRelationComposeDecl):
                result[name] = ComposedRelationSpec(
                    left=source, right=primitive[operands[1]]
                )
            else:
                other = primitive[operands[1]] if len(operands) == 2 else None
                result[name] = _transform_spec(declaration, source, other)
        except (TypeError, ValueError, dx.ValidationError) as error:
            found[name] = diagnostic(declaration, _cause(error))
            blocked.add(name)
    written = [(name, found[name]) for name in declarations if name in found]
    if written and refused is None:
        raise written[0][1]
    if refused is not None:
        refused.update(written)
    # a recipe lifted from an operand is reached only through its owner
    return {
        name: result[name]
        for name, declaration in declarations.items()
        if declaration.name not in lifted and name in result
    }


@dataclass(frozen=True)
class TextRelation:
    """A relation whose tapes read and render text, with its weights layout.

    Parameters
    ----------
    declaration : object
        The relation's declaration.
    spec : AuthoredRelationSpec
        Its specification.
    alphabets : tuple of tuple of str
        The symbol names of each tape, in order.
    fields : dict
        Each weights-record field by name, over every primitive relation
        the relation reaches.
    slots : dict
        Each weight slot by name, over the same primitives.
    weight_origins : dict
        The original namespace path and field name for each live field.
    """

    declaration: _Declaration
    spec: AuthoredRelationSpec
    alphabets: tuple[tuple[str, ...], ...]
    fields: Mapping[str, WeightField]
    slots: Mapping[str, WeightSlot]
    weight_origins: Mapping[str, tuple[str, ...]] = dataclass_field(
        default_factory=dict
    )

    @property
    def flat(self) -> bool:
        """Whether every slot is a scalar field of its own name."""
        return set(self.fields) == set(self.slots) and all(
            slot.field == name and not slot.position
            for name, slot in self.slots.items()
        )


def _reached(
    name: str, declarations: Mapping[str, _Declaration]
) -> list[_ScopedRelation]:
    """Read the primitive leaves and their weight scopes in lookup order."""
    pending = [_scoped_relation(name, (), declarations)]
    seen: dict[_ScopedRelation, None] = {}
    leaves = []
    while pending:
        key = pending.pop()
        if key in seen:
            continue

        seen[key] = None
        item, scope = key
        declaration = declarations[item]
        if isinstance(declaration, QiecRelationDecl):
            leaves.append(key)

        pending.extend(_scoped_operands(declaration, scope, declarations))

    return leaves


def text_relations(
    syntax: Module,
    module_name: str,
    file_path: str,
    read_tables: bool = True,
    refused: dict[str, QiecDiagnosticError] | None = None,
) -> dict[str, TextRelation]:
    """Select the relations whose result tapes read and render text.

    A relation qualifies, whether primitive or derived, when every tape
    of its result has an enumerated alphabet.

    Parameters
    ----------
    syntax : Module
        The parsed module.
    module_name : str
        The module's name, which the weight identities derive from.
    file_path : str
        The file diagnostics name, which table-backed relations are read
        relative to.
    read_tables : bool
        Whether to read the files of table-backed relations; see
        `authored_relation_specs`.
    refused : dict or None
        When given, receives each refused relation's diagnostic in place of
        raising the first; see `authored_relation_specs`.

    Returns
    -------
    dict
        Each qualifying relation with its specification, the symbol names
        of each tape, and its weights layout, in source order.
    """
    syntax = specialize_relations(syntax, file_path)
    declarations = relation_declarations(syntax.statements, lifted=False)
    if not declarations:
        return {}
    reachable = relation_declarations(syntax.statements)
    symbols = symbol_alphabets(syntax)
    expansions: dict[str, ExpandedRelation] = {}
    specs = authored_relation_specs(
        syntax, module_name, file_path, expansions, read_tables, refused
    )
    result = {}
    for name, declaration in declarations.items():
        if name not in specs:
            continue
        tapes = relation_layout(specs[name]).tapes
        alphabets = tuple(symbols.get(tape.alphabet.name) for tape in tapes)
        if all(alphabet is not None for alphabet in alphabets):
            fields: dict[str, WeightField] = {}
            slots: dict[str, WeightSlot] = {}
            origins: dict[str, tuple[str, ...]] = {}
            for primitive, scope in _reached(name, reachable):
                expanded = expansions[primitive]
                if not scope:
                    fields.update(expanded.fields)
                    origins.update((field, (field,)) for field in expanded.fields)
                    slots.update(expanded.slots)
                    continue

                for field in expanded.fields.values():
                    label = _scoped_field(field.name, scope)
                    fields[label] = field.with_(name=label)
                    origins[label] = (*scope, field.name)

                for slot in expanded.slots.values():
                    scoped = _scoped_slot(slot, scope)
                    slots[scoped.name] = scoped

            result[name] = TextRelation(
                declaration=declaration,
                spec=specs[name],
                alphabets=cast(tuple[tuple[str, ...], ...], alphabets),
                fields=fields,
                slots=slots,
                weight_origins=origins,
            )
    return result


def text_relation_members(
    tapes: int, outputs: bool, primitive: bool = False
) -> tuple[tuple[str, Literal["family", "constructor", "computation"]], ...]:
    """Name the members a text relation generates.

    Parameters
    ----------
    tapes : int
        The number of tapes.
    outputs : bool
        Whether the relation has an output tape.
    primitive : bool
        Whether the relation is declared by its arcs, which gives it
        expected traversals by arc.

    Returns
    -------
    tuple of pairs
        Each member's name below the relation and its kind.
    """
    members: list[tuple[str, Literal["family", "constructor", "computation"]]] = []
    for index in range(tapes):
        members.extend(
            (
                (f"Tape{index}", "family"),
                (f"tape{index}", "constructor"),
                (f"tape{index}_split", "constructor"),
                (f"any{index}", "constructor"),
                (f"text{index}", "computation"),
                (f"tape{index}_symbols", "computation"),
                (f"symbols{index}", "computation"),
            )
        )
    members.extend(
        (name, "computation")
        for name in TEXT_RELATION_QUERIES
        if (outputs or name != "log_prob")
        and (primitive or name != "expected_arc_counts")
    )
    return tuple(members)


TEXT_RELATION_QUERIES = (
    "weight",
    "log_prob",
    "expected_counts",
    "expected_arc_counts",
    "best",
    "sample",
    "entropy",
)
"""The queries of text relations, in declaration order.

`log_prob` needs an output tape, and `expected_arc_counts` a relation
declared by its arcs.
"""
