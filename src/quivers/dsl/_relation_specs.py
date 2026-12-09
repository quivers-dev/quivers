"""Elaborate authored sparse topology without binding runtime weights."""

from __future__ import annotations

from graphlib import CycleError, TopologicalSorter
from typing import Literal, cast

import didactic.api as dx

from quivers.core.algebras import LOG_PROB, MARKOV
from quivers.core.objects import FinSet, StringSet
from quivers.core.relations import Arc, Boundary, RelationTopology
from quivers.dsl.ast_nodes import (
    Module,
    QiecRelationComposeDecl,
    QiecRelationDecl,
    QiecRelationTransformDecl,
)
from quivers.dsl.ast_nodes.declarations import ObjectDecl, TypeEnumSet, TypeFromExpr
from quivers.dsl.ast_nodes.objects import DiscreteConstructor, TypeName
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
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


def _alphabet(
    name: str, objects: dict[str, ObjectDecl]
) -> tuple[FinSet, tuple[str, ...] | None]:
    visited: set[str] = set()
    original = name
    while name in objects and name not in visited:
        visited.add(name)
        init = objects[name].init
        if isinstance(init, TypeEnumSet):
            if len(set(init.elements)) != len(init.elements):
                raise ValueError(f"relation alphabet {name!r} repeats a symbol")
            return FinSet(name=name, cardinality=len(init.elements)), init.elements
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


def _specification(
    declaration: QiecRelationDecl,
    objects: dict[str, ObjectDecl],
    module_name: str,
) -> RationalRelationSpec:
    count = sum(tape.direction == "input" for tape in declaration.tapes)
    order = tuple(tape.direction for tape in declaration.tapes)
    if order != ("input",) * count + ("output",) * (len(order) - count):
        raise ValueError("input relation tapes must precede output tapes")
    tapes = tuple(
        StringSet(alphabet=_alphabet(tape.alphabet, objects)[0])
        for tape in declaration.tapes
    )
    slots = tuple(
        dict.fromkeys(
            (
                *(mark.weight for mark in declaration.initial),
                *(arc.weight for arc in declaration.arcs),
                *(mark.weight for mark in declaration.final),
            )
        )
    )
    positions = {name: index for index, name in enumerate(slots)}
    topology = RelationTopology(
        tapes=tapes,
        input_tapes=count,
        n_states=declaration.n_states,
        arcs=tuple(
            Arc(arc.source, arc.target, arc.labels, positions[arc.weight])
            for arc in declaration.arcs
        ),
        initial=tuple(
            Boundary(mark.state, positions[mark.weight]) for mark in declaration.initial
        ),
        final=tuple(
            Boundary(mark.state, positions[mark.weight]) for mark in declaration.final
        ),
        weight_names=slots,
    )
    algebra = MARKOV if declaration.algebra == "markov" else LOG_PROB
    identities = tuple(
        ParameterId.derive(module_name, "relation_weights", name) for name in slots
    )
    return RationalRelationSpec.of(topology, algebra, identities)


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


def _cascade(
    root: str,
    declarations: dict[str, _Declaration],
    primitive: dict[str, RationalRelationSpec],
    dependencies: dict[str, tuple[str, ...]],
) -> RelationCascadeSpec:
    # Postorder following ordered operands makes the reachable wire independent
    # of unrelated declarations and of source order for forward references.
    pending = [(root, False)]
    indices: dict[str, int] = {}
    steps = []
    while pending:
        name, expanded = pending.pop()
        if name in indices:
            continue
        declaration = declarations[name]
        if not expanded:
            pending.append((name, True))
            pending.extend((item, False) for item in reversed(dependencies[name]))
            continue
        indices[name] = len(steps)
        operands = tuple(indices[item] for item in dependencies[name])
        if isinstance(declaration, QiecRelationDecl):
            step = RelationCascadeStep(name=name, primitive=primitive[name])
        elif isinstance(declaration, QiecRelationComposeDecl):
            step = RelationCascadeStep(
                name=name, operation="compose", operands=operands
            )
        else:
            step = RelationCascadeStep(
                name=name,
                operation=declaration.operation,
                operands=operands,
                positions=declaration.positions,
                word=declaration.word,
                keep_shared=declaration.keep_shared,
            )
        steps.append(step)
    return RelationCascadeSpec(steps=tuple(steps))


def authored_relation_specs(
    syntax: Module, module_name: str, file_path: str
) -> dict[str, AuthoredRelationSpec]:
    """Build checked primitive and derived relation specifications from source."""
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
    primitive: dict[str, RationalRelationSpec] = {}
    for declaration in syntax.statements:
        if isinstance(
            declaration,
            QiecRelationDecl | QiecRelationComposeDecl | QiecRelationTransformDecl,
        ):
            if declaration.name in declarations:
                raise diagnostic(
                    declaration, f"duplicate authored relation {declaration.name!r}"
                )
            declarations[declaration.name] = declaration
        if isinstance(declaration, QiecRelationDecl):
            try:
                primitive[declaration.name] = _specification(
                    declaration, objects, module_name
                )
            except (TypeError, ValueError, dx.ValidationError) as error:
                raise diagnostic(declaration, str(error)) from error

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
        order = tuple(TopologicalSorter(dependencies).static_order())
    except CycleError as error:
        names = tuple(cast(list[str], error.args[1]))
        raise diagnostic(
            declarations[names[0]], f"cyclic authored relation: {' -> '.join(names)}"
        ) from error

    result: dict[str, AuthoredRelationSpec] = {}
    for name in order:
        declaration = declarations[name]
        if isinstance(declaration, QiecRelationDecl):
            result[name] = primitive[name]
            continue
        operands = dependencies[name]
        try:
            if any(operand not in primitive for operand in operands):
                result[name] = _cascade(name, declarations, primitive, dependencies)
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
            raise diagnostic(declaration, str(error)) from error
    return {name: result[name] for name in declarations}


def text_relations(
    syntax: Module, module_name: str, file_path: str
) -> dict[str, tuple[_Declaration, AuthoredRelationSpec, tuple[tuple[str, ...], ...]]]:
    """Select the relations whose result tapes read and render text.

    A relation qualifies, whether primitive or derived, when every tape
    of its result has an enumerated alphabet of single-character
    symbols.

    Parameters
    ----------
    syntax : Module
        The parsed module.
    module_name : str
        The module's name, which the weight identities derive from.
    file_path : str
        The file diagnostics name.

    Returns
    -------
    dict
        Each qualifying relation's declaration, specification, and the
        symbol names of each tape, in source order.
    """
    from quivers.qiec._text_relation import relation_layout

    declarations = {
        statement.name: statement
        for statement in syntax.statements
        if isinstance(
            statement,
            QiecRelationDecl | QiecRelationComposeDecl | QiecRelationTransformDecl,
        )
    }
    if not declarations:
        return {}
    symbols = symbol_alphabets(syntax)
    specs = authored_relation_specs(syntax, module_name, file_path)
    result = {}
    for name, declaration in declarations.items():
        tapes = relation_layout(specs[name]).tapes
        alphabets = tuple(symbols.get(tape.alphabet.name) for tape in tapes)
        if all(
            alphabet is not None and all(len(symbol) == 1 for symbol in alphabet)
            for alphabet in alphabets
        ):
            result[name] = (
                declaration,
                specs[name],
                cast(tuple[tuple[str, ...], ...], alphabets),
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
