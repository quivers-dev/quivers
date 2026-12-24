"""An item slot that holds a chart position is written ``Nat``.

An item constructor's ``Int`` slot holds an integer, compared by equality,
and a ``Nat`` slot holds a natural number, which an offset ``N + 1``
matches. At v0.97.0 every ``Int`` slot held a natural number, with or
without offsets, and ``Nat`` was no slot type. So the hop rewrites to
``Nat`` each ``Int`` slot whose values v0.97.0 read as a position:

* a slot v0.97.0's own position inference reaches from an offset, a
  numeral or a lexical span through the rules of some deduction holding
  the constructor (`_released_positions`, that inference unchanged except
  that it does not mark a slot for being declared ``Int``);
* a slot the bound of a scoped variable fills (``N`` in ``rule r[M : F[N]]``),
  which counts variables; and
* a slot a variable of a rule with a learned weight fills. A learned
  weight has one parameter for each binding of the rule's variables that
  are not positions, so reading the slot as an integer would give the rule
  a parameter for each value.

Every other ``Int`` slot is compared by equality only, and equality of
natural numbers is equality of integers, so it is left as written and
derives what it derived.

A constructor is read in every deduction of the unit that composes it, not
only where it is declared: the rules that write an offset in a signature's
slot are often those of a deduction extending it. A signature's own rules
are read as well. The deductions are composed without their guards, which
write no slot.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    RewriteExample,
    line_column,
    replace_span,
)
from quivers.cli.migrations._unit import FileContext, MigrationUnit
from quivers.dsl.ast_nodes import (
    INT_FIELD,
    DataSlot,
    DeductionDecl,
    DeductionExtension,
    DeductionItemConstructor,
    DeductionSignatureDecl,
    ObjectExpr,
    ObjectInstantiation,
    ObjectOffset,
    ObjectScope,
    QiecTypeName,
    QiecUserIndexSort,
    TypeName,
)
from quivers.dsl.compiler._deduction_positions import (
    SPAN_SYMBOL,
    PositionSlots,
    has_lexicon,
    is_pattern_variable,
    pattern_arguments,
    pattern_symbol,
)
from quivers.dsl.compiler._options import get_option_flag, get_option_value
from quivers.dsl.deduction_composition import CompositionError, assemble_deductions
from quivers.dsl.deduction_schemata import scoped_binders
from quivers.dsl.modules.interpret import interpret

__all__: list[str] = []

_CONSTRUCTOR = "deduction_item_constructor"
_RELEASED_SLOT = "Int"
_POSITION_SLOT = "Nat"


def _released_positions(
    decl: DeductionDecl, keyed: Iterable[tuple[str, int]]
) -> PositionSlots:
    """Infer the position slots as v0.97.0 did, declarations aside.

    v0.97.0 marked a declared ``Int`` slot a position before it read a
    rule; here no declared slot is marked, so a flag says that the rules
    themselves make the slot a position.

    Parameters
    ----------
    decl : DeductionDecl
        The composed deduction.
    keyed : Iterable[tuple[str, int]]
        Slots marked beside those the rules and the lexicon mark.

    Returns
    -------
    PositionSlots
        For every symbol the rules apply, one flag per slot (up to the
        largest arity the symbol is applied at), ``True`` where the
        slot holds a position.
    """
    atoms = frozenset((*decl.atoms, *(item.name for item in decl.item_constructors)))
    slots: PositionSlots = {
        item.name: [False for _slot in item.slots] for item in decl.item_constructors
    }

    def ensure(symbol: str, arity: int) -> list[bool]:
        """The flags of a symbol, grown to an arity.

        Parameters
        ----------
        symbol : str
            The symbol.
        arity : int
            The arity it is applied at.

        Returns
        -------
        list[bool]
            Its flags.
        """
        flags = slots.setdefault(symbol, [])
        flags.extend([False] * (arity - len(flags)))
        return flags

    def register(expr: ObjectExpr) -> None:
        """Record every symbol a pattern applies, and its literal slots.

        Parameters
        ----------
        expr : ObjectExpr
            The pattern.
        """
        if isinstance(expr, ObjectScope):
            register(expr.body)
            return
        if isinstance(expr, ObjectInstantiation):
            for value in expr.values:
                register(value)
            return
        symbol = pattern_symbol(expr)
        if symbol is None:
            return
        arguments = pattern_arguments(expr)
        flags = ensure(symbol, len(arguments))
        for index, argument in enumerate(arguments):
            if (
                isinstance(argument, TypeName) and argument.name.isdigit()
            ) or isinstance(argument, ObjectOffset):
                flags[index] = True
            register(argument)

    for rule in decl.rules:
        for pattern in (*rule.premises, rule.conclusion):
            register(pattern)
    if has_lexicon(decl):
        flags = ensure(SPAN_SYMBOL, 2)
        flags[0] = flags[1] = True
    for symbol, index in keyed:
        ensure(symbol, index + 1)[index] = True

    changed = True
    while changed:
        changed = False
        for rule in decl.rules:
            occurrences: dict[str, list[tuple[str, int]]] = {}
            positional: set[str] = set()

            def walk(expr: ObjectExpr) -> None:
                """Collect the slots each variable of a pattern fills.

                Parameters
                ----------
                expr : ObjectExpr
                    The pattern.
                """
                if isinstance(expr, ObjectScope):
                    walk(expr.body)
                    return
                if isinstance(expr, ObjectInstantiation):
                    for value in expr.values:
                        walk(value)
                    return
                symbol = pattern_symbol(expr)
                if symbol is None:
                    return
                for index, argument in enumerate(pattern_arguments(expr)):
                    if isinstance(argument, ObjectOffset):
                        occurrences.setdefault(argument.variable, []).append(
                            (symbol, index)
                        )
                        positional.add(argument.variable)
                    elif is_pattern_variable(argument, atoms):
                        assert isinstance(argument, TypeName)
                        occurrences.setdefault(argument.name, []).append(
                            (symbol, index)
                        )
                        if slots[symbol][index]:
                            positional.add(argument.name)
                    else:
                        walk(argument)

            for pattern in (*rule.premises, rule.conclusion):
                walk(pattern)
            for name in positional:
                for symbol, index in occurrences[name]:
                    if not slots[symbol][index]:
                        slots[symbol][index] = True
                        changed = True
    return slots


def _applications(expr: ObjectExpr) -> Iterator[tuple[str, tuple[ObjectExpr, ...]]]:
    """Each symbol a pattern applies, with its arguments."""
    pending = [expr]
    while pending:
        node = pending.pop()
        if isinstance(node, ObjectScope):
            pending.append(node.body)
        elif isinstance(node, ObjectInstantiation):
            pending.extend(node.values)
        else:
            symbol = pattern_symbol(node)
            if symbol is not None:
                arguments = pattern_arguments(node)
                yield symbol, arguments
                pending.extend(arguments)


def _counted_slots(decl: DeductionDecl) -> Iterator[tuple[str, int]]:
    """The ``Int`` slots a scope bound or a learned weight's rule fixes.

    A scope's bound fills them with a number of variables. In a rule with a
    learned weight every variable fills them with a position, which keys no
    parameter; a rule with a parent reads its parent's parameters at its own
    bindings, so it is read as the parent is.
    """
    atoms = frozenset((*decl.atoms, *(item.name for item in decl.item_constructors)))
    declared = {
        (item.name, index)
        for item in decl.item_constructors
        for index in _integer_slots(item)
    }
    for rule in decl.rules:
        weighed = (
            get_option_flag(rule.options, "learnable")
            or get_option_value(rule.options, "parent") is not None
        )
        bounds = {
            binder.sort.scope
            for binder in scoped_binders(rule)
            if isinstance(binder.sort, QiecUserIndexSort)
        }
        if not weighed and not bounds:
            continue
        for pattern in (*rule.premises, rule.conclusion):
            for symbol, arguments in _applications(pattern):
                for index, argument in enumerate(arguments):
                    if (
                        (symbol, index) in declared
                        and is_pattern_variable(argument, atoms)
                        and isinstance(argument, TypeName)
                        and (weighed or argument.name in bounds)
                    ):
                        yield symbol, index


def _integer_slots(constructor: DeductionItemConstructor) -> Iterator[int]:
    """The indices of a constructor's slots written ``Int``."""
    for index, slot in enumerate(constructor.slots):
        if (
            isinstance(slot, DataSlot)
            and isinstance(slot.type, QiecTypeName)
            and slot.type.name == INT_FIELD
        ):
            yield index


def released_position_slots(decl: DeductionDecl) -> frozenset[tuple[str, int]]:
    """The declared ``Int`` slots of a composed deduction that hold positions.

    Parameters
    ----------
    decl : DeductionDecl
        A composed deduction.

    Returns
    -------
    frozenset[tuple[str, int]]
        Each slot, as its constructor and its index, that v0.97.0's
        inference reaches, or that a scope's bound or a learned weight's rule
        fixes.
    """
    flags = _released_positions(decl, _counted_slots(decl))
    return frozenset(
        (item.name, index)
        for item in decl.item_constructors
        for index in _integer_slots(item)
        if flags[item.name][index]
    )


def _signature_view(
    signature: DeductionSignatureDecl, domain: ObjectExpr
) -> DeductionDecl:
    """A deduction of a signature's own rules, to read them as composed."""
    return DeductionDecl(
        name=f"{signature.name}.positions",
        domain=domain,
        codomain=domain,
        extends=(DeductionExtension(name=signature.name),),
        line=signature.line,
        col=signature.col,
    )


def _program_positions(
    unit: MigrationUnit, path: str
) -> set[tuple[str, int, str, int]]:
    """The position slots the program rooted at one file of the unit fixes.

    Each is the file and the line of the constructor's declaration, its
    name, and the slot's index.

    Raises
    ------
    MigrationError
        If the program does not interpret or a deduction does not compose.
    """
    flat = interpret(unit.graph(path))
    domain = TypeName(name="Unit")
    statements = []
    for statement in flat.module.statements:
        if isinstance(statement, DeductionDecl | DeductionSignatureDecl):
            statement = statement.with_(
                rules=tuple(rule.with_(guard=None) for rule in statement.rules)
            )
        statements.append(statement)
        if isinstance(statement, DeductionSignatureDecl):
            statements.append(_signature_view(statement, domain))
    try:
        composed = assemble_deductions(flat.module.with_(statements=tuple(statements)))
    except CompositionError as error:
        raise MigrationError(
            f"{path}: the hop reads which item slots hold positions from the "
            f"composed deductions, and one does not compose: {error}"
        ) from error
    found: set[tuple[str, int, str, int]] = set()
    for statement in composed.statements:
        if not isinstance(statement, DeductionDecl):
            continue
        lines = {item.name: item.line for item in statement.item_constructors}
        for name, index in released_position_slots(statement):
            place = flat.source_map.locate(lines[name])
            if place is not None:
                found.add((place.file, place.line, name, index))
    return found


def _integer_slot_vertices(view: SchemaView) -> Iterator[tuple[int, str, int, str]]:
    """Each slot written ``Int``: its constructor's line and name, its index, its vertex."""
    for vertex in view.schema.vertices:
        if view.kind(vertex.id) != _CONSTRUCTOR:
            continue
        name = view.field(vertex.id, "name")
        assert name is not None
        line, _column = line_column(view.source, view.span(vertex.id)[0])
        for index, slot in enumerate(view.fields(vertex.id, "slots")):
            if view.text(slot) == _RELEASED_SLOT:
                yield line, view.text(name), index, slot


def site_bound(view: SchemaView) -> int:
    """The slots this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        The number of item slots written ``Int``.
    """
    return sum(1 for _slot in _integer_slot_vertices(view))


def position_slots(view: SchemaView, context: FileContext) -> list[Edit]:
    """Write ``Nat`` for each ``Int`` slot v0.97.0 read as a position.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    context : FileContext
        The unit, every program of which composes the file's constructors.

    Returns
    -------
    list[Edit]
        One edit per slot that holds a position in some deduction of the
        unit.

    Raises
    ------
    MigrationError
        If a program of the unit does not resolve or compose.
    """
    slots = list(_integer_slot_vertices(view))
    if not slots:
        return []
    here = Path(context.path).resolve(strict=False)
    positions = {
        (line, name, index)
        for item in context.unit.files
        if b"deduction" in item.source
        for file, line, name, index in _program_positions(context.unit, item.path)
        if Path(file).resolve(strict=False) == here
    }
    return [
        replace_span(view, slot, _POSITION_SLOT)
        for line, name, index, slot in slots
        if (line, name, index) in positions
    ]


FEATURE = Feature(
    name="position_item_slots",
    unit_collectors=(position_slots,),
    site_bound=site_bound,
    semantic=(
        "an item slot written `Int` holds an integer, where it held a position; "
        "a slot whose values the rules read as positions is written `Nat`"
    ),
    rewrites=(
        RewriteExample(
            name="offsets-reach-a-slot-through-the-rules",
            source=b"""import std.semiring

object Word : FinSet 4

deduction G[W = std.semiring.Boolean] : Word -> Word [start=done]
    atoms done
    constructor at : Int * Item -> Item
    constructor seen : Int -> Item
    constructor index : Int * Item -> Item
    rule step : at(N, X) |- at(N + 1, X)
    rule see : at(N, X) |- seen(N)
    rule keep : index(N, X) |- index(N, done)
""",
            expected=b"""import std.semiring

object Word : FinSet 4

deduction G[W = std.semiring.Boolean] : Word -> Word [start=done]
    atoms done
    constructor at : Nat, Item -> Item
    constructor seen : Nat -> Item
    constructor index : Int, Item -> Item
    rule step : at(N, X) |- at(N + 1, X)
    rule see : at(N, X) |- seen(N)
    rule keep : index(N, X) |- index(N, done)
""",
        ),
        RewriteExample(
            name="a-learned-weight-keeps-its-parameters",
            source=b"""import std.semiring

object Word : FinSet 4

deduction G[W = std.semiring.Boolean] : Word -> Word [start=done]
    atoms done
    constructor index : Int * Item -> Item
    rule keep : index(N, X) |- index(N, done) #[learnable]
""",
            expected=b"""import std.semiring

object Word : FinSet 4

deduction G[W = std.semiring.Boolean] : Word -> Word [start=done]
    atoms done
    constructor index : Nat, Item -> Item
    rule keep : index(N, X) |- index(N, done) #[learnable]
""",
        ),
    ),
)
