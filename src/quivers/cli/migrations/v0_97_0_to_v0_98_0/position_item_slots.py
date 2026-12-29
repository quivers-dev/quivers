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

A constructor is read in every deduction of the run that composes it, not
only where it is declared: the rules that write an offset in a signature's
slot, and the lexicon that makes its spans positions, are often those of a
deduction extending it, in a file that imports the signature's. A slot that
is a position in one deduction is one in each, since it has one type, so
the slots the rules of another deduction connect to it are positions too.
When a unit finds a position slot declared in a file of another unit, the
run migrates that file again under that reading, with every unit that read
it (`quivers.cli.migrations._findings`). A signature's own rules are read
as well. The deductions are composed without their guards, which write no
slot.

A signature may leave the reading to the deductions extending it: a rule
connects the slot to a slot of an undeclared atom, as
``rule move : span(I, J, S) |- hold(I, J, nil)`` does, and only a lexicon
or a rule of an extending deduction makes that atom's slot a position. If
an importer can extend the signature and no deduction of the run does, the
hop refuses the slot at its place. If one does and none makes the slot a
position, the slot stays ``Int`` with a note saying so.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    declaration_line,
    named_declaration_lines,
    Edit,
    Feature,
    RewriteExample,
    replace_span,
)
from quivers.cli.migrations._findings import (
    Fact,
    Question,
    RunFindings,
    file_of,
    run_findings,
)
from quivers.cli.migrations._unit import (
    COMPILER_REFUSALS,
    FileContext,
    MigrationUnit,
    UnitReading,
)
from quivers.dsl.ast_nodes import (
    INT_FIELD,
    DataSlot,
    DeductionDecl,
    DeductionExtension,
    DeductionItemConstructor,
    DeductionSignatureDecl,
    Module,
    NatSlot,
    ObjectExpr,
    ObjectInstantiation,
    ObjectOffset,
    ObjectScope,
    QiecTypeName,
    QiecUserIndexSort,
    Statement,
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
from quivers.dsl.modules.graph import ModuleGraph
from quivers.dsl.modules.interpret import FlatProgram

__all__: list[str] = []

FEATURE_NAME = "position_item_slots"
"""The feature's name, which marks its findings among a run's."""

_CONSTRUCTOR = "deduction_item_constructor"
_RELEASED_SLOT = "Int"
_POSITION_SLOT = "Nat"
_DEDUCTIONS = frozenset({"deduction", "deduction_signature"})
"""The declaration kinds that declare item constructors."""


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
            bound
            for binder in scoped_binders(rule)
            if isinstance(binder.sort, QiecUserIndexSort)
            for bound in binder.sort.scopes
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


class _Declaration(ValueModel):
    """A deduction or a signature, named alike by every program that loads it.

    Parameters
    ----------
    file : str
        The file, as the program that loads it names it.
    names : tuple[str, ...]
        The names of the modules enclosing it, outermost first, and its own.
    line, column : int
        The 1-based place of its name.
    exported : bool
        Whether an importer of the file can name the outermost of ``names``.
    """

    file: str
    names: tuple[str, ...]
    line: int
    column: int
    exported: bool

    @property
    def subject(self) -> Fact:
        """The declaration, whichever unit names its file."""
        return (str(file_of(self.file)), *self.names)


class _Constructor(ValueModel):
    """Where an item constructor of a composed deduction is written.

    Parameters
    ----------
    declaration : _Declaration
        The deduction or signature that declares it.
    name : str
        Its name.
    line, column : int
        Its 1-based place in the declaration's file.
    """

    declaration: _Declaration
    name: str
    line: int
    column: int

    def slot(self, index: int) -> Fact:
        """One of its slots, in words that no rewrite of the file changes."""
        return (*self.declaration.names, self.name, str(index))


class _Composed(ValueModel):
    """One composed deduction of a program.

    Parameters
    ----------
    declaration : DeductionDecl
        The deduction, its guards left out.
    signature : _Declaration | None
        The signature whose own rules it holds, when it was made to read
        them.
    extended : tuple[tuple[str, ...], ...]
        Each signature it extends, directly or through another
        (`_Declaration.subject`).
    constructors : dict[str, _Constructor]
        The place of each item constructor written in a loaded file.
    """

    declaration: DeductionDecl
    signature: _Declaration | None
    extended: tuple[tuple[str, ...], ...]
    constructors: dict[str, _Constructor] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )


class _ItemSlots(UnitReading):
    """How v0.97.0 read the item slots a unit's programs compose.

    Parameters
    ----------
    positions : frozenset[tuple[str, int, str, int]]
        The file, the line and the name of the constructor, and the index,
        of each ``Int`` slot that holds a position.
    """

    positions: frozenset[tuple[str, int, str, int]] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )


def _declarations(graph: ModuleGraph) -> dict[tuple[str, int], _Declaration]:
    """The deductions and signatures of a module graph, by file and line.

    The line is the one the compiler reports for the declaration, and the
    place of a `_Declaration` is that of its name.
    """
    found: dict[tuple[str, int], _Declaration] = {}
    for identity, loaded in graph.loaded.items():
        regions = {region.vid: region for region in loaded.names.regions}
        public = graph.checked[identity].interface
        lines = named_declaration_lines(
            SchemaView(loaded.tree.schema, loaded.tree.source)
        )
        for item in (*loaded.names.declarations, *loaded.names.nested_declarations):
            if item.kind not in _DEDUCTIONS:
                continue
            names = [item.name]
            enclosing = item.region
            while enclosing:
                region = regions[enclosing]
                names.insert(0, region.name)
                enclosing = region.parent
            found[loaded.source.label, lines[item.start]] = _Declaration(
                file=loaded.source.label,
                names=tuple(names),
                line=item.line,
                column=item.column + 1,
                exported=public.get(names[0]) is not None,
            )
    return found


def _composes(source: bytes) -> bool:
    """Whether a file may compose a deduction no file it imports composes.

    It writes one, or it applies or links an imported module that does.
    """
    return b"deduction" in source or (
        b"import" in source and (b"module" in source or b"link" in source)
    )


def _composed_deductions(unit: MigrationUnit, path: str) -> Iterator[_Composed]:
    """The deductions the program rooted at one file of the unit composes.

    A program with functors is read twice, as it runs and at the abstract
    arguments its functor bodies are checked at, so that a deduction in the
    body of a functor no file applies is read.

    Parameters
    ----------
    unit : MigrationUnit
        The unit.
    path : str
        The file.

    Yields
    ------
    _Composed
        Each deduction, and one for each signature, of the signature's own
        rules.

    Raises
    ------
    MigrationError
        If the program does not interpret or a deduction does not compose.
    """
    graph = unit.graph(path)
    if not any(
        "deduction" in loaded.source.text and _RELEASED_SLOT in loaded.source.text
        for loaded in graph.loaded.values()
    ):
        return
    declarations = _declarations(graph)
    try:
        flat = unit.flat_program(path)
        programs = [flat.module]
        if flat.checking is not None:
            programs.append(flat.checking)
        for program in programs:
            yield from _composed_program(program, flat, declarations)
    except (CompositionError, *COMPILER_REFUSALS) as error:
        raise MigrationError(
            f"{path}: the hop reads which item slots hold positions from the "
            f"composed deductions, and one does not compose: {error}"
        ) from error


def _composed_program(
    program: Module,
    flat: FlatProgram,
    declarations: dict[tuple[str, int], _Declaration],
) -> Iterator[_Composed]:
    """The composed deductions of one module of a flat program."""
    domain = TypeName(name="Unit")
    statements: list[Statement] = []
    extends: dict[str, tuple[str, ...]] = {}
    signatures: dict[str, _Declaration] = {}
    written: dict[tuple[int, str], _Constructor] = {}
    views: dict[str, _Declaration] = {}

    for statement in program.statements:
        if not isinstance(statement, DeductionDecl | DeductionSignatureDecl):
            statements.append(statement)
            continue
        statements.append(
            statement.with_(
                rules=tuple(rule.with_(guard=None) for rule in statement.rules)
            )
        )
        extends[statement.name] = tuple(item.name for item in statement.extends)
        place = flat.source_map.locate(statement.line)
        # A declaration a splice writes is in no file, so no slot of it is.
        declaration = (
            None if place is None else declarations.get((place.file, place.line))
        )
        if declaration is not None:
            for item in statement.item_constructors:
                where = flat.source_map.locate(item.line, item.col)
                assert where is not None
                written[item.line, item.name] = _Constructor(
                    declaration=declaration,
                    name=item.name,
                    line=where.line,
                    column=where.column + 1,
                )
        if isinstance(statement, DeductionSignatureDecl):
            view = _signature_view(statement, domain)
            statements.append(view)
            if declaration is not None:
                signatures[statement.name] = views[view.name] = declaration

    for statement in assemble_deductions(
        program.with_(statements=tuple(statements))
    ).statements:
        if not isinstance(statement, DeductionDecl):
            continue
        pending = list(extends.get(statement.name, ()))
        reached: set[str] = set()
        while pending:
            name = pending.pop()
            if name not in reached:
                reached.add(name)
                pending.extend(extends.get(name, ()))
        yield _Composed(
            declaration=statement,
            signature=views.get(statement.name),
            extended=tuple(
                signatures[name].subject for name in sorted(reached & set(signatures))
            ),
            constructors={
                item.name: written[item.line, item.name]
                for item in statement.item_constructors
                if (item.line, item.name) in written
            },
        )


def _read_item_slots(unit: MigrationUnit, findings: RunFindings) -> _ItemSlots:
    """Read every deduction of a unit, and tell the run what other files need.

    Parameters
    ----------
    unit : MigrationUnit
        The unit.
    findings : RunFindings
        The run's findings: the position slots other units found in the
        unit's files are read from it, and those of other units' files, the
        slots the unit leaves open, and the signatures its deductions
        extend, are written to it.

    Returns
    -------
    _ItemSlots
        The reading.

    Raises
    ------
    MigrationError
        If a program of the unit does not resolve or compose.
    """
    deductions = [
        composed
        for item in unit.files
        if _composes(item.source)
        for composed in _composed_deductions(unit, item.path)
    ]
    files = {
        place.declaration.file
        for composed in deductions
        for place in composed.constructors.values()
    }
    known = {
        (file_of(file), slot)
        for file in files
        for slot in findings.required(file)
        if slot[0] == FEATURE_NAME
    }

    def keyed(composed: _Composed) -> list[tuple[str, int]]:
        """The slots of a deduction known to be positions before its rules."""
        return [
            *_counted_slots(composed.declaration),
            *(
                (item.name, index)
                for item in composed.declaration.item_constructors
                for index, slot in enumerate(item.slots)
                if isinstance(slot, NatSlot)
            ),
            *(
                (name, index)
                for name, place in composed.constructors.items()
                for index in _written_integers(composed, name)
                if (file_of(place.declaration.file), _fact(place, index)) in known
            ),
        ]

    found: dict[tuple[Path, Fact], _Constructor] = {}
    growing = True
    while growing:
        growing = False
        for composed in deductions:
            flags = _released_positions(composed.declaration, keyed(composed))
            for name, place in composed.constructors.items():
                for index in _written_integers(composed, name):
                    slot = (file_of(place.declaration.file), _fact(place, index))
                    if flags[name][index] and slot not in found:
                        found[slot] = place
                        growing = growing or slot not in known
                        known.add(slot)

    findings.require(
        (place.declaration.file, fact)
        for (_file, fact), place in found.items()
        if not unit.holds(place.declaration.file)
    )
    for composed in deductions:
        if composed.signature is None:
            for subject in composed.extended:
                findings.answer((FEATURE_NAME, *subject))
        elif composed.signature.exported and unit.holds(composed.signature.file):
            for question in _open_slots(composed, composed.signature, keyed(composed)):
                findings.ask(question)
    return _ItemSlots(
        positions=frozenset(
            (str(file), place.line, place.name, int(fact[-1]))
            for (file, fact), place in found.items()
        )
    )


def _written_integers(composed: _Composed, name: str) -> Iterator[int]:
    """The slots one constructor of a deduction writes ``Int``."""
    for item in composed.declaration.item_constructors:
        if item.name == name:
            yield from _integer_slots(item)


def _fact(place: _Constructor, index: int) -> Fact:
    """The finding that a slot holds a position."""
    return (FEATURE_NAME, *place.slot(index))


def _open_slots(
    composed: _Composed, signature: _Declaration, keyed: list[tuple[str, int]]
) -> Iterator[Question]:
    """The slots a signature leaves to the deductions extending it.

    Each is a slot written ``Int`` that the signature's own rules make no
    position, and that would be one if a slot of an atom the signature does
    not declare a constructor for were one.

    Parameters
    ----------
    composed : _Composed
        The deduction of the signature's own rules.
    signature : _Declaration
        The signature.
    keyed : list[tuple[str, int]]
        The slots known to be positions.

    Yields
    ------
    Question
        One per constructor and atom its slots are connected to.
    """
    declaration = composed.declaration
    flags = _released_positions(declaration, keyed)
    declared = {item.name for item in declaration.item_constructors}
    asked: set[tuple[str, int]] = set()
    for symbol in flags:
        if symbol in declared:
            continue
        reached = _released_positions(
            declaration,
            [*keyed, *((symbol, index) for index in range(len(flags[symbol])))],
        )
        for name, place in composed.constructors.items():
            opened = [
                index
                for index in _written_integers(composed, name)
                if reached[name][index]
                and not flags[name][index]
                and (name, index) not in asked
            ]
            if not opened:
                continue
            asked.update((name, index) for index in opened)
            here = file_of(place.declaration.file) == file_of(signature.file)
            numbers = " and ".join(str(index + 1) for index in opened)
            stated = (
                f"`{name}` writes `Int` for argument {numbers}, and a rule of "
                f"`{signature.names[-1]}` connects that to `{symbol}`, whose "
                "arguments are positions only if a deduction extending the "
                "signature makes them positions"
            )
            yield Question(
                site=(
                    *signature.subject,
                    *place.declaration.subject,
                    name,
                    symbol,
                ),
                subject=(FEATURE_NAME, *signature.subject),
                path=signature.file,
                line=place.line if here else signature.line,
                column=place.column if here else signature.column,
                unanswered=(
                    f"{stated}. No file of this migration extends it, so the "
                    "choice between a position (`Nat`) and an integer (`Int`) is "
                    "not decided; migrate the file together with one whose deduction "
                    "extends the signature"
                ),
                answered=(
                    f"{stated}. No deduction of this migration does, so it stays "
                    "`Int`; a deduction whose lexicon or offsets make one "
                    "needs `Nat` there"
                ),
            )


def _integer_slot_vertices(view: SchemaView) -> Iterator[tuple[int, str, int, str]]:
    """Each slot written ``Int``: its constructor's line and name, its index, its vertex."""
    for vertex in view.schema.vertices:
        if view.kind(vertex.id) != _CONSTRUCTOR:
            continue
        name = view.field(vertex.id, "name")
        assert name is not None
        line = declaration_line(view, vertex.id)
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
        unit, or in one another unit of the run composes.

    Raises
    ------
    MigrationError
        If a program of the unit does not resolve or compose.
    """
    unit = context.unit
    with run_findings(context.notes) as findings:
        reading = unit.reading(_ItemSlots, lambda: _read_item_slots(unit, findings))
    here = str(file_of(context.path))
    return [
        replace_span(view, slot, _POSITION_SLOT)
        for line, name, index, slot in _integer_slot_vertices(view)
        if (here, line, name, index) in reading.positions
    ]


FEATURE = Feature(
    name=FEATURE_NAME,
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
