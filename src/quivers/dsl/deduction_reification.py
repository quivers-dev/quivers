"""Item families of deduction signatures, inclusions, and copaired folds.

A deduction signature ``S`` that derives classes (``deduction signature S
deriving (Quote[Term via q])``) has an item family of its own, ``S.Item``,
whose constructors are its atoms: the term algebra of the core. Every
composed deduction ``G`` extending ``S`` then gets

* the inclusion ``G.include.S : S.Item -> G.Item``, the unique fold sending
  each core constructor to the constructor of ``G`` it is (its item family
  is ``Item[S | rho]``: the core's constructors and the extension's);
* every class ``S`` derives, derived for ``G.Item`` too. A class derived
  through morphisms (a fold, as ``Quote`` is) is copaired: ``G``'s own
  ``via`` morphisms, then the core's, each clause renamed from the
  constructor's declaring origin (``S.Fwd``, ``Lexicon.dog``) to ``G``'s
  constructor (``G.Fwd``). The first clause for a constructor wins, so an
  extension may give a core constructor an algebra of its own; a
  constructor with no clause in any part is refused, naming the
  declaration that introduces it. There is no default clause.
* the naturality law of each such fold along the inclusion, generated as a
  ``property``: for every core item ``x``, the core's fold of ``x`` equals
  the extension's fold of ``G.include.S(x)``, compared by the target's
  ``eq``. The law fails exactly when an extension's own clause for a core
  constructor disagrees with the core's. It is a test of the module
  declaring the extension, so a flat program holds the laws of its root
  module's deductions only, titled with the names people write:
  ``quote of std.grammar.ccg.Categorial.Item is natural along its
  inclusion into G.Item``, the extension identifying the instantiation.

Every generated declaration and refusal is located at the declaration it
concerns: a core's fold where the signature derives it, and an
extension's inclusion, copaired fold, and law where the deduction is
declared, so a diagnostic names that declaration's file and line through
the module graph's source map.

A signature that declares sorts beside ``Item`` has one family per sort,
``S.Item`` and ``S.Mode``, one inclusion per sort, ``G.include.S`` and
``G.include.S.Mode``, and one law per sort. A class derived through
morphisms is the homomorphism of the many-sorted algebra the morphisms give
and takes one target per sort: ``Quote[Category, Mode via q]`` gives
``G.Item.quote : G.Item -> Category`` and ``G.Mode.quote : G.Mode -> Mode``,
each field of a sort replaced by its image in that sort's target. Its clauses
form one morphism, since the constructors of a deduction are named once
across its sorts.

Binders take part like other constructors: a term's bound variables are
items ``bound(k)`` numbered canonically in binding order, so the item term
algebra is first-order, alpha-equivalent terms are equal items, and the
inclusion, which keeps every number, preserves binding.

The slots ``S``'s rules leave open (`slot_classes`), and the slots of an
atom its rules never apply, take the sorts each extension gives them, and
a fold's clauses read each slot at one type, so the item family is
instantiated once per sort assignment: ``S.Item`` when ``S`` leaves
nothing open, else ``S.at_<sorts>.Item`` (``CCGCore.at_int.Item`` for
lexicalized extensions, ``CCGCore.at_item.Item`` for those taking axioms
as input), each with its own constructors ``S.at_<sorts>.<atom>`` and its
own derived classes. Each extension includes, and states the law along,
its own instantiation; extensions with one assignment share one.

Composition identifies a constructor by its origin, so a clause may name
it through any part reaching it, whatever the instantiation: its
declaring signature (``Categorial.S``), any included signature extending
that one (``Reified.S`` for ``Reified extends Categorial``), or the
signature or deduction whose fold the clause is for. Every spelling is
the one constructor, in the core's fold and in each extension's copair.

A core whose every constructor holds an item (``Fwd``, ``Bwd``, and ``span``
with no atom) has no finite item, so its naturality law holds vacuously and
is not generated.

Everything here is surface QVR generated from the composed deduction, so
it elaborates and checks like hand-written code.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    DeductionCore,
    LABEL_SEPARATOR,
    INT_FIELD,
    ITEM_FIELD,
    ITEM_SORT,
    TEXT_FIELD,
    DeductionDecl,
    DerivingClass,
    DerivingDecl,
    NatSlot,
    LetExprCall,
    LetExprNode,
    LetExprVar,
    LexiconCategoryFixed,
    MetaDecl,
    Module,
    ObjectExpr,
    QiecCaseComputation,
    QiecComputationDecl,
    QiecEffectRow,
    QiecValueParameter,
    QiecFamilyConstructor,
    QiecFamilyDecl,
    QiecStaticArgument,
    QiecTypeKind,
    QiecTypeExpr,
    QiecTypeName,
    Statement,
    SubItemSlot,
    TestDecl,
    TypeName,
)
from quivers.dsl.compiler._deduction_positions import (
    BOUND_SYMBOL,
    SPAN_SYMBOL,
    has_lexicon,
    uses_forms,
    pattern_arguments,
    pattern_symbol,
    position_slots,
)
from quivers.dsl.emit import static_argument_to_source
from quivers.dsl.parser import parse
from quivers.qiec.names import (
    MODULE_SEPARATOR,
    local_segment,
    member_name,
    source_spelling,
    split_module,
)

#: The generated family name each declaring placeholder stands for.
_FAMILY = "__deduction_family"

#: The prefix of the slot sort of a slot holding data, before the data
#: type's key; a space occurs in no key and in no other sort.
DATA_SORT = "data "


def data_sort(key: str) -> str:
    """The slot sort of a slot holding data of one type.

    Parameters
    ----------
    key : str
        The data type's key (`DeductionDataType.key`), or ``"String"``.

    Returns
    -------
    str
        ``data KEY``.
    """
    return DATA_SORT + key


def sort_data_key(sort: str) -> str | None:
    """The data type a slot sort holds.

    Parameters
    ----------
    sort : str
        A slot sort.

    Returns
    -------
    str | None
        The key of the data type, or ``None`` for a sort holding no data.
    """
    return sort.removeprefix(DATA_SORT) if sort.startswith(DATA_SORT) else None


def is_fixed_sort(sort: str) -> bool:
    """Whether a slot sort is fixed rather than an open class.

    Parameters
    ----------
    sort : str
        A slot sort (`slot_classes`).

    Returns
    -------
    bool
        ``True`` for ``int``, ``item`` and a data sort.
    """
    return sort in ("int", "item") or sort_data_key(sort) is not None


def _sort_segment(sort: str, declared: Mapping[str, str]) -> str:
    """A slot sort as part of an identifier.

    Parameters
    ----------
    sort : str
        ``"int"``, ``"item"``, or a data sort.
    declared : Mapping[str, str]
        The declared sort each family of the deduction's sorts is of. A slot
        of one is spelled by the sort, so extensions of a signature that
        differ only in their names share an instantiation.

    Returns
    -------
    str
        The sort, each character no identifier holds written as its code
        point between underscores, so ``data Formula`` is
        ``data_20_Formula`` and two sorts never share a spelling.
    """
    key = sort_data_key(sort)
    if key is None:
        return sort
    if key in declared:
        sort = data_sort(declared[key])
    return re.sub(r"[^A-Za-z0-9]", lambda found: f"_{ord(found[0]):x}_", sort)


def _is_label(symbol: str) -> bool:
    """Whether a pattern head is the label of a data constructor.

    Parameters
    ----------
    symbol : str
        A pattern head.

    Returns
    -------
    bool
        ``True`` for ``KEY::NAME`` (`DeductionDataType.label`), which a
        slot holding data holds and which is no item symbol.
    """
    return LABEL_SEPARATOR in symbol


def _data_slots(decl: DeductionDecl) -> dict[tuple[str, int], str]:
    """The slot sort of each slot of a deduction that holds data.

    Parameters
    ----------
    decl : DeductionDecl
        A composed deduction.

    Returns
    -------
    dict[tuple[str, int], str]
        The data sort (`data_sort`) by symbol and slot index.
    """
    return {
        (slot.symbol, slot.slot): "int"
        if slot.key == INT_FIELD
        else data_sort(slot.key)
        for slot in decl.data_slots
    }


class ReificationError(ValueError):
    """A signature whose item family or folds cannot be generated.

    Parameters
    ----------
    message : str
        What is wrong.
    line : int
        Where.
    col : int
        Where.
    """

    def __init__(self, message: str, line: int, col: int) -> None:
        super().__init__(message)
        self.line = line
        self.col = col


def _arities(decl: DeductionDecl) -> dict[str, int]:
    """Each symbol of a deduction and how many slots it has.

    The symbols are its atoms, its binder constructors, and, when it
    declares binders, `BOUND_SYMBOL`, the item of a canonically numbered
    bound variable. An atom's arity is the one its rules, its lexicon's
    categories, and its lexicon's logical forms apply it at; an atom never
    applied is nullary.
    """
    arities: dict[str, int] = {atom: 0 for atom in decl.atoms}
    arities.update({binder: 0 for binder in decl.binders})
    arities.update({item.name: len(item.slots) for item in decl.item_constructors})
    if decl.binders:
        arities[BOUND_SYMBOL] = 1

    def visit(expr: ObjectExpr) -> None:
        symbol = pattern_symbol(expr)
        if symbol is None or _is_label(symbol):
            return
        arguments = pattern_arguments(expr)
        arities[symbol] = max(arities.get(symbol, 0), len(arguments))
        for argument in arguments:
            visit(argument)

    def form(node: LetExprNode) -> None:
        if isinstance(node, LetExprCall):
            arities[node.func] = max(arities.get(node.func, 0), len(node.args))
            for argument in node.args:
                form(argument)

    for rule in decl.rules:
        for pattern in rule.patterns:
            visit(pattern)
    for entry in decl.lexicon:
        if isinstance(entry.category, LexiconCategoryFixed):
            visit(entry.category.category)
        if entry.lf is not None:
            form(entry.lf)
    # Lexical axioms introduce spans even without an explicit rule.
    # Keep signature atoms open until the concrete deduction fixes them.
    if has_lexicon(decl) and SPAN_SYMBOL in arities and not arities[SPAN_SYMBOL]:
        arities[SPAN_SYMBOL] = 4 if uses_forms(decl) else 3
    return arities


def open_atoms(decl: DeductionDecl) -> frozenset[str]:
    """The atoms a deduction signature's rules never mention.

    Nothing in the signature fixes such an atom's arity or the sorts of
    its slots: each extension fixes them (`core_instantiation`), and generic
    code over the signature requires what its own uses fix.

    Parameters
    ----------
    decl : DeductionDecl
        A deduction signature's atoms, binders, and rules, as a deduction
        with no lexicon.

    Returns
    -------
    frozenset[str]
        The atoms no rule writes, applied or bare.
    """
    mentioned: set[str] = set()

    def visit(expr: ObjectExpr) -> None:
        if isinstance(expr, TypeName):
            mentioned.add(expr.name)
        symbol = pattern_symbol(expr)
        if symbol is None:
            return
        mentioned.add(symbol)
        for argument in pattern_arguments(expr):
            visit(argument)

    for rule in decl.rules:
        for pattern in rule.patterns:
            visit(pattern)
    return frozenset(atom for atom in decl.atoms if atom not in mentioned)


def slot_sorts(decl: DeductionDecl) -> dict[str, tuple[str, ...]]:
    """Each symbol of a deduction and the sorts of its slots.

    A slot is ``Int`` where it holds a chart position (`position_slots`),
    a bound variable's number or an integer, the data sort of its type
    (`data_sort`) where it holds other data, and an item otherwise. This is
    the item family
    the deduction's elaboration declares.

    Parameters
    ----------
    decl : DeductionDecl
        A composed deduction.

    Returns
    -------
    dict[str, tuple[str, ...]]
        ``"int"``, ``"item"`` or a data sort per slot, by symbol: atoms in
        declaration order, then binders, item constructors and the
        bound-variable item.
    """
    flags = position_slots(decl)
    data = _data_slots(decl)
    sorts: dict[str, tuple[str, ...]] = {}
    for symbol, arity in _arities(decl).items():
        if symbol == BOUND_SYMBOL and decl.binders:
            sorts[symbol] = ("int",)
            continue
        marks = flags.get(symbol, [])
        sorts[symbol] = tuple(
            data.get(
                (symbol, position),
                "int" if position < len(marks) and marks[position] else "item",
            )
            for position in range(arity)
        )
    return sorts


def sort_tables(decl: DeductionDecl) -> dict[str, dict[str, tuple[str, ...]]]:
    """The constructors of each sort of a deduction and the sorts of their slots.

    Parameters
    ----------
    decl : DeductionDecl
        A composed deduction, its data described.

    Returns
    -------
    dict[str, dict[str, tuple[str, ...]]]
        By sort, ``Item`` first (`slot_sorts`) and then each declared sort in
        order, its atoms and constructors with a slot sort per slot. A slot of
        a declared sort holds data of the sort's family.
    """
    types = {data.key: data for data in decl.data}
    tables = {ITEM_SORT: slot_sorts(decl)}
    for sort in decl.declared_sorts:
        tables[sort.name] = {
            symbol: tuple(_field_sort(field) for field in constructor.fields)
            for symbol, constructor in zip(
                sort.symbols, types[sort.family].constructors, strict=True
            )
        }
    return tables


def _field_sort(field: str) -> str:
    """The slot sort of a field of a declared sort's constructor.

    Parameters
    ----------
    field : str
        The field's key (`DeductionDataConstructor.fields`).

    Returns
    -------
    str
        ``"int"``, ``"item"`` or a data sort.
    """
    if field == ITEM_FIELD:
        return "item"
    return "int" if field == INT_FIELD else data_sort(field)


def slot_classes(decl: DeductionDecl) -> dict[str, tuple[str, ...]]:
    """The slot sorts a deduction signature fixes, and those it leaves open.

    A signature has no lexicon of its own, so whether a slot holds a chart
    position may be decided only by the deduction extending it: ``span``'s
    first two slots are positions in a deduction that reads a sentence
    through a lexicon and items in one that takes its axioms as input. A
    slot is

    * ``"int"`` when the signature's rules make it a position (a numeral
      fills it, or a variable shared with such a slot);
    * the data sort of a type (`data_sort`) when the slot holds data,
      which a declared item constructor's slot or the typing of the
      signature's patterns decides (`DeductionDecl.data_slots`);
    * ``"int"`` or ``"item"`` when a declared item constructor's slot is
      written ``Nat``, ``Int`` or ``Item``;
    * ``"item"`` when they fill it with an atom or an application (which
      no position slot holds), when it is a binder's bound variable, when
      a rule's premise or conclusion is a variable that also fills it
      (``X, imp(X, Y) |- Y``), or when a variable connects it with such a
      slot;
    * ``"slot<k>"`` otherwise: one of the open classes, numbered in order
      of appearance, of slots the rules connect by shared variables. Every
      slot of a class has one sort in any deduction extending the
      signature, since a shared variable fills them all, and that sort is
      the extension's to fix.

    Parameters
    ----------
    decl : DeductionDecl
        A deduction signature's atoms, binders, and rules (schema
        instances included), as a deduction with no lexicon.

    Returns
    -------
    dict[str, tuple[str, ...]]
        The sort or class of each slot, by symbol, ordered as `slot_sorts`.
    """
    arities = _arities(decl)
    flags = position_slots(decl)
    atoms = frozenset(decl.atoms) | frozenset(decl.binders)
    parent: dict[tuple[str, int], tuple[str, int]] = {}

    def find(slot: tuple[str, int]) -> tuple[str, int]:
        while parent.setdefault(slot, slot) != slot:
            slot = parent[slot]
        return slot

    def union(left: tuple[str, int], right: tuple[str, int]) -> None:
        parent[find(left)] = find(right)

    forced: dict[tuple[str, int], str] = dict(_data_slots(decl))
    for constructor in decl.item_constructors:
        for position, slot in enumerate(constructor.slots):
            if isinstance(slot, NatSlot):
                forced[(constructor.name, position)] = "int"
            elif isinstance(slot, SubItemSlot):
                forced[(constructor.name, position)] = "item"
    for symbol, marks in flags.items():
        if _is_label(symbol):
            continue
        for position, positional in enumerate(marks):
            if positional:
                forced[(symbol, position)] = "int"
    for binder in decl.binders:
        if arities.get(binder, 0):
            forced.setdefault((binder, 0), "item")
    for rule in decl.rules:
        variables: dict[str, tuple[str, int]] = {}

        def visit(expr: ObjectExpr) -> None:
            symbol = pattern_symbol(expr)
            if symbol is None or _is_label(symbol):
                return
            for position, argument in enumerate(pattern_arguments(expr)):
                slot = (symbol, position)
                find(slot)
                if (
                    isinstance(argument, TypeName)
                    and argument.name not in atoms
                    and not _is_label(argument.name)
                ):
                    if argument.name.isdigit():
                        forced[slot] = "int"
                    elif argument.name in variables:
                        union(slot, variables[argument.name])
                    else:
                        variables[argument.name] = slot
                    continue
                forced.setdefault(slot, "item")
                visit(argument)

        for pattern in rule.patterns:
            visit(pattern)
        # A variable that is a whole judgment stands for an item.
        for pattern in rule.patterns:
            if isinstance(pattern, TypeName) and pattern.name in variables:
                forced.setdefault(variables[pattern.name], "item")
    decided: dict[tuple[str, int], str] = {}
    for slot, sort in forced.items():
        root = find(slot)
        if decided.get(root) != "int":
            decided[root] = sort
    classes: dict[tuple[str, int], str] = {}
    out: dict[str, tuple[str, ...]] = {}
    for symbol, arity in arities.items():
        if symbol == BOUND_SYMBOL and decl.binders:
            out[symbol] = ("int",)
            continue
        sorts: list[str] = []
        for position in range(arity):
            root = find((symbol, position))
            sort = decided.get(root)
            if sort is None:
                sort = classes.setdefault(root, f"slot{len(classes)}")
            sorts.append(sort)
        out[symbol] = tuple(sorts)
    return out


def _origin_names(decl: DeductionDecl) -> dict[str, str]:
    """Each symbol's declaring origin."""
    return {origin.symbol: origin.origin for origin in decl.origins}


def _class_key(item: DerivingClass) -> str:
    """A class with its static arguments, as written."""
    arguments = ", ".join(
        static_argument_to_source(argument) for argument in item.static_arguments
    )
    return f"{item.name}[{arguments}]" if arguments else item.name


def _shown_class(item: DerivingClass) -> str:
    """A class with its static arguments, as diagnostics and titles read it.

    A name an imported module declares reads as its dotted module path
    (``std.grammar.ccg.Category``), never as its flat spelling.
    """
    arguments = ", ".join(
        source_spelling(argument.name)
        if isinstance(argument, QiecTypeName)
        else static_argument_to_source(argument)
        for argument in item.static_arguments
    )
    name = source_spelling(item.name)
    return f"{name}[{arguments}]" if arguments else name


def _shown_family(owner: str, sort: str = ITEM_SORT) -> str:
    """The family of a sort of a signature or deduction, as people read it.

    A signature's item family is named by the signature whatever sorts an
    extension instantiates it at, since the extension the diagnostic or
    law concerns identifies the instantiation.
    """
    return member_name(source_spelling(owner), sort)


def _member(item: DerivingClass) -> str:
    """The member a class derives: its name in snake case."""
    out: list[str] = []
    for index, char in enumerate(local_segment(item.name)):
        if char.isupper() and index:
            out.append("_")
        out.append(char.lower())
    return "".join(out)


def _string(text: str) -> str:
    """A QVR string literal."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _strings(texts: tuple[str, ...]) -> str:
    """A QVR literal of a sequence of strings."""
    sequence = "SeqNil"
    for text in reversed(texts):
        sequence = f"SeqCons({_string(text)}, {sequence})"
    return sequence


class _Fields(dx.Model):
    """The fields of an item constructor a fold's clause may read.

    Parameters
    ----------
    names
        The fields, ``arg0`` onward, one per slot.
    cause
        For an atom no rule or lexicon entry applies to arguments, why it
        has no fields and how to give it slots, as a refusal of a clause
        reading one states it; ``None`` for a constructor whose fields are
        the slots it is applied or declared with.
    """

    names: tuple[str, ...]
    cause: str | None


def _constructor_fields(
    deduction: DeductionDecl,
    sorts: Mapping[str, tuple[str, ...]],
    introducing: Mapping[str, str],
) -> dict[str, _Fields]:
    """Each symbol's fields in a composed deduction's item family.

    An atom has the slots its rules and lexicon apply it at, so an atom
    they never apply to arguments has none; a declared constructor, a
    binder and the bound-variable item have the slots they are declared
    with.

    Parameters
    ----------
    deduction : DeductionDecl
        The composed deduction.
    sorts : Mapping[str, tuple[str, ...]]
        Each symbol's slot sorts (`slot_sorts`).
    introducing : Mapping[str, str]
        Each symbol to the declaration introducing it, as people read it.

    Returns
    -------
    dict[str, _Fields]
        The fields of each symbol, by symbol.
    """
    declared = frozenset(item.name for item in deduction.item_constructors)
    atoms = frozenset(deduction.atoms)
    shown = source_spelling(deduction.name)
    out: dict[str, _Fields] = {}
    for symbol, slots in sorts.items():
        names = tuple(f"arg{position}" for position in range(len(slots)))
        cause = None
        if symbol in atoms and symbol not in declared and not names:
            cause = (
                f"no rule or lexicon entry of {shown} applies the atom "
                f"{source_spelling(symbol)!r} to arguments, so it has no fields; "
                f"a line 'constructor {local_segment(symbol)} : ... -> Item' in "
                f"{introducing[symbol]} declares its slots"
            )
        out[symbol] = _Fields(names=names, cause=cause)
    return out


type _Field = dx.Model | str | int | float | bool | None | tuple[_Field, ...]
"""A field value of a syntax node, as `_respelled` rebuilds it."""


class _Spelling:
    """Placeholders for flat names that source text cannot spell.

    A declaration of an imported module is named ``module.path:name`` in
    the flat program, and ``:`` is no character of a source name, so
    generated source writes a placeholder for such a name and the parsed
    declaration has the placeholder replaced by it (`respelled`).
    """

    def __init__(self) -> None:
        self.names: dict[str, str] = {}

    def __call__(self, name: str) -> str:
        """The spelling of a name in generated source.

        Parameters
        ----------
        name : str
            A flat-program name.

        Returns
        -------
        str
            The name itself when source can spell it, else a placeholder.
        """
        if MODULE_SEPARATOR not in name:
            return name
        for placeholder, spelled in self.names.items():
            if spelled == name:
                return placeholder
        placeholder = f"__deduction_name{len(self.names)}"
        self.names[placeholder] = name
        return placeholder

    def respelled(self, node: dx.Model) -> dx.Model:
        """A parsed node with every placeholder replaced by its name.

        Parameters
        ----------
        node : dx.Model
            A node parsed from generated source.

        Returns
        -------
        dx.Model
            The node, each string field equal to a placeholder replaced.
        """
        if not self.names:
            return node
        changes: dict[str, _Field] = {}
        for field in type(node).__field_specs__:
            value: _Field = getattr(node, field)
            replaced = self._value(value)
            if replaced is not value:
                changes[field] = replaced
        return node.with_(**changes) if changes else node

    def _value(self, value: _Field) -> _Field:
        """One field value with its placeholders replaced."""
        if isinstance(value, str):
            return self.names.get(value, value)
        if isinstance(value, dx.Model):
            return self.respelled(value)
        if isinstance(value, tuple):
            items = tuple(self._value(item) for item in value)
            if any(new is not old for new, old in zip(items, value, strict=True)):
                return items
        return value


def _parse_statements(
    source: str, line: int, col: int, spelling: _Spelling
) -> tuple[Statement, ...]:
    """Parse generated declarations, located at the deduction that needs them."""
    statements: list[Statement] = []
    for statement in parse(source).statements:
        respelled = spelling.respelled(statement.with_(line=line, col=col))
        assert isinstance(respelled, Statement)
        statements.append(respelled)
    return tuple(statements)


def _spellings(origin: str, symbol: str) -> tuple[str, ...]:
    """The names a clause may give a constructor through one part.

    The constructor's member of a part reaching it, as the flat program
    names it and as the part's module spells it.
    """
    flat = member_name(origin, symbol)
    local = member_name(split_module(origin)[1], symbol)
    return (flat,) if local == flat else (flat, local)


def _reaches(
    core: DeductionCore, symbol: str, origin: str, binders: frozenset[str]
) -> bool:
    """Whether a signature's terms, of any sort, include a constructor.

    A signature reaches the symbols it declares or extends, by their origins,
    and the bound-variable item when it reaches a binder.
    """
    if symbol == BOUND_SYMBOL:
        return any(name in binders for name in core.symbols)
    return origin in core.includes


def _paths(
    origins: tuple[str, ...], site: str, reaching: tuple[str, ...]
) -> tuple[str, ...]:
    """The parts a clause may name one constructor through.

    Composition identifies a constructor by its origin, so every part that
    reaches it names the same constructor: its declaring parts
    (``origins``), the signature or deduction whose fold the clause is
    for (``site``), and every included signature extending a declaring
    part (``reaching``). A clause for ``S`` declared by ``Categorial`` may
    thus say ``Categorial.S`` or, in a signature ``Reified extends
    Categorial``, ``Reified.S``; both are the one constructor.

    Parameters
    ----------
    origins : tuple[str, ...]
        The parts declaring the constructor (every part declaring a binder,
        for the bound-variable item).
    site : str
        The signature or deduction whose fold the clause belongs to.
    reaching : tuple[str, ...]
        The included signatures whose items include the constructor.

    Returns
    -------
    tuple[str, ...]
        The parts, each once, declaring parts first.
    """
    return tuple(dict.fromkeys((*origins, site, *reaching)))


def core_instantiation(
    core: DeductionCore,
    deduction: DeductionDecl,
    sorts: Mapping[str, tuple[str, ...]],
) -> str:
    """The prefix of the core's item family as one extension instantiates it.

    The slots the core's own rules leave open (`slot_classes`) take the
    sorts the extension gives them, and so do the slots of an atom the
    core's rules never apply: its arity is the extension's to fix, and
    each of its slots is open. A core with nothing open has one item
    family, ``S.Item``; otherwise its instantiation at the sorts
    ``s_0, s_1, ...`` of its open classes, in their order, followed for
    each atom whose slots the core leaves open (in declaration order) by
    its name and the sorts of those slots, is
    ``S.at_s_0_s_1_..._a_t_0_t_1.Item``. A ``Categorial`` with no rules
    declaring ``S, Fwd, Bwd, span`` is thus instantiated at
    ``Categorial.at_Fwd_item_item_Bwd_item_item_span_int_int_item.Item`` by
    a lexicalized extension. Extensions that agree share one family and
    extensions that differ get one each.

    Raises
    ------
    ReificationError
        If the extension gives two slots of one open class different sorts.
    """
    included = frozenset(core.includes)
    origins = {origin.symbol: origin.origin for origin in deduction.rule_origins}
    binders = frozenset(deduction.binders)
    probe = DeductionDecl(
        name=core.name,
        domain=TypeName(name=core.name),
        codomain=TypeName(name=core.name),
        atoms=tuple(symbol for symbol in core.symbols if symbol not in binders),
        binders=tuple(symbol for symbol in core.symbols if symbol in binders),
        rules=tuple(
            rule for rule in deduction.rules if origins.get(rule.name) in included
        ),
    )
    named = {sort.family: sort.name for sort in deduction.declared_sorts}
    assignment: dict[str, str] = {}
    unconstrained: list[str] = []
    for symbol, classes in slot_classes(probe).items():
        given = sorts.get(symbol, ())
        for sort, required in zip(given, classes, strict=False):
            if is_fixed_sort(required):
                continue
            if assignment.setdefault(required, sort) != sort:
                raise ReificationError(
                    f"deduction {deduction.name} gives the slots of one open class "
                    f"of {core.name} different sorts",
                    deduction.line,
                    deduction.col,
                )
        if len(given) > len(classes):
            unconstrained.append(
                "_".join(
                    (
                        symbol,
                        *(_sort_segment(sort, named) for sort in given[len(classes) :]),
                    )
                )
            )
    if not assignment and not unconstrained:
        return core.name
    ordered = sorted(assignment, key=lambda name: int(name.removeprefix("slot")))
    return member_name(
        core.name,
        "_".join(
            (
                "at",
                *(_sort_segment(assignment[name], named) for name in ordered),
                *unconstrained,
            )
        ),
    )


def _shape(family: QiecFamilyDecl) -> tuple[tuple[str, str], ...]:
    """A family's constructors and their argument types, without locations."""
    return tuple(
        (
            constructor.name,
            ", ".join(
                argument.name
                if isinstance(argument, QiecTypeName)
                else type(argument).__name__
                for argument in constructor.arguments
            ),
        )
        for constructor in family.constructors
    )


def _include_name(
    deduction: DeductionDecl, core: DeductionCore, sort: str = ITEM_SORT
) -> str:
    """``G.include.S``, the inclusion of a core's items into an extension's.

    The inclusion of a declared sort's terms is ``G.include.S.Mode``.

    A core of an imported module is named by its module path and name
    (``G.include.std.grammar.ccg.Categorial``), which no source name can
    otherwise reach.
    """
    module, local = split_module(core.name)
    path = (*(module.split(".") if module is not None else ()), *local.split("."))
    below = () if sort == ITEM_SORT else (sort,)
    return member_name(deduction.name, "include", *path, *below)


def _core_constructors(
    core: DeductionCore, deduction: DeductionDecl, sort: str = ITEM_SORT
) -> tuple[str, ...]:
    """The constructors of a signature's family of one sort.

    Its items are built by its atoms and binders, and, when it has binders,
    the item of a bound variable: a binder's first slot holds that item,
    numbered canonically by binding order, so alpha-equivalent terms are one
    item and the inclusion, which keeps every number, preserves binding. The
    terms of a declared sort are built by the symbols the signature declares
    or includes at that sort.
    """
    if sort != ITEM_SORT:
        origins = _origin_names(deduction)
        return tuple(
            symbol
            for declared in deduction.declared_sorts
            if declared.name == sort
            for symbol in declared.symbols
            if origins[symbol] in core.includes
        )
    binders = frozenset(deduction.binders)
    if any(symbol in binders for symbol in core.symbols):
        return (*core.symbols, BOUND_SYMBOL)
    return core.symbols


def _core_sorts(core: DeductionCore) -> tuple[str, ...]:
    """The sorts of a signature: ``Item`` and its declared ones, in order."""
    return (ITEM_SORT, *core.sorts)


def _family(
    core: DeductionCore,
    sort: str,
    sorts: Mapping[str, tuple[str, ...]],
    deduction: DeductionDecl,
    prefix: str,
) -> QiecFamilyDecl:
    """A core's family of one sort at one instantiation, ``prefix.Item``.

    Its constructors, ``prefix.<atom>``, are typed as the extension types
    them: a slot holding data holds the data type, and a slot of a declared
    sort the core's own family of that sort.
    """
    types = {data.key: data.type for data in deduction.data} | {
        declared.family: QiecTypeName(name=member_name(prefix, declared.name))
        for declared in deduction.declared_sorts
    }
    item = QiecTypeName(name=member_name(prefix, ITEM_SORT))
    family = member_name(prefix, sort)
    line, col = deduction.line, deduction.col
    return QiecFamilyDecl(
        name=family,
        result_kind=QiecTypeKind(line=line, col=col),
        constructors=tuple(
            QiecFamilyConstructor(
                name=member_name(prefix, symbol),
                arguments=tuple(
                    _data_type(slot, types)
                    or (QiecTypeName(name=INT_FIELD) if slot == "int" else item)
                    for slot in sorts.get(symbol, ())
                ),
                result=QiecTypeName(name=family),
                line=line,
                col=col,
            )
            for symbol in _core_constructors(core, deduction, sort)
        ),
        line=line,
        col=col,
    )


def _data_type(sort: str, types: Mapping[str, QiecTypeExpr]) -> QiecTypeExpr | None:
    """The type of the data a slot sort holds.

    Parameters
    ----------
    sort : str
        A slot sort.
    types : Mapping[str, QiecTypeExpr]
        Each data type of the deduction by key.

    Returns
    -------
    QiecTypeExpr | None
        The data type, ``String`` for text, or ``None`` for a sort holding
        no data.
    """
    key = sort_data_key(sort)
    if key is None:
        return None
    return QiecTypeName(name=TEXT_FIELD) if key == TEXT_FIELD else types[key]


def _inclusion(
    core: DeductionCore,
    sort: str,
    sorts: Mapping[str, tuple[str, ...]],
    deduction: DeductionDecl,
    prefix: str,
) -> QiecComputationDecl:
    """The inclusion of a core's terms of one sort into the extension's.

    ``G.include.S`` sends each constructor of the core's instantiation to the
    extension's, and a field that is a term of a sort to its own image.
    """
    spelling = _Spelling()
    name = _include_name(deduction, core, sort)
    symbols = _core_constructors(core, deduction, sort)
    if not symbols:
        # No source spelling exists for a case with zero arms. Its result
        # type is the extension's sort, which may now have constructors.
        return QiecComputationDecl(
            name=name,
            parameters=(
                QiecValueParameter(
                    name="x", type_expr=QiecTypeName(name=member_name(prefix, sort))
                ),
            ),
            result_type=QiecTypeName(name=member_name(deduction.name, sort)),
            effects=QiecEffectRow(),
            body=QiecCaseComputation(
                scrutinee=LetExprVar(name="x"),
                branches=(),
                line=deduction.line,
                col=deduction.col,
            ),
            line=deduction.line,
            col=deduction.col,
        )
    source_family = spelling(member_name(prefix, sort))
    target_family = spelling(member_name(deduction.name, sort))
    images_of = {"item": spelling(_include_name(deduction, core))} | {
        data_sort(declared.family): spelling(
            _include_name(deduction, core, declared.name)
        )
        for declared in deduction.declared_sorts
    }
    lines = [
        f"define __include(x : {source_family}) : {target_family} !{{}} =",
        "    case x",
    ]
    for symbol in symbols:
        fields = sorts.get(symbol, ())
        source = spelling(member_name(prefix, symbol))
        target = spelling(member_name(deduction.name, symbol))
        if not fields:
            lines += [f"        {source} =>", f"            return {target}"]
            continue
        names = [f"a{position}" for position in range(len(fields))]
        lines.append(f"        {source}({', '.join(names)}) =>")
        images: list[str] = []
        for position, slot in enumerate(fields):
            include = images_of.get("item" if slot.startswith("slot") else slot)
            if include is None:
                images.append(names[position])
                continue
            lines.append(f"            let b{position} <- {include}({names[position]})")
            images.append(f"b{position}")
        lines.append(f"            return {target}({', '.join(images)})")
    (statement,) = _parse_statements(
        "\n".join(lines) + "\n", deduction.line, deduction.col, spelling
    )
    assert isinstance(statement, QiecComputationDecl)
    return statement.with_(name=name)


def _targets(
    item: DerivingClass, sorts: tuple[str, ...], owner: str, located: DeductionDecl
) -> dict[str, QiecStaticArgument]:
    """The target of each sort in a class derived through morphisms.

    Parameters
    ----------
    item : DerivingClass
        The class.
    sorts : tuple[str, ...]
        The sorts of the signature or deduction deriving it, in order.
    owner : str
        How a refusal names that signature or deduction.
    located : DeductionDecl
        The deduction, for the location of a class with none.

    Returns
    -------
    dict[str, QiecStaticArgument]
        The target by sort.

    Raises
    ------
    ReificationError
        If it has another number of targets than there are sorts.
    """
    if len(item.static_arguments) != len(sorts):
        raise ReificationError(
            f"{owner} derives {_shown_class(item)} through morphisms; a fold along "
            "a signature morphism takes one target type per sort, and its sorts "
            f"are {', '.join(sorts)}, in this order",
            item.line or located.line,
            item.col or located.col,
        )
    return dict(zip(sorts, item.static_arguments, strict=True))


class _Fold(dx.Model):
    """A class the items of a deduction derive through its cores' morphisms.

    Parameters
    ----------
    item
        The class as the first core deriving it states it.
    morphisms
        The ``via`` morphisms of every core deriving it, nearest first.
    sorts
        The sorts those cores give a target.
    targets
        The target of each, in the order of ``sorts``.
    """

    item: DerivingClass
    morphisms: tuple[str, ...]
    sorts: tuple[str, ...]
    targets: tuple[QiecStaticArgument, ...]

    def joined(
        self,
        item: DerivingClass,
        targets: Mapping[str, QiecStaticArgument],
        deduction: DeductionDecl,
        earlier: bool = False,
    ) -> _Fold:
        """The class with another part's morphisms and targets.

        Parameters
        ----------
        item : DerivingClass
            The class as the other part states it.
        targets : Mapping[str, QiecStaticArgument]
            The targets that part gives.
        deduction : DeductionDecl
            The deduction, for a refusal.
        earlier : bool
            Whether the other part's clauses take precedence.

        Returns
        -------
        _Fold
            The class with the targets and morphisms of both.

        Raises
        ------
        ReificationError
            If the two give one sort different targets.
        """
        known = dict(zip(self.sorts, self.targets, strict=True))
        for sort, target in targets.items():
            other = known.setdefault(sort, target)
            if static_argument_to_source(other) != static_argument_to_source(target):
                raise ReificationError(
                    f"deduction {source_spelling(deduction.name)} takes "
                    f"{source_spelling(item.name)} with two targets for the sort "
                    f"{sort}, {static_argument_to_source(other)} and "
                    f"{static_argument_to_source(target)}; a sort has one target",
                    item.line or deduction.line,
                    item.col or deduction.col,
                )
        return self.with_(
            item=item if earlier else self.item,
            morphisms=(*item.morphisms, *self.morphisms)
            if earlier
            else (*self.morphisms, *item.morphisms),
            sorts=tuple(known),
            targets=tuple(known.values()),
        )

    def over(self, deduction: DeductionDecl) -> DerivingClass:
        """The class with one target per sort of a deduction.

        Parameters
        ----------
        deduction : DeductionDecl
            The deduction.

        Returns
        -------
        DerivingClass
            The class, its targets in the deduction's order of sorts.

        Raises
        ------
        ReificationError
            If a sort of the deduction has no target.
        """
        known = dict(zip(self.sorts, self.targets, strict=True))
        sorts = _deduction_sorts(deduction)
        for sort in sorts:
            if sort not in known:
                raise ReificationError(
                    f"deduction {source_spelling(deduction.name)} takes "
                    f"{_shown_class(self.item)} from a signature it extends and has "
                    f"the sort {sort}, for which it has no target; derive "
                    f"{source_spelling(self.item.name)} in the deduction with one "
                    f"target per sort, in the order {', '.join(sorts)}",
                    self.item.line or deduction.line,
                    self.item.col or deduction.col,
                )
        return self.item.with_(static_arguments=tuple(known[sort] for sort in sorts))


def _deduction_sorts(deduction: DeductionDecl) -> tuple[str, ...]:
    """The sorts of a deduction: ``Item`` and its declared ones, in order."""
    return (ITEM_SORT, *(sort.name for sort in deduction.declared_sorts))


def _fold_key(item: DerivingClass) -> str:
    """What identifies a class derived through morphisms across its parts.

    Two parts derive one class when they fold items into one type; each may
    give targets for sorts the other does not have.
    """
    return _class_key(item.with_(static_arguments=item.static_arguments[:1]))


def _inhabited(
    core: DeductionCore,
    tables: Mapping[str, Mapping[str, tuple[str, ...]]],
    deduction: DeductionDecl,
) -> frozenset[str]:
    """The sorts of a core that have a finite term.

    Parameters
    ----------
    core : DeductionCore
        The core.
    tables : Mapping[str, Mapping[str, tuple[str, ...]]]
        Each sort's constructors with their slot sorts (`sort_tables`).
    deduction : DeductionDecl
        The deduction extending it.

    Returns
    -------
    frozenset[str]
        The least set of sorts each having a constructor whose every field
        that is a term of a sort is of a sort in the set.
    """
    families = {
        data_sort(sort.family): sort.name for sort in deduction.declared_sorts
    } | {"item": ITEM_SORT}
    found: frozenset[str] = frozenset()
    while True:
        grown = found | {
            sort
            for sort in _core_sorts(core)
            if any(
                all(
                    slot not in families or families[slot] in found
                    for slot in tables[sort].get(symbol, ())
                )
                for symbol in _core_constructors(core, deduction, sort)
            )
        }
        if grown == found:
            return found
        found = grown


def _algebra(
    item: DerivingClass,
    parts: tuple[str, ...],
    owner: str,
    renaming: Mapping[str, str],
    described: Mapping[str, str],
    fields: Mapping[str, _Fields],
    shown: str,
    index: int,
    located: DeductionDecl,
) -> tuple[Statement, ...]:
    """The meta computations copairing a fold's morphisms for an item family.

    Parameters
    ----------
    item : DerivingClass
        The class, as the core derives it.
    parts : tuple[str, ...]
        The ``via`` morphisms, the first taking precedence.
    owner : str
        The deduction or signature whose item family ``owner.Item`` the
        fold is over.
    renaming : Mapping[str, str]
        Each spelling a clause may name a constructor by (its origin's
        member, as the declaring module spells it or in the flat program)
        to the family's constructor.
    described : Mapping[str, str]
        Each constructor of the family to how a refusal describes it: the
        constructor as people read it and the declaration introducing it.
    fields : Mapping[str, _Fields]
        Each constructor of the family to the fields a clause for it may
        read and, for an atom nothing applies, why it has none.
    shown : str
        The item family as people read it.
    index : int
        The class's position, which keeps the generated names apart.
    located : DeductionDecl
        The deduction the declarations are generated for, for locations.

    Returns
    -------
    tuple[Statement, ...]
        ``meta define`` declarations; the first is the copaired morphism.
    """
    deduction = located
    spelling = _Spelling()
    base = member_name(owner, f"algebra{index}")
    names = {
        "algebra": base,
        "clauses": member_name(base, "clauses"),
        "rename": member_name(base, "rename"),
        "name": member_name(base, "name"),
        "has": member_name(base, "has"),
        "missing": member_name(base, "missing"),
        "described": member_name(base, "described"),
        "overreach": member_name(base, "overreach"),
        "overreach_clauses": member_name(base, "overreach_clauses"),
        "fields": member_name(base, "fields"),
        "shape": member_name(base, "shape"),
        "stray": member_name(base, "stray"),
    }
    # An item constructor's fields are ``arg0`` onward. A template's name
    # outside its own constructor's fields may be a constant of the module,
    # unless it is a field name of the family: these, up to one past the
    # widest constructor's last.
    widest = max((len(shape.names) for shape in fields.values()), default=0)
    item_fields = _strings(tuple(f"arg{position}" for position in range(widest + 1)))
    spelled = {key: spelling(name) for key, name in names.items()}
    sequence = "SeqNil"
    for position in reversed(range(len(parts))):
        sequence = f"SeqCons(m{position}, {sequence})"
    constructors = "SeqNil"
    for constructor in reversed(tuple(described)):
        constructors = f"SeqCons({_string(constructor)}, {constructors})"
    lines: list[str] = [
        "meta define __algebra : Morph !{refusal} =",
        *(
            f"    let m{position} <- {spelling(part)}()"
            for position, part in enumerate(parts)
        ),
        f"    let clauses <- {spelled['clauses']}({sequence})",
        f"    let missing <- {spelled['missing']}(clauses, {constructors})",
        "    case missing",
        "        SeqCons(constructor, _) =>",
        f"            let description <- {spelled['described']}(constructor)",
        f"            let refused <- refuse[Morph]({_string(f'the fold {_shown_class(item)} over {shown} has no algebra for constructor ')} + description + {_string('; give it a clause in a via morphism')})",
        "            return refused",
        "        SeqNil =>",
        f"            let overreach <- {spelled['overreach']}({sequence}, SeqNil)",
        "            case overreach",
        "                SeqCons(reason, _) =>",
        "                    let refused <- refuse[Morph](reason)",
        "                    return refused",
        "                SeqNil =>",
        "                    return Morph(clauses)",
        "",
        # The clause the fold uses for each constructor is the first one
        # naming it, so a later clause for the same constructor is never
        # read and its template is not checked.
        "meta define __overreach(parts : Seq[Morph], seen : Seq[String]) : Seq[String] !{} =",
        "    case parts",
        "        SeqNil =>",
        "            return SeqNil",
        "        SeqCons(Morph(clauses), rest) =>",
        f"            let found <- {spelled['overreach_clauses']}(clauses, rest, seen)",
        "            return found",
        "",
        "meta define __overreach_clauses(clauses : Seq[MorphClause], rest : Seq[Morph], seen : Seq[String]) : Seq[String] !{} =",
        "    case clauses",
        "        SeqNil =>",
        f"            let found <- {spelled['overreach']}(rest, seen)",
        "            return found",
        "        SeqCons(MorphClause(written, template), tail) =>",
        f"            let own <- {spelled['name']}(written)",
        f"            let known <- seq_contains({_strings(tuple(fields))}, own)",
        "            let used <- seq_contains(seen, own)",
        "            if used then",
        f"                let found <- {spelled['overreach_clauses']}(tail, rest, seen)",
        "                return found",
        "            else",
        "                if known then",
        f"                    let readable <- {spelled['fields']}(own)",
        "                    let unbound <- value_unbound(template, readable)",
        f"                    let stray <- {spelled['stray']}(unbound)",
        "                    case stray",
        "                        SeqCons(read, _) =>",
        f"                            let description <- {spelled['described']}(own)",
        f"                            let shape <- {spelled['shape']}(own, readable)",
        f"                            return SeqCons({_string('the clause ')} + written + {_string(f' of the fold {_shown_class(item)} over {shown} reads ')} + read + {_string(', which is not a field of ')} + description + {_string(': ')} + shape, SeqNil)",
        "                        SeqNil =>",
        f"                            let found <- {spelled['overreach_clauses']}(tail, rest, SeqCons(own, seen))",
        "                            return found",
        "                else",
        f"                    let found <- {spelled['overreach_clauses']}(tail, rest, seen)",
        "                    return found",
        "",
        "meta define __stray(reads : Seq[String]) : Seq[String] !{} =",
        "    case reads",
        "        SeqNil =>",
        "            return SeqNil",
        "        SeqCons(read, rest) =>",
        f"            let field <- seq_contains({item_fields}, read)",
        "            if field then",
        "                return SeqCons(read, SeqNil)",
        "            else",
        f"                let found <- {spelled['stray']}(rest)",
        "                return found",
        "",
        "meta define __fields(constructor : String) : Seq[String] !{} =",
        "    case constructor",
        *(
            line
            for constructor, shape in fields.items()
            for line in (
                f"        {_string(constructor)} =>",
                f"            return {_strings(shape.names)}",
            )
        ),
        "        _ =>",
        "            return SeqNil",
        "",
        "meta define __shape(constructor : String, readable : Seq[String]) : String !{} =",
        "    case constructor",
        *(
            line
            for constructor, shape in fields.items()
            if shape.cause is not None
            for line in (
                f"        {_string(constructor)} =>",
                f"            return {_string(shape.cause)}",
            )
        ),
        "        _ =>",
        "            let shown <- quoted_fields_shown(readable)",
        "            return shown",
        "",
        "meta define __clauses(parts : Seq[Morph]) : Seq[MorphClause] !{} =",
        "    case parts",
        "        SeqNil =>",
        "            return SeqNil",
        "        SeqCons(Morph(clauses), rest) =>",
        f"            let tail <- {spelled['clauses']}(rest)",
        f"            let renamed <- {spelled['rename']}(clauses, tail)",
        "            return renamed",
        "",
        "meta define __rename(clauses : Seq[MorphClause], tail : Seq[MorphClause]) : Seq[MorphClause] !{} =",
        "    case clauses",
        "        SeqNil =>",
        "            return tail",
        "        SeqCons(MorphClause(constructor, template), rest) =>",
        f"            let renamed <- {spelled['rename']}(rest, tail)",
        f"            let own <- {spelled['name']}(constructor)",
        "            return SeqCons(MorphClause(own, template), renamed)",
        "",
        "meta define __name(constructor : String) : String !{} =",
        "    case constructor",
        *(
            line
            for source, target in renaming.items()
            for line in (
                f"        {_string(source)} =>",
                f"            return {_string(target)}",
            )
        ),
        "        _ =>",
        "            return constructor",
        "",
        "meta define __has(clauses : Seq[MorphClause], constructor : String) : Bool !{} =",
        "    case clauses",
        "        SeqNil =>",
        "            return false",
        "        SeqCons(MorphClause(name, _), rest) =>",
        "            if name == constructor then",
        "                return true",
        "            else",
        f"                let found <- {spelled['has']}(rest, constructor)",
        "                return found",
        "",
        "meta define __missing(clauses : Seq[MorphClause], constructors : Seq[String]) : Seq[String] !{} =",
        "    case constructors",
        "        SeqNil =>",
        "            return SeqNil",
        "        SeqCons(constructor, rest) =>",
        f"            let found <- {spelled['has']}(clauses, constructor)",
        "            if found then",
        f"                let others <- {spelled['missing']}(clauses, rest)",
        "                return others",
        "            else",
        "                return SeqCons(constructor, SeqNil)",
        "",
        "meta define __described(constructor : String) : String !{} =",
        "    case constructor",
        *(
            line
            for constructor, description in described.items()
            for line in (
                f"        {_string(constructor)} =>",
                f"            return {_string(description)}",
            )
        ),
        "        _ =>",
        "            return constructor",
    ]
    statements = _parse_statements(
        "\n".join(lines) + "\n", deduction.line, deduction.col, spelling
    )
    placeholders = {
        "__algebra": names["algebra"],
        "__clauses": names["clauses"],
        "__rename": names["rename"],
        "__name": names["name"],
        "__has": names["has"],
        "__missing": names["missing"],
        "__described": names["described"],
        "__overreach": names["overreach"],
        "__overreach_clauses": names["overreach_clauses"],
        "__fields": names["fields"],
        "__shape": names["shape"],
        "__stray": names["stray"],
    }
    renamed: list[Statement] = []
    for statement in statements:
        assert isinstance(statement, MetaDecl)
        declaration = statement.declaration
        assert isinstance(declaration, QiecComputationDecl)
        renamed.append(
            statement.with_(
                declaration=declaration.with_(name=placeholders[declaration.name])
            )
        )
    return tuple(renamed)


def _naturality(
    item: DerivingClass,
    core: DeductionCore,
    deduction: DeductionDecl,
    prefix: str,
    sort: str,
) -> TestDecl:
    """The law that a fold of an extension restricts to the core's fold.

    Parameters
    ----------
    item : DerivingClass
        The class, with one target per sort of the deduction.
    core : DeductionCore
        The core.
    deduction : DeductionDecl
        The extension.
    prefix : str
        The prefix of the core's families (`core_instantiation`).
    sort : str
        The sort of the terms the law is about.

    Returns
    -------
    TestDecl
        The property.

    Raises
    ------
    ReificationError
        If the sort's target is no named family.
    """
    targets = dict(zip(_deduction_sorts(deduction), item.static_arguments, strict=True))
    target = targets[sort]
    if not isinstance(target, QiecTypeName):
        raise ReificationError(
            f"deduction signature {source_spelling(core.name)} derives "
            f"{_shown_class(item)} through morphisms into a type that is not a "
            "named family; the naturality law compares the folds by the target "
            "family's eq",
            item.line or deduction.line,
            item.col or deduction.col,
        )
    member = _member(item)
    core_family = member_name(prefix, sort)
    family = member_name(deduction.name, sort)
    include = _include_name(deduction, core, sort)
    # The extension identifies the instantiation, so the title names the
    # family its signature declares.
    title = (
        f"{member} of {_shown_family(core.name, sort)} is natural along its "
        f"inclusion into {_shown_family(deduction.name, sort)}"
    )
    spelling = _Spelling()
    source = (
        f"property {_string(title)} forall (x : {spelling(core_family)}) =\n"
        f"    expect {spelling(member_name(target.name, 'eq'))}("
        f"{spelling(member_name(core_family, member))}(x), "
        f"{spelling(member_name(family, member))}({spelling(include)}(x)))\n"
    )
    (test,) = parse(source).tests
    respelled = spelling.respelled(test.with_(line=deduction.line, col=deduction.col))
    assert isinstance(respelled, TestDecl)
    return respelled


def reify_cores(module: Module) -> Module:
    """Generate the core families, inclusions, folds, and laws of a module.

    Parameters
    ----------
    module : Module
        A module whose deductions are composed.

    Returns
    -------
    Module
        The module itself when no extended signature derives a class;
        otherwise the module with each such signature's item family and
        its classes, each extension's inclusion and copaired classes, and
        the naturality law of each fold.

    Raises
    ------
    ReificationError
        If two extensions type a core constructor differently, or a fold
        has another number of target types than its signature has sorts.
    """
    if not any(
        isinstance(statement, DeductionDecl)
        and any(core.deriving for core in statement.cores)
        for statement in module.statements
    ):
        return module
    families: dict[str, tuple[tuple[QiecFamilyDecl, ...], str]] = {}
    generated: list[Statement] = []
    laws: list[TestDecl] = []
    statements: list[Statement] = []
    for statement in module.statements:
        if not (
            isinstance(statement, DeductionDecl)
            and any(core.deriving for core in statement.cores)
        ):
            statements.append(statement)
            continue
        deduction = statement
        tables = sort_tables(deduction)
        sorts = tables[ITEM_SORT]
        origins = _origin_names(deduction)
        cores = {core.name for core in deduction.cores}
        introducing = {
            symbol: (
                f"deduction {source_spelling(origin)}"
                if origin == deduction.name
                else f"deduction signature {source_spelling(origin)}"
                if origin in cores
                else f"lexicon module {source_spelling(origin)}"
            )
            for symbol, origin in origins.items()
        }
        binders = frozenset(deduction.binders)
        symbol_fields = _constructor_fields(
            deduction,
            {
                symbol: slots
                for table in tables.values()
                for symbol, slots in table.items()
            },
            introducing,
        )
        # Each constructor's declaring parts; the bound-variable item
        # belongs to every part declaring a binder, and its description
        # names the first.
        declaring: dict[str, tuple[str, ...]] = {
            symbol: (origin,) for symbol, origin in origins.items()
        }
        if deduction.binders:
            binding = tuple(
                dict.fromkeys(origins[binder] for binder in deduction.binders)
            )
            declaring[BOUND_SYMBOL] = binding
            introducing[BOUND_SYMBOL] = introducing[deduction.binders[0]]
        own_constructors = {
            member_name(deduction.name, symbol): (
                f"{source_spelling(member_name(deduction.name, symbol))}, which "
                f"{description} introduces"
            )
            for symbol, description in introducing.items()
        }
        renaming = {
            spelled: member_name(deduction.name, symbol)
            for symbol, parts in declaring.items()
            for part in _paths(
                parts,
                deduction.name,
                tuple(
                    core.name
                    for core in deduction.cores
                    if _reaches(core, symbol, parts[0], binders)
                ),
            )
            for spelled in _spellings(part, symbol)
        }
        derived = {_class_key(item): item for item in deduction.deriving}
        inherited: dict[str, DerivingClass] = {}
        folded: dict[str, _Fold] = {}
        prefixes: dict[str, str] = {}
        for core in reversed(deduction.cores):
            if not core.deriving:
                continue
            prefix = core_instantiation(core, deduction, sorts)
            prefixes[core.name] = prefix
            family = tuple(
                _family(core, sort, tables[sort], deduction, prefix)
                for sort in _core_sorts(core)
            )
            constructors = tuple(
                symbol
                for sort in _core_sorts(core)
                for symbol in _core_constructors(core, deduction, sort)
            )
            targets = {
                _fold_key(item): _targets(
                    item,
                    _core_sorts(core),
                    f"deduction signature {source_spelling(core.name)}",
                    deduction,
                )
                for item in core.deriving
                if item.morphisms
            }
            known = families.get(prefix)
            if known is not None and tuple(map(_shape, known[0])) != tuple(
                map(_shape, family)
            ):
                # One instantiation fixes the sort of every slot the core's
                # rules leave open; the others are fixed by those rules, so
                # an extension typing one otherwise is no extension of them.
                shown = source_spelling(core.name)
                raise ReificationError(
                    f"deductions {source_spelling(known[1])} and "
                    f"{source_spelling(deduction.name)} both extend {shown} and "
                    f"give its open slots the same sorts, but type a slot {shown}'s "
                    "rules fix differently",
                    deduction.line,
                    deduction.col,
                )
            if known is None:
                families[prefix] = (family, deduction.name)
                generated.extend(family)
                below = tuple(
                    part for part in deduction.cores if part.name in core.includes
                )
                core_constructors = {
                    member_name(prefix, symbol): (
                        f"{source_spelling(member_name(core.name, symbol))}, which "
                        "deduction signature "
                        f"{source_spelling(declaring[symbol][0])} introduces"
                    )
                    for symbol in constructors
                }
                core_renaming = {
                    spelled: member_name(prefix, symbol)
                    for symbol in constructors
                    for spelled in (
                        *(
                            spelled
                            for part in _paths(
                                declaring[symbol],
                                core.name,
                                tuple(
                                    part.name
                                    for part in below
                                    if _reaches(
                                        part, symbol, declaring[symbol][0], binders
                                    )
                                ),
                            )
                            for spelled in _spellings(part, symbol)
                        ),
                        member_name(prefix, symbol),
                    )
                }
                core_classes: list[DerivingClass] = []
                for position, item in enumerate(core.deriving):
                    if not item.morphisms:
                        core_classes.append(item)
                        continue
                    algebra = _algebra(
                        item,
                        item.morphisms,
                        prefix,
                        core_renaming,
                        core_constructors,
                        {
                            member_name(prefix, symbol): symbol_fields[symbol]
                            for symbol in constructors
                        },
                        _shown_family(core.name),
                        position,
                        deduction,
                    )
                    generated.extend(algebra)
                    head = algebra[0]
                    assert isinstance(head, MetaDecl)
                    core_classes.append(item.with_(morphisms=(head.declaration.name,)))
                # The core's fold concerns the signature, so it is derived,
                # and refused, where the signature derives it.
                generated.append(
                    DerivingDecl(
                        classes=tuple(core_classes),
                        family=member_name(prefix, "Item"),
                        shown=_shown_family(core.name),
                        sorts=tuple(member_name(prefix, sort) for sort in core.sorts),
                        line=core_classes[0].line if core_classes else deduction.line,
                        col=core_classes[0].col if core_classes else deduction.col,
                    )
                )
            generated.extend(
                _inclusion(core, sort, tables[sort], deduction, prefix)
                for sort in _core_sorts(core)
            )
            for item in core.deriving:
                if not item.morphisms:
                    inherited.setdefault(_class_key(item), item)
                    continue
                key = _fold_key(item)
                folded[key] = (
                    folded[key].joined(item, targets[key], deduction)
                    if key in folded
                    else _Fold(
                        item=item,
                        morphisms=item.morphisms,
                        sorts=tuple(targets[key]),
                        targets=tuple(targets[key].values()),
                    )
                )
        classes: list[DerivingClass] = []
        # An inherited class is derived for the deduction's items, so it is
        # derived, and refused, where the deduction is declared.
        for key, item in inherited.items():
            own = derived.pop(key, None)
            classes.append(
                item.with_(line=deduction.line, col=deduction.col)
                if own is None
                else own
            )
        for position, (key, fold) in enumerate(folded.items()):
            own = next(
                (
                    item
                    for item in deduction.deriving
                    if item.static_arguments and _fold_key(item) == key
                ),
                None,
            )
            if own is None:
                fold = fold.with_(
                    item=fold.item.with_(line=deduction.line, col=deduction.col)
                )
            else:
                derived.pop(_class_key(own))
                fold = fold.joined(
                    own,
                    _targets(
                        own,
                        _deduction_sorts(deduction),
                        f"deduction {source_spelling(deduction.name)}",
                        deduction,
                    ),
                    deduction,
                    earlier=True,
                )
            template = fold.over(deduction)
            algebra = _algebra(
                template,
                fold.morphisms,
                deduction.name,
                renaming,
                own_constructors,
                {
                    member_name(deduction.name, symbol): fields
                    for symbol, fields in symbol_fields.items()
                },
                _shown_family(deduction.name),
                position,
                deduction,
            )
            generated.extend(algebra)
            first = algebra[0]
            assert isinstance(first, MetaDecl)
            classes.append(template.with_(morphisms=(first.declaration.name,)))
            if split_module(deduction.name)[0] is not None:
                # A flat program's tests are its root module's; an imported
                # deduction's laws are tests of the module declaring it.
                continue
            for core in deduction.cores:
                if not any(
                    item.morphisms and _fold_key(item) == key for item in core.deriving
                ):
                    continue
                # A sort whose every constructor holds a term of a sort with
                # no finite term has none either, so its law holds vacuously
                # and has no case to test.
                inhabited = _inhabited(core, tables, deduction)
                laws.extend(
                    _naturality(template, core, deduction, prefixes[core.name], sort)
                    for sort in _core_sorts(core)
                    if sort in inhabited
                )
        classes.extend(derived.values())
        statements.append(
            deduction.with_(
                deriving=tuple(classes),
                cores=tuple(core.with_(deriving=()) for core in deduction.cores),
            )
        )
    first = next(
        index
        for index, statement in enumerate(statements)
        if isinstance(statement, DeductionDecl) and statement.cores
    )
    statements[first + 1 : first + 1] = generated
    return module.with_(statements=tuple(statements), tests=(*module.tests, *laws))


__all__ = [
    "ReificationError",
    "open_atoms",
    "reify_cores",
    "slot_classes",
    "slot_sorts",
    "sort_tables",
]
