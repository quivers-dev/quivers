"""Deductions whose terms have several sorts.

A declared sort is a family of the deduction beside ``Item``, and a slot of
the sort holds a value of that family. These tests pin that every engine
derives with a sort what it derives with one constructor per term of the
sort, how a name is read at the sort of its slot, and the refusals.
"""

from __future__ import annotations

import math
import re

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl.ast_nodes import (
    DeductionDecl,
    DeductionItemConstructor,
    DeductionSignatureDecl,
    Module,
    SortedAtom,
    Statement,
)
from quivers.dsl.ast_nodes.structural import SortDecl
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
from quivers.dsl.emit import module_to_source, static_argument_to_source
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.stochastic.agenda import DeductionSystem
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes
from tests.dsl.deductions._support import reference_weight

SENTENCES = (("a", "a"), ("a", "a", "a"), ("b", "a"), ("b", "b", "a"), ("a", "b"))

_HEADER = """import std.semiring

object Token : FinSet 2

family Mode : Type deriving (Eq)
    constructor Unmoded : Mode

"""

# Words are items or functors at one of two modes; only the starred mode
# composes, so a derivation depends on the mode an item holds.
_WITH_A_SORT = """deduction signature Moded
    atoms S
    constructor span : Nat, Nat, Item -> Item
    constructor Fwd : Mode, Item, Item -> Item
    rule apply : span(I, K, Fwd(M, X, Y)), span(K, J, Y) |- span(I, J, X)
    rule compose : span(I, K, Fwd(Star, X, Y)), span(K, J, Fwd(Star, Y, Z)) |- span(I, J, Fwd(Star, X, Z))

"""

_WITH_TWO_ATOMS = """deduction signature Moded
    atoms S
    constructor span : Nat, Nat, Item -> Item
    constructor StarFwd : Item, Item -> Item
    constructor PlainFwd : Item, Item -> Item
    rule apply_star : span(I, K, StarFwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule apply_plain : span(I, K, PlainFwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule compose : span(I, K, StarFwd(X, Y)), span(K, J, StarFwd(Y, Z)) |- span(I, J, StarFwd(X, Z))

"""

_GRAMMAR = """deduction G[W = std.semiring.LogProb] : Token -> Token [start=S, depth=4]
    extends Moded
    lexicon
        "a" : S = S
        "a" : {star} = S
        "a" : {plain} = S
        "b" : {plain} = S
"""

_FACTS = """deduction F[W = std.semiring.Boolean] : Token -> Token
    extends Moded

define closed(facts : F.WeightedItems, wanted : F.Item) : Bool !{} =
    let rows <- F.closure(facts)
    holds(rows, wanted)

define holds(rows : F.WeightedItems, wanted : F.Item) : Bool !{} =
    case rows
        F.weighted_nil =>
            return false
        F.weighted_cons(item, weight, tail) =>
            let same = item == wanted
            if same then
                return weight
            else
                holds(tail, wanted)

define proved(facts : F.WeightedItems, wanted : F.Item) : Bool !{} =
    let result <- F.Certificate.search(facts, wanted, 50, 10000, F.SearchOrder.Earliest)
    case result
        F.WitnessResult.Proved(proof) =>
            let checked <- F.Certificate.check(facts, wanted, proof)
            case checked
                F.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false

define both(facts : F.WeightedItems, wanted : F.Item) : Bool * Bool !{} =
    let c <- closed(facts, wanted)
    let p <- proved(facts, wanted)
    return (c, p)

"""

_QUERY = """test "{title}" =
    let facts = F.weighted_cons(F.span(0, 1, {left}), true, F.weighted_cons(F.span(1, 2, {right}), true, F.weighted_nil))
    let wanted = F.span(0, 2, {goal})
    expect both(facts, wanted) == ({holds}, {holds})

"""


def _sorted(
    source: str,
    part: str,
    sorts: tuple[str, ...],
    atoms: dict[str, str],
    results: dict[str, str] | None = None,
) -> Module:
    """A parsed source with sorts added to one of its deductions.

    Parameters
    ----------
    source : str
        The source.
    part : str
        The deduction or deduction signature that declares the sorts.
    sorts : tuple[str, ...]
        The sorts.
    atoms : dict[str, str]
        Each atom of a declared sort, with its sort.
    results : dict[str, str] or None
        The sort each item constructor of the part builds, when not ``Item``.

    Returns
    -------
    Module
        The module.
    """
    return _with_sorts(interpret_source(source).module, part, sorts, atoms, results)


def _with_sorts(
    module: Module,
    part: str,
    sorts: tuple[str, ...],
    atoms: dict[str, str],
    results: dict[str, str] | None = None,
) -> Module:
    """A module with sorts added to one of its deductions (`_sorted`)."""
    built = results or {}
    statements: list[Statement] = []
    for statement in module.statements:
        if (
            isinstance(statement, DeductionSignatureDecl | DeductionDecl)
            and statement.name == part
        ):
            line = statement.line
            statement = statement.with_(
                sorts=tuple(
                    SortDecl(name=name, kind="object", line=line) for name in sorts
                ),
                sorted_atoms=tuple(
                    SortedAtom(atom=atom, sort=sort, line=line)
                    for atom, sort in atoms.items()
                ),
                item_constructors=tuple(
                    _resulting(item, built) for item in statement.item_constructors
                ),
            )
        statements.append(statement)
    return module.with_(statements=tuple(statements))


def _resulting(
    item: DeductionItemConstructor, built: dict[str, str]
) -> DeductionItemConstructor:
    """A constructor at the sort a test gives it.

    Parameters
    ----------
    item : DeductionItemConstructor
        The constructor as parsed.
    built : dict[str, str]
        The sorts of the constructors that build no item.

    Returns
    -------
    DeductionItemConstructor
        The constructor.
    """
    return item.with_(result=built[item.name]) if item.name in built else item


def _moded(source: str) -> Module:
    """A source whose signature ``Moded`` has the sort ``Mode`` of two atoms."""
    return _flat(
        source.replace(
            "deduction signature Moded\n",
            "deduction signature Moded\n"
            "    sorts\n        Mode : object\n"
            "    atoms Star, Plain : Mode\n",
        )
    )


def _flat(source: str) -> Module:
    """The flat program of a source."""
    return interpret_source(source).module


def _agenda(module: Module, name: str) -> DeductionSystem:
    """The agenda system of one deduction of a module."""
    deductions = getattr(Compiler(module).compile(), "deductions")
    system = deductions[name]
    assert isinstance(system, DeductionSystem)
    return system


def _outcomes(module: Module) -> dict[str, str]:
    """Each test's outcome in a module, by title."""
    expansion = expand_meta(
        compose_deductions(module), module_name="main", file_path="main.qvr"
    )
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


SORTED = _moded(
    _HEADER
    + _WITH_A_SORT
    + _GRAMMAR.format(star="Fwd(Star, S, S)", plain="Fwd(Plain, S, S)")
)
FLAT = _flat(
    _HEADER
    + _WITH_TWO_ATOMS
    + _GRAMMAR.format(star="StarFwd(S, S)", plain="PlainFwd(S, S)")
)


def test_the_agenda_weighs_sorted_items_as_it_weighs_one_atom_per_mode() -> None:
    """Mutation caught: a mode slot that matches every mode."""
    ours, theirs = _agenda(SORTED, "G"), _agenda(FLAT, "G")
    weights = [
        (
            float(ours(list(words)).goal_weight()),
            float(theirs(list(words)).goal_weight()),
        )
        for words in SENTENCES
    ]
    assert all(one == pytest.approx(two) for one, two in weights)
    assert any(math.isfinite(one) and one > 0 for one, _ in weights)


def test_the_reference_machine_weighs_sorted_items_alike() -> None:
    ours, theirs = (
        lower_qvr_to_qiec(module, file_path="main.qvr") for module in (SORTED, FLAT)
    )
    for words in SENTENCES:
        one, two = (
            reference_weight(module, words, name="G") for module in (ours, theirs)
        )
        assert one == pytest.approx(two)


def test_the_closure_and_the_search_derive_with_sorted_items() -> None:
    """Both engines over facts match and build terms of the sort."""
    queries = "".join(
        _QUERY.format(title=title, left=left, right=right, goal=goal, holds=holds)
        for title, left, right, goal, holds in (
            (
                "stars compose",
                "F.Fwd(F.Star, F.S, F.S)",
                "F.Fwd(F.Star, F.S, F.S)",
                "F.Fwd(F.Star, F.S, F.S)",
                "true",
            ),
            (
                "plain functors do not",
                "F.Fwd(F.Plain, F.S, F.S)",
                "F.Fwd(F.Plain, F.S, F.S)",
                "F.Fwd(F.Plain, F.S, F.S)",
                "false",
            ),
            ("every mode applies", "F.Fwd(F.Plain, F.S, F.S)", "F.S", "F.S", "true"),
        )
    )
    outcomes = _outcomes(_moded(_HEADER + _WITH_A_SORT + _FACTS + queries))
    assert outcomes == dict.fromkeys(outcomes, "passed")
    assert len(outcomes) == 3


def test_a_sort_whose_terms_hold_items_derives_on_both_engines() -> None:
    """``Until(X)`` is a mode that holds an item, so the item family and the
    sort's family are built from each other."""
    signature = _WITH_A_SORT.replace(
        "    rule apply",
        "    constructor Until : Item -> Item\n"
        "    rule release : span(I, K, Fwd(Until(X), X, Y)) |- span(I, K, X)\n"
        "    rule apply",
    )
    queries = "".join(
        _QUERY.format(title=title, left=left, right="F.S", goal=goal, holds=holds)
        for title, left, goal, holds in (
            ("applies", "F.Fwd(F.Until(F.S), F.S, F.S)", "F.S", "true"),
            (
                "keeps the item the mode holds",
                "F.Fwd(F.Until(F.S), F.S, F.Fwd(F.Star, F.S, F.S))",
                "F.S",
                "false",
            ),
        )
    )
    module = _sorted(
        _HEADER + signature + _FACTS + queries,
        "Moded",
        ("Mode",),
        {"Star": "Mode", "Plain": "Mode"},
        {"Until": "Mode"},
    )
    outcomes = _outcomes(module)
    assert outcomes == {
        "applies": "passed",
        "keeps the item the mode holds": "passed",
    }


_TARGETS = """import std.semiring

family Mode : Type deriving (Eq, Show)
    constructor Unmoded : Mode
    constructor Restricted : String -> Mode

family Category : Type deriving (Eq, Show)
    constructor Atom : String -> Category
    constructor Forward : Mode, Category, Category -> Category

meta define quoting : Morph !{} =
    let s = MorphClause("Moded.S", ValueCall("Atom", SeqCons(ValueString("S"), SeqNil)))
    let star = MorphClause("Moded.Star", ValueCall("Restricted", SeqCons(ValueString("star"), SeqNil)))
    let fwd = MorphClause("Moded.ModeFwd", ValueCall("Forward", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqCons(ValueVar("arg2"), SeqNil)))))
    let span = MorphClause("Moded.span", ValueVar("arg2"))
    return Morph(SeqCons(s, SeqCons(star, SeqCons(fwd, SeqCons(span, SeqNil)))))

object Token : FinSet 1

"""

_QUOTED = """deduction signature Moded deriving (Quote[Category, Mode via quoting])
    atoms S
    constructor ModeFwd : Mode, Item, Item -> Item
    constructor span : Nat, Nat, Item -> Item

deduction Quoted[W = std.semiring.Boolean] : Token -> Token [start=S]
    extends Moded
    lexicon
        "x" : S = S

"""

_QUOTES = """test "a slash quotes with its mode" =
    let slash = Quoted.ModeFwd(Quoted.Star, Quoted.S, Quoted.S)
    expect Quoted.Item.quote(slash) == Forward(Restricted("star"), Atom("S"), Atom("S"))

test "a mode quotes as a mode" =
    expect Quoted.Mode.quote(Quoted.Star) == Restricted("star")
"""


def _quoted(source: str) -> Module:
    """A source whose signature ``Moded`` has the sort ``Mode`` of one atom."""
    return _flat(
        source.replace(
            "    atoms S\n",
            "    sorts\n        Mode : object\n    atoms Star : Mode\n    atoms S\n",
        )
    )


def test_a_quotation_maps_each_sort_into_its_own_target() -> None:
    """Mutation caught: a field of a sort passed on without its quotation."""
    module = _quoted(_TARGETS + _QUOTED + _QUOTES)
    composed = compose_deductions(module)
    laws = [test.name for test in composed.tests if "natural" in test.name]
    assert laws == [
        "quote of Moded.Item is natural along its inclusion into Quoted.Item",
        "quote of Moded.Mode is natural along its inclusion into Quoted.Mode",
    ]
    outcomes = _outcomes(module)
    assert outcomes == dict.fromkeys(outcomes, "passed")
    assert len(outcomes) == 4


_HOLDING = """import std.semiring

family Mode : Type deriving (Eq)
    constructor Unmoded : Mode
    constructor During : Category -> Mode

family Category : Type deriving (Eq)
    constructor Atom : String -> Category
    constructor Forward : Mode, Category -> Category

meta define quoting : Morph !{} =
    let s = MorphClause("Held.S", ValueCall("Atom", SeqCons(ValueString("S"), SeqNil)))
    let until = MorphClause("Held.Until", ValueCall("During", SeqCons(ValueVar("arg0"), SeqNil)))
    let fwd = MorphClause("Held.ModeFwd", ValueCall("Forward", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))
    return Morph(SeqCons(s, SeqCons(until, SeqCons(fwd, SeqNil))))

object Token : FinSet 1

deduction signature Held deriving (Quote[TARGETS via quoting])
    atoms S
    constructor Until : Item -> Item
    constructor ModeFwd : Mode, Item -> Item

deduction Nested[W = std.semiring.Boolean] : Token -> Token
    extends Held

test "an item inside a mode quotes at the item's target" =
    let slash = Nested.ModeFwd(Nested.Until(Nested.S), Nested.S)
    expect Nested.Item.quote(slash) == Forward(During(Atom("S")), Atom("S"))
"""


def _held(targets: str) -> Module:
    """A signature whose sort ``Mode`` is built from items, quoted into targets."""
    return _sorted(
        _HOLDING.replace("TARGETS", targets), "Held", ("Mode",), {}, {"Until": "Mode"}
    )


def test_a_sort_recursive_with_the_items_quotes_into_its_own_target() -> None:
    """Mutation caught: the targets taken in another order than the sorts."""
    outcomes = _outcomes(_held("Category, Mode"))
    assert outcomes == dict.fromkeys(outcomes, "passed")
    assert len(outcomes) == 3


def test_a_fold_has_its_carriers_in_the_order_of_the_sorts() -> None:
    """Mutation caught: the carriers in the order the families are emitted."""
    source = (
        _HOLDING.replace(" deriving (Quote[TARGETS via quoting])", "")
        .replace(
            "    extends Held\n",
            "    extends Held\n\nderiving (Fold) for Nested.Item\n",
        )
        .split('test "an item')[0]
        + """define size(x : Nested.Item) : Int !{} =
    Nested.Item.fold[Int, Bool](s, slash, until, x)
where
    define s(u : Unit) : Int !{} =
        return 1
    define slash(under : Bool, argument : Int) : Int !{} =
        if under then
            return 10 + argument
        else
            return 20 + argument
    define until(event : Int) : Bool !{} =
        return event == 1

test "a mode folds at its own carrier" =
    expect size(Nested.ModeFwd(Nested.Until(Nested.S), Nested.S)) == 11
"""
    )
    outcomes = _outcomes(_sorted(source, "Held", ("Mode",), {}, {"Until": "Mode"}))
    assert outcomes == {"a mode folds at its own carrier": "passed"}


@pytest.mark.parametrize("targets", ["Category", "Category, Mode, Mode"])
def test_a_quotation_takes_one_target_per_sort(targets: str) -> None:
    """Mutation caught: a missing or spare target passed over."""
    with pytest.raises(
        CompositionError,
        match="takes one target type per sort, and its sorts are Item, Mode, "
        "in this order",
    ):
        compose_deductions(_held(targets))


def test_targets_in_the_wrong_order_are_refused() -> None:
    """Mutation caught: a target matched to a sort by its type."""
    with pytest.raises(
        QiecDiagnosticError, match="'Atom' builds Category, but Mode is expected"
    ):
        _outcomes(_held("Mode, Category"))


_TYPED = """deduction signature Moded
    atoms S
    constructor span : Nat, Nat, Item -> Item
    constructor Fwd : Mode, Item, Item -> Item
    constructor at : Nat -> Item
    rule apply : PREMISE |- CONCLUSION

deduction G[W = std.semiring.LogProb] : Token -> Token [start=S, depth=4]
    extends Moded
    lexicon
        "a" : CATEGORY = S
"""

_WELL_SORTED = {
    "PREMISE": "span(I, J, Fwd(Star, X, Y))",
    "CONCLUSION": "span(I, J, X)",
    "CATEGORY": "Fwd(Star, S, S)",
}


def _composed(
    written: dict[str, str],
    sorts: tuple[str, ...] = ("Mode",),
    atoms: dict[str, str] | None = None,
    results: dict[str, str] | None = None,
) -> DeductionDecl:
    """The deduction ``G`` with parts of the well-sorted source replaced."""
    source = _HEADER + _TYPED
    for part, text in {**_WELL_SORTED, **written}.items():
        source = source.replace(part, text)
    module = compose_deductions(
        _sorted(source, "Moded", sorts, atoms or {"Star": "Mode"}, results)
    )
    (deduction,) = (
        statement
        for statement in module.statements
        if isinstance(statement, DeductionDecl)
    )
    return deduction


def test_a_slot_of_a_sort_takes_a_variable_or_a_term_of_the_sort() -> None:
    """Mutation caught: a sort's slot left without its type."""
    for premise in ("Fwd(Star, X, Y)", "Fwd(M, X, Y)"):
        composed = _composed({"PREMISE": f"span(I, J, {premise})"})
        assert [(s.symbol, s.slot, s.key) for s in composed.data_slots] == [
            ("Fwd", 0, "G.Mode")
        ]


@pytest.mark.parametrize(
    "part, text, message",
    [
        (
            "PREMISE",
            "span(I, J, Fwd(S, X, Y))",
            "'S' is an atom of sort Item, written where a G.Mode is expected",
        ),
        (
            "PREMISE",
            "span(I, J, Fwd(Fwd(Star, X, Y), X, Y))",
            "'Fwd' is written where a G.Mode is expected",
        ),
        ("PREMISE", "span(I, J, Fwd(3, X, Y))", "the numeral 3 is written where"),
        ("PREMISE", "at(Star)", "'Star' is of sort Mode, written where"),
        ("CONCLUSION", "span(I, J, Star)", "'Star' is of sort Mode, written where"),
        ("CONCLUSION", "span(I, J, Fwd(X, X, Y))", "variable 'X' holds both"),
        (
            "CATEGORY",
            "Fwd(S, S, S)",
            "'S' is an atom of sort Item, written where a G.Mode is expected",
        ),
        ("CATEGORY", "Star", "'Star' is of sort Mode, written where"),
    ],
)
def test_a_term_of_another_sort_is_refused(part: str, text: str, message: str) -> None:
    """Mutation caught: a sort read as `Item`, or its atoms as variables."""
    with pytest.raises(CompositionError, match=re.escape(message)):
        _composed({part: text})


@pytest.mark.parametrize(
    "sorts, atoms, results, message",
    [
        (
            ("Mode",),
            {"Star": "Mode", "S": "Mode"},
            None,
            "one declaration and one sort",
        ),
        (("Mode",), {"Star": "Moed"}, None, "'Star' is declared at sort 'Moed', and"),
        (("Mode", "Mode"), {"Star": "Mode"}, None, "sort 'Mode' is declared by"),
        (("Certificate",), {"Star": "Certificate"}, None, "rename the sort"),
        (("Mode",), {"Star": "Mode"}, {"at": "Mode"}, "write `Int` for a number"),
    ],
)
def test_a_declaration_of_a_sort_that_cannot_hold_is_refused(
    sorts: tuple[str, ...],
    atoms: dict[str, str],
    results: dict[str, str] | None,
    message: str,
) -> None:
    """Mutation caught: the check of the declaration dropped."""
    with pytest.raises(CompositionError, match=re.escape(message)):
        _composed({}, sorts, atoms, results)


def test_a_signature_with_sorts_prints_its_sort_lines() -> None:
    """Mutation caught: a sort, an atom's sort or a result left unprinted."""
    module = _sorted(
        _HOLDING.replace("TARGETS", "Category, Mode"),
        "Held",
        ("Mode",),
        {"Star": "Mode", "Plain": "Mode"},
        {"Until": "Mode"},
    )
    (signature,) = (
        statement
        for statement in module.statements
        if isinstance(statement, DeductionSignatureDecl)
    )
    text = module_to_source(Module(statements=(signature,)))
    assert module_to_source(parse(text)) == text
    assert (
        "    sorts\n        Mode : object\n    atoms S\n    atoms Star, Plain : Mode\n"
        "    constructor Until : Item -> Mode\n"
        "    constructor ModeFwd : Mode, Item -> Item\n"
    ) in text


_TWO_SORTS = """import std.semiring

family Mode : Type deriving (Eq)
    constructor Unmoded : Mode

family Time : Type deriving (Eq)
    constructor Noon : Time

family Category : Type deriving (Eq)
    constructor Atom : Category

meta define moding : Morph !{} =
    return Morph(SeqNil)

meta define timing : Morph !{} =
    return Morph(SeqNil)

object Token : FinSet 1

deduction signature Moded deriving (Quote[Category, Mode via moding])
    atoms S
    constructor Fwd : Mode, Item -> Item

deduction signature Timed deriving (Quote[Category, Time via timing])
    atoms T
    constructor tick : Time -> Item

deduction Both[W = std.semiring.Boolean] : Token -> Token
    extends Timed, Moded
"""


def _targets(source: str) -> list[str]:
    """The targets of the class ``Both`` derives, over the sorts of its parts."""
    module = _sorted(source, "Moded", ("Mode",), {"Star": "Mode"})
    module = _with_sorts(module, "Timed", ("Time",), {"Dawn": "Time"})
    (derived,) = (
        item
        for statement in compose_deductions(module).statements
        if isinstance(statement, DeductionDecl)
        for item in statement.deriving
    )
    return list(map(static_argument_to_source, derived.static_arguments))


def test_targets_of_several_signatures_are_joined_by_sort() -> None:
    """Mutation caught: a target taken by position instead of by sort."""
    assert _targets(_TWO_SORTS) == ["Category", "Time", "Mode"]
    swapped = _TWO_SORTS.replace("extends Timed, Moded", "extends Moded, Timed")
    assert _targets(swapped) == ["Category", "Mode", "Time"]


@pytest.mark.parametrize(
    "written, changed, message",
    [
        (
            "Timed deriving (Quote[Category, Time via timing])",
            "Timed",
            "has the sort Time, for which it has no target; derive Quote in the "
            "deduction with one target per sort, in the order Item, Time, Mode",
        ),
        (
            ": Token -> Token\n",
            ": Token -> Token deriving (Quote[Category, Mode, Mode via moding])\n",
            "with two targets for the sort Time, Time and Mode; a sort has one target",
        ),
    ],
)
def test_a_sort_without_one_target_is_refused(
    written: str, changed: str, message: str
) -> None:
    """Mutation caught: a missing or conflicting target passed over."""
    assert written in _TWO_SORTS
    with pytest.raises(CompositionError, match=re.escape(message)):
        _targets(_TWO_SORTS.replace(written, changed))


_SCHEMA = """index Permission = Star | Plain

deduction signature Moded
    atoms S
    constructor span : Nat, Nat, Item -> Item
    constructor Fwd : Mode, Item, Item -> Item
    rule apply[p : Permission] : span(I, K, Fwd(p, X, Y)), span(K, J, Y) |- span(I, J, X)
    rules apply[p in Permission]

deduction G[W = std.semiring.LogProb] : Token -> Token [start=S, depth=4]
    extends Moded
    lexicon
        "a" : Fwd(Star, S, S) = S
"""


def _instances(source: str) -> set[str]:
    """The names of the rules of the deduction ``G`` of a source."""
    module = _sorted(
        _HEADER + source, "Moded", ("Mode",), {"Star": "Mode", "Plain": "Mode"}
    )
    return {
        rule.name
        for statement in compose_deductions(module).statements
        if isinstance(statement, DeductionDecl)
        for rule in statement.rules
    }


def test_a_schema_ranges_over_the_atoms_of_a_sort() -> None:
    """Mutation caught: an index value left out of the sort its slot declares."""
    assert _instances(_SCHEMA) == {"apply_Star", "apply_Plain"}
    with pytest.raises(
        CompositionError, match="'S' is an atom of sort Item, written where"
    ):
        _instances(_SCHEMA.replace("Star | Plain", "Star | S"))
