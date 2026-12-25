"""The hop renames a reified categorial signature's item family.

The released name lists the slashes before ``span`` and today's lists
``span`` first. Each migrated file is loaded, so the names the hop writes
are the names the compiler gives the families.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._features import migrate_unit_with
from quivers.cli.migrations._unit import FileMigrationError, MigrationUnit
from quivers.dsl import loads

RELEASED = "at_Fwd_item_item_Bwd_item_item_span_int_int_item"
CURRENT = "at_span_int_int_item_Fwd_item_item_Bwd_item_item"

GRAMMAR = """import std.semiring
import std.grammar.ccg as C

object Word : FinSet 4

meta define quoted : Morph !{} =
    let clauses <- C.atoms("OWNER", SeqCons("NP", SeqCons("kim", SeqNil)))
    return Morph(clauses)

deduction G[W = std.semiring.Boolean] : Word -> Word [start=S] deriving (Quote[C.Category via quoted])
    extends C.Application, C.Reified
    atoms NP, kim
    lexicon
        "kim" : NP = kim
""".replace("OWNER", "G")

LOCAL = """
family Shape : Type deriving (Eq)
    constructor Leaf : Shape
    constructor Node : Shape * Shape -> Shape

meta define shapes : Morph !{} =
    let s = MorphClause("Reified.S", ValueCall("Leaf", SeqNil))
    let fwd = MorphClause("Reified.Fwd", ValueCall("Node", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))
    let bwd = MorphClause("Reified.Bwd", ValueCall("Node", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))
    let span = MorphClause("Reified.span", ValueVar("arg2"))
    return Morph(SeqCons(s, SeqCons(fwd, SeqCons(bwd, SeqCons(span, SeqNil)))))

meta define words : Morph !{} =
    let word = MorphClause("H.word", ValueCall("Leaf", SeqNil))
    return Morph(SeqCons(word, SeqNil))

deduction signature Categorial
    atoms S, Fwd, Bwd, span

deduction signature Reified deriving (Quote[Shape via shapes])
    extends Categorial

deduction H[W = std.semiring.Boolean] : Word -> Word [start=S] deriving (Quote[Shape via words])
    extends Reified
    atoms word
    rule use : span(I, K, Fwd(X, Y)), span(K, J, Bwd(Y, X)) |- span(I, J, X)
    lexicon
        "a" : S = word
"""


def _migrated(files: dict[str, str]) -> dict[str, str]:
    """The files of a unit, migrated together."""
    unit = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of((path, text.encode()) for path, text in files.items()),
        source_revision=hop.SOURCE_REVISION,
        target_revision=hop.TARGET_REVISION,
    )
    return {item.path: item.source.decode() for item in unit.files}


def _reads(owner: str, family: str) -> str:
    """A computation that names a family and one of its constructors."""
    return (
        f"\ndefine left(x : {owner}.{family}.Item) : Int !{{}} =\n"
        "    case x\n"
        f"        {owner}.{family}.span(i, j, c) =>\n"
        "            return i\n"
        "        _ =>\n"
        "            return 0\n"
    )


def test_every_use_of_the_released_name_is_renamed_and_loads() -> None:
    comment = f"\n# C.Reified.{RELEASED} is the released name\n"
    source = GRAMMAR + comment + _reads("C.Reified", RELEASED)
    migrated = _migrated({"main.qvr": source})["main.qvr"]
    assert migrated == GRAMMAR + comment + _reads("C.Reified", CURRENT)
    loads(migrated)


JUDGMENT = """import std.semiring

object Domain : FinSet 1

deduction signature Core deriving (Fold)
    atoms a, imp, box
    rule detach : X, imp(X, Y) |- Y
OPEN
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends Core
    rule start : |- box(a)

define first(x : Core.FAMILYItem) : Core.FAMILYItem !{} =
    case x
        Core.FAMILYimp(y, z) =>
            return y
        _ =>
            return x
"""


@pytest.mark.parametrize(
    ("opened", "released", "current"),
    [
        ("    rule nothing : box(a) |- a\n", "at_item_item.", ""),
        ("    rule nothing : box(Z) |- a\n", "at_item_item_item.", "at_item."),
    ],
    ids=["nothing-open", "another-slot-open"],
)
def test_a_variable_that_is_a_judgment_fixes_its_slots(
    opened: str, released: str, current: str
) -> None:
    """``X`` of ``X, imp(X, Y) |- Y`` is an item in every extension, so the
    family's name no longer lists its sort, and lists the slots the rules do
    leave open. Mutation caught: the released name read with today's slots."""
    source = JUDGMENT.replace("OPEN\n", opened + "\n")
    migrated = _migrated({"main.qvr": source.replace("FAMILY", released)})["main.qvr"]
    assert migrated == source.replace("FAMILY", current)
    loads(migrated)


def test_a_signature_declaring_the_atoms_itself_keeps_its_name() -> None:
    """One file holds both a local ``Reified`` and none of the library's."""
    source = (
        "import std.semiring\n\nobject Word : FinSet 4\n"
        + LOCAL
        + _reads("Reified", RELEASED)
    )
    migrated = _migrated({"main.qvr": source})["main.qvr"]
    assert migrated == source.replace("Shape * Shape", "Shape, Shape")
    loads(migrated)


def test_the_deduction_naming_the_family_may_be_in_another_file(
    tmp_path: Path,
) -> None:
    grammar = str(tmp_path / "grammar_of_kim.qvr")
    main = str(tmp_path / "main.qvr")
    source = "import std.grammar.ccg as C\nimport grammar_of_kim\n" + _reads(
        "C.Reified", RELEASED
    )
    migrated = _migrated({grammar: GRAMMAR, main: source})
    assert migrated[grammar] == GRAMMAR
    assert migrated[main] == source.replace(RELEASED, CURRENT)


def test_two_signatures_of_one_name_with_different_families_are_refused() -> None:
    source = GRAMMAR + LOCAL + _reads("Reified", RELEASED)
    line = source[: source.index(RELEASED)].count("\n") + 1
    with pytest.raises(FileMigrationError, match="two signatures named 'Reified'") as e:
        _migrated({"main.qvr": source})
    assert f"line {line}" in str(e.value)
