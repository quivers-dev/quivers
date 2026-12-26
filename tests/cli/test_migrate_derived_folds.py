"""A program that reads a derived fold keeps the value v0.97.0 gave it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

import pytest
import torch

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.cli.migrations._unit import FileContext, MigrationUnit, UnitMigration
from quivers.cli.migrations.v0_97_0_to_v0_98_0.derived_folds import FEATURE
from quivers.dsl import load, loads
from quivers.program import Program
from quivers.qiec.entries import HostValue
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.module import NamedComputation
from quivers.qiec.totality import TotalityError, prove_total


class FoldCase(TypedDict):
    """A program of one or more files, and the value of its ``answer``."""

    name: str
    files: dict[str, str]
    value: int


RECORDED = json.loads(
    (
        Path(__file__).resolve().parent / "fixtures/released-v0.97.0/derived-folds.json"
    ).read_text(encoding="utf-8")
)
CASES: dict[str, FoldCase] = {case["name"]: case for case in RECORDED["cases"]}


def _answer(program: Program) -> int:
    """The value of a program's ``answer``, an integer of its core."""
    value = program.run("answer", data={}).value
    assert isinstance(value, torch.Tensor)
    number = value.item()
    assert type(number) is int
    return number


def _migrated(directory: Path, files: dict[str, str]) -> UnitMigration:
    """Migrate the files of a program and write them to a directory."""
    result = hop.migrate_unit(
        MigrationUnit.of(
            tuple(
                (str(directory / name), text.encode()) for name, text in files.items()
            )
        )
    )
    for item in result.files:
        Path(item.path).write_bytes(item.source)
    return result


@pytest.mark.parametrize("name", CASES)
def test_a_program_keeps_its_released_value(name: str, tmp_path: Path) -> None:
    assert RECORDED["package"] == "quivers 0.97.0"
    case = CASES[name]
    _migrated(tmp_path, case["files"])
    assert _answer(load(tmp_path / "main.qvr")) == case["value"]


def test_a_source_that_would_check_at_another_value_is_rewritten() -> None:
    """The target accepts this source as v0.97.0 wrote it, and answers 12."""
    case = CASES["inside-a-product"]
    source = case["files"]["main.qvr"]
    assert _answer(loads(source)) == 12 != case["value"]
    unit = MigrationUnit.of((("main.qvr", source.encode()),))
    result = hop.migrate_unit(unit)
    assert result.files[0].source.decode() != source
    assert len(result.notes) == 1


def _computations(source: str) -> dict[str, NamedComputation]:
    """The computations of a program, by name."""
    return {item.name: item for item in loads(source).qiec.computations}


def test_the_written_recursion_is_total_where_its_functions_are(tmp_path: Path) -> None:
    """The definition calls itself at a part of its argument alone.

    The check follows no call of a function a computation is passed, so it
    proves neither a fold the target derives nor the written one, whose
    recursion is proved with a total computation for each function.
    """
    _migrated(tmp_path, CASES["syntax-group"]["files"])
    text = (tmp_path / "main.qvr").read_text()
    body = text.partition("define args_fold[")[2].partition("\n")[2]
    body = body.partition("\n\n")[0]
    for written, given in (
        ("args_fold[R](algebra0, algebra1, x1)", "args_fold(x1)"),
        ("algebra0(unit)", "none()"),
        ("algebra1((x0, r1))", "more(x0, r1)"),
    ):
        assert body.count(written) == 1
        body = body.replace(written, given)
    source = (
        text.partition("define size")[0]
        + "define none() : Int !{} =\n    return 0\n\n"
        + "define more(first : FO.Term, rest : Int) : Int !{} =\n"
        + "    return rest + 1\n\n"
        + "define args_fold(x : FO.Args) : Int !{} =\n"
        + body
        + "\n"
    )
    known = _computations(source)
    prove_total([known["args_fold"]], {item.id: item for item in known.values()})
    known = _computations(source.replace("args_fold(x1)", "args_fold(x)"))
    with pytest.raises(TotalityError, match="cycle with no decrease"):
        prove_total([known["args_fold"]], {item.id: item for item in known.values()})
    derived = known["FO.Args.fold"]
    with pytest.raises(TotalityError, match="uses Apply"):
        prove_total([derived], {item.id: item for item in known.values()})


def test_a_definition_is_the_one_the_release_generated(tmp_path: Path) -> None:
    """The arguments' own tail is folded, and the term beside it is not."""
    _migrated(tmp_path, CASES["syntax-group"]["files"])
    text = (tmp_path / "main.qvr").read_text()
    assert text.count("deriving (Fold)") == 1
    assert "    FO.Term.fold[" not in text
    assert (
        """

# The fold of FO.Args alone: it folds the fields of that type and passes every other field as it is.
define args_fold[R : Type](algebra0 : Unit -> R, algebra1 : FO.Term * R -> R, x : FO.Args) : R !{} =
    case x
        None() =>
            algebra0(unit)
        More(x0, x1) =>
            let r1 <- args_fold[R](algebra0, algebra1, x1)
            algebra1((x0, r1))

export define answer"""
        in text
    )


def test_an_imported_family_is_named_as_the_file_names_it(tmp_path: Path) -> None:
    _migrated(tmp_path, CASES["imported-group"]["files"])
    text = (tmp_path / "main.qvr").read_text()
    assert (
        "define term_fold[R : Type](algebra0 : String * T.FO.Args -> R, "
        "algebra1 : String -> R, x : T.FO.Term) : R !{} =\n"
        "    case x\n"
        "        T.Fun(x0, x1) =>\n"
    ) in text


def _notes(result: UnitMigration, text: str) -> list[tuple[str, str]]:
    """Each note with the output line it stands at."""
    lines = text.splitlines()
    return [(lines[note.line - 1].strip(), note.message) for note in result.notes]


def test_the_notes_stand_at_the_edits_and_name_the_group_s_fold(
    tmp_path: Path,
) -> None:
    result = _migrated(tmp_path, CASES["syntax-group"]["files"])
    text = (tmp_path / "main.qvr").read_text()
    removed, term, args = _notes(result, text)
    assert (
        "`FO.Args.fold` is derived with the recursive group of `FO.Term`" in removed[1]
    )
    assert term[0] == "term_fold[Int](function, variable, t)"
    assert args[0] == "args_fold[Int](none, more, xs)"
    for (_, message), family in ((term, "Term"), (args, "Args")):
        call = f"`FO.{family}.fold[R0, R1](Fun, Var, None, More, x)`"
        assert f"is called {call}, a function in the place" in message


def test_a_note_says_which_constructor_changed(tmp_path: Path) -> None:
    result = _migrated(tmp_path, CASES["inside-a-product"]["files"])
    ((line, message),) = _notes(result, (tmp_path / "main.qvr").read_text())
    assert line == "p_fold[P](leaf, two, x)"
    assert "inside the other types of the fields of `Two` as well" in message


@pytest.mark.parametrize("name", CASES)
def test_a_migrated_file_has_nothing_left_to_rewrite(name: str, tmp_path: Path) -> None:
    unit = MigrationUnit.of(
        tuple(
            (item.path, item.source)
            for item in _migrated(tmp_path, CASES[name]["files"]).files
        )
    )
    for item in unit.files:
        view = SchemaView(parse_validated_source("HEAD", item.source), item.source)
        context = FileContext(unit=unit, path=item.path, notes=[])
        for collector in FEATURE.unit_collectors:
            assert collector(view, context) == []


def test_a_fold_of_a_family_in_its_own_fields_migrates_unchanged() -> None:
    (probe,) = FEATURE.probes
    assert hop.migrate(probe.source) == probe.source


def test_a_call_with_the_group_s_functions_is_kept() -> None:
    """The call the note writes checks, with an argument for each name."""
    source = CASES["family-group"]["files"]["main.qvr"]
    declarations = source.partition("define value")[0].replace(
        "family B : Type deriving (Fold)", "family B : Type"
    )
    source = f"""{declarations}define depth(x : E) : Int !{{}} =
    E.fold[Int, Int](num, sub, one, more, x)
where
    define num(n : Int) : Int !{{}} =
        return n
    define sub(b : Int) : Int !{{}} =
        return b
    define one(e : Int) : Int !{{}} =
        return e
    define more(e : Int, rest : Int) : Int !{{}} =
        return e - rest

export define answer() : Int !{{}} =
    depth(Sub(More(Num(9), One(Num(1)))))
"""
    migrated = hop.migrate(source.encode()).decode()
    assert "E.fold[Int, Int](num, sub, one, more, x)" in migrated
    assert _answer(loads(migrated)) == 8


def test_a_new_name_is_free_in_the_file(tmp_path: Path) -> None:
    case = CASES["inside-a-product"]
    source = case["files"]["main.qvr"].replace("total", "p_fold")
    _migrated(tmp_path, {"main.qvr": source})
    assert "p_fold_2[P](leaf, two, x)" in (tmp_path / "main.qvr").read_text()
    assert _answer(load(tmp_path / "main.qvr")) == case["value"]


def test_a_type_the_file_cannot_name_is_refused(tmp_path: Path) -> None:
    """A field's family of a third module has no name in the calling file."""
    files = {
        "leaves.qvr": "export family Leaf : Type\n    constructor Green : Leaf\n",
        "trees.qvr": "import leaves\n\nexport family Tree : Type deriving (Fold)\n"
        "    constructor Tip : leaves.Leaf -> Tree\n"
        "    constructor Pair : (Tree * Tree) -> Tree\n",
        "main.qvr": "import trees\n\ndefine one(t : trees.Tree) : Int !{} =\n"
        "    trees.Tree.fold[Int](x -> 1, x -> 1, t)\n",
    }
    with pytest.raises(
        MigrationError, match="has no name for a type it takes"
    ) as error:
        _migrated(tmp_path, files)
    assert "line 4, column 5: `trees.Tree.fold` now folds" in str(error.value)


class ReleasedConstructor(TypedDict):
    """A constructor of a program, with the identity v0.97.0 gave it."""

    identity: str
    family: str
    name: str
    arity: int


type Term = int | list[Term] | dict[str, Term] | str
"""A recorded term: a constructor's identity with its fields, or a number."""

TERMS = json.loads(
    (
        Path(__file__).resolve().parent / "fixtures/released-v0.97.0/fold-terms.json"
    ).read_text(encoding="utf-8")
)


def _constructors(program: Program) -> dict[tuple[str, str, int], str]:
    """A program's constructors: their identities by family, name and arity."""
    families = {item.id: item.name for item in program.qiec.families}
    found = {
        (families[item.family], item.name, len(item.fields)): item.id.digest
        for item in program.qiec.constructors
        if item.family in families
    }
    assert len(set(found.values())) == len(found)
    return found


def _term(value: HostValue) -> Term:
    """A term a program returned, as the recording holds one."""
    if isinstance(value, RuntimeConstructor):
        return {
            "constructor": value.constructor.digest,
            "fields": [_term(field) for field in value.fields],
        }
    if isinstance(value, tuple):
        return [_term(field) for field in value]
    assert isinstance(value, torch.Tensor)
    return value.item()


def _renamed(term: Term, identities: dict[str, str]) -> Term:
    """A recorded term with each constructor's identity at the target."""
    if isinstance(term, dict):
        return {
            "constructor": identities[term["constructor"]],
            "fields": _renamed(term["fields"], identities),
        }
    if isinstance(term, list):
        return [_renamed(item, identities) for item in term]
    return term


def test_a_term_a_fold_rebuilds_keeps_every_constructor_and_field(
    tmp_path: Path,
) -> None:
    """The recorded term is the target's, read through the constructors' names.

    An identity is a digest of the module it derives from, the family's name
    and the constructor's, and of nothing in a term. v0.97.0 derived an
    imported family's from the importing program, and the target derives it
    from the module that declares the family, so the two releases give an
    imported constructor two identities and the program's own one. The
    correspondence compared here is between all the constructors of the two
    programs, one to one, by family, name and number of fields.
    """
    assert TERMS["package"] == "quivers 0.97.0"
    recorded: list[ReleasedConstructor] = TERMS["constructors"]
    released = {
        (item["family"], item["name"], item["arity"]): item["identity"]
        for item in recorded
    }
    assert len(set(released.values())) == len(released) == len(recorded)
    _migrated(tmp_path, TERMS["files"])
    program = load(tmp_path / "main.qvr")
    target = _constructors(program)
    assert target.keys() == released.keys()
    moved = {key for key in released if released[key] != target[key]}
    assert moved == {key for key in released if key[0].startswith("trees:")}
    identities = {released[key]: target[key] for key in released}
    found = _term(program.run("answer", data={}).value)
    assert found == _renamed(TERMS["value"], identities)
    assert found != TERMS["value"]
