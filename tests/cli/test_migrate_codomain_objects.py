"""A coordinate or declared codomain factor the return does not fit is retargeted."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.cli.migrations._features import (
    IdentityProbe,
    migrate_unit_with,
)
from quivers.cli.migrations._unit import (
    FileContext,
    LocatedCodomain,
    MigrationUnit,
)
from quivers.dsl import loads
from quivers.cli.migrations.v0_97_0_to_v0_98_0.codomain_objects import (
    FEATURE,
    retargeted_codomains,
)
from quivers.qiec.entries import HostValue
from quivers.qiec.evaluator import HeldValue
from tests.cli._chain_support import at_head


def _migrated(source: str, path: Path, revision: str = hop.SOURCE_REVISION) -> str:
    """Migrate one file through the row, each round read by the compiler.

    Parameters
    ----------
    source : str
        The released source.
    path : Path
        The file's path.
    revision : str
        The release whose language the source is in.

    Returns
    -------
    str
        The migrated source, which the compiler accepts.
    """
    path.write_text(source, encoding="utf-8")
    result = migrate_unit_with(
        (FEATURE,),
        MigrationUnit.of(((str(path), source.encode("utf-8")),)),
        source_revision=revision,
        target_revision=hop.TARGET_REVISION,
    )
    migrated = result.files[0].source.decode("utf-8")
    loads(at_head(migrated))
    return migrated


_PROOF = """family Proof : Type
    constructor Done : Proof
    constructor Step : Int -> Proof

"""
_WIDE = "object Obs : Real 3\n"


def _returning(value: str, before: str = "", codomain: str = "Obs") -> str:
    """A program of one ``Real`` input that returns a value."""
    return (
        f"{before}{_WIDE}\nprogram p(x : Real) : Obs -> {codomain}\n"
        f"    let z = {value}\n    return z\n"
    )


_VALUES = "object Values : Real 1"
_FLAGS = "object Flags : Bool"
_PAIR = "object StringsAndStrings : Strings * Strings"

RETURNS: dict[str, tuple[str, tuple[str, ...], str, HostValue]] = {
    "real": (_returning("x + 1.0"), (_VALUES,), "Values", 1.5),
    "real-table": (_returning("[x, x]"), (_VALUES,), "Values", [0.5, 0.5]),
    "bool": (_returning("x > 0.0"), (_FLAGS,), "Flags", True),
    "weight": (
        _returning("weight(x)"),
        ("object Weights : LogWeight",),
        "Weights",
        0.5,
    ),
    "complex": (
        _returning("complex(x, 1.0)"),
        ("object ComplexValues : Complex 1",),
        "ComplexValues",
        0.5 + 1.0j,
    ),
    "int": (_returning("3"), ("object Integers : Int",), "Integers", 3),
    "string": (_returning('"a"'), ("object Strings : String",), "Strings", "a"),
    "tuple": (_returning("(x, x > 0.0)"), (_VALUES, _FLAGS), "Values * Flags", ()),
    "tuple-at-a-product": (
        _returning("(x, x > 0.0)", codomain="Obs * Obs"),
        (_VALUES, _FLAGS),
        "Values * Flags",
        (),
    ),
    "table-of-tuples": (
        _returning('[("a", "b"), ("c", "d")]'),
        ("object Strings : String", _PAIR),
        "StringsAndStrings",
        (("a", "b"), ("c", "d")),
    ),
    "object-of-the-space": (
        _returning("x + 1.0", "object Out : Real 1\n"),
        (),
        "Out",
        1.5,
    ),
}
"""Per return: the released program, the objects the row declares, the
codomain it writes, and the value v0.97.0 returned at ``x = 0.5``, with
``()`` for the pair of ``0.5`` and ``True``."""


def _plain(value: HeldValue) -> HostValue:
    """A held value as the Python value it holds."""
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, tuple):
        return tuple(map(_plain, value))
    assert isinstance(value, (str, bool, int, float))
    return value


@pytest.mark.parametrize("name", RETURNS)
def test_a_return_gets_the_object_its_values_lie_in(tmp_path: Path, name: str) -> None:
    source, declared, codomain, value = RETURNS[name]
    written = source.rsplit("-> ", 1)[1].split("\n")[0]
    migrated = _migrated(source, tmp_path / "typing.qvr")
    assert migrated == source.replace(
        "program p", "".join(f"{item}\n\n" for item in declared) + "program p"
    ).replace(f"Obs -> {written}", f"Obs -> {codomain}")
    again = _migrated(migrated, tmp_path / "typing.qvr", hop.TARGET_REVISION)
    assert again == migrated
    found = (
        loads(at_head(migrated)).run("p", data={"x": 0.5, "obs": torch.zeros(3)}).value
    )
    assert _plain(found) == (value if value != () else (0.5, True))


def test_an_export_keeps_its_place_after_the_inserted_object(tmp_path: Path) -> None:
    source = _returning("x + 1.0").replace("program p", "export program p")
    migrated = _migrated(source, tmp_path / "typing.qvr")
    assert f"{_VALUES}\n\nexport program p" in migrated


@pytest.mark.parametrize(
    ("before", "codomain", "value", "objects", "written"),
    [
        (_PROOF, "Obs", "Step(2)", (), "Proof"),
        (_PROOF + "object Rows : Proof\n", "Obs", "Step(2)", (), "Rows"),
        (_PROOF + "object Rows : Proof\n", "Rows", "x + 1.0", (_VALUES,), "Values"),
        (
            "object Text : String\nobject Pairs : Text * Text\n",
            "Obs",
            '[("a", "b")]',
            (),
            "Pairs",
        ),
        (
            "object Text : String\n",
            "Obs",
            '[("a", (1.0, 1 == 1))]',
            (
                _VALUES,
                _FLAGS,
                "object ValuesAndFlags : Values * Flags",
                "object TextAndValuesAndFlags : Text * ValuesAndFlags",
            ),
            "TextAndValuesAndFlags",
        ),
    ],
    ids=["declared", "its-object", "real-at-its-object", "product-object", "nested"],
)
def test_an_object_only_the_target_declares_is_read_by_the_same_rule(
    tmp_path: Path,
    before: str,
    codomain: str,
    value: str,
    objects: tuple[str, ...],
    written: str,
) -> None:
    """v0.97.0 has no object of a declared or ``String`` type; a file that has
    one, half written in the target's language, is retargeted to it."""
    source = _returning(value, before, codomain)
    assert _migrated(source, tmp_path / "typing.qvr") == source.replace(
        "program p", "".join(f"{item}\n\n" for item in objects) + "program p"
    ).replace(f": Obs -> {codomain}", f": Obs -> {written}")


@pytest.mark.parametrize(
    ("source", "column", "reason"),
    [
        (_returning("unit"), 30, "element kind 'Unit', which no object space"),
        (_returning("{a = x}"), 30, "a return of a declared type the file cannot name"),
        (
            _returning("x + 1.0", "object Values : FinSet 2\n"),
            30,
            "lies in Real 1, and the hop would declare `object Values : Real 1`",
        ),
        (
            _returning("x + 1.0", codomain="Real 3"),
            30,
            "write the codomain as a declared object",
        ),
    ],
    ids=["unit", "record", "name-in-use", "space-in-the-arrow"],
)
def test_a_return_no_object_can_hold_is_refused_at_its_factor(
    tmp_path: Path, source: str, column: int, reason: str
) -> None:
    line = source[: source.index("program p")].count("\n") + 1
    with pytest.raises(MigrationError) as caught:
        _migrated(source, tmp_path / "typing.qvr")
    message = str(caught.value)
    assert message.startswith(f"line {line}, column {column}: ")
    assert reason in message


_SHIFT = """object Row : FinSet 4
object Obs : Real 3

program shift : Row -> Obs
    let x <- sample Normal(loc=0.0, scale=1.0)
    return x
"""


def test_two_programs_share_one_inserted_object(tmp_path: Path) -> None:
    text = _SHIFT + "\n" + _SHIFT.split("\n\n", 1)[1].replace("shift", "again")
    migrated = _migrated(text, tmp_path / "typing.qvr")
    assert migrated == text.replace(
        "program shift", "object Values : Real 1\n\nprogram shift"
    ).replace("Row -> Obs", "Row -> Values")


_DRAW = """    export program {name}(offset : Real) : Row -> Obs
        let x <- sample Normal(loc=offset, scale=1.0)
        return x
"""
_FUNCTOR = (
    "object Row : FinSet 4\nobject Obs : Real 3\n\n"
    "signature Scale\n    define spread() : Real !{}\n\n"
    "module Model(S : Scale)\n" + _DRAW.format(name="fit")
)


def test_the_programs_of_a_functor_share_one_object_of_the_file(
    tmp_path: Path,
) -> None:
    """The object is declared once, where every body can name it."""
    text = (
        _FUNCTOR
        + "\n"
        + _DRAW.format(name="again")
        + "\nprogram outside : Row -> Obs\n"
        "    let x <- sample Normal(loc=0.0, scale=1.0)\n    return x\n"
    )
    assert _migrated(text, tmp_path / "functor.qvr") == text.replace(
        "signature Scale", "object Values : Real 1\n\nsignature Scale"
    ).replace("Row -> Obs", "Row -> Values")


def test_an_object_declared_after_the_program_is_not_reused(tmp_path: Path) -> None:
    """A later declaration is not in scope at the program."""
    text = _SHIFT + "\nobject Out : Real 1\n"
    assert _migrated(text, tmp_path / "later.qvr") == text.replace(
        "program shift", "object Values : Real 1\n\nprogram shift"
    ).replace("Row -> Obs", "Row -> Values")


def test_an_object_of_the_enclosing_body_is_reused(tmp_path: Path) -> None:
    text = _FUNCTOR.replace(
        "module Model(S : Scale)\n",
        "module Model(S : Scale)\n    object Out : Real 1\n\n",
    )
    assert _migrated(text, tmp_path / "body.qvr") == text.replace(
        "Row -> Obs", "Row -> Out"
    )


def test_a_name_an_enclosing_body_declares_is_refused(tmp_path: Path) -> None:
    text = _FUNCTOR.replace(
        "module Model(S : Scale)\n",
        "module Model(S : Scale)\n    object Values : FinSet 2\n\n",
    )
    with pytest.raises(MigrationError, match="already names a declaration in scope"):
        _migrated(text, tmp_path / "body.qvr")


_DRAWING = (
    "object Row : FinSet 4\nobject Obs : Real 3\n\n"
    "signature Drawing\n"
    "    program draw(offset : Real) : Row -> Obs [effects = [Sample]] returns Real\n"
)


@pytest.mark.parametrize("ascription", [" : Drawing", ""])
def test_the_header_a_signature_states_is_retargeted_with_its_modules(
    tmp_path: Path, ascription: str
) -> None:
    """The signature and both modules matched against it change at once.

    Parameters
    ----------
    ascription : str
        The second module's ascription; without one the module is matched
        where the functor is applied to it.
    """
    text = (
        _DRAWING
        + "\nmodule First : Drawing\n"
        + _DRAW.format(name="draw")
        + f"\nmodule Second{ascription}\n"
        + _DRAW.format(name="draw")
        + "\nmodule Use(D : Drawing)\n"
        "    export program top : Row -> Row\n"
        "        let a <- D.draw(2.0)\n"
        "        observe y : Row <- Normal(loc=a, scale=1.0)\n"
        "        return y\n"
        "\nmodule Applied = Use(Second)\n"
    )
    assert _migrated(text, tmp_path / "sealed.qvr") == text.replace(
        "signature Drawing", "object Values : Real 1\n\nsignature Drawing"
    ).replace("Row -> Obs", "Row -> Values")


def test_a_program_no_signature_states_leaves_other_modules_alone(
    tmp_path: Path,
) -> None:
    """A program of the same name in an unmatched module keeps its codomain."""
    other = (
        "\nmodule Other\n    export program draw(offset : Real) : Row -> Obs\n"
        "        let x <- sample Normal(loc=offset, scale=1.0) [over=Dim]\n"
        "        return x\n"
    )
    text = (
        _DRAWING.replace("\nsignature", "object Dim : FinSet 3\n\nsignature")
        + "\nmodule First : Drawing\n"
        + _DRAW.format(name="draw")
        + other
    )
    assert _migrated(text, tmp_path / "other.qvr").endswith(other)


def test_an_imported_codomain_is_retargeted_where_it_is_written() -> None:
    """The compiler names the object ``spaces:Out`` and the source ``spaces.Out``."""
    spaces = b"export object In : Real 1\nexport object Out : Real 1\n"
    source = b"""import spaces

program prog(n : Int) : spaces.In -> spaces.Out
    let r = n + 1
    return r
"""
    unit = MigrationUnit.of((("spaces.qvr", spaces), ("main.qvr", source)))
    result = hop.migrate_unit(unit)
    assert [item.source for item in result.files] == [
        spaces,
        source.replace(b"program", b"object Integers : Int\n\nprogram").replace(
            b"spaces.Out", b"Integers"
        ),
    ]


def test_a_codomain_of_a_module_s_own_object_is_retargeted() -> None:
    source = b"""module M
    export object Out : Real 1
    export program prog(n : Int) : Out -> Out
        let r = n + 1
        return r
"""
    assert hop.migrate(source) == b"object Integers : Int\n\n" + source.replace(
        b"-> Out", b"-> Integers"
    )


def test_the_row_declares_its_meaning_change() -> None:
    assert FEATURE.semantic
    assert not FEATURE.keywords


@pytest.mark.parametrize("probe", FEATURE.probes, ids=lambda probe: probe.name)
def test_a_fitting_return_migrates_unchanged(
    tmp_path: Path, probe: IdentityProbe
) -> None:
    """Each probe checks under v0.97.0's ``qvr check`` and at HEAD."""
    path = tmp_path / "fit.qvr"
    path.write_bytes(probe.source)
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), probe.source),)),
        source_revision="v0.97.0",
        target_revision=hop.TARGET_REVISION,
    )
    assert result.files[0].source == probe.source


TUPLES = """object Item : FinSet 1
object Out : Real 1

program pairs : Item -> Out
    let w = [("a", "b"), ("c", "d")]
    return w

program count : Item -> Out
    let n = [1, 2]
    return n
"""


def test_tuple_and_integer_returns_migrate_to_objects_the_target_checks(
    tmp_path: Path,
) -> None:
    """The compiler reports the table of tuples down to its leaves."""
    path = tmp_path / "tuples.qvr"
    path.write_text(TUPLES, encoding="utf-8")
    result = migrate_unit_with(
        (FEATURE,),
        MigrationUnit.of(((str(path), TUPLES.encode("utf-8")),)),
        source_revision="v0.97.0",
        target_revision=hop.TARGET_REVISION,
    )
    migrated = result.files[0].source.decode("utf-8")
    assert migrated == (
        TUPLES.replace(
            "program pairs : Item -> Out",
            "object Strings : String\n\n"
            "object StringsAndStrings : Strings * Strings\n\n"
            "object Integers : Int\n\n"
            "program pairs : Item -> StringsAndStrings",
        ).replace("program count : Item -> Out", "program count : Item -> Integers")
    )
    module = loads(migrated)
    assert module.run("pairs").value == (("a", "b"), ("c", "d"))
    counts = module.run("count").value
    assert isinstance(counts, torch.Tensor)
    assert counts.tolist() == [1, 2]


CONCATENATED = """object Half : Real 2
object Whole : Real 4

program joined(a : Real[Fin 2], b : Real[Fin 2]) : Half -> Whole
    let both = concat(a, b)
    return both
"""


def test_a_return_another_row_makes_fit_keeps_its_codomain(tmp_path: Path) -> None:
    """The concat rewrite makes the return a vector of four, so no retarget."""
    path = tmp_path / "joined.qvr"
    path.write_text(CONCATENATED, encoding="utf-8")
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), CONCATENATED.encode("utf-8")),)),
        source_revision="v0.97.0",
        target_revision=hop.TARGET_REVISION,
    )
    assert result.files[0].source.decode("utf-8") == CONCATENATED.replace(
        "concat(a, b)", "reindex_axis[Fin 4](concat(a, b))"
    )


@pytest.mark.parametrize("comment", ["", "# Plain.\n", "#! Documented.\n"])
def test_a_documented_export_is_migrated_as_its_declaration(
    comment: str, tmp_path: Path
) -> None:
    source = (
        f"{comment}export object Obs : Real 3\n"
        f"{comment}export object Scores : Real 1\n\n"
        f"{comment}export program p(x : Real) : Obs -> Obs\n"
        "    let z = x + 1.0\n"
        "    return z\n"
    )
    migrated = _migrated(source, tmp_path / "typing.qvr")
    assert migrated == source.replace("-> Obs", "-> Scores")


@pytest.mark.parametrize(
    ("damaged", "fault"),
    [
        pytest.param(
            lambda factor: factor.with_(elements=factor.elements[:-1]),
            "a product's node is followed by fewer components than it counts",
            id="product-ends-early",
        ),
        pytest.param(
            lambda factor: factor.with_(factor_column=factor.factor_column + 1),
            "is placed where the header of its program writes no name",
            id="factor-at-no-name",
        ),
    ],
)
def test_a_report_that_misstates_a_factor_is_a_fault_and_no_refusal(
    damaged: Callable[[LocatedCodomain], LocatedCodomain], fault: str, tmp_path: Path
) -> None:
    """The compiler makes neither report, so each is its own with one entry changed."""
    source = RETURNS["table-of-tuples"][0].encode()
    path = str(tmp_path / "typing.qvr")
    unit = MigrationUnit.of(((path, source),))
    checked = unit.checked(path)
    (factor,) = checked.codomains
    view = SchemaView(parse_validated_source("HEAD", source), source)
    context = FileContext(unit=unit, path=path, notes=[])
    assert retargeted_codomains(view, context)
    unit.reads[path] = checked.with_(codomains=(damaged(factor),))
    with pytest.raises(RuntimeError, match=fault):
        retargeted_codomains(view, context)
