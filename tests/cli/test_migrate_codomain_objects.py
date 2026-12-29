"""A coordinate or declared codomain factor the return does not fit is retargeted."""

from __future__ import annotations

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
    apply_edits,
    migrate_unit_with,
)
from quivers.cli.migrations._unit import (
    CheckedFile,
    FileContext,
    LocatedCodomain,
    MigrationUnit,
)
from quivers.dsl import loads
from quivers.dsl.program_elaboration import CodomainElement
from quivers.cli.migrations.v0_97_0_to_v0_98_0.codomain_objects import (
    FEATURE,
    retargeted_codomains,
)
from tests.cli._chain_support import at_head

REGRESSION = """object Obs : Real 3

program regression(offset : Real, y : Real[Fin 8]) : Obs -> Obs
    let location <- sample Normal(loc=0.0, scale=2.0)
    let scale <- sample HalfNormal(scale=1.0)
    let mean = location + offset
    observe y <- Normal(loc=mean, scale=scale)
    return y
"""


def _factor(
    text: str,
    program: str,
    *elements: str,
    written: str | None = None,
    coordinate: bool = True,
    fits: bool = False,
) -> LocatedCodomain:
    """The report of a program's last codomain factor, located in the text."""
    lines = text.split("\n")
    program_line = next(
        number
        for number, line in enumerate(lines, start=1)
        if f"program {program}" in line
    )
    header = lines[program_line - 1]
    name = header.rsplit("-> ", 1)[1].split()[0]
    return LocatedCodomain(
        program_line=program_line,
        position=0,
        factor_line=program_line,
        factor_column=header.rindex("-> ") + 3,
        object_name=name,
        elements=tuple(_node(kind, written) for kind in elements),
        coordinate=coordinate,
        fits=fits,
    )


def _node(kind: str, written: str | None = None) -> CodomainElement:
    """One element node: a builtin's, a declared type's, or ``product/N``."""
    if kind.startswith("product/"):
        return CodomainElement(kind="product", parts=int(kind.split("/")[1]))
    return CodomainElement(kind=kind, written=written if kind == "declared" else None)


def _retargeted(path: Path, text: str, *factors: LocatedCodomain) -> str:
    """Run the row once over a file whose codomain reports are given."""
    path.write_text(text, encoding="utf-8")
    source = text.encode("utf-8")
    unit = MigrationUnit.of(((str(path), source),))
    unit.reads[str(path)] = CheckedFile(observations=(), codomains=factors)
    view = SchemaView(parse_validated_source("HEAD", source), source)
    edits = retargeted_codomains(view, FileContext(unit=unit, path=str(path), notes=[]))
    return apply_edits(source, edits).decode("utf-8")


def test_a_real_table_at_a_wider_coordinate_space_gets_a_width_one_object(
    tmp_path: Path,
) -> None:
    migrated = _retargeted(
        tmp_path / "typing.qvr", REGRESSION, _factor(REGRESSION, "regression", "Real")
    )
    assert migrated == REGRESSION.replace(
        "program regression(offset : Real, y : Real[Fin 8]) : Obs -> Obs",
        "object Values : Real 1\n\n"
        "program regression(offset : Real, y : Real[Fin 8]) : Obs -> Values",
    )


def test_a_retargeted_program_reports_a_fit_and_is_left_alone(tmp_path: Path) -> None:
    once = _retargeted(
        tmp_path / "typing.qvr", REGRESSION, _factor(REGRESSION, "regression", "Real")
    )
    twice = _retargeted(
        tmp_path / "typing.qvr", once, _factor(once, "regression", "Real", fits=True)
    )
    assert twice == once


def test_an_object_of_the_space_already_declared_is_reused(tmp_path: Path) -> None:
    text = "object Out : Real 1\n" + REGRESSION
    migrated = _retargeted(
        tmp_path / "typing.qvr", text, _factor(text, "regression", "Real")
    )
    assert migrated == text.replace(": Obs -> Obs", ": Obs -> Out")


@pytest.mark.parametrize(
    ("element", "declaration"),
    [
        ("Bool", "object Flags : Bool"),
        ("LogWeight", "object Weights : LogWeight"),
        ("Complex", "object ComplexValues : Complex 1"),
        ("Int", "object Integers : Int"),
        ("String", "object Strings : String"),
    ],
)
def test_each_element_kind_gets_its_object(
    tmp_path: Path, element: str, declaration: str
) -> None:
    migrated = _retargeted(
        tmp_path / "typing.qvr", REGRESSION, _factor(REGRESSION, "regression", element)
    )
    local = declaration.split()[1]
    assert migrated == REGRESSION.replace(
        "program regression", f"{declaration}\n\nprogram regression"
    ).replace(": Obs -> Obs", f": Obs -> {local}")


def test_a_declared_type_at_a_coordinate_codomain_is_written_itself(
    tmp_path: Path,
) -> None:
    text = """object Result : Real 1

export program proof_rows : Token -> Result
    let proofs = parse_proofs(Meaning, sentence, 64)
    return proofs
"""
    migrated = _retargeted(
        tmp_path / "noisy.qvr",
        text,
        _factor(text, "proof_rows", "declared", written="Meaning.Proofs"),
    )
    assert migrated == text.replace(
        "export program proof_rows : Token -> Result",
        "export program proof_rows : Token -> Meaning.Proofs",
    )


def test_an_object_of_the_declared_type_is_reused(tmp_path: Path) -> None:
    text = """object Result : Real 1
object Rows : Meaning.Proofs

export program proof_rows : Token -> Result
    let proofs = parse_proofs(Meaning, sentence, 64)
    return proofs
"""
    migrated = _retargeted(
        tmp_path / "noisy.qvr",
        text,
        _factor(text, "proof_rows", "declared", written="Meaning.Proofs"),
    )
    assert migrated == text.replace("Token -> Result", "Token -> Rows")


def test_a_real_return_at_a_declared_object_gets_a_real_object(tmp_path: Path) -> None:
    text = """object Parse : Meaning.Proofs

program score(x : Real) : Parse -> Parse
    let y = x + 1.0
    return y
"""
    migrated = _retargeted(
        tmp_path / "declared.qvr",
        text,
        _factor(text, "score", "Real", coordinate=False),
    )
    assert migrated == text.replace(
        "program score(x : Real) : Parse -> Parse",
        "object Values : Real 1\n\nprogram score(x : Real) : Parse -> Values",
    )


def test_a_product_return_gets_a_product_codomain(tmp_path: Path) -> None:
    migrated = _retargeted(
        tmp_path / "typing.qvr",
        REGRESSION,
        _factor(REGRESSION, "regression", "Real", "Bool"),
    )
    assert migrated == REGRESSION.replace(
        "program regression",
        "object Values : Real 1\n\nobject Flags : Bool\n\nprogram regression",
    ).replace(": Obs -> Obs", ": Obs -> Values * Flags")


def _migrated(source: str, path: Path) -> str:
    """Migrate one file through the row, each round read by the compiler.

    Parameters
    ----------
    source : str
        The released source.
    path : Path
        The file's path.

    Returns
    -------
    str
        The migrated source, which the compiler accepts.
    """
    path.write_text(source, encoding="utf-8")
    result = migrate_unit_with(
        (FEATURE,),
        MigrationUnit.of(((str(path), source.encode("utf-8")),)),
        source_revision="v0.97.0",
        target_revision=hop.TARGET_REVISION,
    )
    migrated = result.files[0].source.decode("utf-8")
    loads(at_head(migrated))
    return migrated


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


def test_an_export_keeps_its_place_after_the_inserted_object(tmp_path: Path) -> None:
    text = REGRESSION.replace("program regression", "export program regression")
    migrated = _retargeted(
        tmp_path / "typing.qvr", text, _factor(text, "regression", "Real")
    )
    assert "object Values : Real 1\n\nexport program regression" in migrated


@pytest.mark.parametrize("comment", ["", "# Plain.\n", "#! Documented.\n"])
def test_a_documented_export_is_migrated_as_its_declaration(
    comment: str, tmp_path: Path
) -> None:
    program = REGRESSION.split("\n\n", 1)[1]
    source = (
        f"{comment}export object Obs : Real 3\n"
        f"{comment}export object Scores : Real 1\n\n{comment}export {program}"
    )
    migrated = _retargeted(
        tmp_path / "typing.qvr", source, _factor(source, "regression", "Real")
    )
    assert migrated == source.replace("-> Obs", "-> Scores")


def test_a_table_of_tuples_gets_an_object_of_the_product_of_its_components(
    tmp_path: Path,
) -> None:
    migrated = _retargeted(
        tmp_path / "typing.qvr",
        REGRESSION,
        _factor(REGRESSION, "regression", "product/2", "String", "String"),
    )
    assert migrated == REGRESSION.replace(
        "program regression",
        "object Strings : String\n\n"
        "object StringsAndStrings : Strings * Strings\n\n"
        "program regression",
    ).replace(": Obs -> Obs", ": Obs -> StringsAndStrings")


def test_a_nested_product_element_declares_its_components_first(
    tmp_path: Path,
) -> None:
    text = "object Text : String\n" + REGRESSION
    migrated = _retargeted(
        tmp_path / "typing.qvr",
        text,
        _factor(text, "regression", "product/2", "String", "product/2", "Real", "Bool"),
    )
    assert migrated == text.replace(
        "program regression",
        "object Values : Real 1\n\n"
        "object Flags : Bool\n\n"
        "object ValuesAndFlags : Values * Flags\n\n"
        "object TextAndValuesAndFlags : Text * ValuesAndFlags\n\n"
        "program regression",
    ).replace(": Obs -> Obs", ": Obs -> TextAndValuesAndFlags")


def test_a_declared_product_object_is_reused(tmp_path: Path) -> None:
    text = "object Text : String\nobject Pairs : Text * Text\n" + REGRESSION
    migrated = _retargeted(
        tmp_path / "typing.qvr",
        text,
        _factor(text, "regression", "product/2", "String", "String"),
    )
    assert migrated == text.replace(": Obs -> Obs", ": Obs -> Pairs")


def test_a_report_that_ends_inside_a_product_is_refused(tmp_path: Path) -> None:
    factor = _factor(REGRESSION, "regression", "product/2", "String")
    with pytest.raises(MigrationError, match="ends inside a product$"):
        _retargeted(tmp_path / "typing.qvr", REGRESSION, factor)


def test_a_declared_type_the_file_cannot_name_is_refused(tmp_path: Path) -> None:
    factor = _factor(REGRESSION, "regression", "declared")
    with pytest.raises(MigrationError) as caught:
        _retargeted(tmp_path / "typing.qvr", REGRESSION, factor)
    assert str(caught.value).startswith(
        f"line {factor.factor_line}, column {factor.factor_column + 1}: the compiler "
        "reports a return of a declared type the file cannot name"
    )


def test_an_unknown_element_kind_is_refused(tmp_path: Path) -> None:
    factor = _factor(REGRESSION, "regression", "Unit")
    with pytest.raises(MigrationError, match="element kind 'Unit', which no object"):
        _retargeted(tmp_path / "typing.qvr", REGRESSION, factor)


def test_a_fitting_factor_is_left_alone(tmp_path: Path) -> None:
    assert (
        _retargeted(
            tmp_path / "typing.qvr",
            REGRESSION,
            _factor(REGRESSION, "regression", "Int", fits=True),
        )
        == REGRESSION
    )


def test_a_name_in_use_is_refused_at_the_factor(tmp_path: Path) -> None:
    text = "object Values : FinSet 2\n" + REGRESSION
    factor = _factor(text, "regression", "Real")
    with pytest.raises(MigrationError) as caught:
        _retargeted(tmp_path / "typing.qvr", text, factor)
    assert str(caught.value).startswith(
        f"line {factor.factor_line}, column {factor.factor_column + 1}: the program's "
        "return lies in Real 1, and the hop would declare `object Values : Real 1`"
    )


def test_a_report_at_no_written_factor_is_refused(tmp_path: Path) -> None:
    factor = _factor(REGRESSION, "regression", "Real").with_(factor_column=0)
    with pytest.raises(MigrationError, match="writes no factor"):
        _retargeted(tmp_path / "typing.qvr", REGRESSION, factor)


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


def test_a_space_written_in_the_arrow_is_refused_at_it(tmp_path: Path) -> None:
    factor = _factor(REGRESSION, "regression", "Real").with_(object_name=None)
    with pytest.raises(MigrationError, match="write the codomain as a declared object"):
        _retargeted(tmp_path / "typing.qvr", REGRESSION, factor)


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
