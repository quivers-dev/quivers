"""A codomain factor a program's return does not fit is retargeted."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.cli.migrations._features import apply_edits
from quivers.cli.migrations._unit import (
    CheckedFile,
    FileContext,
    LocatedCodomain,
    MigrationUnit,
)
from quivers.cli.migrations.v0_97_0_to_v0_98_0.codomain_objects import (
    FEATURE,
    retargeted_codomains,
)

REGRESSION = """object Row : FinSet 8

program regression(offset : Real, y : Real[Fin Row]) : Row -> Row
    let location <- sample Normal(loc=0.0, scale=2.0)
    let scale <- sample HalfNormal(scale=1.0)
    let mean = location + offset
    observe y : Row <- Normal(loc=mean, scale=scale)
    return y
"""


def _factor(
    text: str,
    program: str,
    *elements: str,
    written: str | None = None,
    finite: bool = True,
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
        returned_written=written,
        elements=elements,
        coordinate=not finite,
        finite=finite,
        fits=fits,
    )


def _retargeted(path: Path, text: str, *factors: LocatedCodomain) -> str:
    """Run the row once over a file whose codomain reports are given."""
    path.write_text(text, encoding="utf-8")
    source = text.encode("utf-8")
    unit = MigrationUnit.of(((str(path), source),))
    unit.reads[str(path)] = CheckedFile(observations=(), codomains=factors)
    view = SchemaView(parse_validated_source("HEAD", source), source)
    edits = retargeted_codomains(view, FileContext(unit=unit, path=str(path), notes=[]))
    return apply_edits(source, edits).decode("utf-8")


def test_a_real_return_at_a_finite_codomain_gets_a_real_object(tmp_path: Path) -> None:
    migrated = _retargeted(
        tmp_path / "typing.qvr", REGRESSION, _factor(REGRESSION, "regression", "Real")
    )
    assert migrated == REGRESSION.replace(
        "program regression(offset : Real, y : Real[Fin Row]) : Row -> Row",
        "object Values : Real 1\n\n"
        "program regression(offset : Real, y : Real[Fin Row]) : Row -> Values",
    )


def test_a_retargeted_program_reports_a_fit_and_is_left_alone(tmp_path: Path) -> None:
    once = _retargeted(
        tmp_path / "typing.qvr", REGRESSION, _factor(REGRESSION, "regression", "Real")
    )
    twice = _retargeted(
        tmp_path / "typing.qvr",
        once,
        _factor(once, "regression", "Real", fits=True, finite=False),
    )
    assert twice == once


def test_an_object_of_the_space_already_declared_is_reused(tmp_path: Path) -> None:
    text = "object Out : Real 1\n" + REGRESSION
    migrated = _retargeted(
        tmp_path / "typing.qvr", text, _factor(text, "regression", "Real")
    )
    assert migrated == text.replace(": Row -> Row", ": Row -> Out")


@pytest.mark.parametrize(
    ("element", "declaration"),
    [
        ("Bool", "object Flags : Bool"),
        ("LogWeight", "object Weights : LogWeight"),
        ("Complex", "object ComplexValues : Complex 1"),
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
    ).replace(": Row -> Row", f": Row -> {local}")


def test_a_declared_type_at_a_coordinate_codomain_is_its_own_object(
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
        _factor(
            text,
            "proof_rows",
            "declared",
            written="Meaning.Proofs",
            finite=False,
        ),
    )
    assert migrated == text.replace(
        "export program proof_rows : Token -> Result",
        "object Proofs : Meaning.Proofs\n\nexport program proof_rows : Token -> Proofs",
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
    ).replace(": Row -> Row", ": Row -> Values * Flags")


def test_two_programs_share_one_inserted_object(tmp_path: Path) -> None:
    text = (
        REGRESSION
        + "\n"
        + REGRESSION.split("\n\n", 1)[1].replace("regression", "again")
    )
    migrated = _retargeted(
        tmp_path / "typing.qvr",
        text,
        _factor(text, "regression", "Real"),
        _factor(text, "again", "Real"),
    )
    assert migrated.count("object Values : Real 1") == 1
    assert migrated.index("object Values") < migrated.index("program regression")
    assert migrated.count("-> Values") == 2


def test_an_int_return_fits_and_is_left_alone(tmp_path: Path) -> None:
    assert (
        _retargeted(
            tmp_path / "typing.qvr",
            REGRESSION,
            _factor(REGRESSION, "regression", "Int"),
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


def test_a_report_that_does_not_match_the_source_is_refused(tmp_path: Path) -> None:
    factor = _factor(REGRESSION, "regression", "Real").with_(object_name="Rows")
    with pytest.raises(MigrationError, match="writes something else"):
        _retargeted(tmp_path / "typing.qvr", REGRESSION, factor)


def test_the_row_declares_its_meaning_change() -> None:
    assert FEATURE.semantic
    assert not FEATURE.keywords


def test_a_space_written_in_the_arrow_is_refused_at_it(tmp_path: Path) -> None:
    factor = _factor(REGRESSION, "regression", "Real").with_(object_name=None)
    with pytest.raises(MigrationError, match="write the codomain as a declared object"):
        _retargeted(tmp_path / "typing.qvr", REGRESSION, factor)
