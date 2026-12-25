"""A call of the fold of one family of a mutually recursive group is refused."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.mutual_folds import FEATURE

_CUTS = {cut.name: cut for cut in FEATURE.cuts}


@pytest.mark.parametrize(
    ("name", "call"),
    [
        (
            "fold-of-the-first-family",
            "`FirstOrder.Term.fold[R0, R1](Function, Variable, None, More, x)`",
        ),
        (
            "fold-of-the-second-family",
            "`FirstOrder.Arguments.fold[R0, R1](Function, Variable, None, More, x)`",
        ),
    ],
)
def test_the_refusal_writes_the_call_of_the_group(name: str, call: str) -> None:
    cut: Cut = _CUTS[name]
    with pytest.raises(MigrationError) as caught:
        hop.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}: the fold of a family" in message
    assert (
        "FirstOrder.Term, FirstOrder.Arguments are one group, with carriers R0, R1"
        in message
    )
    assert f"this call is written {call}" in message


def test_a_fold_imported_from_another_file_is_refused_where_it_is_called(
    tmp_path: Path,
) -> None:
    source = _CUTS["fold-of-the-first-family"].source.decode()
    library, _, calling = source.partition("define size")
    files = {
        "terms.qvr": library.replace("syntax FirstOrder", "export syntax FirstOrder"),
        "size.qvr": "import terms\n\ndefine size"
        + calling.replace("FirstOrder.", "terms.FirstOrder."),
    }
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    unit = MigrationUnit.of(
        tuple((str(tmp_path / name), text.encode()) for name, text in files.items())
    )
    with pytest.raises(MigrationError) as caught:
        hop.migrate_unit(unit)
    message = str(caught.value)
    assert "line 4, column 5: the fold of a family" in message
    assert (
        "`terms.FirstOrder.Term.fold[R0, R1](Function, Variable, None, More, x)`"
        in message
    )


def test_a_fold_of_one_recursive_family_migrates_unchanged() -> None:
    (probe,) = FEATURE.probes
    assert hop.migrate(probe.source) == probe.source


def test_a_call_with_the_group_s_functions_is_accepted() -> None:
    """The call the refusal writes checks, with an argument for each name."""
    source = _CUTS["fold-of-the-first-family"].source.decode()
    source = source.replace(
        "FirstOrder.Term.fold[Int](function, variable, t)",
        "FirstOrder.Term.fold[Int, Int](function, variable, none, more, t)",
    ).replace("xs : FirstOrder.Arguments) : Int", "xs : Int) : Int")
    source += """    define none(u : Unit) : Int !{} =
        return 0
    define more(first : Int, rest : Int) : Int !{} =
        return first + rest
"""
    parsed = hop.migrate(source.encode())
    assert b"fold[Int, Int](function, variable, none, more, t)" in parsed
