"""A module's or a signature's name names nothing else in its scope.

A token that reads a module's name reads the module, so a record, a family
or any other declaration of the same name in the module's scope could never
be reached. The second declaration in source order is refused, naming both
kinds, and no diagnostic names an internal module identifier.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import loads
from quivers.dsl.modules import ModuleError
from quivers.testing.runner import run_module

LAW = """\
signature Law
    define rate() : Real !{}

"""

USE = """
define add_clock(race : Race, total : Real) : Race !{} =
    return {position = race.position + 1, total = race.total + total}
"""

RECORD = "record Race {position : Int, total : Real}\n\n"

FUNCTOR = """\
export module Race(L : Law)
    export define first() : Real !{} =
        L.rate()

"""

PLAIN = """\
module Race
    export define first() : Real !{} =
        return 1.0

"""

SIGNATURE = """\
signature Race
    define first() : Real !{}

"""

CASES = {
    "a record, then a functor": (
        LAW + RECORD + FUNCTOR + USE,
        "'Race' names both a record, declared at line 4, and a module; the name of "
        "a module names nothing else in its scope",
        (6, 14),
    ),
    "a module, then a record": (
        LAW + PLAIN + RECORD + USE,
        "'Race' names both a module, declared at line 4, and a record; the name of "
        "a module names nothing else in its scope",
        (8, 7),
    ),
    "a record, then a signature": (
        LAW + RECORD + SIGNATURE + USE,
        "'Race' names both a record, declared at line 4, and a signature; the name "
        "of a signature names nothing else in its scope",
        (6, 10),
    ),
}

DISTINCT = (
    LAW
    + RECORD
    + FUNCTOR.replace("module Race(", "module Racing(")
    + USE
    + """
define advanced() : Real !{} =
    let race <- add_clock({position = 0, total = 1.5}, 2.0)
    return race.total
"""
)


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_a_name_of_a_module_and_of_another_declaration_is_refused(
    tmp_path: Path, case: tuple[str, str, tuple[int, int]]
) -> None:
    source, refusal, position = case
    with pytest.raises(ModuleError) as caught:
        loads(source)
    diagnostic = caught.value.diagnostic
    assert caught.value.code == "module-alias-clash"
    assert diagnostic.message == refusal
    assert (diagnostic.location.line, diagnostic.location.column) == position
    path = tmp_path / "main.qvr"
    path.write_text(source, encoding="utf-8")
    (error,) = [d for d in check_file(path) if d.severity == "error"]
    assert (error.code, error.message) == ("module-alias-clash", refusal)
    assert (error.line, error.col) == position
    assert "@module" not in error.message
    report = run_module(path, None, roots=(tmp_path,))
    assert refusal in report.error


def test_a_record_and_a_module_of_different_names_both_resolve(
    tmp_path: Path,
) -> None:
    assert loads(DISTINCT).run("advanced").value == 3.5
    path = tmp_path / "main.qvr"
    path.write_text(DISTINCT, encoding="utf-8")
    assert [d for d in check_file(path) if d.severity == "error"] == []
