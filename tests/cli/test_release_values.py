"""The comparison of a program's values at two releases.

Both sides run under the working release here, on sources that differ by hand,
so each kind of difference is seen to be reported. The comparison with an
earlier release's environment is the command
`tests.cli.release_values.compare_releases`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec.programs import ProgramEntry
from quivers.qiec.types import TypeVariable
from tests.cli.release_values.compare_releases import (
    Finding,
    compare,
    migrate,
    report,
    unseen_controls,
)
from tests.cli.release_values.program_inputs import (
    STYLES,
    InputError,
    InputStyle,
    program_inputs,
    type_input,
)
from tests.cli.release_values.records import decode, difference, encode

_COUNTS = """object Out : Real 1
object Count : Int
object Start : FinSet 1

program drawn(level : Real) : Start -> {codomain}
    let rate = level + 2.0
    let x <- sample Poisson(rate=rate)
    let y = {value}
    return y
"""


def _entry(source: str) -> ProgramEntry:
    module = loads(source).qiec
    assert module is not None
    return module.entries[0]


_HALVED = _COUNTS.format(value="1.0 * (x / 2)", codomain="Out")
_APPLIED = """object Out : Real 1
object Start : FinSet 1

program applied(f : Real -> Real) : Start -> Out
    let y = f(1.0)
    return y
"""

_CASES: dict[str, tuple[str, str, str, str]] = {
    "same": (_HALVED, _HALVED, "agrees", "6 runs"),
    "value": (_HALVED, _HALVED.replace("x / 2)", "x) / 2.0"), "differs", "value is "),
    "kind": (
        _HALVED,
        _COUNTS.format(value="x / 2", codomain="Count"),
        "differs",
        "of kind float, ",
    ),
    "density": (
        _HALVED,
        _HALVED.replace("level + 2.0", "level + 2.5"),
        "differs",
        "log joint density",
    ),
    "family": (
        _HALVED,
        _HALVED.replace("Poisson", "Exponential"),
        "differs",
        "is from Exponential and was from Poisson",
    ),
    "more_draws": (
        _HALVED,
        _HALVED.replace(
            "    let y", "    let z <- sample Normal(loc=0.0, scale=1.0)\n    let y"
        ),
        "differs",
        "more than the 1 recorded values",
    ),
    "name": (
        _HALVED,
        _HALVED.replace("drawn(", "renamed("),
        "differs",
        "no program has its name",
    ),
    "parameter": (
        _HALVED,
        _HALVED.replace("level", "height"),
        "differs",
        "missing parameter(s) height",
    ),
    "refused": (
        _HALVED,
        _HALVED.replace("return y", "return z"),
        "differs",
        "the working release refuses the migrated file",
    ),
    "template": (_APPLIED, _APPLIED, "not compared", "no entry point"),
    "broken": ("object A :: 2\n", _HALVED, "not compared", "the previous release"),
    "unmigrated": (_HALVED, "", "not compared", "the migration refuses the file"),
}
"""A source at each side, and the outcome and detail expected; an empty source
is a file the migration left out."""


@pytest.fixture(scope="module")
def findings(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Finding]:
    """The finding of each case, from one comparison of all of them."""
    root = tmp_path_factory.mktemp("releases")
    for place, side in enumerate(("before", "after")):
        (root / side).mkdir()
        for name, case in _CASES.items():
            if case[place]:
                (root / side / f"{name}.qvr").write_text(case[place])
    found = compare(root / "before", root / "after", previous=sys.executable)
    assert len(found) == len(_CASES)
    return {finding.path.removesuffix(".qvr"): finding for finding in found}


@pytest.mark.parametrize("name", _CASES)
def test_each_difference_is_reported(findings: dict[str, Finding], name: str) -> None:
    _, _, outcome, detail = _CASES[name]
    assert findings[name].outcome == outcome, findings[name].detail
    assert detail in findings[name].detail


def test_a_program_without_a_comparison_is_listed(findings: dict[str, Finding]) -> None:
    text = report(list(findings.values()))
    assert "not compared: template.qvr applied: " in text
    assert text.endswith("agrees: 1, differs: 8, not compared: 3")


def test_a_control_that_does_not_differ_is_unseen() -> None:
    """The controls are of another release, so this one reads them alike."""
    unseen = unseen_controls("v0.97.0", sys.executable)
    assert {finding.outcome for finding in unseen} == {"agrees"}
    with pytest.raises(FileNotFoundError, match="no control program for v0.1.0"):
        unseen_controls("v0.1.0", sys.executable)


def test_a_file_the_migration_refuses_does_not_hold_back_the_others(
    tmp_path: Path,
) -> None:
    good = "object A : FinSet 2\n"
    (tmp_path / "good.qvr").write_text(good)
    (tmp_path / "bad.qvr").write_text("object A :: 2\n")
    refused = migrate(tmp_path, "v0.97.0")
    assert list(refused) == ["bad.qvr"]
    assert (tmp_path / "good.qvr").read_text() == good
    assert not (tmp_path / "bad.qvr").exists()


@pytest.mark.parametrize(
    ("before", "after", "found"),
    [
        (1, 1.0, "of kind int"),
        (True, 1, "of kind bool"),
        (torch.tensor([1, 2]), torch.tensor([1, 3]), "entry 1 of the value"),
        (torch.tensor([1.0]), torch.tensor(1.0), "shape [1] and []"),
        (1.0, 1.0 + 1e-9, "the value is 1.0"),
        (1.0, 1.0 + 1e-14, ""),
        (float("nan"), float("nan"), ""),
        (float("nan"), 1.0, "NaN"),
        ({"a": 1}, {"a": 2}, "a of fields of the value"),
        ((1, 2), (1,), "2 items and 1"),
        (1j, torch.tensor(1j), ""),
        (torch.tensor(3), 3, ""),
    ],
)
def test_values_are_compared_by_kind_shape_and_entry[T](
    before: T, after: T, found: str
) -> None:
    detail = difference(encode(before, {}), encode(after, {}), tolerance=1e-12)
    assert found in detail and bool(found) == bool(detail)


@pytest.mark.parametrize(
    "value", [torch.tensor([[1, 2]]), torch.tensor([1 + 2j]), torch.tensor(True), 0.1]
)
def test_a_draw_is_read_back_as_it_was_written[T](value: T) -> None:
    text = encode(value, {})
    assert encode(decode(text), {}) == text


def test_inputs_are_read_off_the_types() -> None:
    entry = _entry(
        """object Out : Real 1
object Row : FinSet 2

program p(n : Nat, b : Bool, i : Fin 4, r : {a : Real, k : Int}, m : Real[Fin 2, Fin 2]) : Unit -> Out
    let x <- sample Normal(loc=m[0, 1], scale=1.0)
    return x
"""
    )
    inputs = program_inputs(entry, STYLES[0])
    assert inputs["n"] == 3 and inputs["b"] is True and inputs["i"] == 1
    assert inputs["r"] == {"a": 0.375, "k": 3}
    definite = InputStyle(reals="definite", integers="positions", extent=3)
    filled = program_inputs(entry, definite)
    assert filled["n"] == 1
    matrix = torch.tensor(filled["m"])
    assert torch.linalg.eigvalsh(matrix).min() > 0
    simplex = InputStyle(reals="simplex", integers="counts", extent=3)
    rows = torch.tensor(program_inputs(entry, simplex)["m"])
    torch.testing.assert_close(rows.sum(-1), torch.ones(2))


def test_a_type_without_a_synthesized_value_is_named() -> None:
    with pytest.raises(InputError, match="no value of T is synthesized"):
        type_input(TypeVariable(name="T"), STYLES[0], {})
