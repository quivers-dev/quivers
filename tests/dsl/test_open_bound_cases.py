"""Generic code over an open deduction bound is judged once, against the bound.

``Deduction extends Core`` admits every deduction extending ``Core``, and an
extension may add constructors to ``K.Item``. A case analysis on ``K.Item`` in
generic code is checked in the checking program against the bound: the core's
cases and a last case (``_ =>``) for the items the bound does not name. The
last case is required there and is never redundant at an instance, even one
that adds nothing; an analysis without it is refused once, at the definition.
Instances are not judged again for coverage or redundancy. Over a closed type
nothing changes, and a repeated case is still refused. A declared item
constructor's ``Item`` slot holds an item in generic code too.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import load, loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing import run_module

HEADER = """\
import std.semiring

object Domain : FinSet 1

deduction signature Core
    atoms need, done
    constructor leaf : String -> Item
    constructor pair : Item, Item -> Item
    rule demand : need(X) |- done(X)

deduction Plain[W = std.semiring.Boolean] : Domain -> Domain
    extends Core

deduction Marked[W = std.semiring.Boolean] : Domain -> Domain
    extends Core
    constructor mark : String -> Item
    rule marked : need(mark(S)) |- done(mark(S))
"""

LEAVES = """
define leaves(module K : Deduction[W = std.semiring.Boolean] extends Core, x : K.Item) : Int !{} =
    case x
        K.leaf(_) =>
            return 1
        K.pair(l, r) =>
            let a <- leaves(K, l)
            let b <- leaves(K, r)
            return a + b
        K.need(_) =>
            return 0
        K.done(_) =>
            return 0
LAST
"""

LAST_CASE = """        _ =>
            return 0"""

TESTS = """
test "the case at the bound's own constructors" =
    expect leaves(Plain, Plain.pair(Plain.leaf("a"), Plain.leaf("b"))) == 2

test "the same case at a constructor that only the extension has" =
    expect leaves(Marked, Marked.pair(Marked.leaf("a"), Marked.mark("m"))) == 1
"""

LOCAL = """
define size(module K : Deduction[W = std.semiring.Boolean] extends Core, x : K.Item) : Int !{} =
    weigh(x)
where
    define weigh(y : K.Item) : Int !{} =
        case y
            K.leaf(_) =>
                return 1
            K.pair(_, _) =>
                return 2
            K.need(_) =>
                return 0
            K.done(_) =>
                return 0
            _ =>
                return 5

test "a local definition's case at the bound's own constructors" =
    expect size(Plain, Plain.pair(Plain.leaf("a"), Plain.leaf("b"))) == 2

test "a local definition's case at a constructor that only the extension has" =
    expect size(Marked, Marked.mark("m")) == 5
"""

CLOSED = """
define plain_leaves(x : Plain.Item) : Int !{} =
    case x
        Plain.leaf(_) =>
            return 1
        Plain.pair(l, r) =>
            return 2
        Plain.need(_) =>
            return 0
        Plain.done(_) =>
            return 0
        _ =>
            return 0
"""

HIDDEN = (
    "case is not exhaustive: K.Item is abstract here, so a value built by a "
    "constructor no client can name reaches no branch; add a wildcard or variable "
    "arm (no branch matches _ (a K.Item no client can build))"
)


def _write(tmp_path: Path, source: str) -> Path:
    path = tmp_path / "main.qvr"
    path.write_text(source, encoding="utf-8")
    return path


def _line(source: str, text: str, occurrence: int = 0) -> int:
    lines = [
        number
        for number, item in enumerate(source.splitlines(), start=1)
        if item.strip() == text
    ]
    return lines[occurrence]


def _refused_everywhere(
    tmp_path: Path, source: str, code: str, message: str, position: tuple[int, int]
) -> None:
    """``source`` is refused once, with one code, message and position, everywhere."""
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(source)
    assert (caught.value.code, caught.value.message) == (code, message)
    assert (caught.value.line, caught.value.column) == position
    path = _write(tmp_path, source)
    with pytest.raises(QiecDiagnosticError) as loaded:
        load(path)
    assert (loaded.value.code, loaded.value.message) == (code, message)
    errors = [d for d in check_file(path) if d.severity == "error"]
    assert [(d.code, d.message, (d.line, d.col)) for d in errors] == [
        (code, message, position)
    ]
    report = run_module(path, None, roots=(tmp_path,))
    assert report.error is not None and message in report.error


def test_a_generic_case_with_a_last_case_runs_at_every_instance(
    tmp_path: Path,
) -> None:
    source = HEADER + LEAVES.replace("LAST", LAST_CASE) + TESTS
    module = loads(source)
    assert module is not None
    path = _write(tmp_path, source)
    assert [d for d in check_file(path) if d.severity == "error"] == []
    report = run_module(path, None, roots=(tmp_path,))
    assert report.ok, report.error
    assert [result.status for result in report.results] == ["passed", "passed"]


def test_a_last_case_in_a_local_definition_of_generic_code_runs_at_every_instance(
    tmp_path: Path,
) -> None:
    source = HEADER + LOCAL
    module = loads(source)
    assert module is not None
    path = _write(tmp_path, source)
    assert [d for d in check_file(path) if d.severity == "error"] == []
    report = run_module(path, None, roots=(tmp_path,))
    assert report.ok, report.error
    assert [result.status for result in report.results] == ["passed", "passed"]


def test_a_last_case_runs_at_every_instance_beside_derived_code(
    tmp_path: Path,
) -> None:
    derived = (
        "family Tag : Type deriving (Eq, Show)\n"
        "    constructor Red : Tag\n"
        "    constructor Blue : Tag\n"
    )
    source = HEADER + derived + LEAVES.replace("LAST", LAST_CASE) + TESTS
    module = loads(source)
    assert module is not None
    path = _write(tmp_path, source)
    assert [d for d in check_file(path) if d.severity == "error"] == []
    report = run_module(path, None, roots=(tmp_path,))
    assert report.ok, report.error
    assert [result.status for result in report.results] == ["passed", "passed"]


def test_a_generic_case_without_a_last_case_is_refused_at_the_definition(
    tmp_path: Path,
) -> None:
    source = HEADER + LEAVES.replace("LAST\n", "") + TESTS
    _refused_everywhere(
        tmp_path, source, "qiec-coverage", HIDDEN, (_line(source, "case x"), 4)
    )


def test_a_generic_case_without_a_last_case_is_refused_where_no_instance_extends(
    tmp_path: Path,
) -> None:
    plain_only = TESTS.split('\ntest "the same case')[0] + "\n"
    source = HEADER + LEAVES.replace("LAST\n", "") + plain_only
    assert "Marked.mark" not in plain_only
    _refused_everywhere(
        tmp_path, source, "qiec-coverage", HIDDEN, (_line(source, "case x"), 4)
    )


def test_a_repeated_core_case_in_generic_code_is_still_redundant(
    tmp_path: Path,
) -> None:
    repeated = LEAVES.replace(
        "        K.need(_) =>\n",
        "        K.leaf(_) =>\n            return 1\n        K.need(_) =>\n",
    ).replace("LAST", LAST_CASE)
    source = HEADER + repeated + TESTS
    line = _line(source, "K.leaf(_) =>", 1)
    _refused_everywhere(
        tmp_path,
        source,
        "qiec-redundant",
        f"the branch at line {line} is redundant: every value it matches is matched "
        "by an earlier branch",
        (line, 8),
    )


def test_a_last_case_over_a_closed_type_is_still_redundant(tmp_path: Path) -> None:
    source = HEADER + CLOSED
    line = _line(source, "_ =>")
    _refused_everywhere(
        tmp_path,
        source,
        "qiec-redundant",
        f"the branch at line {line} is redundant: every value it matches is matched "
        "by an earlier branch",
        (line, 8),
    )


def test_a_redundant_branch_beside_generic_code_is_refused_once(tmp_path: Path) -> None:
    source = HEADER + LEAVES.replace("LAST", LAST_CASE) + CLOSED + TESTS
    line = _line(source, "_ =>", 1)
    _refused_everywhere(
        tmp_path,
        source,
        "qiec-redundant",
        f"the branch at line {line} is redundant: every value it matches is matched "
        "by an earlier branch",
        (line, 8),
    )


@pytest.mark.parametrize("nested", [False, True])
def test_a_concrete_caller_retains_the_generic_coverage_check(nested: bool) -> None:
    wrapper = (
        """
define count(module K : Deduction[W = std.semiring.Boolean] extends Core, x : K.Item) : Int !{} =
    leaves(K, x)
"""
        if nested
        else ""
    )
    entry = """
export define n() : Int !{} =
    CALL(Plain, Plain.pair(Plain.leaf("a"), Plain.leaf("b")))
""".replace("CALL", "count" if nested else "leaves")
    source = HEADER + LEAVES.replace("LAST", LAST_CASE) + wrapper + entry
    assert int(loads(source).run("n").value) == 2


def test_a_concrete_caller_cannot_close_the_open_bound(tmp_path: Path) -> None:
    source = (
        HEADER
        + LEAVES.replace("LAST\n", "")
        + """
export define n() : Int !{} =
    leaves(Plain, Plain.leaf("a"))
"""
    )
    _refused_everywhere(
        tmp_path, source, "qiec-coverage", HIDDEN, (_line(source, "case x"), 4)
    )
