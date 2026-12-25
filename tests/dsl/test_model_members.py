"""Code names the sorts and operations of a model of a theory.

A member of a model is the declaration that interprets it, so the
computation code calls through the model is the one the model's laws are
checked of, and a model is a module that matches its theory.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl import load
from quivers.testing import run_module
from quivers.testing.runner import ModuleReport

_SWAP = """\
theory Swap
    sorts Site
    operations
        exchange : Site -> Site
    equations
        restore : exchange(exchange(y)) = y

family Ref : Type deriving (Eq)
    constructor SiteA : Ref
    constructor SiteB : Ref

define rename_ref(r : Ref) : Ref !{} =
    case r
        SiteA =>
            return SiteB
        SiteB =>
            return SiteA

model Cache of Swap
    Site = Ref
    exchange = rename_ref
"""

_TWICE = """
module Twice(M : Swap)
    export define twice(r : M.Site) : M.Site !{} =
        let once <- M.exchange(r)
        M.exchange(once)

module OnCache = Twice(Cache)
"""

_BOUNDED = """\
theory Bounded
    sorts V
    operations
        meet : V, V -> V
        top : V

define both(x : Bool, y : Bool) : Bool !{} =
    return x && y

define truth() : Bool !{} =
    return true

model Two of Bounded
    V = Bool
    meet = both
    top = truth
"""


def _report(tmp_path: Path, source: str, **modules: str) -> ModuleReport:
    """Test a file beside the modules it imports.

    Parameters
    ----------
    tmp_path : Path
        A directory for the files.
    source : str
        The file.
    **modules : str
        Each other file's source, by stem.

    Returns
    -------
    ModuleReport
        Its tests' outcomes.
    """
    for name, text in {**modules, "main": source}.items():
        (tmp_path / f"{name}.qvr").write_text(text)
    return run_module(tmp_path / "main.qvr", roots=(tmp_path,))


def _passes(report: ModuleReport) -> None:
    """Require one test, passed."""
    assert report.error == ""
    assert [(item.status, item.message) for item in report.results] == [("passed", "")]


@pytest.mark.parametrize(
    "body",
    [
        "    Cache.exchange(r)",
        "    let op = Cache.exchange\n    op(r)",
        "    let once <- Cache.exchange(r)\n    return once",
    ],
    ids=["call", "value", "bound"],
)
def test_an_operation_is_the_computation_the_model_binds(
    tmp_path: Path, body: str
) -> None:
    source = (
        _SWAP
        + f"\ndefine through(r : Cache.Site) : Ref !{{}} =\n{body}\n"
        + '\ntest "through" =\n    expect through(SiteA) == SiteB\n'
        + "    expect Cache.exchange(SiteB) == SiteA\n"
    )
    _passes(_report(tmp_path, source))


def test_a_file_with_a_model_and_no_module_names_its_members(tmp_path: Path) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(
        _BOUNDED + "\ndefine use(x : Two.V) : Bool !{} =\n    Two.meet(x, true)\n"
    )
    assert load(path).qiec is not None


def test_a_model_is_an_argument_of_a_functor(tmp_path: Path) -> None:
    source = (
        _SWAP + _TWICE + '\ntest "twice" =\n    expect OnCache.twice(SiteB) == SiteB\n'
    )
    _passes(_report(tmp_path, source))


def test_a_model_is_an_argument_of_a_computation(tmp_path: Path) -> None:
    """A built-in type interprets the sort."""
    source = (
        _BOUNDED
        + "\ndefine meet_in(module V : Bounded, x : V.V, y : V.V) : V.V !{} =\n"
        + "    V.meet(x, y)\n"
        + '\ntest "generic" =\n    expect meet_in(Two, true, false) == false\n'
        + "    expect meet_in(Two, true, Two.top()) == true\n"
    )
    _passes(_report(tmp_path, source))


@pytest.mark.parametrize("client", ["", _TWICE], ids=["alone", "applied"])
def test_a_model_that_breaks_an_equation_is_refused(
    tmp_path: Path, client: str
) -> None:
    source = _SWAP.replace("return SiteA", "return SiteB") + client
    error = _report(tmp_path, source).error
    assert "'Swap.restore'" in error or "'restore'" in error
    assert "SiteA" in error


def test_a_sort_named_as_a_built_in_type_is_its_own_interpretation(
    tmp_path: Path,
) -> None:
    source = (
        _BOUNDED.replace("sorts V", "sorts Unit")
        .replace("V, V -> V", "Unit, Unit -> Unit")
        .replace("top : V", "top : Unit")
        .replace("    V = Bool", "    Unit = Bool")
        + "\ndefine use(x : Two.Unit) : Bool !{} =\n    return x\n"
        + '\ntest "carrier" =\n    expect use(true) == true\n'
    )
    _passes(_report(tmp_path, source))


def test_an_imported_model_is_named_by_its_path(tmp_path: Path) -> None:
    library = "\n".join(
        f"export {line}" if line.startswith(("theory", "family", "model")) else line
        for line in _SWAP.splitlines()
    )
    source = (
        "import lib\nopen lib (Ref)\n"
        + _TWICE.replace("M : Swap", "M : lib.Swap").replace("(Cache)", "(lib.Cache)")
        + '\ntest "imported" =\n'
        + "    expect lib.Cache.exchange(lib.SiteA) == lib.SiteB\n"
        + "    expect OnCache.twice(lib.SiteB) == lib.SiteB\n"
    )
    _passes(_report(tmp_path, source, lib=library + "\n"))


_REDUCT = (
    _BOUNDED
    + """
theory Magma
    sorts C
    operations
        op : C, C -> C

view Plain : Magma -> Bounded
    C => V
    op => meet

view Derived : Magma -> Bounded
    C => V
    op(a, b) => meet(b, a)

model Reduced = reduct Two along Plain

model Flipped = reduct Two along Derived

theory Pointed
    sorts P
    operations
        point : P

define nothing() : Unit !{} =
    return unit

model One of Pointed
    P = Unit
    point = nothing

theory Marked
    include Pointed
    operations
        meet : P, P -> P
    equations
        only : meet(x, y) = point

view Marking : Pointed -> Marked
    P => P

model Extended = free One along Marking

model Again = reduct Extended along Marking
"""
)


def test_a_symbol_a_view_leaves_unmapped_is_sent_to_itself(tmp_path: Path) -> None:
    source = (
        _BOUNDED
        + """
theory Lower
    sorts W
    operations
        least : W

theory Both
    include Lower
    operations
        join : W, W -> W

define lie() : Bool !{} =
    return false

model Full of Both
    W = Bool
    least = lie
    join = both

view Part : Lower -> Both

model Small = reduct Full along Part

define use() : Small.W !{} =
    Small.least()

test "unmapped" =
    expect use() == false
"""
    )
    _passes(_report(tmp_path, source))


def test_a_reduct_names_what_its_source_names(tmp_path: Path) -> None:
    source = (
        _REDUCT
        + "\nmodule Square(M : Magma)\n"
        + "    export define square(x : M.C) : M.C !{} =\n        M.op(x, x)\n"
        + "\nmodule Squared = Square(Reduced)\n"
        + '\ntest "reduct" =\n    expect Reduced.op(true, false) == false\n'
        + "    expect Squared.square(true) == true\n"
    )
    _passes(_report(tmp_path, source))


@pytest.mark.parametrize(
    ("model", "member", "reason"),
    [
        ("Two", "missing", "exports no 'missing'"),
        ("Flipped", "op", "view 'Derived' sends it to a term"),
        ("Extended", "meet", "a free extension's elements are terms"),
    ],
)
def test_a_member_without_a_declaration_is_refused(
    tmp_path: Path, model: str, member: str, reason: str
) -> None:
    source = (
        _REDUCT + f"\ndefine use(x : Bool) : Bool !{{}} =\n    {model}.{member}(x, x)\n"
    )
    error = _report(tmp_path, source).error
    line = source[: source.index("define use")].count("\n") + 2
    assert f"main.qvr:{line}:4: error[name-unknown]" in error
    assert reason in error
