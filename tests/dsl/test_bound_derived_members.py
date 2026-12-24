"""A member derived for a bound's items is refused in generic code.

A signature states an abstract family and nothing below it, and a
`Deduction extends S` bound states the item family and the constructors
of `S`, and admits the items it does not name: the constructors an
extension adds. A member derived for the items, such as the fold
`deriving (Fold)` gives, is declared with each deduction, so the fold of
one deduction takes more cases than the fold of another. Generic code that
names such a member is refused where it names it. A generic case analysis
with a case for the unnamed items runs at every extension, and the
constructors the bound states build items a deduction's own fold folds.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import loads
from quivers.dsl.modules import ModuleError
from quivers.testing.runner import run_module

PRELUDE = """\
import std.semiring

object Domain : FinSet 1

family Formula : Type deriving (Eq, Show)
    constructor Atom : String -> Formula
    constructor Over : Formula * Formula -> Formula

deduction signature Core deriving (Fold)
    atoms need, sub, done
    constructor hyp : Formula -> Item
    constructor node : Item * Item -> Item
    rule demand : need(G, C) |- sub(G)
    rule left_part : sub(node(X, Y)) |- sub(X)
    rule right_part : sub(node(X, Y)) |- sub(Y)
    rule axiom : sub(hyp(A)) |- done(hyp(A), A)
    rule over_elim : done(X, Over(A, B)), done(Y, B), sub(node(X, Y)) |- done(node(X, Y), A)

deduction N[W = std.semiring.Boolean] : Domain -> Domain
    extends Core

"""

ALGEBRA = """\
where
    define judgment(x : Int, y : Int) : Int !{} =
        return 0
    define answered(x : Int, a : Formula) : Int !{} =
        return 0
    define single(x : Int) : Int !{} =
        return 0
    define leaf(a : Formula) : Int !{} =
        return 1
    define both(x : Int, y : Int) : Int !{} =
        return x + y
"""

GENERIC_FOLD = (
    PRELUDE
    + "define size(module K : Deduction[W = std.semiring.Boolean] extends Core, "
    "g : K.Item) : Int !{} =\n"
    "    K.Item.fold[Int](judgment, single, answered, leaf, both, g)\n"
    + ALGEBRA
    + "\ndefine main() : Int !{} =\n    return 0\n"
)

REFUSAL = (
    "K.Item.fold is not a member of the bound Deduction[W = std.semiring.Boolean] "
    "extends Core: the bound admits items it does not name, the constructors an "
    "extension adds, and a member derived for Item, such as a fold with one case "
    "per constructor, is declared with each deduction; a generic operation cases "
    "on the item, with a case for each constructor the bound names and a case "
    "(`_ =>`) for the items it does not name"
)

FOLD_LINE = GENERIC_FOLD.splitlines().index(
    "    K.Item.fold[Int](judgment, single, answered, leaf, both, g)"
) + 1

CONSTRUCTED = (
    PRELUDE
    + "define pair(module K : Deduction[W = std.semiring.Boolean] extends Core, "
    "a : Formula) : K.Item !{} =\n"
    "    return K.node(K.hyp(a), K.hyp(a))\n\n"
    "define size(g : N.Item) : Int !{} =\n"
    "    N.Item.fold[Int](judgment, single, answered, leaf, both, g)\n"
    + ALGEBRA
    + "\ndefine counted() : Int !{} =\n"
    '    let g <- pair(N, Atom("a"))\n'
    "    size(g)\n\n"
    'test "a generic pair folds at the instance" =\n'
    "    expect counted() == 2\n"
)

CASED = (
    PRELUDE
    + """deduction M[W = std.semiring.Boolean] : Domain -> Domain
    extends Core
    atoms extra
    rule mark : sub(X) |- extra(X)

define leaves(module K : Deduction[W = std.semiring.Boolean] extends Core, g : K.Item) : Int !{} =
    case g
        K.hyp(_) =>
            return 1
        K.node(x, y) =>
            let a <- leaves(K, x)
            let b <- leaves(K, y)
            return a + b
        _ =>
            return 0

define at_base() : Int !{} =
    leaves(N, N.node(N.hyp(Atom("a")), N.node(N.hyp(Atom("b")), N.hyp(Atom("c")))))

define at_extension() : Int !{} =
    leaves(M, M.node(M.hyp(Atom("a")), M.extra(M.hyp(Atom("b")))))

test "a generic case analysis counts the hypotheses the bound names" =
    expect at_base() == 3
    expect at_extension() == 1
"""
)

ORDINARY = """\
signature Sig
    family Item : Type

module Box
    export family Item : Type deriving (Show)
        constructor Mk : Int -> Item

define shown(module K : Sig, x : K.Item) : String !{} =
    K.Item.show(x)

define main() : String !{} =
    shown(Box, Box.Mk(3))
"""

ORDINARY_REFUSAL = (
    "K.Item.show is not a member of the signature main.Sig: the signature states "
    "Item abstract, and a member derived for it is declared with each module that "
    "gives the family; generic code reaches only what the signature states"
)


def test_a_derived_member_of_a_bound_is_refused_where_it_is_named(
    tmp_path: Path,
) -> None:
    with pytest.raises(ModuleError) as caught:
        loads(GENERIC_FOLD)
    diagnostic = caught.value.diagnostic
    assert caught.value.code == "module-abstraction"
    assert diagnostic.message == REFUSAL
    assert (diagnostic.location.line, diagnostic.location.column) == (FOLD_LINE, 4)
    path = tmp_path / "main.qvr"
    path.write_text(GENERIC_FOLD, encoding="utf-8")
    (error,) = [d for d in check_file(path) if d.severity == "error"]
    assert (error.code, error.message) == ("module-abstraction", REFUSAL)
    assert (error.line, error.col) == (FOLD_LINE, 4)
    report = run_module(path, None, roots=(tmp_path,))
    assert REFUSAL in report.error


def test_the_constructors_of_a_bound_build_items_the_instance_folds(
    tmp_path: Path,
) -> None:
    assert loads(CONSTRUCTED).run("counted").value == 2
    path = tmp_path / "main.qvr"
    path.write_text(CONSTRUCTED, encoding="utf-8")
    assert [d for d in check_file(path) if d.severity == "error"] == []
    report = run_module(path, None, roots=(tmp_path,))
    assert report.ok, report.error


def test_a_case_for_the_unnamed_items_runs_at_every_extension(
    tmp_path: Path,
) -> None:
    program = loads(CASED)
    assert program.run("at_base").value == 3
    assert program.run("at_extension").value == 1
    path = tmp_path / "main.qvr"
    path.write_text(CASED, encoding="utf-8")
    assert [d for d in check_file(path) if d.severity == "error"] == []
    report = run_module(path, None, roots=(tmp_path,))
    assert report.ok, report.error


def test_a_derived_member_of_an_abstract_family_is_refused_where_it_is_named(
    tmp_path: Path,
) -> None:
    with pytest.raises(ModuleError) as caught:
        loads(ORDINARY)
    diagnostic = caught.value.diagnostic
    assert caught.value.code == "module-abstraction"
    assert diagnostic.message == ORDINARY_REFUSAL
    assert (diagnostic.location.line, diagnostic.location.column) == (9, 4)
    path = tmp_path / "main.qvr"
    path.write_text(ORDINARY, encoding="utf-8")
    (error,) = [d for d in check_file(path) if d.severity == "error"]
    assert (error.code, error.message) == ("module-abstraction", ORDINARY_REFUSAL)
