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
    constructor Over : Formula, Formula -> Formula

deduction signature Core deriving (Fold)
    atoms need, sub, done
    constructor hyp : Formula -> Item
    constructor node : Item, Item -> Item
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
    "(`_ =>`) for the items it does not name, or folds with K.Item.fold.Core, "
    "which has the cases of the signature it names and one for every other item"
)

FOLD_LINE = (
    GENERIC_FOLD.splitlines().index(
        "    K.Item.fold[Int](judgment, single, answered, leaf, both, g)"
    )
    + 1
)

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
    "K.Item.show is not a member of the signature Sig: the signature states "
    "Item abstract, and a member derived for it is declared with each module that "
    "gives the family; generic code reaches only what the signature states"
)

BUILT = """\
import std.semiring

theory NL
    sorts Structure
    operations
        fork : Structure, Structure -> Structure

theory NLP
    include NL
    equations
        exchange : fork(x, y) = fork(y, x)

deduction signature Sequents
    atoms plain, fork, s, goal, a, b
    rule seed : s(a) |- s(fork(plain, a, b))
    rule finish : s(fork(plain, X, Y)) |- goal

view plain_nlp : NLP -> Sequents
    Structure => Item
    fork(x, y) => fork(plain, x, y)

object Word : FinSet 1

deduction Base[W = std.semiring.Boolean] : Word -> Word
    extends Sequents

deduction Exchange[W = std.semiring.Boolean] : Word -> Word
    extends Sequents, plain_nlp

define rebuilt(module K : Deduction[W = std.semiring.Boolean] extends Sequents) : Bool !{} =
    let start = K.s(K.a)
    let facts = K.weighted_cons(start, true, K.weighted_nil)
    let result <- K.Certificate.search(facts, K.s(K.fork(K.plain, K.a, K.b)), 10, 100, K.SearchOrder.Earliest)
    case result
        K.WitnessResult.Proved(proof) =>
            let whole = K.Certificate.rule.finish(K.goal, K.a, K.b, proof)
            let checked <- K.Certificate.check(facts, K.goal, whole)
            case checked
                K.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false

test "a built rule certificate replays at the base" =
    expect rebuilt(Base)
"""

MATCHED = """\
import std.semiring

theory NL
    sorts Structure
    operations
        fork : Structure, Structure -> Structure

theory NLP
    include NL
    equations
        exchange : fork(x, y) = fork(y, x)

deduction signature Sequents
    atoms plain, fork, s, goal, a, b
    rule seed : s(a) |- s(fork(plain, a, b))
    rule finish : s(fork(plain, X, Y)) |- goal

view plain_nlp : NLP -> Sequents
    Structure => Item
    fork(x, y) => fork(plain, x, y)

object Word : FinSet 1

deduction Base[W = std.semiring.Boolean] : Word -> Word
    extends Sequents

deduction Exchange[W = std.semiring.Boolean] : Word -> Word
    extends Sequents, plain_nlp

define premises(module K : Deduction[W = std.semiring.Boolean] extends Sequents) : Int !{} =
    let start = K.s(K.a)
    let facts = K.weighted_cons(start, true, K.weighted_nil)
    let result <- K.Certificate.search(facts, K.goal, 10, 100, K.SearchOrder.Earliest)
    case result
        K.WitnessResult.Proved(K.Certificate.rule.finish(_, _, _, _)) =>
            return 1
        K.WitnessResult.Proved(_) =>
            return 2
        _ =>
            return 0

test "a generic match on a rule certificate at the base" =
    expect premises(Base) == 1
"""

SEARCHED = """\
import std.semiring

theory NL
    sorts Structure
    operations
        fork : Structure, Structure -> Structure

theory NLP
    include NL
    equations
        exchange : fork(x, y) = fork(y, x)

deduction signature Sequents
    atoms plain, fork, s, goal, a, b
    rule seed : s(a) |- s(fork(plain, a, b))
    rule finish : s(fork(plain, X, Y)) |- goal

view plain_nlp : NLP -> Sequents
    Structure => Item
    fork(x, y) => fork(plain, x, y)

object Word : FinSet 1

deduction Base[W = std.semiring.Boolean] : Word -> Word
    extends Sequents

deduction Exchange[W = std.semiring.Boolean] : Word -> Word
    extends Sequents, plain_nlp

define searched(module K : Deduction[W = std.semiring.Boolean] extends Sequents) : Bool !{} =
    let start = K.s(K.a)
    let facts = K.weighted_cons(start, true, K.weighted_nil)
    let result <- K.Certificate.search(facts, K.goal, 10, 100, K.SearchOrder.Earliest)
    case result
        K.WitnessResult.Proved(proof) =>
            let checked <- K.Certificate.check(facts, K.goal, proof)
            case checked
                K.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false

test "search and check at the base" =
    expect searched(Base)

test "search and check at the extension" =
    expect searched(Exchange)
"""

CERTIFICATE_REFUSAL = (
    "K.Certificate.rule.finish is not a member of the bound Deduction[W = "
    "std.semiring.Boolean] extends Sequents: the bound states K.Certificate "
    "abstract, since its constructors are each deduction's own and an "
    "extension's differ from the core's, so generic code names none of them; it "
    "holds a value of K.Certificate and uses it through what the bound states "
    "with it, K.WitnessResult.Proved, K.Certificate.search and "
    "K.Certificate.check"
)

CERTIFICATE_CASES = {
    "building a rule certificate": (BUILT, "K.Certificate.rule.finish(K.goal"),
    "matching a rule certificate": (MATCHED, "K.Certificate.rule.finish(_"),
}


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


@pytest.mark.parametrize(
    "case", CERTIFICATE_CASES.values(), ids=CERTIFICATE_CASES.keys()
)
def test_a_certificate_constructor_of_a_bound_is_refused_where_it_is_named(
    tmp_path: Path, case: tuple[str, str]
) -> None:
    source, written = case
    (line,) = [
        number
        for number, text in enumerate(source.splitlines(), start=1)
        if written in text
    ]
    column = source.splitlines()[line - 1].index("K.Certificate.rule.finish")
    with pytest.raises(ModuleError) as caught:
        loads(source)
    diagnostic = caught.value.diagnostic
    assert caught.value.code == "module-abstraction"
    assert diagnostic.message == CERTIFICATE_REFUSAL
    assert (diagnostic.location.line, diagnostic.location.column) == (line, column)
    path = tmp_path / "main.qvr"
    path.write_text(source, encoding="utf-8")
    (error,) = [d for d in check_file(path) if d.severity == "error"]
    assert (error.code, error.message) == ("module-abstraction", CERTIFICATE_REFUSAL)
    assert (error.line, error.col) == (line, column)
    assert "#K:" not in error.message
    report = run_module(path, None, roots=(tmp_path,))
    assert CERTIFICATE_REFUSAL in report.error


def test_generic_search_and_check_run_at_the_base_and_at_an_extension_with_laws(
    tmp_path: Path,
) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(SEARCHED, encoding="utf-8")
    assert [d for d in check_file(path) if d.severity == "error"] == []
    report = run_module(path, None, roots=(tmp_path,))
    assert report.ok, report.error
    assert [result.status for result in report.results] == ["passed", "passed"]
