"""The fold over a deduction's items with the cases of a signature.

``K.Item.fold.S[R](cases.., other, x)`` has a case for each constructor the
signature ``S`` fixes and ``other`` for every other item. Its type names
``S`` alone, so generic code over a parameter bounded by ``S`` calls it, and
at each deduction it gives what the fold written over the deduction gives
when that fold's further cases return ``other`` of the item.
"""

from __future__ import annotations

import pytest

from quivers.dsl.ast_nodes import DeductionDecl, QiecComputationDecl
from quivers.dsl.compiler import CompileError
from quivers.dsl.deduction_composition import compose_deductions
from quivers.dsl.loading import check_module_language
from quivers.dsl.modules import MappingLoader, ModuleError, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from tests.dsl.deductions.test_deduction_bounds import _outcomes

CALCULI = """import std.semiring

object Domain : FinSet 1

export family Formula : Type deriving (Eq, Show)
    constructor Atom : String -> Formula
    constructor Over : Formula, Formula -> Formula

export deduction signature Core deriving (Fold)
    atoms goal, sub, done, free
    constructor hyp : Formula -> Item
    constructor node : Item, Item -> Item
    rule open : sub(hyp(A)) |- done(hyp(A), A)
    rule close : done(node(X, Y), A) |- goal

export deduction Base[W = std.semiring.Boolean] : Domain -> Domain
    extends Core

export deduction More[W = std.semiring.Boolean] : Domain -> Domain
    extends Core
    atoms extra
    constructor tag : Int, Item -> Item
    rule add : goal |- extra
    rule use : tag(N, goal) |- free(goal)
"""

SIZE = """
export define size(module K : Deduction[W = std.semiring.Boolean] extends Core, x : K.Item) : Int !{} =
    K.Item.fold.Core[Int](nothing, up, judged, leaf, both, other, x)
where
    define nothing(u : Unit) : Int !{} =
        return 7
    define up(n : Int) : Int !{} =
        return 10 * n
    define judged(n : Int, a : Formula) : Int !{} =
        return n + 100
    define leaf(a : Formula) : Int !{} =
        return 1
    define both(m : Int, n : Int) : Int !{} =
        return m + n
    define other(item : K.Item) : Int !{} =
        case item
            K.sub(y) =>
                return -1
            _ =>
                return 1000
"""

DIRECT = """
define nothing(u : Unit) : Int !{} =
    return 7

define up(n : Int) : Int !{} =
    return 10 * n

define judged(n : Int, a : Formula) : Int !{} =
    return n + 100

define leaf(a : Formula) : Int !{} =
    return 1

define both(m : Int, n : Int) : Int !{} =
    return m + n

define free(n : Int) : Int !{} =
    return 1000

define extra(u : Unit) : Int !{} =
    return 1000

define tag(i : Int, n : Int) : Int !{} =
    return 1000

define other(item : More.Item) : Int !{} =
    return 1000

define direct(x : More.Item) : Int !{} =
    More.Item.fold[Int](nothing, up, judged, free, extra, leaf, both, tag, x)

define restricted(x : More.Item) : Int !{} =
    More.Item.fold.Core[Int](nothing, up, judged, leaf, both, other, x)
"""

ITEMS = (
    "More.goal",
    "More.sub(More.goal)",
    'More.done(More.node(More.hyp(Atom("a")), More.sub(More.goal)), Atom("b"))',
    "More.extra",
    "More.sub(More.node(More.extra, More.goal))",
    "More.tag(3, More.goal)",
    "More.node(More.goal, More.sub(More.tag(3, More.goal)))",
    "More.free(More.goal)",
)


def _refusal(source: str) -> ModuleError | QiecDiagnosticError:
    """The refusal of a program's generic code.

    Parameters
    ----------
    source : str
        The root module.

    Returns
    -------
    ModuleError or QiecDiagnosticError
        The refusal.
    """
    with pytest.raises((ModuleError, QiecDiagnosticError)) as raised:
        flat = interpret_source(source, loader=MappingLoader({}))
        check_module_language(flat, module_name="main", file_path="main.qvr")
    return raised.value


def test_a_generic_fold_serves_every_extension() -> None:
    """An extension's atom and constructor reach ``other`` whole, inside a
    constructor of the signature too, which is folded down to them, and so
    does an atom whose slots the signature leaves open. Mutation caught:
    ``other`` given a folded child, or an extension's constructor refused."""
    text = CALCULI + SIZE
    text += """
test "at the signature's own items" =
    expect size(Base, Base.goal) == 7
    expect size(Base, Base.sub(Base.goal)) == 70
    expect size(Base, Base.done(Base.node(Base.hyp(Atom("a")), Base.goal), Atom("b"))) == 108

test "at an extension's items" =
    expect size(More, More.extra) == 1000
    expect size(More, More.tag(3, More.sub(More.goal))) == 1000
    expect size(More, More.node(More.sub(More.extra), More.goal)) == 10007

test "at an atom the signature leaves open" =
    expect size(More, More.free(More.goal)) == 1000
"""
    outcomes = _outcomes(text, {})
    assert outcomes == dict.fromkeys(outcomes, "passed")
    assert len(outcomes) == 3


def test_the_fold_is_the_deduction_s_own_with_other_for_the_rest() -> None:
    """The law: at a deduction, generic code's fold, the signature's fold
    written over the deduction, and the deduction's fold whose further cases
    are ``other``'s value agree on every item. Mutation caught: a case in
    another constructor's place, or a child folded by another algebra."""
    text = CALCULI + SIZE + DIRECT + '\ntest "law" =\n'
    for item in ITEMS:
        text += f"    expect size(More, {item}) == direct({item})\n"
        text += f"    expect restricted({item}) == direct({item})\n"
    assert _outcomes(text, {}) == {"law": "passed"}


def test_a_functor_and_an_importing_module_fold_a_parameter_s_items() -> None:
    root = """import std.semiring
import calculi as C

module Sized(K : Deduction[W = std.semiring.Boolean] extends C.Core)
    export define sized(x : K.Item) : Int !{} =
        C.size(K, x)

    export define tagged(x : K.Item) : Int !{} =
        K.Item.fold.Core[Int](one, id, first, leaf, sum, other, x)
    where
        define one(u : Unit) : Int !{} =
            return 1
        define id(n : Int) : Int !{} =
            return n
        define first(n : Int, a : C.Formula) : Int !{} =
            return n
        define leaf(a : C.Formula) : Int !{} =
            return 1
        define sum(m : Int, n : Int) : Int !{} =
            return m + n
        define other(item : K.Item) : Int !{} =
            return 0

module M = Sized(C.More)

test "imported" =
    expect M.sized(C.More.sub(C.More.extra)) == 10000
    expect M.tagged(C.More.node(C.More.goal, C.More.node(C.More.goal, C.More.extra))) == 2
"""
    assert _outcomes(root, {"calculi": CALCULI + SIZE}) == {"imported": "passed"}


def test_a_case_of_the_wrong_type_is_refused_with_no_deduction() -> None:
    """Generic code is checked at the bound, at the call, and the refusal
    names the case's constructor. Mutation caught: the case named by its
    position alone, or by another constructor."""
    wrong = SIZE.replace(
        "define leaf(a : Formula) : Int !{} =\n        return 1",
        'define leaf(a : Formula) : String !{} =\n        return ""',
    )
    error = _refusal(CALCULI + wrong)
    assert (
        "argument 3: expected Formula -> Int, got Formula -> String, for its "
        "parameter 'case_hyp'" in str(error)
    )
    lines = (CALCULI + wrong).splitlines()
    line = next(i for i, text in enumerate(lines, 1) if "K.Item.fold.Core" in text)
    assert isinstance(error, QiecDiagnosticError)
    assert error.line == line
    short = SIZE.replace("leaf, both, other, x)", "leaf, both, x)")
    assert "supplies 6 argument(s); the declaration takes 7" in str(
        _refusal(CALCULI + short)
    )


@pytest.mark.parametrize(
    "written", ["K.Item.fold", "K.Item.fold.Other"], ids=["no-signature", "another"]
)
def test_the_deduction_s_own_fold_is_refused_with_the_one_there_is(
    written: str,
) -> None:
    """Its cases differ with the deduction. Mutation caught: a refusal that
    leaves out the fold generic code can call."""
    error = _refusal(CALCULI + SIZE.replace("K.Item.fold.Core", written))
    assert error.code == "module-abstraction"
    assert f"{written} is not a member of the bound" in str(error)
    assert "folds with K.Item.fold.Core" in str(error)


def test_a_signature_that_derives_no_fold_has_none() -> None:
    text = CALCULI.replace("Core deriving (Fold)", "Core") + SIZE
    error = _refusal(text)
    assert error.code == "module-abstraction"
    assert "K.Item.fold.Core is not a member of the bound" in str(error)
    assert "folds with" not in str(error)


def test_a_deduction_has_no_fold_of_a_signature_that_derives_none() -> None:
    """Mutation caught: the fold defined for whatever signature a program
    names."""
    text = CALCULI.replace("Core deriving (Fold)", "Core") + DIRECT.replace(
        "define direct(x : More.Item) : Int !{} =\n"
        "    More.Item.fold[Int](nothing, up, judged, free, extra, leaf, both, tag, x)\n",
        "",
    )
    with pytest.raises((CompileError, ModuleError, QiecDiagnosticError)) as raised:
        _outcomes(text, {})
    assert "More.Item.fold.Core" in str(raised.value)


TWO = """import std.semiring

object Domain : FinSet 1

module M
    export deduction signature Core deriving (Fold)
        atoms a
        rule start : |- a

module N
    export deduction signature Core deriving (Fold)
        atoms b
        rule begin : |- b

deduction Both[W = std.semiring.Boolean] : Domain -> Domain
    extends M.Core, N.Core
"""


def test_two_signatures_of_one_name_have_no_fold_of_that_name() -> None:
    """Neither is chosen for the other."""
    direct = """
define one(u : Unit) : Int !{} =
    return 1

define other(item : Both.Item) : Int !{} =
    return 0

define count(x : Both.Item) : Int !{} =
    Both.Item.fold.Core[Int](one, other, x)
"""
    with pytest.raises((CompileError, ModuleError, QiecDiagnosticError)) as raised:
        _outcomes(TWO + direct, {})
    message = str(raised.value)
    assert "Both.Item.fold.Core names the fold of deduction signature" in message
    assert "M.Core" in message and "N.Core" in message


def test_a_module_that_writes_no_such_fold_declares_none() -> None:
    """Mutation caught: a fold added to every deduction whose signature
    derives one."""
    flat = interpret_source(CALCULI)
    composed = compose_deductions(flat.module)
    assert not [
        statement.name
        for statement in composed.statements
        if isinstance(statement, QiecComputationDecl) and ".fold." in statement.name
    ]
    assert not [
        statement.name
        for statement in composed.statements
        if isinstance(statement, DeductionDecl) and "#" in statement.name
    ]
