"""Generated computations over a moded judgment, including scoped and open terms."""

from functools import cache
from itertools import product
from pathlib import Path

import pytest

from quivers.dsl import loads
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.qiec.entries import HostValue, invoke_entry
from quivers.qiec.module import QiecModule
from quivers.qiec.serialization import dumps, loads as deserialize
from quivers.testing.runner import check_module
from quivers.transpile import UnsupportedConstruct, available_targets, transpile
from quivers.transpile.qiec_ir import outcome_capability_diagnostics
from tests._qvr_outcomes import qvr_outcomes

LAMBDA = """syntax Lambda
    sorts
        Term : object
        Type : object
        Name : data
    constructors
        Base : Name -> Type
        Arr : Type, Type -> Type
        Const : Name -> Term
        App : Term, Term -> Term
        Lam : (x : Term).Term -> Term

judgment Ty(ctx : Context[Type] in, t : Term in, ty : Type out)
    rule var : lookup(ctx, i, A) |- Ty(ctx, Term.var(i), A)
    rule app : Ty(ctx, F, Arr(A, B)), Ty(ctx, N, A) |- Ty(ctx, App(F, N), B)
    rule c : |- Ty(ctx, Const("c"), Base("o"))
"""


def _compile(source: str, roots: tuple[Path, ...] = ()) -> QiecModule:
    module = loads(source, roots=roots).qiec
    assert module is not None
    return module


def test_closed_query_in_a_qvr_test():
    source = (
        LAMBDA
        + """
define typed() : Bool !{} =
    let r <- Ty.infer(Const("c"))
    return true

test "a judgment can be called from a computation" =
    expect typed()
"""
    )
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    assert qvr_outcomes(checked, expansion.module.tests) == {
        "a judgment can be called from a computation": "passed"
    }


@cache
def _module() -> QiecModule:
    return _compile(
        LAMBDA
        + """
    rule lam : Ty((ctx, x : A), M[x], B) |- Ty(ctx, Lam(x. M[x]), Arr(A, B))

define typed() : Bool !{} =
    let r <- Ty.infer(App(Lam(Lambda.Term.var(0)), Const("c")))
    case r
        Ok(Base(s)) =>
            return s == "o"
        _ =>
            return false

define fails() : Bool !{} =
    let r <- Ty.infer(App(Const("c"), Const("c")))
    case r
        Err(e) =>
            return e != ""
        _ =>
            return false

define same(t : Lambda.Term) : Bool !{} =
    let r <- Ty.infer(t)
    case r
        Ok(u) =>
            Ty.check(t,u)
        Err(_) =>
            let yes <- Ty.check(t, Base("o"))
            return not yes

define plain() : Bool !{} =
    return true
"""
    )


def test_first_order_inference_preserves_both_variant_alternatives():
    from quivers.qiec.elimination import first_order_module

    module = deserialize(dumps(first_order_module(_module())))
    assert isinstance(module, QiecModule)
    assert invoke_entry(module, "typed", ()).value
    assert invoke_entry(module, "fails", ()).value


def test_checks_and_inference_on_a_binder_and_a_stuck_application():
    module = _module()
    assert invoke_entry(module, "typed", ()).value
    assert invoke_entry(module, "fails", ()).value
    terms: list[HostValue] = [{"Const": (name,)} for name in ("c", "missing")]
    terms.append({"Lam": ({"var": (0,)},)})
    for t, u in product(terms, repeat=2):
        assert invoke_entry(module, "same", ({"App": (t, u)},)).value


def test_inference_follows_rule_order_and_check_accepts_each_derivable_type():
    module = _compile(
        LAMBDA
        + """
    rule duplicate : |- Ty(ctx, Const("c"), Base("o"))
    rule also : |- Ty(ctx, Const("c"), Base("other"))

define first() : Bool !{} =
    let r <- Ty.infer(Const("c"))
    case r
        Ok(Base(t)) =>
            return t == "o"
        _ =>
            return false

define permits(t : String) : Bool !{} =
    Ty.check(Const("c"), Base(t))
"""
    )
    assert invoke_entry(module, "first", ()).value
    assert invoke_entry(module, "permits", ("o",)).value
    assert invoke_entry(module, "permits", ("other",)).value
    assert not invoke_entry(module, "permits", ("absent",)).value


def test_a_solved_term_preserves_the_annotation_and_binder_depth_through_the_wire():
    module = _compile("""syntax Lambda
    sorts
        Term : object
        Type : object
        Name : data
    constructors
        Base : Name -> Type
        Arr : Type, Type -> Type
        Const : Name -> Term
        App : Term, Term -> Term
        Annotated : Type, (x : Term).Term -> Term
        Lam : (x : Term).Term -> Term

judgment Copy(t : Term in, u : Term out)
    rule exact : |- Copy(X, X)

define typed() : Bool !{} =
    let r <- Copy.infer(Annotated(Base("a"), Lam(Lambda.Term.var(1))))
    case r
        Ok(Annotated(Base(s), Lam(Lambda.Term.var(i)))) =>
            return s == "a" && i == 1
        _ =>
            return false
""")
    restored = deserialize(dumps(module))
    assert isinstance(restored, QiecModule)
    assert invoke_entry(restored, "typed", ()).value


def test_a_context_is_ordered_from_the_outermost_binder_and_can_be_omitted():
    module = _compile(
        "import std.data as D\n\n"
        + LAMBDA
        + """
define typed() : Bool !{} =
    let stack = D.Cons(Base("a"), D.Cons(Base("b"), D.Nil))
    let x <- Ty.infer(stack, Lambda.Term.var(1))
    case x
        Ok(Base(s)) =>
            return s == "a"
        Err(_) =>
            return false
        _ =>
            return false

define implicit() : Bool !{} =
    let r <- Ty.infer(Const("c"))
    case r
        Ok(_) =>
            return true
        Err(_) =>
            return false

define open_term() : Bool !{} =
    Ty.check(D.Cons(Base("o"), D.Nil), Lambda.Term.var(0), Base("o"))
"""
    )
    for name in ("typed", "implicit", "open_term"):
        assert invoke_entry(module, name, ()).value


def test_an_imported_judgment_can_solve_a_data_argument(tmp_path: Path):
    (tmp_path / "syntax_name.qvr").write_text(
        """export syntax Words
    sorts
        Term : object
        Name : data
    constructors
        Const : Name -> Term

export judgment Head(t : Term in, n : Name out)
    rule name : |- Head(Const(n), n)
"""
    )
    source = """import syntax_name as W

define typed() : Bool !{} =
    let r <- W.Head.infer(W.Const("hello"))
    case r
        Ok(s) =>
            W.Head.check(W.Const("hello"), s)
        _ =>
            return false
"""
    module = _compile(source, roots=(tmp_path,))
    assert invoke_entry(module, "typed", ()).value


FUNCTOR = """syntax Shapes
    sorts
        Thing : object
    constructors
        Hold : Thing
        Fail : Thing

signature Rules
    judgment Known(t : Thing in)
        rule holds : |- Known(Hold)

module Concrete
    export judgment Known(t : Thing in)
        rule holds : |- Known(Hold)

module Use(R : Rules)
    export define asks() : Bool !{} =
        R.Known.check(Hold)

module Client = Use(Concrete)

define typed() : Bool !{} =
    Client.asks()
"""


def test_a_functor_body_can_check_a_judgment_of_its_parameter():
    assert invoke_entry(_compile(FUNCTOR), "typed", ()).value


def test_an_all_input_judgment_has_no_inference_reading():
    with pytest.raises(ValueError, match="requires exactly one output"):
        _compile(FUNCTOR.replace("R.Known.check", "R.Known.infer"))


@pytest.mark.parametrize("target", available_targets())
def test_targets_name_the_capability_only_for_callers(target):
    refused = {
        item.computation
        for item in outcome_capability_diagnostics(_module(), target)
        if item.feature == "judgment-query"
    }
    assert {"typed", "fails", "same"} <= refused
    assert "plain" not in refused
    source = (
        LAMBDA
        + """
object Domain : FinSet 2
object Flags : Bool
program summary : Domain -> Flags
    let b <- Ty.check(Const("c"), Base("o"))
    return b
export summary
"""
    )
    flat = interpret_source(source, loader=MappingLoader({}))
    with pytest.raises(UnsupportedConstruct, match="judgment-query"):
        transpile(flat.module, target=target)


def test_legacy_judgment_declarations_do_not_claim_unqualified_computation_names():
    from quivers.cli.migrations import compose_migration

    source = (
        LAMBDA
        + """
define infer() : Bool !{} =
    return true

define check() : Bool !{} =
    infer()

define label() : String !{} =
    return "Ty.infer"
"""
    )
    assert compose_migration("v0.98.0", "v0.99.0")(source.encode()) == source.encode()
    module = _compile(source)
    assert invoke_entry(module, "check", ()).value
    assert all(c.name not in {"Ty.infer", "Ty.check"} for c in module.computations)
