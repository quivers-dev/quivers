"""A judgment over a syntax that uses judgments over the syntax it extends."""

import pytest

from quivers.dsl import loads
from quivers.qiec.elimination import first_order_module
from quivers.qiec.entries import HostValue, invoke_entry
from quivers.qiec.module import QiecModule

SOURCE = """syntax Lambda
    sorts
        Type : object
        Name : data
    constructors
        Base : Name -> Type
        Arr : Type, Type -> Type

syntax Typed extends Lambda
    sorts
        Term : object
    constructors
        Lam : Type, (x : Term).Term -> Term
        App : Term, Term -> Term

judgment Same(left : Type in, right : Type in)
    rule refl : |- Same(A, A)

judgment HasType(ctx : Context[Type] in, t : Term in, ty : Type out)
    rule variable : lookup(ctx, i, A) |- HasType(ctx, Term.var(i), A)
    rule abstraction : HasType((ctx, x : A), M[x], B) |- HasType(ctx, Lam(A, x. M[x]), Arr(A, B))
    rule application : HasType(ctx, F, Arr(A, B)), HasType(ctx, N, C), Same(A, C) |- HasType(ctx, App(F, N), B)

define typed(t : Typed.Term, ty : Lambda.Type) : Bool !{} =
    HasType.check(t, ty)

define same(a : Lambda.Type, b : Lambda.Type) : Bool !{} =
    Same.check(a, b)
"""

O: HostValue = {"Base": ("o",)}
P: HostValue = {"Base": ("p",)}
VAR: HostValue = {"var": (0,)}


def _arrow(source: HostValue, target: HostValue) -> HostValue:
    """A function type."""
    return {"Arr": (source, target)}


def _identity(over: HostValue) -> HostValue:
    """The identity function of a type."""
    return {"Lam": (over, VAR)}


def test_a_premise_of_the_extended_syntax_is_derived():
    """The identity on `o -> o` takes the identity on `o` and not that on `p`."""
    checked = loads(SOURCE).qiec
    assert checked is not None
    endo = _arrow(O, O)
    good: HostValue = {"App": (_identity(endo), _identity(O))}
    bad: HostValue = {"App": (_identity(endo), _identity(P))}
    lowered = first_order_module(checked)
    assert isinstance(lowered, QiecModule)
    for module in (checked, lowered):
        assert bool(invoke_entry(module, "typed", (good, endo)).value)
        assert not bool(invoke_entry(module, "typed", (bad, endo)).value)
        assert bool(invoke_entry(module, "same", (endo, endo)).value)
        assert not bool(invoke_entry(module, "same", (O, P)).value)


def test_each_judgment_keeps_the_syntax_it_is_about():
    """`Same` is over `Lambda` alone, and `HasType` over the extension."""
    judgments = loads(SOURCE).judgments
    assert judgments["Same"].signature.name == "Lambda"
    assert judgments["HasType"].signature.name == "Typed"


def test_a_judgment_of_inherited_sorts_may_use_one_of_the_extension():
    """`Inhabited` has a sort of `Lambda` and a premise over `Typed`."""
    judged = (
        SOURCE
        + """
judgment Witness(ty : Type in, t : Term out)
    rule function : |- Witness(Arr(A, A), Lam(A, x. x))

judgment Inhabited(ty : Type in)
    rule witness : Witness(A, M) |- Inhabited(A)

define inhabited(ty : Lambda.Type) : Bool !{} =
    Inhabited.check(ty)
"""
    )
    module = loads(judged).qiec
    assert module is not None
    assert bool(invoke_entry(module, "inhabited", (_arrow(O, O),)).value)
    assert not bool(invoke_entry(module, "inhabited", (_arrow(O, P),)).value)


def test_a_premise_over_an_unrelated_syntax_is_refused():
    """No syntax has both sorts, which the message states."""
    source = """syntax A
    sorts
        X : object
    constructors
        One : X

syntax B
    sorts
        Y : object
    constructors
        Two : Y

judgment OnX(x : X in)
    rule one : |- OnX(One)

judgment OnY(y : Y in)
    rule two : OnX(One) |- OnY(Two)
"""
    with pytest.raises(ValueError, match="OnY.*those of 'OnX', which its rules use"):
        loads(source)


def test_a_chain_of_extensions_shares_its_judgments():
    """The syntax two extensions up has a judgment the last one uses."""
    source = """syntax Types
    sorts
        Type : object
    constructors
        Unit : Type
        Arr : Type, Type -> Type

syntax Terms extends Types
    sorts
        Term : object
    constructors
        Star : Term

syntax Programs extends Terms
    sorts
        Program : object
    constructors
        Return : Term -> Program

judgment Same(left : Type in, right : Type out)
    rule reflexive : |- Same(A, A)

judgment Ty(t : Term in, ty : Type out)
    rule star : Same(Unit, A) |- Ty(Star, A)

judgment Runs(p : Program in, ty : Type out)
    rule returned : Ty(M, A), Same(A, B) |- Runs(Return(M), B)

define star() : Bool !{} =
    Ty.check(Star, Unit)

define returned() : Bool !{} =
    Runs.check(Return(Star), Unit)

define not_an_arrow() : Bool !{} =
    Runs.check(Return(Star), Arr(Unit, Unit))
"""
    module = loads(source).qiec
    assert module is not None
    assert bool(invoke_entry(module, "star", ()).value)
    assert bool(invoke_entry(module, "returned", ()).value)
    assert not bool(invoke_entry(module, "not_an_arrow", ()).value)


IMPORTED = """module S
    export syntax Lambda
        sorts
            Type : object
        constructors
            Unit : Type
            Arr : Type, Type -> Type

syntax Typed extends S.Lambda
    sorts
        Term : object
    constructors
        Star : Term
        Quote : Type -> Term

judgment Same(left : Type in, right : Type in)
    rule reflexive : |- Same(A, A)

judgment Codes(t : Term in, ty : Type in)
    rule star : Same(S.Unit, A) |- Codes(Star, A)
    rule quote : Same(A, B) |- Codes(Quote(A), B)

define star() : Bool !{} =
    Codes.check(Star, S.Unit)

define quoted() : Bool !{} =
    Codes.check(Quote(S.Arr(S.Unit, S.Unit)), S.Arr(S.Unit, S.Unit))

define mistaken() : Bool !{} =
    Codes.check(Quote(S.Arr(S.Unit, S.Unit)), S.Unit)
"""


def test_the_extended_syntax_may_come_from_another_module():
    """`Same` is over the sorts of `S.Lambda`, and `Codes` uses it."""
    module = loads(IMPORTED).qiec
    assert module is not None
    assert bool(invoke_entry(module, "star", ()).value)
    assert bool(invoke_entry(module, "quoted", ()).value)
    assert not bool(invoke_entry(module, "mistaken", ()).value)
