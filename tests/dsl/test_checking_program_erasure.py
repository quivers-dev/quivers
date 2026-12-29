"""A module with signatures or functors is erased while it is checked.

Such a module is checked through a checking program, whose abstract families
keep their sizes open. Its concrete programs are lowered to first order there
as in a module that runs, so the checking program has an erasure and a record
of it. The record is verified by the same comparison as any other: a program
that rewrites the erased module checks it again, and a false record is
refused.
"""

from __future__ import annotations

import pytest

from quivers.dsl import check_module_language
from quivers.dsl.modules import interpret_source
from quivers.qiec import QiecModule, state_specialization
from quivers.qiec.checking import KernelError
from quivers.qiec.discharge import discharge_first_order
from quivers.qiec.elimination import first_order_module
from quivers.qiec.erasure import ErasedForm, FiniteLayout, is_own_erasure
from quivers.qiec.module import declaration_registry, validate_module
from quivers.qiec.types import TypeApplication, size_atom
from tests.evidence.counters import CallCounter

_CLOCKS = """\
import std.data as D
import std.weights as weights

instance score : Score

object Trial : FinSet 1

family Phase : Type
    constructor early : Phase
    constructor late : Phase

define code(phase : Phase) : Int !{} =
    case phase
        early =>
            return 0
        late =>
            return 1

define weights_of(x : Real[Phase]) : Real[Phase] !{} =
    return x

program clock(law : Sampleable[Real], time : Real, code : Int) : Trial -> Real 1
    observe time <- law [cens=code]
    return time

define each(laws : D.List[Sampleable[Real]], time : Real) : Int !{score} =
    D.fold_left[Sampleable[Real], Int](advance, 0, laws)
where
    define advance(position : Int, law : Sampleable[Real]) : Int !{score} =
        let censored <- code(late)
        let observed <- clock(law, time, select(position == 0, 0, censored))
        return position + 1

program clocks(laws : D.List[Sampleable[Real]], time : Real) : Trial -> Real 1
    let count <- each(laws, time)
    return time

define clocks_run(laws : D.List[Sampleable[Real]], time : Real) : Real * LogWeight !{} =
    handle score with weights.weigh in
        clocks(laws, time)

signature Latency
    family Params : Type
    define law(p : Params) : Sampleable[Real] !{}

"""

_SEALED = """\
module Constant : Latency
    export family Params : Type = {rate : Real}
    export define law(p : Params) : Sampleable[Real] !{} =
        return Exponential(rate=p.rate)
"""

_FUNCTOR = """\
module Race(Law : Latency)
    export program race[Clock : Nat](p : Law.Params, time : Real[Fin Clock]) : Clock -> Real 1
        let law <- Law.law(p)
        observe time : Clock <- law
        return time
"""

_FORMS = pytest.mark.parametrize(
    "form", [_SEALED, _FUNCTOR], ids=["signature", "functor"]
)


def _checking(form: str) -> QiecModule:
    """The checked core of a module's checking program."""
    module = check_module_language(interpret_source(_CLOCKS + form))
    assert module is not None and module.checking
    return module


@_FORMS
def test_a_module_checked_through_signatures_reaches_state_specialization(
    form: str,
) -> None:
    """The specialization checks the erased module it is given.

    The load translates only what a compiled program reaches, and that
    specializes no state here, so the test translates the whole module and
    discharges its handlers.
    """
    with CallCounter({"specialize": state_specialization._specialize_state}) as calls:
        module = _checking(form)
    assert calls.counts["specialize"] == 0
    for elements in (False, True):
        erased = first_order_module(module, elements=elements)
        assert erased.checking and erased.erasure is not None
        assert erased.erasure.elements is elements
        validate_module(erased)
        with CallCounter(
            {"specialize": state_specialization._specialize_state}
        ) as calls:
            discharged = discharge_first_order(erased).module
        assert calls.counts["specialize"] > 0
        validate_module(discharged)


@_FORMS
def test_a_false_record_of_a_checking_program_is_refused(form: str) -> None:
    module = _checking(form)
    kept = first_order_module(module, elements=False)
    for forged in (
        module.with_(erasure=ErasedForm(elements=False)),
        module.with_(erasure=ErasedForm(elements=True)),
        kept.with_(erasure=ErasedForm(elements=True)),
    ):
        with pytest.raises(KernelError, match="records an erasure it does not have"):
            validate_module(forged)


def test_the_size_of_an_abstract_family_is_no_erased_term() -> None:
    """Erasure has no form for the size alone, so a record over it is false."""
    module = _checking(_FUNCTOR)
    registry = declaration_registry(module)
    family = next(item for item in module.families if item.name.endswith("Params"))
    size = size_atom(TypeApplication(constructor=family.type_constructor))
    assert not is_own_erasure(size, FiniteLayout(registry))
