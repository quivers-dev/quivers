"""Laws as local effect theories of an instance.

An ``effect_law`` without ``handlers`` holds of every handler installed for
its instance. A handler that violates it is refused at compile time with
the counterexample; one the method cannot decide is recorded as assumed.
"""

from __future__ import annotations

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl._effect_law_declarations import _check_effect_laws
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_THEORY = """
effect World
    holds : Bool -> Bool

instance world : World

define read_twice(f : Bool) : Bool !{world} =
    let first <- perform world.holds(f)
    let second <- perform world.holds(f)
    if first then
        return second
    else
        if second then
            return false
        else
            return true

define agreed(f : Bool) : Bool !{} =
    return true

effect_law stable_reading [instance=world, operations=[holds], left=read_twice, right=agreed]

handler identity_world for World : Bool -> Bool [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    holds(f : Bool) resumes 1 =>
        resume(f)

define judge(f : Bool) : Bool !{} =
    handle world with identity_world in
        read_twice(f)
"""

_FLIPPING = """
handler flipping for World : Bool -> Bool with (seen : Bool) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    holds(f : Bool) resumes 1 =>
        if seen then
            resume(f) with (seen)
        else
            resume(true) with (true)

define flipped(f : Bool) : Bool !{} =
    handle world with flipping(false) in
        read_twice(f)
"""


def _compiler(source: str) -> Compiler:
    compiler = Compiler(parse(source), module_name="theory", file_path="w.qvr")
    compiler.compile()
    return compiler


def test_an_installed_handler_that_satisfies_the_theory_is_checked() -> None:
    compiler = _compiler(_THEORY)
    module = compiler.qiec_module
    assert module is not None
    (decision,) = _check_effect_laws(parse(_THEORY), module, "w.qvr")
    assert decision.handler_name == "identity_world"
    assert decision.status == "checked"


def test_an_installed_handler_that_violates_the_theory_is_refused() -> None:
    with pytest.raises(QiecDiagnosticError) as error:
        _compiler(_THEORY + _FLIPPING)
    assert error.value.code == "qiec-effect-law"
    message = str(error.value)
    assert "stable_reading" in message and "`flipping`" in message
    # The diagnostic sits at the law and carries the counterexample.
    assert (
        error.value.line
        == _THEORY.splitlines().index(
            next(line for line in _THEORY.splitlines() if line.startswith("effect_law"))
        )
        + 1
    )
    assert "arguments" in message


def test_listing_handlers_keeps_the_law_off_other_installations() -> None:
    """The explicit form decides only the handlers it names, at compile time.

    The installed ``flipping`` violates the law, but the law lists
    ``identity_world`` only, so the one decision is that handler's.
    """
    listed = (_THEORY + _FLIPPING).replace(
        "right=agreed]", "right=agreed, handlers=[identity_world]]"
    )
    compiler = _compiler(listed)
    module = compiler.qiec_module
    assert module is not None
    (decision,) = _check_effect_laws(parse(listed), module, "w.qvr")
    assert decision.handler_name == "identity_world"
    assert decision.status == "checked"


def test_an_undecidable_theory_marked_assumed_is_recorded_as_assumed() -> None:
    source = """
effect Scale
    transform : Real -> Real

instance scaling : Scale

handler halving for Scale : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    transform(v : Real) resumes 1 =>
        if v > 0.0 then
            resume(v / 2.0)
        else
            resume(v)

define once(a : Real) : Real !{scaling} =
    perform scaling.transform(a)

define same(a : Real) : Real !{scaling} =
    perform scaling.transform(a)

effect_law reflexive [instance=scaling, operations=[transform], left=once, right=same, method=polynomial, assumed]

define run(a : Real) : Real !{} =
    handle scaling with halving in
        once(a)
"""
    # The law is marked `assumed`: unmarked, the same law is refused.
    with pytest.raises(QiecDiagnosticError, match="cannot be decided"):
        _compiler(source.replace(", assumed]", "]"))
    compiler = _compiler(source)
    module = compiler.qiec_module
    assert module is not None
    (decision,) = _check_effect_laws(parse(source), module, "s.qvr")
    assert decision.status == "assumed"
    assert decision.reason
