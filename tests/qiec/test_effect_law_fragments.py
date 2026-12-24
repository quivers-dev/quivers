"""Effect laws are checked or refused, for monomorphic and generic handlers.

A law whose computations use a primitive on finite values, such as ``==``
or ``not`` on Booleans, is decided by the finite method like one written
with ``if``. A handler generic in its static parameters is held to a law
at the instantiation the instance fixes. A law the method cannot decide
is refused where it is declared, with the reason.
"""

from __future__ import annotations

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl._effect_law_declarations import (
    _check_effect_laws,
    assumed_effect_laws,
)
from quivers.dsl.ast_nodes.qiec import QiecEffectLawDecl, QiecHandlerInterchangeDecl
from quivers.dsl.emit import module_to_source
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.parser._registry import ParseError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.handler_instances import (
    HandlerInstantiationError,
    handler_at_instance,
)
from quivers.qiec.types import BOOL

_READER = """
effect Reader[A : Type]
    ask : Unit -> A

instance flag : Reader[Bool]

define flag_twice() : Bool !{flag} =
    let first <- perform flag.ask()
    let second <- perform flag.ask()
    if first then
        return second
    else
        if second then
            return false
        else
            return true

define agreed() : Bool !{} =
    return true

effect_law same_flag [instance=flag, operations=[ask], left=flag_twice, right=agreed]
"""

_FLIPPING_WITH_NOT = """
handler flipping for Reader[Bool] : Bool -> Bool with (value : Bool) [coverage=total, forwards=none, implementation=authored]
    return result =>
        return result
    ask resumes 1 =>
        resume(value) with (not value)

define flipped_flag(v : Bool) : Bool !{} =
    handle flag with flipping(v) in
        flag_twice()
"""

_FLIPPING_WITH_IF = """
handler flipping for Reader[Bool] : Bool -> Bool with (value : Bool) [coverage=total, forwards=none, implementation=authored]
    return result =>
        return result
    ask resumes 1 =>
        if value then
            resume(value) with (false)
        else
            resume(value) with (true)

define flipped_flag(v : Bool) : Bool !{} =
    handle flag with flipping(v) in
        flag_twice()
"""

_STABLE_WITH_NOT = """
handler steady for Reader[Bool] : Bool -> Bool with (value : Bool) [coverage=total, forwards=none, implementation=authored]
    return result =>
        return result
    ask resumes 1 =>
        resume(not (not value)) with (value)

define steady_flag(v : Bool) : Bool !{} =
    handle flag with steady(v) in
        flag_twice()
"""

_GENERIC = """
handler reading[A : Type, B : Type] for Reader[A] : B -> B with (value : A) [coverage=total, forwards=none, implementation=authored]
    return result =>
        return result
    ask resumes 1 =>
        resume(value)

define bound_flag(v : Bool) : Bool !{} =
    handle flag with reading[Bool, Bool](v) in
        flag_twice()
"""

_GENERIC_ONE = """
handler reading[A : Type] for Reader[A] : Bool -> Bool with (value : A) [coverage=total, forwards=none, implementation=authored]
    return result =>
        return result
    ask resumes 1 =>
        resume(value)

define bound_flag(v : Bool) : Bool !{} =
    handle flag with reading[Bool](v) in
        flag_twice()
"""

_GENERIC_FLIPPING = """
handler toggling[B : Type] for Reader[Bool] : B -> B with (value : Bool) [coverage=total, forwards=none, implementation=authored]
    return result =>
        return result
    ask resumes 1 =>
        resume(value) with (not value)

define toggled_flag(v : Bool) : Bool !{} =
    handle flag with toggling[Bool](v) in
        flag_twice()
"""


def _decisions(source: str) -> tuple[str, ...]:
    """Compile a module and decide its local theories.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    tuple[str, ...]
        Each decision's status.
    """
    compiler = Compiler(parse(source), module_name="laws", file_path="laws.qvr")
    compiler.compile()
    module = compiler.qiec_module
    assert module is not None
    return tuple(
        decision.status
        for decision in _check_effect_laws(parse(source), module, "laws.qvr")
    )


def _refusal(source: str) -> QiecDiagnosticError:
    """Compile a module that must be refused.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    QiecDiagnosticError
        The refusal.
    """
    with pytest.raises(QiecDiagnosticError) as raised:
        Compiler(parse(source), module_name="laws", file_path="laws.qvr").compile()
    assert raised.value.code == "qiec-effect-law"
    return raised.value


@pytest.mark.parametrize("handler", [_FLIPPING_WITH_NOT, _FLIPPING_WITH_IF])
def test_a_flipping_handler_is_refuted_whether_written_with_not_or_if(
    handler: str,
) -> None:
    """``not`` on a Boolean is decided as ``if`` is: both forms are refuted."""
    message = str(_refusal(_READER + handler))
    assert "refuted by the installed handler `flipping`" in message
    assert "FiniteLawCounterexample" in message


def test_a_steady_handler_written_with_not_is_checked() -> None:
    """The control: a handler that uses ``not`` and keeps the law is checked."""
    assert _decisions(_READER + _STABLE_WITH_NOT) == ("checked",)


def test_a_law_whose_side_compares_with_equality_is_checked() -> None:
    """A side returning ``first == second`` is in the finite fragment."""
    source = (
        _READER.replace(
            """    if first then
        return second
    else
        if second then
            return false
        else
            return true
""",
            "    return first == second\n",
        )
        + _STABLE_WITH_NOT
    )
    assert _decisions(source) == ("checked",)


def test_a_law_outside_every_fragment_is_refused_with_its_reason() -> None:
    """A law over real inputs cannot be decided by the finite method."""
    source = """
effect Scale
    transform : Real -> Real

instance scaling : Scale

handler halving for Scale : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    transform(v : Real) resumes 1 =>
        resume(v / 2.0)

define once(a : Real) : Real !{scaling} =
    perform scaling.transform(a)

define same(a : Real) : Real !{scaling} =
    perform scaling.transform(a)

effect_law reflexive [instance=scaling, operations=[transform], left=once, right=same]

define run(a : Real) : Real !{} =
    handle scaling with halving in
        once(a)
"""
    message = str(_refusal(source))
    assert "cannot be decided for the installed handler `halving`" in message
    assert "finite method" in message


@pytest.mark.parametrize("handler", [_GENERIC, _GENERIC_ONE])
def test_a_generic_handler_is_checked_at_the_instance(handler: str) -> None:
    """One and two type parameters, solved against ``Reader[Bool]``."""
    assert _decisions(_READER + handler) == ("checked",)


def test_a_generic_handler_that_violates_the_law_is_refuted() -> None:
    """A handler generic in its answer type is refuted with a counterexample."""
    message = str(_refusal(_READER + _GENERIC_FLIPPING))
    assert "refuted by the installed handler `toggling`" in message
    assert "FiniteLawCounterexample" in message


def test_a_named_generic_handler_is_checked_by_the_plan() -> None:
    """A law naming the generic handler is decided when the plan checks it."""
    source = (_READER + _GENERIC).replace(
        "right=agreed]", "right=agreed, handlers=[reading]]"
    )
    compiler = Compiler(parse(source), module_name="laws", file_path="laws.qvr")
    compiler.compile()
    plan = compiler.effect_plan("bound_flag")
    assert plan.laws
    assert all(report.status == "checked" for report in plan.laws)


def test_a_handler_of_another_application_is_refused_naming_both() -> None:
    """A ``Reader[Unit]`` handler has no instantiation at ``Reader[Bool]``."""
    source = (
        _READER.replace("right=agreed]", "right=agreed, handlers=[united]]")
        + """
handler united for Reader[Unit] : Bool -> Bool [coverage=total, forwards=none, implementation=authored]
    return result =>
        return result
    ask resumes 1 =>
        resume(unit)
"""
    )
    message = str(_refusal(source))
    assert "Reader[Unit]" in message and "Reader[Bool]" in message


def test_the_instantiation_solves_each_binder_and_refuses_an_unsolved_one() -> None:
    """``A`` is fixed by the effect application and ``B`` by the answer type;
    a binder neither fixes is refused by name."""
    compiler = Compiler(
        parse(_READER + _GENERIC), module_name="laws", file_path="laws.qvr"
    )
    compiler.compile()
    module = compiler.qiec_module
    assert module is not None
    reading = next(item for item in module.handlers if item.name == "reading")
    instance = next(item.entry for item in module.instances if item.name == "flag")
    instantiated = handler_at_instance(reading, instance.effect, BOOL)
    assert not instantiated.telescope
    assert instantiated.input_type == BOOL
    assert instantiated.effect == instance.effect
    assert instantiated.id != reading.id
    # Without the answer type to fix it, ``B`` is unsolved.
    unanswered = reading.with_(input_type=BOOL, output_type=BOOL)
    with pytest.raises(HandlerInstantiationError, match="leaves `B` fixed by neither"):
        handler_at_instance(unanswered, instance.effect, BOOL)


_LIBRARY = """
export effect Reader[A : Type]
    ask : Unit -> A

export handler reading[A : Type, B : Type] for Reader[A] : B -> B with (value : A) [coverage=total, forwards=none, implementation=authored]
    return result =>
        return result
    ask resumes 1 =>
        resume(value)
"""

_CLIENT = """
import library as L

instance flag : L.Reader[Bool]

define flag_twice() : Bool !{flag} =
    let first <- perform flag.ask()
    let second <- perform flag.ask()
    return first == second

define agreed() : Bool !{} =
    return true

effect_law same_flag [instance=flag, operations=[ask], left=flag_twice, right=agreed]

define bound_flag(v : Bool) : Bool !{} =
    handle flag with L.reading[Bool, Bool](v) in
        flag_twice()
"""


def test_a_law_in_an_importing_module_checks_the_imported_generic_handler() -> None:
    """The law sits in the client; the generic handler comes from the library."""
    flat = interpret_source(_CLIENT, loader=MappingLoader({"library": _LIBRARY}))
    compiler = Compiler(flat.module, module_name="client")
    compiler.compile()
    module = compiler.qiec_module
    assert module is not None
    (decision,) = _check_effect_laws(flat.module, module, "client.qvr")
    assert decision.status == "checked"


def test_an_assumed_interchange_round_trips_through_the_emitter() -> None:
    """``assumed`` on an interchange is parsed as a flag and printed back."""
    line = "effect_law swap [interchange=[flag_twice, agreed], assumed]"
    (claim,) = (
        item
        for item in parse(_READER + line + "\n").statements
        if isinstance(item, QiecHandlerInterchangeDecl)
    )
    assert claim.assumed
    emitted = module_to_source(parse(_READER + line + "\n"))
    assert line in emitted
    plain = line.replace(", assumed", "")
    (unmarked,) = (
        item
        for item in parse(_READER + plain + "\n").statements
        if isinstance(item, QiecHandlerInterchangeDecl)
    )
    assert not unmarked.assumed
    assert ", assumed" not in module_to_source(parse(_READER + plain + "\n"))


def test_an_assumed_law_round_trips_through_the_emitter() -> None:
    """``assumed`` is parsed as a flag and printed back."""
    source = _READER.replace("right=agreed]", "right=agreed, assumed]")
    (law,) = (
        item for item in parse(source).statements if isinstance(item, QiecEffectLawDecl)
    )
    assert law.assumed
    emitted = module_to_source(parse(source))
    assert "right=agreed, assumed]" in emitted
    assert module_to_source(parse(emitted)) == emitted
    (plain,) = (
        item
        for item in parse(_READER).statements
        if isinstance(item, QiecEffectLawDecl)
    )
    assert not plain.assumed
    assert ", assumed" not in module_to_source(parse(_READER))


@pytest.mark.parametrize(
    "law",
    [
        "effect_law same_flag [instance=flag, operations=[ask], left=flag_twice, "
        "right=agreed, assumed=true]",
        "effect_law swap [interchange=[flag_twice, agreed], assumed=true]",
        "effect_law gradient [primal=flag_twice, jvp=agreed, vjp=[agreed, agreed], "
        "assumed]",
        'effect_law split [completion=flag_twice, sites=["a", "b"], '
        "probabilities=[0.5, 0.5], assumed]",
    ],
)
def test_assumed_takes_no_value_and_marks_only_an_equation(law: str) -> None:
    """A valued ``assumed`` is refused, and so is ``assumed`` on a claim
    that is neither an equation nor an interchange."""
    source = _READER.replace(
        "effect_law same_flag [instance=flag, operations=[ask], left=flag_twice, "
        "right=agreed]",
        law,
    )
    with pytest.raises(ParseError, match="assumed"):
        parse(source)


def test_an_assumed_law_the_method_decides_is_still_decided() -> None:
    """The marker never weakens a check: a refuted law is refused, and a
    checked one is reported checked."""
    marked = _READER.replace("right=agreed]", "right=agreed, assumed]")
    message = str(_refusal(marked + _FLIPPING_WITH_NOT))
    assert "refuted by the installed handler `flipping`" in message
    assert _decisions(marked + _STABLE_WITH_NOT) == ("checked",)


def test_an_assumed_law_outside_the_fragment_is_recorded_as_assumed() -> None:
    """With the marker, an undecidable law compiles and is recorded assumed."""
    source = """
effect Scale
    transform : Real -> Real

instance scaling : Scale

handler halving for Scale : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    transform(v : Real) resumes 1 =>
        resume(v / 2.0)

define once(a : Real) : Real !{scaling} =
    perform scaling.transform(a)

define same(a : Real) : Real !{scaling} =
    perform scaling.transform(a)

effect_law reflexive [instance=scaling, operations=[transform], left=once, right=same, assumed]

define run(a : Real) : Real !{} =
    handle scaling with halving in
        once(a)
"""
    assert _decisions(source) == ("assumed",)


def test_an_assumed_law_yields_one_located_record() -> None:
    """The record names the law, instance, handler, method, reason, and place."""
    flat_source = """
effect Scale
    transform : Real -> Real

instance scaling : Scale

handler halving for Scale : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    transform(v : Real) resumes 1 =>
        resume(v / 2.0)

define once(a : Real) : Real !{scaling} =
    perform scaling.transform(a)

define same(a : Real) : Real !{scaling} =
    perform scaling.transform(a)

effect_law reflexive [instance=scaling, operations=[transform], left=once, right=same, assumed]

define run(a : Real) : Real !{} =
    handle scaling with halving in
        once(a)
"""
    compiler = Compiler(parse(flat_source), module_name="laws", file_path="laws.qvr")
    compiler.compile()
    module = compiler.qiec_module
    assert module is not None
    decisions = _check_effect_laws(parse(flat_source), module, "laws.qvr")
    (record,) = assumed_effect_laws(parse(flat_source), decisions, "laws.qvr")
    assert (record.law, record.instance, record.handler, record.method) == (
        "reflexive",
        "scaling",
        "halving",
        "finite",
    )
    assert (record.file, record.line) == ("laws.qvr", 19)
    assert record.reason
    # A checked law yields no record.
    checked = _READER + _STABLE_WITH_NOT
    compiler = Compiler(parse(checked), module_name="laws", file_path="laws.qvr")
    compiler.compile()
    assert compiler.qiec_module is not None
    decisions = _check_effect_laws(parse(checked), compiler.qiec_module, "laws.qvr")
    assert assumed_effect_laws(parse(checked), decisions, "laws.qvr") == ()
