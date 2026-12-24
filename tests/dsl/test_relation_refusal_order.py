"""A refused relation reports its own cause, at the earliest declaration.

A relation whose specification cannot be built is refused with the reason
the specification gives, not a report about the model that failed to
build. Relations are built in source order, each after the operands it
reaches, so the refusal names the earliest declaration whose own
construction fails. A functor body that joins the tapes of two parameters'
distinct abstract alphabets is refused at the body.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import load, loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing import run_module

INTERFACE = """\
signature Interface
    alphabet Input
    alphabet Response

signature Kernel
    include Interface
    relation answer [algebra=markov]
        input Input
        output Response
        weights : {miss : Real, hit : Real}

signature Task
    include Interface
    relation task [algebra=markov]
        input Response
        output Input
"""

RUN = """
module Run(K : Kernel, T : Task)
    relation run = join(K.answer, T.task, 0, 1, keep_shared=true)
"""

MODULES = """
module Attempts : Kernel
    export object Input : {offer, idle}
    export object Response : {failure, success, nothing}
    export relation answer [algebra=markov]
        input Input
        output Response
        state ready
        initial ready [weight=1.0]
        arc ready -> ready [labels=(offer, failure), weight=miss]
        arc ready -> ready [labels=(offer, success), weight=hit]
        arc ready -> ready [labels=(idle, nothing), weight=1.0]
        final ready [weight=1.0]

module UntilSuccess : Task
    export object Input : {offer, idle}
    export object Response : {failure, success, nothing}
    export relation task [algebra=markov]
        input Response
        output Input
        state open, closed
        initial open [weight=1.0]
        arc open -> open [labels=(failure, offer), weight=1.0]
        arc open -> closed [labels=(success, offer), weight=1.0]
        arc closed -> closed [labels=(nothing, idle), weight=1.0]
        final open [weight=1.0]
        final closed [weight=1.0]
"""


def _apart(left: str, right: str, positions: tuple[int, int] = (0, 1)) -> str:
    """The refusal of a join whose shared tapes are two alphabets."""
    return (
        f"binary products require the same nominal shared tape: tape {positions[0]} of the "
        f"left operand is over {left!r} and tape {positions[1]} of the right operand over "
        f"{right!r}. Two alphabets are one only when they are one declaration; "
        "the abstract alphabets of two functor parameters are distinct even when "
        "both signatures include the signature that declares them, so share them "
        "with an alphabet constraint on the later parameter (`with alphabet A = K.A`), "
        "or pass both relations in one parameter whose signature declares the "
        "shared alphabet"
    )


CONCRETE_APART = _apart("main.Attempts:Input", "main.UntilSuccess:Input")
GENERIC_APART = _apart("main.Run#K:Input", "main.Run#T:Input")

# ``early`` is declared first and reaches ``inverted``, declared after
# ``late``; both joins are refused, and the earlier declaration is reported.
ORDERED = (
    INTERFACE
    + MODULES
    + """
relation early = join(inverted, UntilSuccess.task, 1, 1, keep_shared=true)
relation late = join(Attempts.answer, UntilSuccess.task, 0, 1, keep_shared=true)
relation inverted = invert(Attempts.answer)
"""
)


def _line(source: str, text: str) -> int:
    """The 1-based line of the one line of ``source`` that holds ``text``."""
    (line,) = [
        number
        for number, written in enumerate(source.splitlines(), start=1)
        if text in written
    ]
    return line


def _refused(source: str) -> QiecDiagnosticError:
    """The QIEC refusal ``loads`` raises for ``source``."""
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(source)
    return caught.value


def test_a_refused_join_reports_the_specification_s_reason() -> None:
    source = (
        INTERFACE
        + MODULES
        + "\nrelation joined = join(Attempts.answer, UntilSuccess.task, 0, 1, "
        "keep_shared=true)\n"
    )
    error = _refused(source)
    assert error.code == "qiec-relation-declaration"
    assert error.message == CONCRETE_APART
    assert error.line == _line(source, "relation joined")


def test_the_earliest_refused_declaration_is_reported() -> None:
    error = _refused(ORDERED)
    assert error.code == "qiec-relation-declaration"
    assert error.line == _line(ORDERED, "relation early")
    assert error.message == "cascade step 'early': " + _apart(
        "main.Attempts:Input", "main.UntilSuccess:Input", (1, 1)
    )


def test_a_control_join_over_one_alphabet_loads() -> None:
    source = (
        INTERFACE + MODULES + "\nrelation flipped = invert(Attempts.answer)\n"
        "relation looped = join(Attempts.answer, flipped, 1, 0, keep_shared=true)\n"
    )
    loads(source)


def test_a_functor_joining_two_parameters_alphabets_is_refused_at_its_body(
    tmp_path: Path,
) -> None:
    source = INTERFACE + RUN + MODULES
    path = tmp_path / "main.qvr"
    path.write_text(source, encoding="utf-8")
    line = _line(source, "relation run")
    error = _refused(source)
    assert (error.code, error.message, error.line) == (
        "qiec-relation-signature",
        GENERIC_APART,
        line,
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        load(path)
    assert caught.value.message == GENERIC_APART
    (diagnostic,) = check_file(path)
    assert diagnostic.line == line
    assert GENERIC_APART in diagnostic.message
    report = run_module(path)
    assert report.error is not None and GENERIC_APART in report.error


def test_an_applied_functor_is_refused_at_its_body_before_its_instance(
    tmp_path: Path,
) -> None:
    source = (
        INTERFACE + RUN + MODULES + "\nmodule Played = Run(Attempts, UntilSuccess)\n"
    )
    path = tmp_path / "main.qvr"
    path.write_text(source, encoding="utf-8")
    line = _line(source, "relation run")
    error = _refused(source)
    assert (error.code, error.message, error.line) == (
        "qiec-relation-signature",
        GENERIC_APART,
        line,
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        load(path)
    assert caught.value.message == GENERIC_APART
    (diagnostic,) = check_file(path)
    assert (diagnostic.line, GENERIC_APART in diagnostic.message) == (line, True)
    report = run_module(path)
    assert report.error is not None and GENERIC_APART in report.error


def test_a_primitive_refused_after_an_earlier_refused_join_is_not_reported() -> None:
    source = (
        INTERFACE
        + MODULES
        + "\nrelation joined = join(Attempts.answer, UntilSuccess.task, 0, 1, "
        "keep_shared=true)\n"
        "relation broken [algebra=markov]\n"
        "    input Attempts.Input\n"
        "    output Attempts.Response\n"
        "    state s\n"
        "    initial s [weight=1.0]\n"
        "    arc s -> missing [labels=(offer, failure), weight=1.0]\n"
        "    final s [weight=1.0]\n"
    )
    error = _refused(source)
    assert (error.message, error.line) == (
        CONCRETE_APART,
        _line(source, "relation joined"),
    )


def test_a_concrete_refusal_written_before_a_functor_is_reported_first() -> None:
    source = (
        INTERFACE + MODULES + "\nmodule Early\n"
        "    relation joined = join(Attempts.answer, UntilSuccess.task, 0, 1, "
        "keep_shared=true)\n" + RUN + "\nmodule Played = Run(Attempts, UntilSuccess)\n"
    )
    error = _refused(source)
    assert (error.code, error.message, error.line) == (
        "qiec-relation-declaration",
        CONCRETE_APART,
        _line(source, "relation joined"),
    )
