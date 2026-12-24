"""Two functor parameters share an alphabet through an alphabet constraint.

``S with alphabet A = P`` makes the alphabet item ``A`` of ``S`` the alphabet
the path ``P`` names, beside ``with family`` for families. Inside a functor
the constrained alphabets are one, so a join of two parameters' relations is
well typed when the functor is checked; at an application, and wherever else
the signature is matched (a computation's module parameter, a seal, an
ascription, implicit resolution), the module's alphabet must be the same
declaration, and an object declared as another object names that object's
declaration. Each constraint names an item of its own kind, and the right side
of an alphabet constraint names an alphabet.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.check import check_file
from quivers.dsl import load, loads
from quivers.dsl.modules import ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing import run_module

INTERFACE = """\
import std.strings as S

signature Kernel
    alphabet Input
    alphabet Response
    relation answer [algebra=markov]
        input Input
        output Response
        weights : {miss : Real, hit : Real}

signature Task
    alphabet Input
    alphabet Response
    relation task [algebra=markov]
        input Response
        output Input

module Run(K : Kernel, T : Task with alphabet Input = K.Input with alphabet Response = K.Response)
    relation run = join(K.answer, T.task, 0, 1, keep_shared=true)

    export define probability(record : String, w : run.Weights) : Real !{} =
        let lim <- S.limits()
        run.weight(run.any0, run.tape1_split(record), run.tape2_split(record), w, lim)

"""

MODULES = """
module Symbols
    export object Input : {offer, idle}
    export object Response : {failure, success, nothing}

module Attempts : Kernel
    export object Input : Symbols.Input
    export object Response : Symbols.Response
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
    export object Input : Symbols.Input
    export object Response : Symbols.Response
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

PLAYED = """
module Played = Run(Attempts, UntilSuccess)

export define value(record : String) : Real !{} =
    Played.probability(record, {miss = 0.5, hit = 0.5})

define check() : Bool !{} =
    let a <- value("failure success nothing")
    let b <- value("success failure nothing")
    return abs(a - 0.25) < 1e-12 && abs(b) < 1e-12

test "two parameters share their alphabets" [numbers=float64] =
    expect check()
"""

OTHER = """
module Other : Task
    export object Input : {offer, idle}
    export object Response : Symbols.Response
    export relation task [algebra=markov]
        input Response
        output Input
        state open
        initial open [weight=1.0]
        arc open -> open [labels=(failure, offer), weight=1.0]
        final open [weight=1.0]
"""

TALLY = """
define tally(module T : Task with alphabet Input = Symbols.Input, x : Real[Symbols.Input]) : Real !{} =
    let y : Real[T.Input] = x
    return sum over s : T.Input. y[s]

define total() : Real !{} =
    tally(ARGUMENT, for s : Symbols.Input. 1.0)
"""

SEALED = """
module Sealed = ARGUMENT :> Task with alphabet Input = Symbols.Input

define width() : Real !{} =
    let y : Real[Sealed.Input] = for s : Symbols.Input. 1.0
    return sum over s : Sealed.Input. y[s]
"""

ASCRIBED = """
signature Paired = Task with alphabet Input = Symbols.Input

module Checked : Paired = UntilSuccess

define width() : Real !{} =
    let y : Real[Checked.Input] = for s : Symbols.Input. 1.0
    return sum over s : Checked.Input. y[s]
"""

IMPLICIT = """
implicit module Chosen : Task CONSTRAINT
    export object Input : INPUT
    export object Response : Symbols.Response
    export relation task [algebra=markov]
        input Response
        output Input
        state open
        initial open [weight=1.0]
        arc open -> open [labels=(failure, offer), weight=1.0]
        final open [weight=1.0]

define tally({module T : Task with alphabet Input = Symbols.Input}, x : Real[Symbols.Input]) : Real !{} =
    let y : Real[T.Input] = x
    return sum over s : T.Input. y[s]

define total() : Real !{} =
    tally(for s : Symbols.Input. 1.0)
"""

SCORED_INTERFACE = INTERFACE.replace(
    "        weights : {miss : Real, hit : Real}\n",
    "        weights : {miss : Real, hit : Real}\n    family Score : Type\n",
).replace(
    "signature Task\n    alphabet Input\n",
    "signature Task\n    alphabet Input\n    family Score : Type\n",
)

SCORED_MODULES = MODULES.replace(
    "    export object Response : Symbols.Response\n    export relation",
    "    export object Response : Symbols.Response\n"
    "    export family Score : Type = Real\n    export relation",
)


def _write(tmp_path: Path, source: str) -> Path:
    path = tmp_path / "main.qvr"
    path.write_text(source, encoding="utf-8")
    return path


def _position(source: str, line_text: str, written: str) -> tuple[int, int]:
    """The line of the one line holding ``line_text``, and where ``written`` starts in it."""
    ((line, text),) = [
        (number, item)
        for number, item in enumerate(source.splitlines(), start=1)
        if line_text in item
    ]
    return line, text.index(written)


def _value(source: str, name: str) -> float:
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        value = loads(source).run(name).value
    finally:
        torch.set_default_dtype(previous)
    assert isinstance(value, torch.Tensor)
    return float(value.item())


def _refused_everywhere(
    tmp_path: Path,
    source: str,
    code: str,
    message: str,
    position: tuple[int, int],
) -> None:
    """``source`` is refused with one code, message and position at every entry point."""
    with pytest.raises(ModuleError) as caught:
        loads(source)
    diagnostic = caught.value.diagnostic
    assert (caught.value.code, diagnostic.message) == (code, message)
    assert (diagnostic.location.line, diagnostic.location.column) == position
    path = _write(tmp_path, source)
    with pytest.raises(ModuleError) as loaded:
        load(path)
    assert (loaded.value.code, loaded.value.diagnostic.message) == (code, message)
    (error,) = [d for d in check_file(path) if d.severity == "error"]
    assert (error.code, error.message, (error.line, error.col)) == (
        code,
        message,
        position,
    )
    report = run_module(path, None, roots=(tmp_path,))
    assert report.error is not None and message in report.error


def test_two_parameters_sharing_their_alphabets_join_and_compute_the_values(
    tmp_path: Path,
) -> None:
    source = INTERFACE + MODULES + PLAYED
    assert _value(source, "check") == 1.0
    path = _write(tmp_path, source)
    assert [d for d in check_file(path) if d.severity == "error"] == []
    report = run_module(path, None, roots=(tmp_path,))
    assert report.ok, report.error
    assert [result.status for result in report.results] == ["passed"]


def test_an_application_whose_alphabets_differ_is_refused_naming_both(
    tmp_path: Path,
) -> None:
    source = (
        INTERFACE
        + MODULES.replace(
            "module UntilSuccess : Task\n    export object Input : Symbols.Input\n",
            "module UntilSuccess : Task\n    export object Input : {offer, idle}\n",
        )
        + PLAYED
    )
    message = (
        "module main.UntilSuccess does not match signature main.Task with alphabet "
        "Input with alphabet Response of parameter T: the sharing constraint "
        "`with alphabet Input = main.Symbols:Input` does not hold, since Input of "
        "main.UntilSuccess is main.UntilSuccess:Input"
    )
    _refused_everywhere(
        tmp_path,
        source,
        "sharing-mismatch",
        message,
        _position(source, "module Played =", "Run("),
    )


def test_a_family_constraint_on_an_alphabet_is_refused_naming_its_kind(
    tmp_path: Path,
) -> None:
    source = (
        INTERFACE.replace("T : Task with alphabet Input", "T : Task with family Input")
        + MODULES
        + PLAYED
    )
    _refused_everywhere(
        tmp_path,
        source,
        "signature-item",
        "`with family Input` names no abstract family of signature main.Task; Input "
        "is an alphabet, which `with alphabet Input = ...` shares",
        _position(source, "module Run(", "with family Input"),
    )


def test_an_alphabet_constraint_on_a_family_is_refused_naming_its_kind(
    tmp_path: Path,
) -> None:
    source = (
        SCORED_INTERFACE.replace(
            "with alphabet Response = K.Response)", "with alphabet Score = K.Score)"
        )
        + SCORED_MODULES
        + PLAYED
    )
    _refused_everywhere(
        tmp_path,
        source,
        "signature-item",
        "`with alphabet Score` names no alphabet of signature main.Task; Score is a "
        "family, which `with family Score = ...` fixes",
        _position(source, "module Run(", "with alphabet Score"),
    )


def test_an_alphabet_constraint_whose_path_names_a_family_is_refused(
    tmp_path: Path,
) -> None:
    source = (
        SCORED_INTERFACE.replace(
            "with alphabet Input = K.Input", "with alphabet Input = K.Score"
        )
        + SCORED_MODULES
        + PLAYED
    )
    _refused_everywhere(
        tmp_path,
        source,
        "signature-item",
        "K.Score is not an alphabet; the right side of `with alphabet` names an "
        "alphabet: an alphabet item of a module parameter, or an enumerated object "
        "or an index sort of constructors without arguments",
        _position(source, "module Run(", "K.Score"),
    )


def test_family_and_alphabet_constraints_combine_in_one_list(tmp_path: Path) -> None:
    source = (
        SCORED_INTERFACE.replace(
            "with alphabet Response = K.Response)",
            "with family Score = K.Score with alphabet Response = K.Response)",
        )
        + SCORED_MODULES
        + PLAYED
    )
    assert _value(source, "check") == 1.0
    path = _write(tmp_path, source)
    assert [d for d in check_file(path) if d.severity == "error"] == []


def test_a_computation_module_parameter_shares_an_alphabet(tmp_path: Path) -> None:
    source = INTERFACE + MODULES + TALLY.replace("ARGUMENT", "UntilSuccess")
    assert _value(source, "total") == 2.0
    refused = INTERFACE + MODULES + OTHER + TALLY.replace("ARGUMENT", "Other")
    _refused_everywhere(
        tmp_path,
        refused,
        "sharing-mismatch",
        "module main.Other does not match signature main.Task with alphabet Input of "
        "parameter T: the sharing constraint `with alphabet Input = "
        "main.Symbols:Input` does not hold, since Input of main.Other is "
        "main.Other:Input",
        _position(refused, "tally(Other,", "tally("),
    )


def test_a_seal_and_an_ascription_share_an_alphabet(tmp_path: Path) -> None:
    assert (
        _value(
            INTERFACE + MODULES + SEALED.replace("ARGUMENT", "UntilSuccess"), "width"
        )
        == 2.0
    )
    assert _value(INTERFACE + MODULES + ASCRIBED, "width") == 2.0
    refused = INTERFACE + MODULES + OTHER + SEALED.replace("ARGUMENT", "Other")
    _refused_everywhere(
        tmp_path,
        refused,
        "sharing-mismatch",
        "module main.Other does not match signature main.Task with alphabet Input: "
        "the sharing constraint `with alphabet Input = main.Symbols:Input` does not "
        "hold, since Input of main.Other is main.Other:Input",
        _position(refused, "module Sealed =", "Other :>"),
    )


def test_a_seal_without_the_constraint_keeps_its_alphabet_abstract() -> None:
    source = (
        INTERFACE
        + MODULES
        + SEALED.replace("ARGUMENT", "UntilSuccess").replace(
            " with alphabet Input = Symbols.Input", ""
        )
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(source)
    assert caught.value.code == "qiec-kind"
    assert caught.value.message.endswith("got Real[main.Symbols:Input]")


def test_implicit_resolution_reads_an_alphabet_constraint(tmp_path: Path) -> None:
    solved = IMPLICIT.replace(
        "CONSTRAINT", "with alphabet Input = Symbols.Input"
    ).replace("INPUT", "Symbols.Input")
    assert _value(INTERFACE + MODULES + solved, "total") == 2.0
    refused = (
        INTERFACE
        + MODULES
        + IMPLICIT.replace(" CONSTRAINT", "").replace("INPUT", "{offer, idle}")
    )
    _refused_everywhere(
        tmp_path,
        refused,
        "implicit-missing",
        "no implicit module in scope matches the requirement main.Task with "
        "alphabet Input = main.Symbols:Input",
        _position(refused, "    tally(for s", "tally("),
    )
