"""Exact rational numbers on the reference machine.

Every operation a rational tensor admits is checked against Python's own
exact `fractions.Fraction` arithmetic, and every operation the rationals are
not closed under is checked to be refused, by name. The differential tests
run finite models on the machine exactly and in ``float64`` and pin the
agreement to float error.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import didactic.api as dx
import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec.exact import (
    NOT_CLOSED,
    InexactOperation,
    RationalTensor,
    decimal_fraction,
    exact_value,
    rational,
)
import quivers.cli.run as run_command
from quivers.qiec.entries import invoke_entry
from quivers.qiec.execution import ExecutionFailure, run_named
from quivers.qiec.numbers import NumberDomain, host_value, machine_value
from quivers.qiec.types import INT, REAL

REPOSITORY = Path(__file__).resolve().parents[2]

FLOAT_ERROR = 1e-12
"""The largest relative difference between an exact result and its float64
evaluation that these small finite models may show: a few dozen roundings
of double precision, far above the 2**-52 unit and far below any modeling
difference."""


def test_field_operations_are_exact() -> None:
    a = rational([Fraction(1, 3), Fraction(-2, 7)])
    b = rational([Fraction(1, 6), Fraction(5, 7)])
    assert exact_value(a + b) == (Fraction(1, 2), Fraction(3, 7))
    assert exact_value(a - b) == (Fraction(1, 6), Fraction(-1, 1))
    assert exact_value(a * b) == (Fraction(1, 18), Fraction(-10, 49))
    assert exact_value(a / b) == (Fraction(2), Fraction(-2, 5))
    assert exact_value(-a) == (Fraction(-1, 3), Fraction(2, 7))
    assert exact_value(a.abs()) == (Fraction(1, 3), Fraction(2, 7))
    assert exact_value(a.reciprocal()) == (Fraction(3), Fraction(-7, 2))
    assert exact_value(a**2) == (Fraction(1, 9), Fraction(4, 49))
    assert exact_value(torch.sum(a)) == Fraction(1, 21)
    assert exact_value(torch.prod(b)) == Fraction(5, 42)


def test_one_tenth_is_one_tenth() -> None:
    tenth = rational(0.1)
    assert exact_value(tenth) == Fraction(1, 10)
    total = tenth + tenth + tenth
    assert exact_value(total) == Fraction(3, 10)
    assert 0.1 + 0.1 + 0.1 != 0.3
    assert bool(total == rational(0.3))


def test_structural_operations_keep_entries() -> None:
    matrix = rational(
        [[Fraction(1, 2), Fraction(1, 3)], [Fraction(1, 4), Fraction(1, 5)]]
    )
    assert exact_value(matrix.T) == (
        (Fraction(1, 2), Fraction(1, 4)),
        (Fraction(1, 3), Fraction(1, 5)),
    )
    assert exact_value(matrix[1]) == (Fraction(1, 4), Fraction(1, 5))
    assert exact_value(matrix.reshape(4)) == (
        Fraction(1, 2),
        Fraction(1, 3),
        Fraction(1, 4),
        Fraction(1, 5),
    )
    assert exact_value(torch.stack([matrix[0], matrix[1]])) == exact_value(matrix)
    assert exact_value(torch.cat([matrix[0], matrix[1]])) == exact_value(
        matrix.reshape(4)
    )
    assert exact_value(matrix @ matrix) == (
        (Fraction(1, 4) + Fraction(1, 12), Fraction(1, 6) + Fraction(1, 15)),
        (Fraction(1, 8) + Fraction(1, 20), Fraction(1, 12) + Fraction(1, 25)),
    )
    assert exact_value(matrix.sum(dim=1)) == (Fraction(5, 6), Fraction(9, 20))
    index = torch.tensor([1, 0])
    assert exact_value(matrix[0][index]) == (Fraction(1, 3), Fraction(1, 2))


def test_comparisons_and_rounding_are_exact() -> None:
    third = rational(Fraction(1, 3))
    nearly = rational(Fraction(333333333333333333, 1000000000000000000))
    assert bool(third > nearly)
    assert not bool(third == nearly)
    assert bool((third > nearly).logical_and(torch.tensor(True)))
    assert exact_value(rational(Fraction(-7, 2)).floor()) == Fraction(-4)
    assert exact_value(rational(Fraction(-7, 2)).trunc()) == Fraction(-3)
    assert exact_value(rational(Fraction(5, 2)).round()) == Fraction(2)
    as_int = rational(Fraction(7, 2)).to(torch.int64)
    assert as_int.dtype == torch.int64 and int(as_int) == 3


def test_integers_and_truth_values_mix_exactly() -> None:
    half = rational(Fraction(1, 2))
    assert exact_value(half + torch.tensor(3)) == Fraction(7, 2)
    assert exact_value(half * torch.tensor(True)) == Fraction(1, 2)
    assert exact_value(half + 1.0) == Fraction(3, 2)
    assert exact_value(half + torch.zeros(())) == Fraction(1, 2)


@pytest.mark.parametrize(
    "operation",
    [
        torch.exp,
        torch.log,
        torch.sqrt,
        torch.sigmoid,
        torch.tanh,
        torch.sin,
        torch.special.erf,
        torch.nn.functional.softplus,
        lambda value: torch.softmax(value, dim=0),
        lambda value: torch.logsumexp(value, dim=0),
    ],
    ids=[
        "exp",
        "log",
        "sqrt",
        "sigmoid",
        "tanh",
        "sin",
        "erf",
        "softplus",
        "softmax",
        "logsumexp",
    ],
)
def test_operations_the_rationals_are_not_closed_under_are_refused(operation) -> None:
    value = rational([Fraction(1, 4), Fraction(1, 2)])
    with pytest.raises(InexactOperation, match="not closed under it"):
        operation(value)


def test_the_refused_set_names_the_transcendental_operations() -> None:
    assert {"exp", "log", "sqrt", "sigmoid", "logsumexp", "_softmax"} <= NOT_CLOSED


def test_inexact_operands_and_readings_are_refused() -> None:
    value = rational(Fraction(1, 3))
    with pytest.raises(InexactOperation, match="carries rounding"):
        value + torch.tensor(0.1, dtype=torch.float64)
    with pytest.raises(InexactOperation, match="carries rounding"):
        value + 0.5
    with pytest.raises(InexactOperation, match="read it"):
        float(value)
    with pytest.raises(InexactOperation, match="by zero"):
        value / rational(0)
    with pytest.raises(InexactOperation, match="fractional exponent"):
        value ** rational(Fraction(1, 2))
    with pytest.raises(InexactOperation, match="not a rational number"):
        decimal_fraction(float("inf"))


def test_the_exact_domain_converts_at_the_host_boundary() -> None:
    exact = NumberDomain.exact()
    assert exact.is_exact and not NumberDomain().is_exact
    value = machine_value(REAL, 0.1, exact)
    assert isinstance(value, RationalTensor)
    assert host_value(value) == Fraction(1, 10)
    assert host_value(machine_value(REAL, Fraction(2, 3), exact)) == Fraction(2, 3)
    tensor = machine_value(REAL, (Fraction(1, 2), 3), exact)
    assert host_value(tensor) == (Fraction(1, 2), Fraction(3))
    integer = machine_value(INT, 4, exact)
    assert isinstance(integer, torch.Tensor) and integer.dtype == torch.int64
    assert exact.real_of(torch.tensor(5)).exact() == Fraction(5)
    with pytest.raises(dx.ValidationError, match="on the CPU"):
        NumberDomain(real="rational", device="cuda")


_FINITE_MODEL = """
effect Choice
    select_reading : Unit -> Bool

instance lexical : Choice
instance pronoun : Choice

handler weighted for Choice : Real -> Real with (probability : Real) [coverage=total, forwards=none, implementation=authored]
    return answer =>
        return answer
    select_reading resumes omega =>
        let first <- resume(true)
        let second <- resume(false)
        return probability * first + (1.0 - probability) * second

define reading() : Real !{lexical, pronoun} =
    let strong <- perform lexical.select_reading()
    let bound <- perform pronoun.select_reading()
    if strong then
        if bound then
            return 0.9
        else
            return 0.2
    else
        if bound then
            return 0.6
        else
            return 0.3

define truth(lexical_p : Real, pronoun_p : Real) : Real !{} =
    handle lexical with weighted(lexical_p) in
        handle pronoun with weighted(pronoun_p) in
            reading()

define posterior(prior : Real, hit : Real, false_alarm : Real) : Real !{} =
    let joint = prior * hit
    return joint / (joint + (1.0 - prior) * false_alarm)
"""


@pytest.fixture(scope="module")
def finite_model():
    parsed = parse(_FINITE_MODEL)
    return Compiler(parsed, module_name="finite").qiec_module


@pytest.mark.parametrize(
    ("computation", "arguments", "expected"),
    [
        (
            "truth",
            (Fraction(1, 4), Fraction(3, 5)),
            Fraction(1, 4)
            * (Fraction(3, 5) * Fraction(9, 10) + Fraction(2, 5) * Fraction(1, 5))
            + Fraction(3, 4)
            * (Fraction(3, 5) * Fraction(3, 5) + Fraction(2, 5) * Fraction(3, 10)),
        ),
        ("posterior", (Fraction(1, 4), Fraction(3, 5), Fraction(1, 5)), Fraction(1, 2)),
        (
            "posterior",
            (Fraction(1, 3), Fraction(1, 7), Fraction(5, 9)),
            Fraction(9, 79),
        ),
    ],
)
def test_exact_runs_equal_hand_enumeration_and_float_runs_within_float_error(
    finite_model, computation, arguments, expected
) -> None:
    exact = run_named(
        finite_model, computation, arguments, numbers=NumberDomain.exact()
    )
    assert isinstance(exact.value, RationalTensor)
    assert exact_value(exact.value) == expected
    floating = run_named(
        finite_model, computation, tuple(float(item) for item in arguments)
    )
    assert abs(float(floating.value) - float(expected)) <= FLOAT_ERROR * abs(
        float(expected)
    )


def test_an_exact_run_refuses_a_transcendental_step_by_name() -> None:
    module = Compiler(
        parse("define squash(x : Real) : Real !{} =\n    return sigmoid(x)\n"),
        module_name="squash",
    ).qiec_module
    with pytest.raises(ExecutionFailure, match="sigmoid"):
        run_named(module, "squash", (Fraction(1, 2),), numbers=NumberDomain.exact())
    assert (
        abs(float(run_named(module, "squash", (0.5,)).value) - 0.6224593312018546)
        < 1e-15
    )


_GALLERY_FINITE_MODELS = (
    (
        "referent_judgments.qvr",
        """
define truth_at(lexical_p : Real, pronoun_p : Real) : Real !{} =
    handle lexical with weighted(lexical_p) in
        handle pronoun with weighted(pronoun_p) in
            handle referent with thread(false) in
                sentence()
""",
        "truth_at",
        (Fraction(1, 4), Fraction(3, 5)),
        Fraction(103, 200),
    ),
)


@pytest.mark.parametrize(
    ("example", "entry", "computation", "arguments", "expected"),
    _GALLERY_FINITE_MODELS,
    ids=[item[0] for item in _GALLERY_FINITE_MODELS],
)
def test_gallery_finite_models_agree_exactly_and_in_floating_point(
    example, entry, computation, arguments, expected
) -> None:
    source = (REPOSITORY / "docs" / "examples" / "source" / example).read_text() + entry
    module = Compiler(parse(source), module_name="gallery").qiec_module
    exact = run_named(module, computation, arguments, numbers=NumberDomain.exact())
    assert exact_value(exact.value) == expected
    floating = run_named(module, computation, tuple(float(item) for item in arguments))
    assert abs(float(floating.value) - float(expected)) <= FLOAT_ERROR * float(expected)


def test_an_entry_runs_exactly_and_a_program_refuses_to(finite_model) -> None:
    run = invoke_entry(
        finite_model,
        "posterior",
        (0.25, 0.6, 0.2),
        numbers=NumberDomain.exact(),
    )
    assert exact_value(run.value) == Fraction(1, 2)
    assert run.to_data()["value"] == "1/2"
    program = Compiler(
        parse(
            "object Item : FinSet 2\nobject Score : Real 1\n\n"
            "program draw(mean : Real) : Item -> Score\n"
            "    let x <- sample Normal(loc=mean, scale=1.0)\n"
            "    return x\n\nexport draw\n"
        ),
        module_name="draw",
    ).qiec_module
    with pytest.raises(ExecutionFailure, match="floating point"):
        invoke_entry(program, "draw", (0.5,), numbers=NumberDomain.exact(), seed=0)


def test_qvr_run_exact_prints_the_rational(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = tmp_path / "finite.qvr"
    module.write_text(_FINITE_MODEL)
    arguments = argparse.Namespace(
        file=str(module),
        computation="posterior",
        arguments=["0.25", "0.6", "0.2"],
        list=False,
        static=[],
        data=[],
        site=[],
        seed=None,
        runtime=None,
        fuel=None,
        trace=False,
        json=False,
        exact=True,
    )
    assert run_command.main(arguments) == 0
    assert capsys.readouterr().out == "posterior = 1/2 : Real\n"
    arguments.computation = "truth"
    arguments.arguments = ["0.25", "0.6"]
    arguments.json = True
    assert run_command.main(arguments) == 0
    assert '"value": "103/200"' in capsys.readouterr().out
