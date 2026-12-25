"""A probability vector written as literals is refused at check time when off the simplex.

A literal vector is a vector of exact rationals, each decimal standing for
the rational it writes, so it is a point of the probability simplex
exactly when its entries are nonnegative and each row sums to one. A
vector off the simplex is refused with `qiec-simplex` at the argument,
naming the sum; a vector the program computes or reads is checked when the
program runs. Each refusal has a control that differs from it only in the
checked entries.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_HEAD = "object Row : FinSet 4\nobject Class : FinSet 3\nobject Codes : Int\n\n"


def _draw(family: str, argument: str, extra: str = "") -> str:
    return (
        _HEAD
        + f"program p : Row -> {'Class' if family == 'Categorical' else 'Codes'}\n"
        + f"    let z <- sample {family}(probs={argument}{extra})\n"
        + "    return z\n\nexport p\n"
    )


def _refused(source: str) -> QiecDiagnosticError:
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert raised.value.code == "qiec-simplex"
    return raised.value


@pytest.mark.parametrize(
    "argument",
    ["[0.2, 0.3, 0.5]", "[0.1, 0.2, 0.7]", "[0.25, 0.125, 0.625]", "[1, 0, 0]"],
    ids=["tenths", "tenths-whose-binary-sum-is-not-one", "eighths", "integers"],
)
def test_a_literal_point_of_the_simplex_is_accepted(argument: str) -> None:
    """`0.1 + 0.2 + 0.7` is one: each decimal is the rational it writes."""
    loads(_draw("Categorical", argument))


def test_a_literal_off_the_simplex_is_refused_at_the_argument() -> None:
    error = _refused(_draw("Categorical", "[0.25, 0.125, 0.125]"))
    assert error.message == (
        "Categorical probs must be a point of the probability simplex: its "
        "entries sum to 0.5 (exactly 1/2), not one; pass unnormalized weights "
        "as logits, or divide them by their sum"
    )
    assert (error.line, error.column) == (6, 38)


def test_a_sum_with_no_finite_decimal_is_named_as_a_fraction() -> None:
    error = _refused(_draw("Categorical", "[0.5, 0.5, 1]"))
    assert "its entries sum to 2, not one" in error.message


def test_a_negative_entry_is_refused_though_the_sum_is_one() -> None:
    error = _refused(_draw("Categorical", "[-0.2, 0.6, 0.6]"))
    assert error.message == (
        "Categorical probs must be a point of the probability simplex: the "
        "entry -0.2 (exactly -1/5) is negative"
    )


def test_each_row_of_a_literal_matrix_is_a_point() -> None:
    source = (
        "define m() : Real !{{}} =\n"
        "    return weight_value(log_prob(Categorical(probs={}), 0))\n"
    )
    error = _refused(source.format("[[0.5, 0.25, 0.25], [0.1, 0.2, 0.6]]"))
    assert "its entries sum to 0.9 (exactly 9/10)" in error.message
    # Control: with both rows on the simplex the matrix passes the simplex
    # check and is refused only for its rank.
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source.format("[[0.5, 0.25, 0.25], [0.1, 0.2, 0.7]]"))
    assert raised.value.code == "qiec-distribution"


def test_each_row_of_a_drawn_literal_matrix_is_a_point() -> None:
    source = (
        _HEAD
        + "object Pair : FinSet 2\nobject Counts : Real 3\n"
        + "program p : Row -> Counts\n"
        + "    let z <- sample OneHotCategorical(probs={}) [over=Pair]\n"
        + "    return z\n\nexport p\n"
    )
    error = _refused(source.format("[[0.5, 0.25, 0.25], [0.1, 0.2, 0.6]]"))
    assert "its entries sum to 0.9 (exactly 9/10)" in error.message
    # Control: with both rows on the simplex the matrix passes the simplex
    # check and is refused only for its shape against the plate.
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source.format("[[0.5, 0.25, 0.25], [0.1, 0.2, 0.7]]"))
    assert raised.value.code == "qiec-program"


@pytest.mark.parametrize("family", ["Multinomial", "OneHotCategorical"])
def test_every_simplex_parameter_is_checked(family: str) -> None:
    extra = ", total_count=4" if family == "Multinomial" else ""
    loads(_draw(family, "[0.2, 0.3, 0.5]", extra))
    error = _refused(_draw(family, "[0.2, 0.3, 0.4]", extra))
    assert error.message.startswith(f"{family} probs must be a point of the")


def test_a_literal_inside_a_nested_family_is_checked() -> None:
    source = (
        _HEAD
        + "program p : Row -> Class\n"
        + "    let z <- sample Mixture(weights=[0.5, 0.5], components="
        + "[Categorical(probs={}), Categorical(probs=[0.5, 0.25, 0.25])])\n"
        + "    return z\n\nexport p\n"
    )
    loads(source.format("[0.2, 0.3, 0.5]"))
    error = _refused(source.format("[0.2, 0.3, 0.4]"))
    assert error.message.startswith("Categorical probs must be a point of the")


@pytest.mark.parametrize(
    "draw",
    ["k", "Independent(base=k, reinterpreted_batch_ndims=0)"],
    ids=["drawn", "passed-as-a-base"],
)
def test_a_kernel_initializer_is_checked(draw: str) -> None:
    source = (
        _HEAD
        + "object In : Real 2\n"
        + "morphism k : In -> Class ~ Categorical(probs={})\n\n"
        + "program p : In -> Class\n"
        + f"    let z <- sample {draw}\n"
        + "    return z\n\nexport p\n"
    )
    loads(source.format("[0.2, 0.3, 0.5]"))
    error = _refused(source.format("[0.2, 0.3, 0.4]"))
    assert error.line == 6


def test_a_vector_the_program_reads_is_checked_when_it_runs() -> None:
    """Control: a named vector is not a literal, so checking accepts it."""
    loads(
        _HEAD
        + "program p(w : Real[Fin Class]) : Row -> Class\n"
        + "    let z <- sample Categorical(probs=w)\n"
        + "    return z\n\nexport p\n"
    )


def test_a_define_argument_is_checked_at_the_list() -> None:
    source = (
        "define mass() : Real !{{}} =\n"
        "    return exp(weight_value(log_prob(Categorical(probs={}), 0)))\n"
    )
    loads(source.format("[0.5, 0.25, 0.25]"))
    error = _refused(source.format("[0.25, 0.125, 0.125]"))
    assert error.message.startswith(
        "Categorical probs must be a point of the probability simplex: its "
        "entries sum to 0.5 (exactly 1/2), not one"
    )
    assert (error.line, error.column) == (2, 55)
