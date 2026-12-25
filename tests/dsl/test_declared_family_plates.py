"""An axis annotation on a declared family with a fixed event is its plate.

A declared family whose value type fixes its event, `Real[Fin 2]`, draws a
variate of that shape whatever its arguments. An observation annotated with
an axis, `observe rows : Participant <- Evidence(model=code)`, therefore
scores one variate per participant, and each parameter is read one entry per
participant, as a built-in family's batched parameter is. A family whose
event extents a binder sets keeps the annotation as its event axis.

The expected values are computed by hand: each participant's latent model
`z` has the prior `[0.75, 0.25]` and the evidence row's entry at `z` is the
log density, so a participant with row `[log a, log b]` contributes
`log(0.75 a + 0.25 b)`.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from quivers.testing import run_module

_PREAMBLE = """\
object Model : FinSet 2

handler weigh[A : Type] for Score : A -> A * Real with (total : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return (x, total)
    add(w : LogWeight) resumes 1 =>
        resume() with (total + weight_value(w))

distribution Evidence(model : Real) : Real[Fin 2]
    define log_density(row : Real[Fin 2]) : Real !{} =
        return row[int(model)]
"""

_LITERAL = """
object Participant : FinSet {N}

object Values : Real 1

program frequencies(log_frequency : Real[Fin 2], log_evidence : Real[Fin {N}, Fin 2]) : Participant -> Values
    marginalize z : Model <- Categorical(logits=log_frequency) [over=Participant, reduction=logsumexp]
        let code = real(int(z))
        observe log_evidence : Participant <- Evidence(model=code)
    return log_frequency

define frequency_run() : Real[Fin 2] * Real !{} =
    handle score with weigh[Real[Fin 2]](0.0) in
        frequencies([log(3.0), 0.0], {ROWS})

define total() : Real !{} =
    let run <- frequency_run()
    return run[1]

test "grouped" [numbers=float64] =
    expect total() == {EXPECTED} within 1e-12
"""

_STATIC = """
object Values : Real 1

program frequencies[Participant : Nat](log_frequency : Real[Fin 2], log_evidence : Real[Fin Participant, Fin 2]) : Participant -> Values
    marginalize z : Model <- Categorical(logits=log_frequency) [over=Participant, reduction=logsumexp]
        let code = real(int(z))
        observe log_evidence : Participant <- Evidence(model=code)
    return log_frequency

define frequency_run() : Real[Fin 2] * Real !{} =
    handle score with weigh[Real[Fin 2]](0.0) in
        frequencies({ROWS_ARGS})

define total() : Real !{} =
    let run <- frequency_run()
    return run[1]

test "grouped" [numbers=float64] =
    expect total() == {EXPECTED} within 1e-12
"""

_ROWS = [(0.8, 0.2), (0.1, 0.7), (0.5, 0.5)]


def _rows(count: int) -> str:
    """The evidence rows of the first participants, as a QVR literal.

    Parameters
    ----------
    count : int
        How many participants.

    Returns
    -------
    str
        The literal.
    """
    return "[" + ", ".join(f"[log({a}), log({b})]" for a, b in _ROWS[:count]) + "]"


def _expected(count: int) -> str:
    """The log marginal of the first participants, computed by hand.

    Parameters
    ----------
    count : int
        How many participants.

    Returns
    -------
    str
        The value as a literal.
    """
    return repr(math.fsum(math.log(0.75 * a + 0.25 * b) for a, b in _ROWS[:count]))


def _passes(source: str, tmp_path: Path) -> list[tuple[str, str]]:
    """Run a module's tests.

    Parameters
    ----------
    source : str
        The module.
    tmp_path : Path
        Where to write it.

    Returns
    -------
    list[tuple[str, str]]
        Each test's name and status; an error loading the module fails.
    """
    path = tmp_path / "main.qvr"
    path.write_text(source)
    report = run_module(path, roots=(tmp_path,))
    assert not report.error, report.error
    return [(result.name, result.status) for result in report.results]


@pytest.mark.parametrize("count", [2, 3], ids=["plate-as-wide-as-event", "wider"])
def test_an_annotated_observation_of_a_fixed_event_family_is_plated(
    count: int, tmp_path: Path
) -> None:
    source = _PREAMBLE + _LITERAL.replace("{N}", str(count)).replace(
        "{ROWS}", _rows(count)
    ).replace("{EXPECTED}", _expected(count))
    assert _passes(source, tmp_path) == [("grouped", "passed")]


def test_the_plate_may_be_a_static_extent(tmp_path: Path) -> None:
    source = _PREAMBLE + _STATIC.replace(
        "{ROWS_ARGS}", f"[log(3.0), 0.0], {_rows(3)}"
    ).replace("{EXPECTED}", _expected(3))
    assert _passes(source, tmp_path) == [("grouped", "passed")]


def test_a_wrong_expected_value_fails(tmp_path: Path) -> None:
    source = _PREAMBLE + _LITERAL.replace("{N}", "3").replace(
        "{ROWS}", _rows(3)
    ).replace("{EXPECTED}", _expected(2))
    assert _passes(source, tmp_path) == [("grouped", "failed")]


_BINDER_SIZED = """\
object Trial : FinSet 1
object Item : FinSet 3

handler weigh[A : Type] for Score : A -> A * Real with (total : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return (x, total)
    add(w : LogWeight) resumes 1 =>
        resume() with (total + weight_value(w))

distribution Spread[n : Nat](loc : Real[Fin n]) : Real[Fin n]
    define log_density(row : Real[Fin n]) : Real !{} =
        return -0.5 * sum((row - loc) * (row - loc))

object Values : Real 1

program spread(loc : Real[Fin 3], y : Real[Fin 3]) : Trial -> Values
    observe y : Item <- Spread(loc=loc)
    return y

define run() : Real[Fin 3] * Real !{} =
    handle score with weigh[Real[Fin 3]](0.0) in
        spread([0.0, 1.0, 2.0], [1.0, 1.0, 1.0])

define total() : Real !{} =
    let result <- run()
    return result[1]

test "one variate over the annotated axis" [numbers=float64] =
    expect total() == -1.0 within 1e-12
"""


def test_a_binder_sized_family_takes_the_annotation_as_its_event(
    tmp_path: Path,
) -> None:
    assert _passes(_BINDER_SIZED, tmp_path) == [
        ("one variate over the annotated axis", "passed")
    ]
