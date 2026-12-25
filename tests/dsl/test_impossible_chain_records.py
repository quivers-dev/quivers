"""A marginalized chain gives an impossible record probability zero.

The forward algorithm normalizes each position's filter by the position's
evidence. A position no state can produce has evidence minus infinity, so
the record's log weight is minus infinity wherever that position falls,
not only at the last one.
"""

from __future__ import annotations

import pytest

from quivers.testing import run_module

_CHAIN = """\
object Symbol : FinSet 2
object State : FinSet 2
object Tick : Real 1

handler weigh[A : Type] for Score : A -> A * Real with (total : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return (x, total)
    add(w : LogWeight) resumes 1 =>
        resume() with (total + weight_value(w))

program cell(symbol, previous) : Symbol * State -> State
    marginalize z : State <- Categorical(probs=transition[previous])
        observe symbol <- Categorical(probs=emission[z])
    return z

define chain = scan(cell, init=start)

program law(start : Real[Fin 2], transition : Real[Fin 2, Fin 2], emission : Real[Fin 2, Fin 2]) : Symbol -> Tick
    let path <- apply chain [start, transition, emission]
    let total = 0.0
    return total

define staying_weight(symbols : (Fin 2)[Fin 3]) : Real * Real !{} =
    handle score with weigh[Real](0.0) in
        law(symbols, [1.0, 0.0], [[1.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]])

define staying(symbols : (Fin 2)[Fin 3]) : Real !{} =
    let run <- staying_weight(symbols)
    return exp(run[1])

define mixing_weight(symbols : (Fin 2)[Fin 3]) : Real * Real !{} =
    handle score with weigh[Real](0.0) in
        law(symbols, [0.5, 0.5], [[0.5, 0.5], [0.5, 0.5]], [[1.0, 0.0], [0.0, 1.0]])

define mixing(symbols : (Fin 2)[Fin 3]) : Real !{} =
    let run <- mixing_weight(symbols)
    return exp(run[1])

test "a possible record keeps its probability" [numbers=float64] =
    expect staying([0, 0, 0]) == 1.0 within 1e-12
    expect mixing([1, 0, 1]) == 0.125 within 1e-12

test "impossible at the first position" [numbers=float64] =
    expect staying([1, 0, 0]) == 0.0 within 1e-12

test "impossible at the middle position" [numbers=float64] =
    expect staying([0, 1, 0]) == 0.0 within 1e-12

test "impossible at the last position" [numbers=float64] =
    expect staying([0, 0, 1]) == 0.0 within 1e-12
"""


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Run the chain module's tests once.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        The temporary directory factory.

    Returns
    -------
    dict[str, str]
        Each test's status, with its failure detail when it did not pass.
    """
    root = tmp_path_factory.mktemp("chain")
    path = root / "impossible_chain.qvr"
    path.write_text(_CHAIN)
    report = run_module(path, roots=(root,))
    assert not report.error, report.error
    return {
        result.name: result.status
        if result.status == "passed"
        else f"{result.status}: {result.detail}"
        for result in report.results
    }


@pytest.mark.parametrize(
    "name",
    [
        "a possible record keeps its probability",
        "impossible at the first position",
        "impossible at the middle position",
        "impossible at the last position",
    ],
)
def test_a_chain_record_has_its_probability(results: dict[str, str], name: str) -> None:
    assert results[name] == "passed"
