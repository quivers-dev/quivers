"""``map`` of a function value at any extent.

``map(xs, f)`` with ``f`` a named computation, a ``where``-local, or a
lambda whose body calls one is the pure traversal of ``f`` over the
leading axis of ``xs``. It is checked once, so it applies at a literal
extent, at a static binder, and at an extent the data fix, and the
checked term holds one traversal whatever the extent. The answers are
pinned under ``qvr test``, ``qvr check``, ``load`` and ``loads``, on the
reference machine and on the compiled runtime against an independent
``torch`` oracle; a function that performs an effect is refused, naming
``traverse``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributions as D

from quivers.cli.check import check_file
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import load, loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.module import NamedComputation, QiecModule, _children
from quivers.qiec.serialization import dumps
from quivers.qiec.terms import Traverse
from quivers.testing import run_module

_MAPS = """\
define half(e : Real) : Real !{} =
    return e / 2.0

define halves[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    return map(xs, half)

define rate(e : Real, left : Real, right : Real) : Real !{} =
    return e * left + right

define rates_literal() : Real[Fin 2, Fin 2] !{} =
    let characters = [[0.0, 1.0], [3.0, 4.0]]
    return map(characters - 1.0, row -> map(row, e -> rate(e, 2.0, 5.0)))

define rates_static[a : Nat, b : Nat](m : Real[Fin a, Fin b], left : Real) : Real[Fin a, Fin b] !{} =
    return map(m, row -> map(row, e -> entry(e)))
where
    define entry(e : Real) : Real !{} =
        rate(e, left, 5.0)

define twice[K : Nat](x : Real) : Real !{} =
    return 2.0 * x

define scaled[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    return map(xs, x -> twice[n](x) + 1.0)

define add_at[K : Nat](acc : Real, x : Real) : Real !{} =
    return acc + x

define folded[n : Nat](xs : Real[Fin n]) : Real !{} =
    let total <- fold(xs, 0.0, acc -> x -> add_at[n](acc, x))
    return total

define soft[n : Nat](xs : Real[Fin n]) : Real !{} =
    return logsumexp_over(xs, half)

test "map of a computation at a static extent" =
    expect halves[3]([2.0, 4.0, 6.0]) == [1.0, 2.0, 3.0] exactly

test "a lambda calling a pure computation at a literal extent" =
    expect rates_literal() == [[3.0, 5.0], [9.0, 11.0]] exactly

test "nested maps with a where-local at static extents" =
    expect rates_static[2, 2]([[0.0, 1.0], [2.0, 3.0]], 2.0) == [[5.0, 7.0], [9.0, 11.0]] exactly

test "a static call inside an expression body" =
    expect scaled[2]([1.0, 2.0]) == [3.0, 5.0] exactly

test "fold with a static call" =
    expect folded[3]([1.0, 2.0, 3.0]) == 6.0 exactly

test "logsumexp_over a computation at a static extent" [numbers=float64] =
    expect soft[2]([0.0, 2.0]) == 1.3132616875182228 within 1e-12
"""


def _nodes(term: object, kind: type) -> int:
    """Count the nodes of a kind in a checked term.

    Parameters
    ----------
    term : object
        The term.
    kind : type
        The node class.

    Returns
    -------
    int
        How many nodes of the term are instances of ``kind``.
    """
    pending = [term]
    found = 0
    while pending:
        node = pending.pop()
        if isinstance(node, kind):
            found += 1
        pending.extend(_children(node))
    return found


def _computation(module: QiecModule, name: str) -> NamedComputation:
    """The named computation of a checked module.

    Parameters
    ----------
    module : QiecModule
        The module.
    name : str
        The computation's name.

    Returns
    -------
    NamedComputation
        It.
    """
    return next(item for item in module.computations if item.name == name)


def test_every_entry_point_maps_a_function_value_at_any_extent(
    tmp_path: Path,
) -> None:
    path = tmp_path / "maps.qvr"
    path.write_text(_MAPS, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"] * 6, [
        result.message for result in report.results
    ]
    assert check_file(path) == []
    load(path)
    program = loads(_MAPS)
    value = program.run("halves", (2.0, 4.0, 6.0), static_arguments=("n=3",)).value
    assert isinstance(value, torch.Tensor)
    assert value.tolist() == [1.0, 2.0, 3.0]


def test_a_map_at_a_static_extent_is_one_traversal() -> None:
    module = loads(_MAPS).qiec
    assert module is not None
    assert _nodes(_computation(module, "halves").body, Traverse) == 1
    assert _nodes(_computation(module, "rates_static").body, Traverse) == 2


_RATES = """\
export define character_rate(e : Real, left : Real, right : Real) : Real !{} =
    return e * left + right
"""

_IMPORTING = """\
import rates

define all_rates() : Real[Fin 2, Fin 2] !{} =
    let characters = [[0.0, 1.0], [3.0, 4.0]]
    return map(characters - 1.0, row -> map(row, e -> rates.character_rate(e, 2.0, 5.0)))

test "an imported computation called in a lambda" =
    expect all_rates() == [[3.0, 5.0], [9.0, 11.0]] exactly
"""


def test_a_lambda_calls_an_imported_computation(tmp_path: Path) -> None:
    (tmp_path / "rates.qvr").write_text(_RATES, encoding="utf-8")
    path = tmp_path / "user.qvr"
    path.write_text(_IMPORTING, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"]
    assert check_file(path) == []
    expected = [[3.0, 5.0], [9.0, 11.0]]
    loaded = load(path).run("all_rates").value
    assert isinstance(loaded, torch.Tensor)
    assert loaded.tolist() == expected
    text = loads(_IMPORTING, modules={"rates": _RATES}).run("all_rates").value
    assert isinstance(text, torch.Tensor)
    assert text.tolist() == expected


def test_a_map_of_an_effectful_computation_is_refused_naming_traverse() -> None:
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(
            """\
instance random : Random

define noisy(x : Real) : Real !{random} =
    let u <- perform random.sample[Real](site("u"), Normal(loc=x, scale=1.0))
    return u

define mapped[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{random} =
    return map(xs, noisy)
"""
        )
    assert refused.value.code == "qiec-primitive"
    message = str(refused.value)
    assert "<source>:8:11:" in message
    assert "map applies a function that performs effects (!{random : Random})" in (
        message
    )
    assert "`let ys <- traverse(xs, f)`" in message


_PROGRAM = """\
object Row : FinSet 1

define half(e : Real) : Real !{} =
    return e / 2.0

define halves[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    return map(xs, half)

object Values : Real 1

program p : Row -> Values
    let s <- sample Normal(loc=0.0, scale=1.0)
    let t <- sample Normal(loc=0.0, scale=1.0)
    let h <- halves[2]([s, t])
    let total = h[0] + 3.0 * h[1]
    observe y <- Normal(loc=total, scale=1.0)
    return total
export p
"""

_S, _T, _Y = 0.4, -1.2, 0.5


def _joint(s: float, t: float, y: float) -> float:
    """The program's joint log density, computed with ``torch`` alone.

    Parameters
    ----------
    s, t : float
        The two draws.
    y : float
        The observation.

    Returns
    -------
    float
        ``log N(s; 0, 1) + log N(t; 0, 1) + log N(y; s / 2 + 3 t / 2, 1)``.
    """
    unit = D.Normal(torch.tensor(0.0, dtype=torch.float64), 1.0)
    mean = torch.tensor(s / 2.0 + 3.0 * t / 2.0, dtype=torch.float64)
    return float(
        unit.log_prob(torch.tensor(s, dtype=torch.float64))
        + unit.log_prob(torch.tensor(t, dtype=torch.float64))
        + D.Normal(mean, 1.0).log_prob(torch.tensor(y, dtype=torch.float64))
    )


def test_the_compiled_runtime_and_the_reference_machine_match_the_oracle() -> None:
    program = loads(_PROGRAM)
    model = program.morphism
    assert isinstance(model, MonadicProgram)
    sites = {
        "s": torch.tensor([[_S]]),
        "t": torch.tensor([[_T]]),
        "y": torch.tensor([_Y]),
    }
    joint = model.log_joint(torch.zeros(1, 1), sites)
    assert float(joint[0]) == pytest.approx(_joint(_S, _T, _Y), rel=1e-6)
    run = program.run("p", data={"y": _Y}, sites={"s": _S, "t": _T}, seed=0)
    assert isinstance(run.value, torch.Tensor)
    assert float(run.value) == pytest.approx(_S / 2.0 + 3.0 * _T / 2.0, abs=1e-12)
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(_joint(_S, _T, _Y), rel=1e-12)


_DATA_SIZED = """\
object Row : FinSet 1
object Item : FinSet _

define half(e : Real) : Real !{} =
    return e / 2.0

family Measurement : Type = Real

program q(xs : Real[Fin Item]) : Row -> Measurement
    let h = map(xs, half)
    let total = sum(h)
    return total
export q
"""


def test_a_map_at_an_extent_the_data_fix_stays_one_traversal() -> None:
    sizes = {}
    for count in (10, 300):
        xs = torch.linspace(0.0, 1.0, count, dtype=torch.float64)
        program = loads(_DATA_SIZED, data={"xs": xs})
        module = program.qiec
        assert module is not None
        assert _nodes(_computation(module, "q").body, Traverse) == 1
        sizes[count] = len(dumps(module))
        value = program.run("q", data={"xs": xs}, seed=0).value
        assert isinstance(value, torch.Tensor)
        assert float(value) == pytest.approx(float(xs.sum()) / 2.0, abs=1e-12)
    assert abs(sizes[300] - sizes[10]) < 200
