"""Comprehensions and kernel functions on the compiled runtime are compiled torch code.

A ``map`` over a tensor and a matrix product inside a function value are
comprehensions in the checked term. The compiled runtime compiles them
through `quivers.qiec.loops.compile_value`, as it compiles a loop's step:
a comprehension is batched over its axis, a sum of products is a
contraction, and a selection by the comprehension's index is a view. The
torch operations a run dispatches are counted, and each log joint is held
to the same computation written in torch at float64.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pytest
import torch
from torch.distributions import Normal
from torch.utils._python_dispatch import TorchDispatchMode

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.effects.joint_plan import JointPlan, compiled_joint
from quivers.modeling import Model
from quivers.qiec.loops import compiled_type
from quivers.qiec.types import BOOL, REAL

_ROWS = 6
_STATE = 4
_RUN = torch.zeros(1, 1)

_ROWS_SOURCE = f"""
object Time : FinSet {_ROWS}
object One : FinSet 1

program rows(path : Real[Fin Time, Fin {_STATE}]) : One -> Real 1
    let level = map(path, row -> row[0])
    let w <- sample Normal(loc=0.0, scale=1.0)
    observe y : Time <- Normal(loc=level, scale=0.5)
    return w

export rows
"""

_FIELD_SOURCE = f"""
object Time : FinSet {_ROWS}
object One : FinSet 1

define trajectory(a : Real[Fin {_STATE}, Fin {_STATE}], c : Real[Fin {_STATE}], ts : Real[Fin {_ROWS}], x0 : Real[Fin {_STATE}]) : Real[Fin {_ROWS}, Fin {_STATE}] !{{}} =
    return odeint(drift, x0, ts, method="rk4", adaptive=false)
where
    define drift(t : Real, x : Real[Fin {_STATE}]) : Real[Fin {_STATE}] !{{}} =
        return matmul(a, tanh(x)) - x + c * sin(t)

program field(a : Real[Fin {_STATE}, Fin {_STATE}], c : Real[Fin {_STATE}], ts : Real[Fin Time], x0 : Real[Fin {_STATE}]) : One -> Real 1
    let path <- trajectory(a, c, ts, x0)
    let level = map(path, row -> row[0])
    let w <- sample Normal(loc=0.0, scale=1.0)
    observe y : Time <- Normal(loc=level, scale=0.5)
    return w

export field
"""


class _Counter(TorchDispatchMode):
    """Count the aten operations a run dispatches, by name."""

    def __init__(self) -> None:
        super().__init__()
        self.names: list[str] = []

    def __torch_dispatch__(
        self,
        func: torch._ops.OpOverload,
        types: Sequence[type],
        args: tuple[object, ...] = (),
        kwargs: Mapping[str, object] | None = None,
    ) -> object:
        self.names.append(str(func.overloadpacket.__name__))
        return func(*args, **(kwargs or {}))


def _inputs() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(_ROWS)
    return {
        "a": 0.4
        * torch.randn(_STATE, _STATE, generator=generator, dtype=torch.float64),
        "c": torch.randn(_STATE, generator=generator, dtype=torch.float64),
        "ts": torch.linspace(0.0, 1.0, _ROWS, dtype=torch.float64),
        "x0": torch.randn(_STATE, generator=generator, dtype=torch.float64),
        "path": torch.randn(_ROWS, _STATE, generator=generator, dtype=torch.float64),
        "w": torch.zeros(1, dtype=torch.float64),
        "y": torch.randn(_ROWS, generator=generator, dtype=torch.float64),
    }


def _program(source: str) -> MonadicProgram:
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    return program


def _counted(
    program: MonadicProgram, values: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, list[str]]:
    """The log joint of fresh copies of the values, and the operations it ran.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    values : dict[str, torch.Tensor]
        The values.

    Returns
    -------
    tuple[torch.Tensor, list[str]]
        The log joint and the names of the aten operations dispatched.
    """
    counter = _Counter()
    fresh = {name: tensor.clone() for name, tensor in values.items()}
    with torch.no_grad(), counter:
        value = program.log_joint(_RUN, fresh)
    return value.reshape(()), counter.names


def _joint(level: torch.Tensor, values: Mapping[str, torch.Tensor]) -> torch.Tensor:
    one = torch.tensor(1.0, dtype=torch.float64)
    return (
        Normal(0.0 * one, one).log_prob(values["w"]).sum()
        + Normal(level, 0.5 * one).log_prob(values["y"]).sum()
    )


def test_numbers_tensors_and_products_are_compiled_types() -> None:
    assert compiled_type(REAL)
    assert compiled_type(BOOL)


def test_a_map_selecting_a_column_is_one_view() -> None:
    program = _program(_ROWS_SOURCE)
    values = _inputs()
    assert isinstance(compiled_joint(program, _RUN, dict(values)), JointPlan)
    value, names = _counted(program, values)
    torch.testing.assert_close(
        value, _joint(values["path"][:, 0], values), rtol=0.0, atol=1e-12
    )
    # The column is one selection: no per-row split, index, or stack.
    assert names.count("select") <= 1
    assert "unbind" not in names and "split" not in names
    assert "stack" not in names


def test_a_matrix_product_in_a_function_is_one_matmul_per_call() -> None:
    program = _program(_FIELD_SOURCE)
    # The program computes its path, so the values bind no ``path``.
    values = {name: tensor for name, tensor in _inputs().items() if name != "path"}
    assert isinstance(compiled_joint(program, _RUN, dict(values)), JointPlan)
    value, names = _counted(program, values)
    steps = _ROWS - 1
    # Four calls of the field per classical Runge-Kutta step, one matrix
    # product each, and no products or stacks of single entries.
    assert names.count("mv") + names.count("mm") == 4 * steps
    assert names.count("stack") <= 1
    a, c, ts = values["a"], values["c"], values["ts"]

    def drift(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return a @ torch.tanh(x) - x + c * torch.sin(t)

    state, levels = values["x0"], [values["x0"][0]]
    for k in range(steps):
        t, h = ts[k], ts[k + 1] - ts[k]
        k1 = drift(t, state)
        k2 = drift(t + 0.5 * h, state + 0.5 * h * k1)
        k3 = drift(t + 0.5 * h, state + 0.5 * h * k2)
        k4 = drift(t + h, state + h * k3)
        state = state + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        levels.append(state[0])
    torch.testing.assert_close(
        value, _joint(torch.stack(levels), values), rtol=0.0, atol=1e-12
    )


_TEMPLATE_SOURCE = """
object Group : FinSet 3
object Obs : FinSet 3

object Values : Real 1

program part[G : FinSet](tau : Real) : Obs -> Values
    let effect : G <- sample Normal(loc=0.0, scale=tau)
    let doubled = map(effect, e -> 2.0 * e)
    let shifted = doubled[1] - effect[0]
    return shifted

program prog : Obs -> Values
    let a <- program part[Group](0.5)
    observe y : Obs <- Normal(loc=a, scale=1.0)
    return a

export prog
"""

_SIZED_SOURCE = """object Out : Real 1
program regression[n : Nat](x : Real[Fin n], y : Real[Fin n]) : n -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = map(x, v -> b * v + 1.0)
    observe y : n <- Normal(loc=mu, scale=1.0)
    return b
export regression
"""


def test_a_map_over_an_object_a_template_takes_reads_its_extent_at_run_time() -> None:
    program = _program(_TEMPLATE_SOURCE)
    effect = torch.tensor([0.3, -0.2, 0.7], dtype=torch.float64)
    # The template's draw is named under the step that runs it.
    values = {
        "a$effect": effect,
        "y": torch.tensor([0.1, 0.2, -0.4], dtype=torch.float64),
    }
    assert isinstance(compiled_joint(program, _RUN, dict(values)), JointPlan)
    value = program.log_joint(_RUN, dict(values)).reshape(())
    one = torch.tensor(1.0, dtype=torch.float64)
    shifted = 2.0 * effect[1] - effect[0]
    expected = (
        Normal(0.0 * one, 0.5 * one).log_prob(effect).sum()
        + Normal(shifted, one).log_prob(values["y"]).sum()
    )
    torch.testing.assert_close(value, expected, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("size", [1, 4, 9])
def test_a_map_over_data_of_any_size_is_compiled(size: int) -> None:
    data = {
        "x": torch.linspace(0.5, 1.5, size, dtype=torch.float64),
        "y": torch.linspace(-0.5, 0.5, size, dtype=torch.float64),
    }
    bound = Model(_SIZED_SOURCE).bind(data)
    b = torch.tensor([0.25], dtype=torch.float64)
    density = bound.trace({"b": b}).log_joint.sum()
    one = torch.tensor(1.0, dtype=torch.float64)
    expected = (
        Normal(0.0 * one, one).log_prob(b).sum()
        + Normal(b * data["x"] + 1.0, one).log_prob(data["y"]).sum()
    )
    torch.testing.assert_close(density, expected, rtol=0.0, atol=1e-12)


_RECORDS_SOURCE = """
record Pt {x : Real[Fin 2], y : Real}
object Obs : FinSet 3

object Values : Real 1

program prog(xs : Real[Fin 3], m : Real[Fin 2, Fin 2]) : Obs -> Values
    let w <- sample Normal(loc=0.0, scale=1.0)
    let ps = map(xs, v -> {x = [m[0, 0] * v + m[0, 1] * w, m[1, 0] * v + m[1, 1] * w], y = v + w})
    let mu = map(ps, p -> p.x[0] * p.y + p.x[1])
    observe y : Obs <- Normal(loc=mu, scale=1.0)
    return w

export prog
"""

_SIZED_RECORDS_SOURCE = """record Pt {a : Real, b : Real}
object Out : Real 1
program regression[n : Nat](x : Real[Fin n], y : Real[Fin n]) : n -> Out
    let s <- sample Normal(loc=0.0, scale=1.0)
    let ps = map(x, v -> {a = s * v, b = v * v})
    let mu = map(ps, p -> p.a + p.b)
    observe y : n <- Normal(loc=mu, scale=1.0)
    return s
export regression
"""


def test_a_map_of_records_is_compiled_field_by_field() -> None:
    program = _program(_RECORDS_SOURCE)
    xs = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
    m = torch.tensor([[1.0, 0.5], [-0.3, 2.0]], dtype=torch.float64)
    w = torch.tensor(0.7, dtype=torch.float64)
    values = {
        "xs": xs,
        "m": m,
        "w": w,
        "y": torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64),
    }
    assert isinstance(compiled_joint(program, _RUN, dict(values)), JointPlan)
    value = program.log_joint(_RUN, dict(values)).reshape(())
    point = torch.stack([m @ torch.stack([v, w]) for v in xs])
    mu = point[:, 0] * (xs + w) + point[:, 1]
    one = torch.tensor(1.0, dtype=torch.float64)
    expected = (
        Normal(0.0 * one, one).log_prob(w) + Normal(mu, one).log_prob(values["y"]).sum()
    )
    torch.testing.assert_close(value, expected, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("size", [1, 5])
def test_a_map_of_records_over_data_of_any_size_is_compiled(size: int) -> None:
    data = {
        "x": torch.linspace(0.5, 1.5, size, dtype=torch.float64),
        "y": torch.linspace(-0.5, 0.5, size, dtype=torch.float64),
    }
    bound = Model(_SIZED_RECORDS_SOURCE).bind(data)
    s = torch.tensor([0.25], dtype=torch.float64)
    density = bound.trace({"s": s}).log_joint.sum()
    one = torch.tensor(1.0, dtype=torch.float64)
    mu = s * data["x"] + data["x"] ** 2
    expected = (
        Normal(0.0 * one, one).log_prob(s).sum()
        + Normal(mu, one).log_prob(data["y"]).sum()
    )
    torch.testing.assert_close(density, expected, rtol=0.0, atol=1e-12)
