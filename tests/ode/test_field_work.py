"""What an integrator's stage costs, and the precision its field computes at.

An integrator applies a compiled field at every stage of every step. The
field's precision is fixed when the integrator is given it, so a stage does
the field's own operations: it compares no dtypes and builds no number. A
traced density replays the integrator with that field, outside the run whose
precision it has.
"""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Callable
from types import FrameType
from typing import cast

import pytest
import torch

from quivers.continuous.literal_precision import literal_precision, run_literal_dtype
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.inference.trace import trace
from quivers.qiec import loops
from quivers.qiec.kernel_functions import CapturingFunction, StructureValue

_PROGRAM = """object One : FinSet 1

define path(x0 : Real[Fin 3], ts : Real[Fin {times}], a : Real[Fin 3, Fin 3], u : Real[Fin 3], v : Real[Fin 3], mu : Real) : Real[Fin {times}, Fin 3] !{{}} =
    return {solve}
where
    define field(t : Real, x : Real[Fin 3]) : Real[Fin 3] !{{}} =
        return {field}
    define spread(t : Real, x : Real[Fin 3]) : Real[Fin 3] !{{}} =
        return 0.0 * x + mu

program scored(x0 : Real[Fin 3], ts : Real[Fin {times}], a : Real[Fin 3, Fin 3], u : Real[Fin 3], v : Real[Fin 3], mu : Real, wide : Real) : One -> Real 1
    let states <- path(x0, ts, a, u, v, mu)
    let w <- sample Normal(loc=sum(states[{last}]) * wide, scale=1.0)
    return w

export scored
"""

_RK4 = 'odeint(field, x0, ts, method="rk4", adaptive=false)'
_DOPRI5 = 'odeint(field, x0, ts, method="dopri5", adaptive=true)'

#: Fields, each with the torch functions one stage calls. Python's own
#: operators are not calls.
_FIELDS: dict[str, tuple[str, dict[str, int]]] = {
    "neural mass": (
        "matmul(a, tanh(x)) - x + u * sin(t)",
        {"tanh": 1, "matmul": 1, "sin": 1, "addcmul": 1},
    ),
    "oscillator": ("[x[1], mu * (1.0 - x[0] * x[0]) * x[1] - x[0], x[2]]", {}),
    "hemodynamics": (
        "sigmoid(4.0 * (t - u)) - 0.65 * x - exp(log(x) / 0.32)",
        {"sigmoid": 1, "add": 1, "log": 1, "exp": 1},
    ),
    "relaxation": ("mu * (1.0 - x)", {}),
    "literal table": ("[0.1, 0.2, 0.3] * x", {}),
    "number of a function": ("log(0.3) * x", {"log": 1}),
    "product of literals": ("0.1 * 0.3 * x", {}),
    "literal multiple": ("x - 0.5 * u", {"add": 1}),
    "comprehension": (
        "for i : Fin 3. a[i, 0] * x[i] + mu",
        {"addcmul": 1},
    ),
}


def _program(field: str, times: int, solve: str = _RK4) -> MonadicProgram:
    source = _PROGRAM.format(field=field, times=times, solve=solve, last=times - 1)
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    return program


def _given(times: int, **dtypes: torch.dtype) -> dict[str, torch.Tensor]:
    values = {
        "x0": torch.tensor([0.7, 0.9, 1.1]),
        "ts": torch.linspace(0.0, 1.0, times),
        "a": torch.tensor([[0.1, 0.2, 0.3], [0.3, 0.1, 0.2], [0.7, 0.1, 0.3]]),
        "u": torch.tensor([0.1, 0.3, 0.7]),
        "v": torch.tensor([0.3, 0.6, 0.9]),
        "mu": torch.tensor(0.3),
        "wide": torch.tensor(1.3),
        "w": torch.zeros(1),
    }
    return {
        name: value.to(dtypes.get(name, torch.float64))
        for name, value in values.items()
    }


def _calls(field: str, times: int, grad: bool) -> tuple[Counter[str], Counter[str]]:
    """The calls of a second evaluation, which replays the first.

    Parameters
    ----------
    field : str
        The field.
    times : int
        The number of times.
    grad : bool
        Whether gradients are recorded.

    Returns
    -------
    tuple[Counter[str], Counter[str]]
        The calls the compiled field makes, by name, with its own under
        ``"run"``; and the calls of the compiler's helper functions.
    """
    program, given = _program(field, times), _given(times)
    point = torch.zeros(1, 1, dtype=torch.float64)
    made: Counter[str] = Counter()
    helpers: Counter[str] = Counter()

    def seen(frame: FrameType, event: str, argument: object) -> None:
        code = frame.f_code
        compiled = code.co_filename.startswith("<compiled")
        if event == "c_call" and compiled:
            made[str(getattr(argument, "__name__", argument))] += 1
        elif event == "call" and compiled:
            made["run"] += 1
        elif event == "call" and code.co_filename == loops.__file__:
            helpers[code.co_name] += 1

    with torch.set_grad_enabled(grad):
        program.log_joint(point, dict(given))
        sys.setprofile(seen)
        try:
            program.log_joint(point, dict(given))
        finally:
            sys.setprofile(None)
    return made, helpers


@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("name", _FIELDS)
def test_a_stage_makes_the_calls_of_its_field(name: str, grad: bool) -> None:
    """Ten more steps add forty applications of the field and nothing else."""
    field, expected = _FIELDS[name]
    short, few = _calls(field, 10, grad)
    long, many = _calls(field, 20, grad)
    added = long - short
    stages = added.pop("run", 0)
    # With gradients an integrator may replay a graph of the field instead.
    assert stages == 40 or (grad and stages == 0)
    if stages:
        assert added == {call: 40 * count for call, count in expected.items()}
    # `_stack` joins the entries a field lists, which the field does itself.
    grown = many - few
    grown.pop("_stack", None)
    assert not grown


_PRECISIONS = {
    "wide run": {"x0": 32, "ts": 32, "a": 32, "u": 32, "v": 32, "mu": 32},
    "narrow parameters": {"u": 32, "v": 32},
    "narrow state": {"x0": 32, "ts": 32},
    "one": {},
}


@pytest.mark.parametrize("solve", [_RK4, _DOPRI5])
@pytest.mark.parametrize("mix", _PRECISIONS)
@pytest.mark.parametrize(
    "field",
    [
        "log(0.3) * x",
        "[0.1, 0.2, 0.3] * x",
        "0.1 * 0.3 * x",
        "x + u * v",
        "matmul(a, x) - 0.1 * u",
        "for i : Fin 3. u[i] * v[i] * mu + x[i]",
    ],
)
def test_a_replay_has_the_value_of_the_first_call(
    field: str, mix: str, solve: str
) -> None:
    """A density keeps its value, which is that of the reference machine."""
    program = _program(field, 6, solve)
    dtypes = {name: torch.float32 for name in _PRECISIONS[mix]}
    given = _given(6, **dtypes)
    point = torch.zeros(1, 1, dtype=torch.float64)
    first, second, third = (program.log_joint(point, dict(given)) for _ in range(3))
    machine = trace(program, point, given).log_joint
    assert machine is not None
    assert first.dtype == second.dtype == machine.dtype
    assert torch.equal(first, second)
    assert torch.equal(second, third)
    unit = 4 * torch.finfo(first.dtype).eps * max(1.0, abs(float(first)))
    assert abs(float(first) - float(machine)) <= unit


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    ("field", "written"),
    [
        ("log(0.3) * x", lambda n, x: torch.log(n(0.3)) * x),
        ("[0.1, 0.2, 0.3] * x", lambda n, x: n([0.1, 0.2, 0.3]) * x),
        ("0.1 * 0.3 * x", lambda n, x: n(0.1) * n(0.3) * x),
    ],
)
def test_a_field_reads_its_numbers_at_the_precision_of_the_run(
    field: str,
    written: Callable[[Callable[..., torch.Tensor], torch.Tensor], torch.Tensor],
    dtype: torch.dtype,
) -> None:
    """The density is that of the same steps written in torch."""

    def number(value: float | list[float]) -> torch.Tensor:
        return torch.tensor(value, dtype=dtype)

    given = _given(6, **{name: dtype for name in _given(6)})
    state, times = given["x0"], given["ts"]
    for step in times.diff():
        k1 = written(number, state)
        k2 = written(number, state + step / 2 * k1)
        k3 = written(number, state + step / 2 * k2)
        k4 = written(number, state + step * k3)
        state = state + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    law = torch.distributions.Normal(state.sum() * given["wide"], 1.0)
    expected = law.log_prob(given["w"])
    program = _program(field, 6)
    for _ in range(2):
        actual = program.log_joint(torch.zeros(1, 1, dtype=dtype), dict(given))
        assert actual.dtype == dtype
        assert torch.allclose(
            actual, expected, rtol=16 * torch.finfo(dtype).eps, atol=0.0
        )


def test_a_form_built_for_inference_can_be_differentiated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The numbers of a field's form outlive the evaluation that built them."""
    asked: list[loops.FixedForms] = []
    build = loops.FixedForms.__call__

    def kept(
        forms: loops.FixedForms, precision: torch.dtype, uniform: bool
    ) -> Callable[..., object]:
        asked.append(forms)
        return build(forms, precision, uniform)

    monkeypatch.setattr(loops.FixedForms, "__call__", kept)
    program, given = _program("[0.1, 0.2, 0.3] * x", 6), _given(6)
    program.log_joint(torch.zeros(1, 1, dtype=torch.float64), dict(given))
    with torch.inference_mode():
        field = build(asked[0], torch.float64, True)
    state = given["x0"].clone().requires_grad_()
    change = field((torch.tensor(0.0), state))
    assert isinstance(change, torch.Tensor)
    (slope,) = torch.autograd.grad(change.sum(), state)
    assert torch.equal(slope, torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64))


def test_a_function_of_the_host_keeps_the_precision_of_its_run() -> None:
    """A function with no compiled form is applied at the run's precision."""

    def literal(
        held: tuple[torch.Tensor, ...], argument: StructureValue
    ) -> StructureValue:
        return torch.tensor(0.1, dtype=run_literal_dtype())

    assert torch.get_default_dtype() == torch.float64
    with literal_precision(torch.float32):
        function = CapturingFunction(body=literal, held=()).kernel_function()
    value = cast(torch.Tensor, function(torch.zeros(()), ()))
    assert value.dtype == torch.float32
