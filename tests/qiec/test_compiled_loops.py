"""Compiled folds and scans agree with the reference machine.

`quivers.qiec.loops.compile_loop` translates a checked loop into a Python
function of torch calls, and `quivers.qiec.recurrences` runs a loop whose
step is affine (or linear in the log semiring) as a blocked scan. Each test
here holds the compiled form to the machine's evaluation of the same term:
values on random inputs, gradients against the sequential loop, the
recurrence families that are recognized and the steps that are not, and the
routing of programs whose loops apply function values onto the compiled
plan.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

import quivers.qiec.recurrences as recurrences
from quivers.dsl import loads
from quivers.effects.interpreter import REFERENCE_EVALUATOR
from quivers.effects.joint_plan import JointPlan, compiled_joint
from quivers.qiec import invoke_entry
from quivers.qiec.loops import compile_loop
from quivers.continuous.programs import MonadicProgram
from quivers.qiec.recurrences import RecurrenceKind, blocked_scan, recurrence_kind
from quivers.qiec.module import QiecModule
from quivers.qiec.terms import IndexFold, IndexScan, Return

STEPS = 37

SOURCE = f"""
export define affine(a : Real, us : Real[Fin {STEPS}]) : Real !{{}} =
    return fold(us, 0.0, x -> u -> a * x + u)

export define affine_path(a : Real, us : Real[Fin {STEPS}]) : Real[Fin {STEPS}] !{{}} =
    return scan(us, 0.0, x -> u -> a * x + u)

export define diagonal(a : Real[Fin 3], x0 : Real[Fin 3], us : Real[Fin {STEPS}, Fin 3]) : Real[Fin {STEPS}, Fin 3] !{{}} =
    return scan(us, x0, x -> u -> a * x - u / 2.0)

export define dense(a : Real[Fin 3, Fin 3], x0 : Real[Fin 3], us : Real[Fin {STEPS}, Fin 3]) : Real[Fin {STEPS}, Fin 3] !{{}} =
    return scan(us, x0, x -> u -> matmul(a, x) + 0.5 * u)

export define dense_last(a : Real[Fin 3, Fin 3], x0 : Real[Fin 3], us : Real[Fin {STEPS}, Fin 3]) : Real[Fin 3] !{{}} =
    return fold(us, x0, x -> u -> matmul(a, x) + 0.5 * u)

export define forward(start : Real[Fin 4], transition : Real[Fin 4, Fin 4], emissions : Real[Fin {STEPS}, Fin 4]) : Real[Fin 4] !{{}} =
    return fold(emissions, start, message -> emission -> map(transition, column -> logsumexp(message + column)) + emission)

export define forward_path(start : Real[Fin 4], transition : Real[Fin 4, Fin 4], emissions : Real[Fin {STEPS}, Fin 4]) : Real[Fin {STEPS}, Fin 4] !{{}} =
    return scan(emissions, start, message -> emission -> map(transition, column -> logsumexp(message + column)) + emission)

export define smooth(x0 : Real[Fin 3], ts : Real[Fin {STEPS}]) : Real[Fin {STEPS}, Fin 3] !{{}} =
    return scan(ts, x0, x -> t -> x + 0.1 * (tanh(x) * t - exp(-1.0 * x * x)))

export define square(x0 : Real[Fin 3], ts : Real[Fin {STEPS}]) : Real[Fin 3] !{{}} =
    return fold(ts, x0, x -> t -> x * x * t)

export define doubled(x0 : Real[Fin 3], ts : Real[Fin {STEPS}]) : Real[Fin 3] !{{}} =
    return fold(ts, x0, x -> t -> map(x, y -> logsumexp(x + x)))
"""

#: The family each loop's step is recognized in; ``None`` for a step in none.
KINDS: dict[str, RecurrenceKind | None] = {
    "affine": "diagonal",
    "affine_path": "diagonal",
    "diagonal": "diagonal",
    "dense": "dense",
    "dense_last": "dense",
    "forward": "log",
    "forward_path": "log",
    "smooth": None,
    "square": None,
    "doubled": None,
}

type Arguments = tuple[torch.Tensor, ...]


def _arguments(name: str, generator: torch.Generator) -> Arguments:
    """Random arguments for one of the computations.

    Parameters
    ----------
    name : str
        The computation.
    generator : torch.Generator
        The source of randomness.

    Returns
    -------
    Arguments
        Its arguments, in float64.
    """

    def normal(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, dtype=torch.float64)

    def scalar() -> torch.Tensor:
        return 0.5 + 0.45 * torch.rand((), generator=generator, dtype=torch.float64)

    makers: dict[str, Callable[[], Arguments]] = {
        "affine": lambda: (scalar(), normal(STEPS)),
        "affine_path": lambda: (scalar(), normal(STEPS)),
        "diagonal": lambda: (0.5 * normal(3), normal(3), normal(STEPS, 3)),
        "dense": lambda: (0.3 * normal(3, 3), normal(3), normal(STEPS, 3)),
        "dense_last": lambda: (0.3 * normal(3, 3), normal(3), normal(STEPS, 3)),
        "forward": lambda: (
            torch.log_softmax(normal(4), -1),
            torch.log_softmax(normal(4, 4), -1),
            normal(STEPS, 4),
        ),
        "forward_path": lambda: (
            torch.log_softmax(normal(4), -1),
            torch.log_softmax(normal(4, 4), -1),
            normal(STEPS, 4),
        ),
        "smooth": lambda: (normal(3), normal(STEPS)),
        "square": lambda: (0.1 * normal(3), 0.1 * normal(STEPS)),
        "doubled": lambda: (normal(3), normal(STEPS)),
    }
    return makers[name]()


def _module(source: str) -> QiecModule:
    """The checked module of some source.

    Parameters
    ----------
    source : str
        The QVR source.

    Returns
    -------
    QiecModule
        Its QIEC module.
    """
    module = loads(source).qiec
    assert module is not None
    return module


@pytest.fixture(scope="module")
def module() -> QiecModule:
    """The checked module of the computations.

    Returns
    -------
    QiecModule
        The QIEC module.
    """
    return _module(SOURCE)


def _loop(module: QiecModule, name: str) -> IndexFold | IndexScan:
    """The loop a computation returns.

    Parameters
    ----------
    module : QiecModule
        The module.
    name : str
        The computation.

    Returns
    -------
    IndexFold | IndexScan
        Its loop.
    """
    (computation,) = (c for c in module.computations if c.name == name)
    assert isinstance(computation.body, Return)
    loop = computation.body.value
    assert isinstance(loop, IndexFold | IndexScan)
    return loop


def _run(
    module: QiecModule, name: str, arguments: Arguments, scan: bool
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Run a computation's compiled loop, by the sequential loop or a scan.

    Parameters
    ----------
    module : QiecModule
        The module.
    name : str
        The computation.
    arguments : Arguments
        Its arguments.
    scan : bool
        Whether the cost model always prefers the blocked scan (true) or
        never does (false).

    Returns
    -------
    tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]
        The result, the arguments it was differentiated at, and the
        gradient of the result's sum with respect to them.
    """
    loop = _loop(module, name)
    compiled = compile_loop(loop)
    (computation,) = (c for c in module.computations if c.name == name)
    named = dict(zip((p.name for p in computation.parameters), arguments, strict=True))
    values = tuple(named[free].clone().requires_grad_(True) for free in compiled.free)
    saved = recurrences.CALL_SECONDS
    recurrences.CALL_SECONDS = 1.0 if scan else 0.0
    try:
        result = compiled(int(loop.extent.value), *values)
    finally:
        recurrences.CALL_SECONDS = saved
    gradients = torch.autograd.grad(result.sum(), values)
    return result, values, gradients


@pytest.mark.parametrize("name", sorted(KINDS))
def test_a_step_is_recognized_in_its_family(module: QiecModule, name: str) -> None:
    loop = _loop(module, name)
    assert recurrence_kind(loop.body, loop.binders[0]) == KINDS[name]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("name", sorted(KINDS))
@pytest.mark.parametrize("scan", [False, True], ids=["sequential", "scan"])
def test_a_compiled_loop_agrees_with_the_machine(
    module: QiecModule, name: str, seed: int, scan: bool
) -> None:
    arguments = _arguments(name, torch.Generator().manual_seed(seed))
    expected = invoke_entry(module, name, arguments).value
    got, _, _ = _run(module, name, arguments, scan)
    assert got.dtype == torch.float64
    torch.testing.assert_close(got.detach(), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", sorted(KINDS))
def test_a_scan_differentiates_as_the_sequential_loop(
    module: QiecModule, name: str
) -> None:
    arguments = _arguments(name, torch.Generator().manual_seed(7))
    _, _, sequential = _run(module, name, arguments, scan=False)
    _, _, scanned = _run(module, name, arguments, scan=True)
    for left, right in zip(sequential, scanned, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-11, atol=1e-12)


def test_only_a_recognized_step_runs_as_a_scan(module: QiecModule) -> None:
    for name, kind in KINDS.items():
        source = compile_loop(_loop(module, name)).source
        assert ("_scan_pays(" in source) == (kind is not None), name


FAMILIES: tuple[RecurrenceKind, ...] = ("diagonal", "dense", "log")


@pytest.mark.parametrize("kind", FAMILIES)
@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 16, 17, 50])
def test_a_blocked_scan_composes_every_prefix(kind: RecurrenceKind, count: int) -> None:
    generator = torch.Generator().manual_seed(count)
    size = 3
    if kind == "diagonal":
        maps = (
            torch.randn(count, size, generator=generator, dtype=torch.float64),
            torch.randn(count, size, generator=generator, dtype=torch.float64),
        )
    else:
        maps = (
            torch.randn(count, size, size, generator=generator, dtype=torch.float64),
            torch.randn(count, size, generator=generator, dtype=torch.float64),
        )
    initial = torch.randn(size, generator=generator, dtype=torch.float64)
    state = initial
    states = []
    for a, c in zip(*maps, strict=True):
        if kind == "diagonal":
            state = a * state + c
        elif kind == "dense":
            state = a @ state + c
        else:
            state = torch.logsumexp(a + state, -1)
        states.append(state)
    path = blocked_scan(kind, maps, initial, collect=True)
    last = blocked_scan(kind, maps, initial, collect=False)
    torch.testing.assert_close(path, torch.stack(states), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(last, states[-1], rtol=1e-12, atol=1e-12)


def test_an_empty_loop_returns_its_initial_state(module: QiecModule) -> None:
    loop = _loop(module, "dense_last")
    compiled = compile_loop(loop)
    arguments: dict[str, torch.Tensor] = dict(
        zip(
            ("a", "x0", "us"),
            _arguments("dense_last", torch.Generator().manual_seed(0)),
        )
    )
    got = compiled(0, *(arguments[name] for name in compiled.free))
    torch.testing.assert_close(got, arguments["x0"], rtol=0.0, atol=0.0)


def test_a_loop_over_too_few_rows_is_refused(module: QiecModule) -> None:
    loop = _loop(module, "affine")
    compiled = compile_loop(loop)
    a, us = _arguments("affine", torch.Generator().manual_seed(0))
    with pytest.raises(IndexError):
        compiled(STEPS, *({"a": a, "us": us[:-1]}[name] for name in compiled.free))


def test_a_loop_whose_state_is_not_numeric_is_refused() -> None:
    module = _module(
        """
export define tokens(xs : Real[Fin 3]) : Bool !{} =
    return fold(xs, true, b -> x -> b)
"""
    )
    (computation,) = module.computations
    assert isinstance(computation.body, Return)
    loop = computation.body.value
    assert isinstance(loop, IndexFold)
    compiled = compile_loop(loop)
    assert "_run_recurrence" not in compiled.source
    assert recurrence_kind(loop.body, loop.binders[0]) is None


ODE_STEPS = 12
ODE_STEP = 0.05


#: Fixed-step methods as higher-order computations, the step of each a
#: computation applying the field it is passed, scanned over the times.
METHODS = """
define euler_step(f : Real * Real[Fin 2] -> Real[Fin 2] !{}, h : Real, t : Real, x : Real[Fin 2]) : Real[Fin 2] !{} =
    return x + h * f(t, x)

define midpoint_step(f : Real * Real[Fin 2] -> Real[Fin 2] !{}, h : Real, t : Real, x : Real[Fin 2]) : Real[Fin 2] !{} =
    let k1 = f(t, x)
    return x + h * f(t + 0.5 * h, x + 0.5 * h * k1)

define heun_step(f : Real * Real[Fin 2] -> Real[Fin 2] !{}, h : Real, t : Real, x : Real[Fin 2]) : Real[Fin 2] !{} =
    let k1 = f(t, x)
    let k2 = f(t + h, x + h * k1)
    return x + 0.5 * h * (k1 + k2)

define rk4_step(f : Real * Real[Fin 2] -> Real[Fin 2] !{}, h : Real, t : Real, x : Real[Fin 2]) : Real[Fin 2] !{} =
    let k1 = f(t, x)
    let k2 = f(t + 0.5 * h, x + 0.5 * h * k1)
    let k3 = f(t + 0.5 * h, x + 0.5 * h * k2)
    let k4 = f(t + h, x + h * k3)
    return x + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

define linear_field(a : Real[Fin 2, Fin 2], b : Real[Fin 2]) : Real * Real[Fin 2] -> Real[Fin 2] !{} =
    return p -> matmul(a, p[1]) + b
"""


def _ode_program(method: str, field: str) -> str:
    """A program integrating a field by a fixed-step method written as a scan.

    Parameters
    ----------
    method : str
        The method: ``euler``, ``midpoint``, ``heun`` or ``rk4``, whose
        step `METHODS` defines.
    field : str
        The field: ``logistic``, a computation the program defines; or a
        call that returns a function value, ``closed(0.0)`` (the logistic
        field as a function value) or ``linear_field(a, b)``.

    Returns
    -------
    str
        The QVR source.
    """
    named = field.isidentifier()
    binding = "" if named else f"    let f <- {field}\n"
    name = field if named else "f"
    return f"""
object Step : FinSet {ODE_STEPS}
object One : FinSet 1
{METHODS}
define logistic(t : Real, x : Real[Fin 2]) : Real[Fin 2] !{{}} =
    return x * (1.0 - x) + 0.0 * t

define closed(c : Real) : Real * Real[Fin 2] -> Real[Fin 2] !{{}} =
    return p -> p[1] * (1.0 - p[1]) + 0.0 * p[0] + c

define trajectory(a : Real[Fin 2, Fin 2], b : Real[Fin 2], ts : Real[Fin {ODE_STEPS}], x0 : Real[Fin 2]) : Real[Fin {ODE_STEPS}, Fin 2] !{{}} =
{binding}    let xs <- scan(ts, x0, x -> t -> {method}_step({name}, {ODE_STEP}, t, x))
    return xs

object Values : Real 1

program growth(a : Real[Fin 2, Fin 2], b : Real[Fin 2], ts : Real[Fin Step], x0 : Real[Fin 2]) : One -> Values
    let path <- trajectory(a, b, ts, x0)
    let level = map(path, row -> row[0])
    let w <- sample Normal(loc=0.0, scale=1.0)
    observe y : Step <- Normal(loc=level, scale=0.1)
    return w

export growth
"""


def _ode_reference(
    method: str, field: str, values: dict[str, torch.Tensor]
) -> torch.Tensor:
    """The log joint of `_ode_program` with the method written in PyTorch.

    Parameters
    ----------
    method : str
        The method.
    field : str
        The field, as `_ode_program` takes it.
    values : dict[str, torch.Tensor]
        The inputs.

    Returns
    -------
    torch.Tensor
        The log joint.
    """
    a, b = values["a"], values["b"]

    def f(x: torch.Tensor) -> torch.Tensor:
        if field in {"logistic", "closed(0.0)"}:
            return x * (1.0 - x)
        return a @ x + b

    h = ODE_STEP
    state = values["x0"]
    path = []
    for _ in range(ODE_STEPS):
        if method == "euler":
            state = state + h * f(state)
        elif method == "midpoint":
            state = state + h * f(state + 0.5 * h * f(state))
        elif method == "heun":
            k1 = f(state)
            state = state + 0.5 * h * (k1 + f(state + h * k1))
        else:
            k1 = f(state)
            k2 = f(state + 0.5 * h * k1)
            k3 = f(state + 0.5 * h * k2)
            k4 = f(state + h * k3)
            state = state + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        path.append(state)
    level = torch.stack(path)[:, 0]
    one = torch.tensor(1.0, dtype=torch.float64)
    return (
        torch.distributions.Normal(0.0 * one, one).log_prob(values["w"]).sum()
        + torch.distributions.Normal(level, 0.1 * one).log_prob(values["y"]).sum()
    )


@pytest.mark.parametrize("method", ["euler", "midpoint", "heun", "rk4"])
@pytest.mark.parametrize("field", ["logistic", "closed(0.0)", "linear_field(a, b)"])
def test_a_loop_over_a_function_argument_runs_on_the_compiled_plan(
    method: str, field: str
) -> None:
    program = loads(_ode_program(method, field)).morphism
    assert isinstance(program, MonadicProgram)
    generator = torch.Generator().manual_seed(3)
    values = {
        "a": 0.3 * torch.randn(2, 2, generator=generator, dtype=torch.float64),
        "b": 0.1 * torch.randn(2, generator=generator, dtype=torch.float64),
        "ts": torch.arange(ODE_STEPS, dtype=torch.float64) * ODE_STEP,
        "x0": torch.tensor([0.1, 0.2], dtype=torch.float64),
        "w": torch.zeros(1, dtype=torch.float64),
        "y": torch.linspace(0.1, 0.3, ODE_STEPS, dtype=torch.float64),
    }
    run = torch.zeros(1, 1)
    assert isinstance(compiled_joint(program, run, dict(values)), JointPlan)
    value = program.log_joint(run, dict(values))
    assert value.dtype == torch.float64
    expected = _ode_reference(method, field, values)
    torch.testing.assert_close(value.reshape(()), expected, rtol=1e-12, atol=1e-12)


CHOSEN = """
object Step : FinSet 5
object One : FinSet 1

define grow(c : Real) : Real * Real[Fin 1] -> Real[Fin 1] !{} =
    return p -> c * p[1]

define shrink(c : Real) : Real * Real[Fin 1] -> Real[Fin 1] !{} =
    return p -> -1.0 * c * p[1]

define rk4_step(f : Real * Real[Fin 1] -> Real[Fin 1] !{}, h : Real, t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
    let k1 = f(t, x)
    let k2 = f(t + 0.5 * h, x + 0.5 * h * k1)
    let k3 = f(t + 0.5 * h, x + 0.5 * h * k2)
    let k4 = f(t + h, x + h * k3)
    return x + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

define pick(c : Real) : Real * Real[Fin 1] -> Real[Fin 1] !{} =
    if c > 0.0 then
        let f <- grow(c)
        return f
    else
        let f <- shrink(c)
        return f

define trajectory(c : Real, ts : Real[Fin 5], x0 : Real[Fin 1]) : Real[Fin 5, Fin 1] !{} =
    let f <- pick(c)
    let xs <- scan(ts, x0, x -> t -> rk4_step(f, 0.1, t, x))
    return xs

object Values : Real 1

program growth(c : Real, ts : Real[Fin Step], x0 : Real[Fin 1]) : One -> Values
    let path <- trajectory(c, ts, x0)
    let level = map(path, row -> row[0])
    let w <- sample Normal(loc=0.0, scale=1.0)
    observe y : Step <- Normal(loc=level, scale=0.1)
    return w

export growth
"""


@pytest.mark.parametrize("c", [0.7, -0.7])
def test_a_loop_over_a_function_chosen_at_run_time_runs_on_the_compiled_plan(
    c: float,
) -> None:
    program = loads(CHOSEN).morphism
    assert isinstance(program, MonadicProgram)
    values = {
        "c": torch.tensor(c, dtype=torch.float64),
        "ts": torch.arange(5, dtype=torch.float64) * 0.1,
        "x0": torch.tensor([0.5], dtype=torch.float64),
        "w": torch.zeros(1, dtype=torch.float64),
        "y": torch.linspace(0.4, 0.6, 5, dtype=torch.float64),
    }
    run = torch.zeros(1, 1)
    assert isinstance(compiled_joint(program, run, dict(values)), JointPlan)
    value = program.log_joint(run, dict(values))
    expected = REFERENCE_EVALUATOR.log_joint(program, run, dict(values))
    assert value.dtype == torch.float64
    torch.testing.assert_close(
        value.reshape(()), expected.reshape(()), rtol=1e-12, atol=1e-12
    )


RECORDS = """
record St {a : Real[Fin 2], b : Real}

export define last(xs : Real[Fin 3]) : St !{} =
    return fold(xs, {a = [0.0, 1.0], b = 1.0}, s -> x -> {a = s.a + x, b = s.b * 2.0})
"""


def test_a_record_accumulator_reads_each_item_at_its_step() -> None:
    module = _module(RECORDS)
    xs = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    last = invoke_entry(module, "last", (xs,)).value
    assert last.labels == ("a", "b")
    torch.testing.assert_close(
        last.values[0],
        torch.tensor([6.0, 7.0], dtype=torch.float64),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        last.values[1], torch.tensor(8.0, dtype=torch.float64), rtol=0.0, atol=0.0
    )
