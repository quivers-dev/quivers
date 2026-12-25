"""Each body form of a fold either compiles and agrees with the machine, or is refused.

`quivers.qiec.loops.compile_loop` translates a loop's step into torch code
and refuses, with `LoopRefused`, a step it has no form for; the runtime then
runs that loop on the interpreted path. This file pins, for each body form a
checked module loads, which of the two happens:

* a compiled form gives the reference machine's value, and its gradient
  flows to every real argument;
* a refused form is refused with its stated reason, and a program whose
  likelihood reads the loop still runs on the compiled plan with the
  reference machine's log joint.

The forms are one per construct of the step compiler's dispatch: tensor
literals, whole-tensor reductions, rowwise operators, `select`, `map`,
selections and gathers, comprehensions, tensor kernels, nested loops, and integer, truth,
product and record states.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.effects.interpreter import REFERENCE_EVALUATOR
from quivers.effects.joint_plan import JointPlan, compiled_joint
from quivers.qiec import invoke_entry
from quivers.qiec.loops import LoopRefused, compile_loop
from quivers.qiec.module import QiecModule
from quivers.qiec.terms import IndexFold, IndexScan, Return
from quivers.qiec.types import IndexLiteral

type Maker = Callable[[torch.Generator], tuple[torch.Tensor, ...]]


def _normal(*shape: int) -> Callable[[torch.Generator], torch.Tensor]:
    """A maker of a standard normal tensor.

    Parameters
    ----------
    *shape : int
        The shape.

    Returns
    -------
    Callable[[torch.Generator], torch.Tensor]
        The maker.
    """
    return lambda generator: torch.randn(
        shape, generator=generator, dtype=torch.float64
    )


def _indices(high: int, count: int) -> Callable[[torch.Generator], torch.Tensor]:
    """A maker of integers in ``[0, high)``.

    Parameters
    ----------
    high : int
        The exclusive bound.
    count : int
        How many.

    Returns
    -------
    Callable[[torch.Generator], torch.Tensor]
        The maker.
    """
    return lambda generator: torch.randint(high, (count,), generator=generator)


def _arguments(*makers: Callable[[torch.Generator], torch.Tensor]) -> Maker:
    """A maker of a computation's arguments.

    Parameters
    ----------
    *makers : Callable[[torch.Generator], torch.Tensor]
        One maker per parameter.

    Returns
    -------
    Maker
        The maker of the tuple.
    """
    return lambda generator: tuple(maker(generator) for maker in makers)


#: Each compiled form: its parameters and result, its body, and its arguments.
COMPILED: dict[str, tuple[str, str, Maker]] = {
    "tensor_literal": (
        "(x0 : Real[Fin 2], us : Real[Fin 5]) : Real[Fin 2]",
        "fold(us, x0, x -> u -> [x[1] + u, 0.5 * x[0]])",
        _arguments(_normal(2), _normal(5)),
    ),
    "sum_reduction": (
        "(x0 : Real[Fin 3], us : Real[Fin 5]) : Real[Fin 3]",
        "fold(us, x0, x -> u -> x - sum(x) / 3.0 + u)",
        _arguments(_normal(3), _normal(5)),
    ),
    "max_reduction": (
        "(x0 : Real[Fin 3], us : Real[Fin 5]) : Real[Fin 3]",
        "fold(us, x0, x -> u -> x - max(x) + u)",
        _arguments(_normal(3), _normal(5)),
    ),
    "rowwise": (
        "(x0 : Real[Fin 3], us : Real[Fin 5]) : Real[Fin 3]",
        "fold(us, x0, x -> u -> softmax(x + u))",
        _arguments(_normal(3), _normal(5)),
    ),
    "cumsum": (
        "(x0 : Real[Fin 3], us : Real[Fin 5]) : Real[Fin 3]",
        "fold(us, x0, x -> u -> cumsum(x) / 3.0 + u)",
        _arguments(_normal(3), _normal(5)),
    ),
    "select": (
        "(x0 : Real, us : Real[Fin 5]) : Real",
        "fold(us, x0, x -> u -> select(u > 0.0, x + u, x * 0.5))",
        _arguments(_normal(), _normal(5)),
    ),
    "map": (
        "(x0 : Real[Fin 3], us : Real[Fin 5]) : Real[Fin 3]",
        "fold(us, x0, x -> u -> map(x, y -> tanh(y) + u))",
        _arguments(_normal(3), _normal(5)),
    ),
    "gather": (
        "(x0 : Real[Fin 3], us : Int[Fin 5]) : Real[Fin 3]",
        "fold(us, x0, x -> u -> 0.5 * x + x[u])",
        _arguments(_normal(3), _indices(3, 5)),
    ),
    "comprehension": (
        "(x0 : Real[Fin 3], us : Real[Fin 5]) : Real[Fin 3]",
        "fold(us, x0, x -> u -> for i : Fin 3. x[i] * u + 1.0)",
        _arguments(_normal(3), _normal(5)),
    ),
    "matmul": (
        "(x0 : Real[Fin 2], a : Real[Fin 2, Fin 2], us : Real[Fin 5]) : Real[Fin 2]",
        "fold(us, x0, x -> u -> matmul(a, x) * u)",
        _arguments(_normal(2), _normal(2, 2), _normal(5)),
    ),
    "outer": (
        "(x0 : Real[Fin 2, Fin 2], us : Real[Fin 5, Fin 2]) : Real[Fin 2, Fin 2]",
        "fold(us, x0, x -> u -> 0.5 * x + outer(u, u))",
        _arguments(_normal(2, 2), _normal(5, 2)),
    ),
    "transpose": (
        "(x0 : Real[Fin 2, Fin 2], us : Real[Fin 5]) : Real[Fin 2, Fin 2]",
        "fold(us, x0, x -> u -> transpose(x) * u)",
        _arguments(_normal(2, 2), _normal(5)),
    ),
    "nested_fold": (
        "(x0 : Real, us : Real[Fin 5], vs : Real[Fin 3]) : Real",
        "fold(us, x0, x -> u -> fold(vs, x, y -> v -> 0.5 * y + u * v))",
        _arguments(_normal(), _normal(5), _normal(3)),
    ),
    "int_state": (
        "(us : Int[Fin 5]) : Int",
        "fold(us, 0, n -> u -> n + u)",
        _arguments(_indices(7, 5)),
    ),
    "bool_state": (
        "(us : Real[Fin 5]) : Bool",
        "fold(us, false, b -> u -> b || u > 0.0)",
        _arguments(_normal(5)),
    ),
}

#: Each refused form: its parameters and result, its body, the reason, and
#: the expression of the program's location that reads its result `s`.
REFUSED: dict[str, tuple[str, str, str, str]] = {
    "product_state": (
        "(a : Real, us : Real[Fin 5]) : Real * Real",
        "fold(us, (0.0, 1.0), s -> u -> (s[0] + a * u, s[1] * u))",
        "a compiled loop's state is a number or a tensor of numbers",
        "s[0] + s[1]",
    ),
    "record_state": (
        "(a : Real, us : Real[Fin 5]) : {total : Real, last : Real}",
        "fold(us, {total = 0.0, last = 0.0}, s -> u -> {total = s.total + a * u, last = u})",
        "a compiled loop's state is a number or a tensor of numbers",
        "s.total + s.last",
    ),
    "negative_index": (
        "(a : Real, us : Real[Fin 5]) : Real[Fin 3]",
        "fold(us, [a, 0.0, 1.0], x -> u -> x + x[-1] * u)",
        "a compiled loop selects at a negative index",
        "sum(s)",
    ),
}


def _source(name: str, signature: str, body: str) -> str:
    """A module of one computation returning a loop.

    Parameters
    ----------
    name : str
        The form; the computation is ``loop_<name>``, so that a form named
        after a builtin does not shadow it.
    signature : str
        Its parameters and result.
    body : str
        The loop.

    Returns
    -------
    str
        The source.
    """
    return f"export define loop_{name}{signature} !{{}} =\n    return {body}\n"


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
    (computation,) = (item for item in module.computations if item.name == name)
    assert isinstance(computation.body, Return)
    loop = computation.body.value
    assert isinstance(loop, IndexFold | IndexScan)
    return loop


def _module(source: str) -> QiecModule:
    """The checked module of a source.

    Parameters
    ----------
    source : str
        The source.

    Returns
    -------
    QiecModule
        The module.
    """
    module = loads(source).qiec
    assert module is not None
    return module


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("name", sorted(COMPILED))
def test_a_compiled_form_agrees_with_the_machine(name: str, seed: int) -> None:
    signature, body, maker = COMPILED[name]
    module = _module(_source(name, signature, body))
    loop = _loop(module, f"loop_{name}")
    compiled = compile_loop(loop)
    arguments = maker(torch.Generator().manual_seed(seed))
    expected = invoke_entry(module, f"loop_{name}", arguments).value
    (computation,) = module.computations
    named = dict(
        zip((item.name for item in computation.parameters), arguments, strict=True)
    )
    values = tuple(
        named[free].clone().requires_grad_(named[free].is_floating_point())
        for free in compiled.free
    )
    assert isinstance(loop.extent, IndexLiteral) and isinstance(loop.extent.value, int)
    got = compiled(loop.extent.value, *values)
    assert isinstance(got, torch.Tensor)
    assert got.dtype == torch.as_tensor(expected).dtype
    torch.testing.assert_close(
        got.detach(), torch.as_tensor(expected), rtol=1e-12, atol=1e-12
    )
    real = [value for value in values if value.requires_grad]
    if got.is_floating_point() and real:
        gradients = torch.autograd.grad(got.sum(), real, allow_unused=False)
        assert all(gradient is not None for gradient in gradients)


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_a_refused_form_names_its_reason(name: str) -> None:
    signature, body, reason, _ = REFUSED[name]
    loop = _loop(_module(_source(name, signature, body)), f"loop_{name}")
    with pytest.raises(LoopRefused) as refused:
        compile_loop(loop)
    assert refused.value.reason == reason


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_a_program_over_a_refused_form_runs_on_the_compiled_plan(name: str) -> None:
    signature, body, _, total = REFUSED[name]
    source = f"""object One : FinSet 1

{_source("run", signature, body)}
object Values : Real 1

program p(a : Real, us : Real[Fin 5]) : One -> Values
    let s <- loop_run(a, us)
    let total = {total}
    observe y <- Normal(loc=total, scale=1.0)
    return y

export p
"""
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    values = {
        "a": torch.tensor(0.3, dtype=torch.float64),
        "us": torch.linspace(-1.0, 1.0, 5, dtype=torch.float64),
        "y": torch.tensor([0.2], dtype=torch.float64),
    }
    run = torch.zeros(1, 1)
    assert isinstance(compiled_joint(program, run, dict(values)), JointPlan)
    value = program.log_joint(run, dict(values))
    expected = REFERENCE_EVALUATOR.log_joint(program, run, dict(values))
    torch.testing.assert_close(
        value.reshape(()), expected.reshape(()), rtol=1e-12, atol=1e-12
    )
