"""A checked program's learned parameters are its compiled morphisms' tensors.

A program that calls another with a learned morphism runs as its checked
computation. Expected densities are computed with torch from the tensors the
morphism holds.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch.distributions import Normal

from quivers.continuous.tensor_backend import TensorBackend
from quivers.effects.checked_program import CheckedProgram
from quivers.modeling import Model
from quivers.qiec.program_runtime import run_program

_HEAD = """\
object In : Real 2
object Out : Real 1
object Label : FinSet 3
"""
_CALL = """
program inner(x) : {domain} -> Out
{body}    return y

program outer(w) : {domain} -> Out
    let y <- inner(w)
    return y

export outer
"""
_KERNEL = "    let y <- sample kernel(x)\n"
_MEAN = "    let h = kernel(x)\n    let y <- sample Normal(loc=h, scale=0.5)\n"
_D = torch.float64
_TOLERANCE = 1e-12
_ROW = torch.tensor([[1.0, -2.0]], dtype=_D)
_Y = torch.tensor([0.4], dtype=_D)

type _Weights = dict[str, torch.Tensor]


def _affine(weights: _Weights, role: str, x: torch.Tensor) -> torch.Tensor:
    return (
        weights[f"kernel_param_{role}weight"] @ x + weights[f"kernel_param_{role}bias"]
    )


def _normal(raw: torch.Tensor) -> torch.Tensor:
    """The density of a kernel whose heads are a mean and a log scale."""
    return Normal(raw[0], raw[1].exp()).log_prob(_Y[0])


def _linear(weights: _Weights) -> torch.Tensor:
    return _normal(_affine(weights, "", _ROW[0]))


def _network(weights: _Weights) -> torch.Tensor:
    first = torch.tanh(_affine(weights, "layer0_", _ROW[0]))
    second = torch.tanh(_affine(weights, "layer1_", first))
    return _normal(_affine(weights, "", second))


def _table(weights: _Weights) -> torch.Tensor:
    return _normal(weights["kernel_param_table"][2])


def _function(weights: _Weights) -> torch.Tensor:
    hidden = torch.tanh(_affine(weights, "layer0_", _ROW[0]))
    mean = torch.tanh(_affine(weights, "", hidden))[0]
    return Normal(mean, 0.5).log_prob(_Y[0])


type _Case = tuple[str, str, str, torch.Tensor, Callable[[_Weights], torch.Tensor]]

_CASES: dict[str, _Case] = {
    "linear": ("In", "[param_source=linear] ~ Normal", _KERNEL, _ROW, _linear),
    "network": ("In", "[param_source=mlp(4, 3)] ~ Normal", _KERNEL, _ROW, _network),
    "table": ("Label", "~ Normal", _KERNEL, torch.tensor([[2]]), _table),
    "function": (
        "In",
        "[role=function, param_source=mlp(4), output=tanh]",
        _MEAN,
        _ROW,
        _function,
    ),
}
_ROLES: dict[str, list[str]] = {
    "linear": ["weight", "bias"],
    "network": [
        "layer0_weight",
        "layer0_bias",
        "layer1_weight",
        "layer1_bias",
        "weight",
        "bias",
    ],
    "table": ["table"],
    "function": ["layer0_weight", "layer0_bias", "weight", "bias"],
}


def _program(case: str) -> tuple[Model, CheckedProgram, _Weights]:
    """The model, its bound program, and its weights by role.

    The roles follow the order the layers apply in.
    """
    domain, options, body, row, _ = _CASES[case]
    model = Model(
        f"{_HEAD}morphism kernel : {domain} -> Out {options}\n"
        + _CALL.format(domain=domain, body=body)
    )
    program = model.bind({}, input=row).program
    assert isinstance(program, CheckedProgram)
    program.double()
    generator = torch.Generator().manual_seed(3)
    held = list(program.parameters())
    with torch.no_grad():
        for parameter in held:
            parameter.copy_(
                0.4 * torch.randn(parameter.shape, generator=generator, dtype=_D)
            )
    names = [f"kernel_param_{role}" for role in _ROLES[case]]
    return model, program, dict(zip(names, held, strict=True))


@pytest.mark.parametrize("case", sorted(_CASES))
def test_a_called_programs_learned_morphism_scores_and_learns(case: str) -> None:
    model, program, weights = _program(case)
    row, density = _CASES[case][3:]
    expected = density(weights)
    # A kernel draws a vector of the codomain's one coordinate, a law a number.
    y = _Y[0] if case == "function" else _Y
    scored = program.log_joint(row, {"y": y})
    assert scored.tolist() == pytest.approx([expected.item()], abs=_TOLERANCE)
    machine = run_program(
        model.checked_module,
        "outer",
        data={
            **{name: tensor.detach() for name, tensor in weights.items()},
            "w": row[0] if row.is_floating_point() else 2,
        },
        sites={"y": y},
        distributions=TensorBackend(),
    )
    assert machine.log_joint.item() == pytest.approx(expected.item(), abs=_TOLERANCE)
    held = list(weights.values())
    actual = torch.autograd.grad(scored.sum(), held)
    wanted = torch.autograd.grad(expected, held)
    assert all(bool(gradient.abs().sum() > 0) for gradient in wanted)
    for ours, theirs in zip(actual, wanted, strict=True):
        torch.testing.assert_close(ours, theirs, rtol=0.0, atol=_TOLERANCE)


def test_a_step_of_an_optimizer_changes_the_next_score() -> None:
    _, program, weights = _program("linear")
    before = [program.log_joint(_ROW, {"y": _Y}) for _ in range(3)][-1]
    optimizer = torch.optim.SGD(program.parameters(), lr=0.01)
    (-before.sum()).backward()
    optimizer.step()
    after = program.log_joint(_ROW, {"y": _Y})
    assert after.item() > before.item()
    assert after.item() == pytest.approx(_linear(weights).item(), abs=_TOLERANCE)


def test_several_runs_share_the_weights() -> None:
    """Two runs, as many as the weight has rows, each read the whole weight."""
    _, program, weights = _program("linear")
    rows = torch.tensor([[1.0, -2.0], [0.5, 0.25]], dtype=_D)
    ys = torch.tensor([[0.4], [-0.3]], dtype=_D)
    expected = []
    for row, y in zip(rows, ys, strict=True):
        raw = _affine(weights, "", row)
        expected.append(Normal(raw[0], raw[1].exp()).log_prob(y[0]).item())
    scored = program.log_joint(rows, {"y": ys})
    assert scored.tolist() == pytest.approx(expected, abs=_TOLERANCE)


def test_the_prior_and_a_draw_read_the_weights() -> None:
    _, program, weights = _program("linear")
    prior = program.prior_program().log_joint(_ROW, {"y": _Y})
    assert prior.item() == pytest.approx(_linear(weights).item(), abs=_TOLERANCE)
    with torch.no_grad():
        weights["kernel_param_weight"][1] = 0.0
        weights["kernel_param_bias"][1] = -40.0
    drawn = torch.as_tensor(program.rsample(_ROW)).reshape(-1)
    mean = _affine(weights, "", _ROW[0])[0].item()
    assert drawn.tolist() == pytest.approx([mean], abs=1e-6)


def test_a_sequence_functions_weights_are_read_by_role() -> None:
    """Expected: positions added, then one causal head, by torch's attention."""
    model = Model(
        """\
object Unit : FinSet 1
object Row : Real 2
object Out : Real 1
morphism pos : Row -> Row [role=function, param_source=positions(4)]
morphism attn : Row -> Row [role=function, param_source=self_attention, causal=true]

program inner(center : Real) : Unit -> Out
    let y <- sample Normal(loc=center, scale=1.0)
    return y

program outer : Unit -> Out
    let moved = pos(seq)
    let seen = attn(moved)
    let y <- inner(sum(sum(seen)))
    return y

export outer
"""
    )
    seq = torch.tensor([[1.0, -0.5], [0.25, 2.0], [-1.0, 0.75]], dtype=_D)
    x = torch.zeros((1, 1), dtype=torch.long)
    program = model.bind({"seq": seq}, input=x).program
    assert isinstance(program, CheckedProgram)
    program.double()
    generator = torch.Generator().manual_seed(5)
    held = dict(program.named_parameters())
    with torch.no_grad():
        for parameter in held.values():
            parameter.copy_(torch.randn(parameter.shape, generator=generator, dtype=_D))

    def layer(role: str, rows: torch.Tensor) -> torch.Tensor:
        weight, bias = (
            next(t for name, t in held.items() if name.endswith(f".{role}.{part}"))
            for part in ("weight", "bias")
        )
        return rows @ weight.T + bias

    table = next(t for name, t in held.items() if name.endswith(".table"))
    rows = seq + table[:3]
    context = torch.nn.functional.scaled_dot_product_attention(
        layer("query", rows), layer("key", rows), layer("value", rows), is_causal=True
    )
    expected = Normal(layer("output", context).sum(), 1.0).log_prob(_Y[0])
    scored = program.log_joint(x, {"seq": seq, "y": _Y[0]})
    assert scored.tolist() == pytest.approx([expected.item()], abs=1e-10)
    actual = torch.autograd.grad(scored.sum(), list(held.values()))
    wanted = torch.autograd.grad(expected, list(held.values()))
    for ours, theirs in zip(actual, wanted, strict=True):
        torch.testing.assert_close(ours, theirs, rtol=0.0, atol=1e-10)


def test_a_computed_value_follows_the_weights() -> None:
    """A program that draws nothing is recomputed after an update."""
    model = Model(
        _HEAD
        + """\
morphism kernel : In -> Out [role=function, param_source=linear]

define shift(x : Real) : Real !{} =
    if x <= 0.0 then
        return 0.0
    else
        let rest <- shift(x - 1.0)
        return x + rest

program outer(w) : In -> Out
    let s <- shift(1.0)
    let h = kernel(w)
    return h

export outer
"""
    )
    program = model.bind({}, input=_ROW).program
    assert isinstance(program, CheckedProgram)
    program.double()
    (layer,) = (m for m in program.modules() if isinstance(m, torch.nn.Linear))
    for scale in (0.5, -1.5):
        layer.weight = torch.nn.Parameter(torch.tensor([[scale, 0.25]], dtype=_D))
        layer.bias = torch.nn.Parameter(torch.tensor([2.0], dtype=_D))
        for _ in range(3):
            output = torch.as_tensor(program.rsample(_ROW)).reshape(-1)
            assert output.tolist() == pytest.approx([scale + 1.5], abs=_TOLERANCE)


def test_a_replaced_tensor_is_read_in_place_of_the_old_one() -> None:
    """Assigning a new parameter changes the next score and the next draw."""
    _, program, weights = _program("linear")
    fresh = {
        name: torch.nn.Parameter(2.0 * tensor.detach())
        for name, tensor in weights.items()
    }
    for _ in range(3):
        program.log_joint(_ROW, {"y": _Y})
    (layer,) = (m for m in program.modules() if isinstance(m, torch.nn.Linear))
    layer.weight, layer.bias = fresh["kernel_param_weight"], fresh["kernel_param_bias"]
    scored = program.log_joint(_ROW, {"y": _Y})
    assert scored.item() == pytest.approx(_linear(fresh).item(), abs=_TOLERANCE)
