"""A program whose own body tabulates or reduces compiles to native steps.

A ``for`` tabulation or a ``sum over`` reduction written in a program is
lowered as the same expression in a ``define`` the program calls is. Each
program is scored in compiled steps and on the reference machine, which
runs its checked computation.
"""

from __future__ import annotations

import pytest
import torch

from quivers import Program
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.qiec.distributions import ReferenceBackend
from quivers.qiec.program_runtime import run_program

_HEADER = """\
object R : Real 1
object K : FinSet 2
object J : FinSet 3

"""

_OBSERVED = "    observe y <- Normal(loc=m, scale=1.0)\n"

_W = torch.tensor([1.0, 2.0, 5.0], dtype=torch.float64)
_U = torch.tensor([0.4, 0.6], dtype=torch.float64)
_V = torch.tensor([[0.0, 0.5, 1.0], [1.5, 2.0, 2.5]], dtype=torch.float64)

_PROGRAMS: dict[str, tuple[str, str, dict[str, torch.Tensor]]] = {
    "entries": (
        "w : Real[Fin 3]",
        "    let t = for i : Fin 3. w[i] * 2.0\n    let m = t[1]\n" + _OBSERVED,
        {"w": _W},
    ),
    "position": (
        "w : Real[Fin 3]",
        "    let t = for i : Fin 3. w[i] * real(int(i))\n    let m = sum(t)\n"
        + _OBSERVED,
        {"w": _W},
    ),
    "reduction": (
        "w : Real[Fin 3]",
        "    let m = sum over i : Fin 3. w[i] * w[i]\n" + _OBSERVED,
        {"w": _W},
    ),
    "nested": (
        "v : Real[Fin 2, Fin 3]",
        "    let t = for i : Fin 2. sum(for j : Fin 3. select(v[i, j] > 1.0, v[i, j], 0.0))\n"
        "    let m = t[0] - t[1]\n" + _OBSERVED,
        {"v": _V},
    ),
    "constant": (
        "w : Real[Fin 3]",
        "    let t = for i : Fin 3. 1.0\n    let m = sum(t * w)\n" + _OBSERVED,
        {"w": _W},
    ),
    "in-a-marginal": (
        "u : Real[Fin 2], w : Real[Fin 3]",
        "    marginalize z : K <- Categorical(probs=u)\n"
        "        let t = for i : Fin 3. w[i] * real(int(z))\n"
        "        let m = sum(t)\n"
        "        observe y <- Normal(loc=m, scale=1.0)\n",
        {"u": _U, "w": _W},
    ),
    "inner-prior": (
        "u : Real[Fin 2], v : Real[Fin 2, Fin 3]",
        "    marginalize a : K <- Categorical(probs=u)\n"
        "        let total = sum over l : Fin 3. exp(v[a, l])\n"
        "        let row = for j : Fin 3. exp(v[a, j]) / total\n"
        "        marginalize b : J <- Categorical(probs=row)\n"
        "            observe y <- Normal(loc=real(int(b)), scale=1.0)\n",
        {"u": _U, "v": _V},
    ),
}


def _load(name: str) -> tuple[Program, dict[str, torch.Tensor]]:
    """Load one program.

    Parameters
    ----------
    name : str
        Its name in the table.

    Returns
    -------
    tuple[Program, dict[str, torch.Tensor]]
        The module and the program's data.
    """
    parameters, body, data = _PROGRAMS[name]
    source = (
        f"{_HEADER}program p({parameters}) : R -> R\n{body}    return y\n\nexport p\n"
    )
    module = loads(source)
    assert isinstance(module, Program)
    return module, data


@pytest.mark.parametrize("name", list(_PROGRAMS))
def test_a_program_that_tabulates_runs_in_compiled_steps(name: str) -> None:
    """The compiled score is the checked computation's.

    Parameters
    ----------
    name : str
        The program.
    """
    module, data = _load(name)
    program = module.morphism
    assert type(program) is MonadicProgram
    compiled = program.log_joint(
        torch.zeros(1, 1, dtype=torch.float64),
        {**data, "y": torch.tensor([3.0], dtype=torch.float64)},
    )
    assert module.qiec is not None
    reference = run_program(
        module.qiec,
        "p",
        data={
            "r": [0.0],
            "y": 3.0,
            **{key: value.tolist() for key, value in data.items()},
        },
        sites={},
        distributions=ReferenceBackend(),
    )
    assert compiled.sum().item() == pytest.approx(float(reference.log_joint), abs=1e-6)


def test_a_compiled_tabulation_and_reduction_are_differentiable() -> None:
    """The score's gradient reaches each entry a body reads."""
    module, data = _load("reduction")
    program = module.morphism
    assert type(program) is MonadicProgram
    w = data["w"].clone().requires_grad_()
    score = program.log_joint(
        torch.zeros(1, 1, dtype=torch.float64),
        {"w": w, "y": torch.tensor([3.0], dtype=torch.float64)},
    ).sum()
    (gradient,) = torch.autograd.grad(score, w)
    residual = 3.0 - float((data["w"] ** 2).sum())
    assert gradient.tolist() == pytest.approx((2 * residual * data["w"]).tolist())
