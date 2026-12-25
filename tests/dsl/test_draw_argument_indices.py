"""An index in a draw's argument is any index a let expression takes."""

from __future__ import annotations

from collections.abc import Mapping

import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl.ast_nodes import DrawArgIndex, DrawArgNamed, ObserveStep, ProgramDecl
from quivers.dsl.emit import module_to_source
from quivers.transpile import transpile

TABLE = torch.arange(6.0).reshape(2, 3)


def _source(argument: str, *, parameters: str, before: str = "") -> str:
    """A program observing ``y`` at a location written as an argument.

    Parameters
    ----------
    argument : str
        The location.
    parameters : str
        The program's parameters.
    before : str
        Steps before the observation.

    Returns
    -------
    str
        The module.
    """
    return (
        f"object R : Real 1\n\nprogram p({parameters}) : R -> R\n"
        + before
        + f"    observe y <- Normal(loc={argument}, scale=1.0)\n"
        + "    return y\n\nexport p\n"
    )


def _log_joint(source: str, data: Mapping[str, torch.Tensor | dict[str, int]]) -> float:
    """The log joint of the program at an observation of 3.

    Parameters
    ----------
    source : str
        The module.
    data : Mapping[str, torch.Tensor | dict[str, int]]
        The program's data.

    Returns
    -------
    float
        The log density.
    """
    observed = {**data, "y": torch.tensor([3.0])}
    return float(loads(source).morphism.log_joint(torch.zeros(1, 1), observed))


CASES = [
    ("w[int(i)]", "w[k]", "let k = int(i)", "i : Fin 3, w : Real[Fin 3]"),
    ("w[2]", "m", "let m = w[2]", "w : Real[Fin 3]"),
    ("t[1, i]", "m", "let m = t[1, i]", "i : Fin 3, t : Real[Fin 2, Fin 3]"),
    ("t[1, int(i)]", "m", "let m = t[1, int(i)]", "i : Fin 3, t : Real[Fin 2, Fin 3]"),
]


@pytest.mark.parametrize(("argument", "bound", "step", "parameters"), CASES)
def test_an_index_expression_reads_the_entry_its_let_reads(
    argument: str, bound: str, step: str, parameters: str
) -> None:
    values = {"i": torch.tensor(2), "w": TABLE[1], "t": TABLE}
    data = {name: v for name, v in values.items() if f"{name} :" in parameters}
    direct = _log_joint(_source(argument, parameters=parameters), data)
    let = _source(bound, parameters=parameters, before=f"    {step}\n")
    assert direct == pytest.approx(_log_joint(let, data))
    # The entry is 5, two away from the observation.
    assert direct == pytest.approx(-0.9189385 - 2.0, abs=1e-4)


@pytest.mark.parametrize(("argument", "bound", "step", "parameters"), CASES)
def test_an_index_expression_transpiles(
    argument: str, bound: str, step: str, parameters: str
) -> None:
    assert transpile(parse(_source(argument, parameters=parameters)), target="stan")


@pytest.mark.parametrize(
    "argument", ["w[i]", "w[int(i)]", "w[i, 0]", "w[i + 1]", "w[v[i]]", "w[0]"]
)
def test_an_index_expression_is_emitted_as_written(argument: str) -> None:
    source = _source(argument, parameters="i : Fin 3, w : Real[Fin 3]")
    module = parse(source)
    (program,) = [item for item in module.statements if isinstance(item, ProgramDecl)]
    (observed,) = [item for item in program.draws if isinstance(item, ObserveStep)]
    assert observed.args is not None
    location = observed.args[0]
    assert isinstance(location, DrawArgNamed)
    assert isinstance(location.value, DrawArgIndex)
    assert f"loc={argument}," in module_to_source(module)


def test_an_index_out_of_range_is_refused() -> None:
    source = _source("w[int(i) + 1]", parameters="i : Fin 3, w : Real[Fin 3]")
    with pytest.raises((IndexError, ValueError, RuntimeError)):
        _log_joint(source, {"i": torch.tensor(2), "w": TABLE[1]})


def test_an_index_reads_a_field_of_a_record() -> None:
    parameters = "q : {k : Fin 3}, w : Real[Fin 3]"
    source = _source("w[q.k]", parameters=parameters)
    assert _log_joint(source, {"q": {"k": 1}, "w": TABLE[1]}) == pytest.approx(
        -0.9189385 - 0.5, abs=1e-4
    )
    assert transpile(parse(source), target="stan")


MIXTURE = """object R : Real 1
object K : FinSet 2

program p(i : Fin 2, w : Real[Fin 2, Fin 2], m : Real[Fin 2]) : R -> R
    marginalize z : K <- Categorical({weights})
        observe y <- Normal(loc=m[z], scale=1.0)
    return y

export p
"""


@pytest.mark.parametrize(
    "weights",
    ["probs=w[1]", "probs=w[int(i)]", "logits=log(w[i])", "logits=log(w[1])"],
)
def test_a_computed_row_is_one_vector_of_class_weights(weights: str) -> None:
    source = MIXTURE.format(weights=weights)
    data = {
        "i": torch.tensor(1),
        "w": torch.tensor([[0.5, 0.5], [0.2, 0.8]]),
        "m": torch.tensor([3.0, 5.0]),
    }
    kernel = torch.exp(torch.tensor([0.0, -2.0]))
    expected = torch.log(torch.dot(data["w"][1], kernel)) - 0.9189385
    assert _log_joint(source, data) == pytest.approx(float(expected), abs=1e-4)


def test_a_computed_row_inside_a_marginal_is_one_vector_of_class_weights() -> None:
    source = """object R : Real 1
object K : FinSet 2

program p(u : Real[Fin 2], w : Real[Fin 2, Fin 2], c : Fin 2) : R -> R
    marginalize z : K <- Categorical(probs=u)
        observe c <- Categorical(probs=w[1])
    observe y <- Normal(loc=3.0, scale=1.0)
    return y

export p
"""
    weights = torch.tensor([[0.5, 0.5], [0.2, 0.8]])
    data = {"u": weights[0], "w": weights, "c": torch.tensor(1)}
    expected = torch.log(torch.tensor(0.8)) - 0.9189385
    assert _log_joint(source, data) == pytest.approx(float(expected), abs=1e-4)


GROUPED = """object R : Real 1
object K : FinSet 2
object G : FinSet 2
object N : FinSet 3

program p(w : Real[Fin 2, Fin 2], g : Int[Fin 3], k : Fin 2, m : Real[Fin 2]) : R -> R
    marginalize z : K <- Categorical(probs={weights}) [over=G]
        observe y : N <- Normal(loc=m[z], scale=1.0) [via=g]
    return y

export p
"""


@pytest.mark.parametrize("weights", ["w[k]", "w[int(k)]", "w[1]"])
def test_a_grouped_marginal_reads_its_weights_at_an_index(weights: str) -> None:
    model = loads(GROUPED.format(weights=weights)).morphism
    rows = torch.tensor([[0.5, 0.5], [0.2, 0.8]])
    observed = torch.tensor([3.0, 3.0, 3.0])
    data = {
        "w": rows,
        "k": torch.tensor(1),
        "g": torch.tensor([0, 1, 1]),
        "m": torch.tensor([3.0, 5.0]),
        "y": observed,
    }
    # A group of one observation and a group of two, one class each.
    terms = [
        torch.log(rows[1] @ torch.exp(torch.tensor([0.0, -2.0 * size])))
        for size in (1, 2)
    ]
    expected = float(sum(terms)) - 3 * 0.9189385
    joint = float(model.log_joint(torch.zeros(1, 1), data))
    assert joint == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("index", ["j", "int(j)", "int(j) + shift"])
def test_an_index_in_a_drawn_program_reads_the_callers_values(index: str) -> None:
    source = f"""object R : Real 1

program inner(v : Real[Fin 3], j : Fin 3) : R -> R
    let shift = 0
    let u <- sample Normal(loc=v[{index}], scale=1.0)
    return u

program p(w : Real[Fin 3], k : Fin 3, j : Fin 3) : R -> R
    let u <- program inner(w, k)
    observe y <- Normal(loc=u, scale=1.0)
    return y

export p
"""
    data = {
        "w": TABLE[1],
        "k": torch.tensor(1),
        "j": torch.tensor(0),
        "u": torch.tensor([3.0]),
    }
    assert _log_joint(source, data) == pytest.approx(-2 * 0.9189385 - 0.5, abs=1e-4)
