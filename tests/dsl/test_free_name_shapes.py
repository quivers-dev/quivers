"""The shape of a free host name is inferred from every use of it.

A name no step binds is a program input whose checked type every path
reads it at: the compiled runtime refuses data that contradicts it, the
reference machine validates against it, and every target declares it so.
A use combining the name elementwise with a value of known shape fixes
the name to that shape, in a ``score`` as in a ``let``; a reduction of a
name nothing else fixes is ambiguous and refused where it is written.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable

import numpy as np
import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.parser import parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import sample_program
from quivers.qiec.execution import ExecutionFailure
from quivers.transpile import transpile

_TEMPLATE = """
object Item : FinSet 4
object Val : Real 1

program weighted : Item -> Val
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Item <- Normal(loc=mu, scale=1.0)
BODY
    return mu

export weighted
"""

_WEIGHTED = _TEMPLATE.replace(
    "BODY", "    let resid = y - mu\n    score weighting = sum(weight * resid)"
)

Y = [0.5, -1.0, 2.0, 0.3]
WEIGHT = [1.0, 0.0, 1.0, 0.0]
MU = 0.2


def _base_joint() -> float:
    """The joint of the prior and the likelihood at the test point.

    Returns
    -------
    float
        ``log Normal(mu; 0, 1) + sum_i log Normal(y_i; mu, 1)``.
    """
    normal = torch.distributions.Normal
    return float(
        normal(0.0, 1.0).log_prob(torch.tensor(MU))
        + normal(MU, 1.0).log_prob(torch.tensor(Y)).sum()
    )


def _rendered_score(target: str, weight: list[float]) -> float:
    """Evaluate the rendered body's score statements on the test point.

    Parameters
    ----------
    target : str
        ``"numpyro"`` or ``"pyro"``.
    weight : list[float]
        The weight datum.

    Returns
    -------
    float
        The value the rendered body binds to ``weighting``.
    """
    tree = ast.parse(transpile(parse(_WEIGHTED), target=target).decode())
    statements = [
        ast.unparse(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {"resid", "weighting"}
    ]
    if target == "numpyro":
        namespace: dict[str, object] = {
            "jnp": np,
            "y": np.asarray(Y),
            "mu": MU,
            "weight": np.asarray(weight),
        }
    else:
        namespace = {
            "torch": torch,
            "y": torch.tensor(Y),
            "mu": torch.tensor(MU),
            "weight": torch.tensor(weight),
        }
    for statement in statements:
        exec(statement, namespace)
    return float(namespace["weighting"])  # type: ignore[arg-type]


def test_a_name_a_score_combines_with_a_plated_value_takes_its_plate() -> None:
    program = loads(_WEIGHTED)
    (entry,) = program.entry_points()
    types = {parameter.name: parameter.type for parameter in entry.parameters}
    assert types["weight"] == "Real[Fin 4]"
    expected = _base_joint() + sum(w * (v - MU) for w, v in zip(WEIGHT, Y))
    compiled = program.morphism.log_joint(
        torch.zeros(1, 1),
        {"mu": torch.tensor(MU), "y": torch.tensor(Y), "weight": torch.tensor(WEIGHT)},
    )
    assert float(compiled.sum()) == pytest.approx(expected, rel=1e-6)
    reference = program.run(
        "weighted",
        data={"y": tuple(Y), "weight": tuple(WEIGHT)},
        sites={"mu": MU},
    )
    assert reference.log_joint == pytest.approx(expected, rel=1e-6)
    score = sum(w * (v - MU) for w, v in zip(WEIGHT, Y))
    for target in ("numpyro", "pyro"):
        assert _rendered_score(target, WEIGHT) == pytest.approx(score, rel=1e-6)


def test_a_scalar_for_a_per_row_name_is_refused() -> None:
    program = loads(_WEIGHTED)
    with pytest.raises(ValueError, match=r"host datum 'weight' has shape \(\)"):
        program.morphism.log_joint(
            torch.zeros(1, 1),
            {"mu": torch.tensor(MU), "y": torch.tensor(Y), "weight": torch.tensor(1.0)},
        )


def test_a_name_only_scalars_meet_stays_a_scalar() -> None:
    program = loads(_TEMPLATE.replace("BODY", "    score s = scale * mu"))
    (entry,) = program.entry_points()
    types = {parameter.name: parameter.type for parameter in entry.parameters}
    assert types["scale"] == "Real"
    joint = program.morphism.log_joint(
        torch.zeros(1, 1),
        {"mu": torch.tensor(MU), "y": torch.tensor(Y), "scale": torch.tensor(2.0)},
    )
    assert float(joint.sum()) == pytest.approx(_base_joint() + 2.0 * MU, rel=1e-6)
    reference = program.run(
        "weighted", data={"y": tuple(Y), "scale": 2.0}, sites={"mu": MU}
    )
    assert reference.log_joint == pytest.approx(_base_joint() + 2.0 * MU, rel=1e-6)
    with pytest.raises(ValueError, match=r"host datum 'scale' has shape \(4,\)"):
        program.morphism.log_joint(
            torch.zeros(1, 1),
            {"mu": torch.tensor(MU), "y": torch.tensor(Y), "scale": torch.ones(4)},
        )


@pytest.mark.parametrize(
    "body",
    (
        "    score s = sum(weight)",
        "    score s = sum(weight * other)",
        "    let w = softmax(weight)\n    score s = w * mu",
    ),
)
def test_a_reduced_name_nothing_shapes_is_refused_where_it_is_read(body: str) -> None:
    with pytest.raises(QiecDiagnosticError) as captured:
        loads(_TEMPLATE.replace("BODY", body))
    message = captured.value.message
    assert "host datum 'weight' is reduced here, but nothing fixes its shape" in message
    assert "factor i : <Object> in weight[i]" in message
    assert str(captured.value).startswith("<source>:8:")


def test_reading_a_name_entrywise_in_a_factor_states_its_extent() -> None:
    program = loads(
        _TEMPLATE.replace(
            "BODY", "    score s = sum(factor i : Item in weight[i] * (y[i] - mu))"
        )
    )
    (entry,) = program.entry_points()
    types = {parameter.name: parameter.type for parameter in entry.parameters}
    assert types["weight"] == "Real[Fin weight_extent]"
    joint = program.morphism.log_joint(
        torch.zeros(1, 1),
        {"mu": torch.tensor(MU), "y": torch.tensor(Y), "weight": torch.tensor(WEIGHT)},
    )
    expected = _base_joint() + sum(w * (v - MU) for w, v in zip(WEIGHT, Y))
    assert float(joint.sum()) == pytest.approx(expected, rel=1e-6)


def test_uses_disagreeing_on_a_name_extent_are_refused() -> None:
    # `z` reaches the `Item`-plated observe through `m`, and so would `x`,
    # while `x * v` fixes `x` to the two entries of `Pair`.
    source = """
object Item : FinSet 4
object Pair : FinSet 2
object Val : Real 1

program clash : Item -> Val
    let v : Pair <- sample Normal(loc=0.0, scale=1.0)
    let m = sum(x * v) + z
    observe y : Item <- Normal(loc=m, scale=1.0)
    return y

export clash
"""
    with pytest.raises(QiecDiagnosticError, match="disagree on its extent"):
        loads(source)


_ROWWISE_PROBS = """object Item : FinSet 3
object Class : FinSet 2
object Val : Real 1

program classes : Item -> Val
    let mu <- sample Normal(loc=0.0, scale=1.0)
STEPS
    return mu

export classes
"""

_CLASSES = [0, 1, 1]
_READINGS = [0.1, 0.2, 0.3]


def _joints(steps: str, data: dict[str, torch.Tensor]) -> tuple[float, float]:
    """The joint of a program over free data on both executors.

    Parameters
    ----------
    steps : str
        The steps after the draw of ``mu``.
    data : dict[str, torch.Tensor]
        The host data, observations included.

    Returns
    -------
    tuple[float, float]
        The reference machine's joint and the compiled one, at ``mu = MU``.
    """
    program = loads(_ROWWISE_PROBS.replace("STEPS", steps))
    sites = {"mu": torch.tensor(MU, dtype=torch.float64)}
    machine = sample_program(program.qiec, "classes", data=data, sites=sites)
    compiled = program.morphism.log_joint(
        torch.zeros(1, 1, dtype=torch.float64), {**data, **sites}
    )
    return float(machine.log_joint), float(compiled.sum())


def _prior() -> float:
    """The log density of ``mu`` at ``MU``.

    Returns
    -------
    float
        ``log Normal(MU; 0, 1)``.
    """
    return -0.5 * MU**2 - 0.5 * math.log(2 * math.pi)


def _normalized(row: list[float]) -> list[float]:
    """A row of weights divided by its sum."""
    return [value / sum(row) for value in row]


def _softmax(row: list[float]) -> list[float]:
    """The exponentials of a row divided by their sum."""
    return _normalized([math.exp(value) for value in row])


@pytest.mark.parametrize(
    ("argument", "shares"),
    [
        ("normalize(w)", _normalized),
        ("softmax(w)", _softmax),
        ("normalize(softmax(w))", _softmax),
    ],
)
@pytest.mark.parametrize("plated", [False, True], ids=["vector", "matrix"])
def test_a_name_under_a_rowwise_operation_has_the_argument_s_shape(
    argument: str, shares: Callable[[list[float]], list[float]], plated: bool
) -> None:
    rows = [[1.0, 3.0], [2.0, 5.0], [4.0, 0.5]] if plated else [[1.0, 3.0]] * 3
    machine, compiled = _joints(
        f"    observe y : Item <- Categorical(probs={argument})",
        {
            "y": torch.tensor(_CLASSES),
            "w": torch.tensor(rows if plated else rows[0], dtype=torch.float64),
        },
    )
    expected = _prior() + sum(
        math.log(shares(row)[k]) for row, k in zip(rows, _CLASSES, strict=True)
    )
    assert machine == pytest.approx(expected, abs=1e-12)
    assert compiled == pytest.approx(expected, abs=1e-12)


def test_a_name_under_a_rowwise_operation_is_shaped_in_a_marginal() -> None:
    machine, compiled = _joints(
        "    let loc = [0.0, 1.0]\n"
        "    marginalize c : Class <- Categorical(probs=normalize(w))\n"
        "        observe y : Item <- Normal(loc=loc[c], scale=1.0)",
        {
            "y": torch.tensor(_READINGS, dtype=torch.float64),
            "w": torch.tensor([1.0, 3.0], dtype=torch.float64),
        },
    )

    def reading(loc: float) -> float:
        return math.prod(
            math.exp(-0.5 * (y - loc) ** 2) / math.sqrt(2 * math.pi) for y in _READINGS
        )

    expected = _prior() + math.log(0.25 * reading(0.0) + 0.75 * reading(1.0))
    assert machine == pytest.approx(expected, abs=1e-12)
    assert compiled == pytest.approx(expected, abs=1e-12)


def test_a_name_under_a_rowwise_operation_is_refused_at_another_length() -> None:
    program = loads(
        _ROWWISE_PROBS.replace(
            "STEPS", "    observe y : Item <- Categorical(probs=normalize(w))"
        )
    )
    data = {
        "y": torch.tensor(_CLASSES),
        "w": torch.tensor([[1.0, 3.0]] * 4, dtype=torch.float64),
    }
    sites = {"mu": torch.tensor(MU, dtype=torch.float64)}
    with pytest.raises(ExecutionFailure, match=r"does not inhabit Real\[Fin 3, Fin"):
        sample_program(program.qiec, "classes", data=data, sites=sites)
    with pytest.raises(ValueError, match=r"host datum 'w' has shape \(4, 2\)"):
        program.morphism.log_joint(
            torch.zeros(1, 1, dtype=torch.float64), {**data, **sites}
        )


@pytest.mark.parametrize(
    "argument",
    ["normalize(slice(w, 0, 2))", "normalize(concat(w, [1.0]))", "slice(w, 0, 2)"],
)
def test_a_name_under_an_operation_that_changes_its_shape_is_refused(
    argument: str,
) -> None:
    # The argument's shape is not that of the name the operation reads.
    with pytest.raises(QiecDiagnosticError, match="acts on the last axis of a tensor"):
        loads(
            _ROWWISE_PROBS.replace(
                "STEPS", f"    observe y : Item <- Categorical(probs={argument})"
            )
        )


def test_a_name_under_a_transpose_is_refused() -> None:
    with pytest.raises(QiecDiagnosticError, match="nothing fixes its shape"):
        loads(
            _ROWWISE_PROBS.replace(
                "STEPS",
                "    observe y : Item <- Categorical(probs=normalize(transpose(w)))",
            )
        )


@pytest.mark.parametrize(
    ("argument", "concentration"),
    [("normalize(w)", (0.25, 0.75)), ("cumsum(w)", (1.0, 4.0))],
)
def test_a_name_under_a_rowwise_operation_spans_the_event_axis(
    argument: str, concentration: tuple[float, float]
) -> None:
    # `concentration=w` would read one number for every class; a rowwise
    # operation reads the vector over them.
    program = loads(
        _ROWWISE_PROBS.replace(
            "STEPS",
            f"    let v <- sample Dirichlet(concentration={argument}) [over=Class]",
        )
    )
    data = {"w": torch.tensor([1.0, 3.0], dtype=torch.float64)}
    sites = {
        "mu": torch.tensor(MU, dtype=torch.float64),
        "v": torch.tensor([0.3, 0.7], dtype=torch.float64),
    }
    a, b = concentration
    expected = (
        _prior()
        + math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + (a - 1.0) * math.log(0.3)
        + (b - 1.0) * math.log(0.7)
    )
    machine = sample_program(program.qiec, "classes", data=data, sites=sites)
    assert float(machine.log_joint) == pytest.approx(expected, abs=1e-12)
    compiled = program.morphism.log_joint(
        torch.zeros(1, 1, dtype=torch.float64), {**data, **sites}
    )
    assert float(compiled.sum()) == pytest.approx(expected, abs=1e-12)
