"""Pushforwards onto matrix manifolds through the registered manifold maps.

``Transformed(base=L, transforms=Cayley(n=3, k=2))`` pushes a law on
``R^3`` onto the Stiefel manifold ``V(3, 2)``; ``SymmetricExp(n=2)`` and
``CholeskyProduct(n=2)`` push a law on ``R^3`` onto the cone of ``2 x 2``
positive-definite matrices, and ``Householder`` reflects vectors. Each
program is scored by the reference machine and the compiled runtime
against an oracle written apart from the bijectors' own log-Jacobians:
the base's log density at the known coordinates of the observed matrix,
minus the volume factor that automatic differentiation gives for the
codomain's measure (the embedded Hausdorff volume of the Stiefel
manifold, the lower-triangle chart of the positive-definite cone). Draws
are shown to land on the manifold, ill-shaped applications are refused
by the checker, and every transpile target refuses the construct.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import pytest
import torch
from torch import Tensor

from quivers.continuous.bijectors import Bijector
from quivers.continuous.manifold_bijectors import (
    CayleyBijector,
    CholeskyBijector,
    HouseholderBijector,
    SymmetricExpBijector,
)
from quivers.dsl import lower_flat_to_qiec, parse
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.modeling import Model
from quivers.qiec import QiecModule, validate_module
from quivers.qiec.program_runtime import run_program, sample_program
from quivers.transpile import UnsupportedConstruct, available_targets, transpile

#: The base law's location and Cholesky factor, on ``R^3``.
LOC = (0.1, -0.2, 0.3)
SCALE_TRIL = ((1.0, 0.0, 0.0), (0.5, 1.0, 0.0), (0.2, 0.1, 1.0))

#: The coordinates of every observed value.
COORDINATES = (0.3, -0.4, 0.8)

#: The Householder normals, as rows.
NORMALS = ((1.0, 0.0, 1.0), (0.0, 2.0, 1.0))

#: The latent scale every program draws, and its value when scored.
SCALE = 0.2


def _literal(rows: tuple[tuple[float, ...], ...]) -> str:
    """A matrix as a QVR list literal.

    Parameters
    ----------
    rows : tuple[tuple[float, ...], ...]
        The matrix's rows.

    Returns
    -------
    str
        The nested list.
    """
    return "[" + ", ".join("[" + ", ".join(map(str, row)) + "]" for row in rows) + "]"


#: Each case's bijection as QVR spells it, the type of the value it
#: returns, the bijector it builds, and the kind of its codomain.
CASES: dict[str, tuple[str, str, Bijector, str]] = {
    "cayley": (
        "Cayley(n=3, k=2)",
        "Real[Fin 3, Fin 2]",
        CayleyBijector(3, 2),
        "stiefel",
    ),
    "symmetric_exp": (
        "SymmetricExp(n=2)",
        "Real[Fin 2, Fin 2]",
        SymmetricExpBijector(2),
        "positive_definite",
    ),
    "cholesky_product": (
        "CholeskyProduct(n=2)",
        "Real[Fin 2, Fin 2]",
        CholeskyBijector(2),
        "positive_definite",
    ),
    "householder": (
        f"Householder(vectors={_literal(NORMALS)})",
        "Real[Fin D]",
        HouseholderBijector(torch.tensor(NORMALS, dtype=torch.float64)),
        "real",
    ),
}


def _source(transform: str, value_type: str) -> str:
    """A module observing a value and drawing one through a bijection.

    Parameters
    ----------
    transform : str
        The bijection as QVR spells it.
    value_type : str
        The type of the value it returns.

    Returns
    -------
    str
        The module, with ``observed`` scoring a datum ``y`` and ``drawn``
        sampling ``q``.
    """
    base = f"MultivariateNormal(loc=m, scale_tril={_literal(SCALE_TRIL)})"
    return f"""object D : FinSet 3
object Values : Real 1

program observed(y : {value_type}, m : Real[Fin D]) : D -> Values
    let s <- sample Normal(loc=0.0, scale=1.0)
    observe y <- Transformed(base={base}, transforms={transform})
    return s

program drawn(m : Real[Fin D]) : D -> Values
    let q <- sample Transformed(base={base}, transforms={transform})
    return q
export observed
export drawn
"""


def _lower_triangle(y: Tensor) -> Tensor:
    """The lower triangle of a square matrix with its diagonal, row by row.

    Parameters
    ----------
    y : Tensor
        A square matrix.

    Returns
    -------
    Tensor
        Its lower-triangle entries.
    """
    rows, columns = torch.tril_indices(y.shape[-1], y.shape[-1])
    return y[..., rows, columns]


def _volume(forward: Callable[[Tensor], Tensor], x: Tensor, kind: str) -> Tensor:
    """The log volume factor of a map in its codomain's measure.

    Parameters
    ----------
    forward : Callable[[Tensor], Tensor]
        The map.
    x : Tensor
        The coordinates.
    kind : str
        The codomain's support kind.

    Returns
    -------
    Tensor
        ``0.5 log det(J^T J)`` of the flattened map onto the Stiefel
        manifold; otherwise the log absolute determinant of the square
        Jacobian in the codomain's chart.
    """
    if kind == "stiefel":
        jacobian = cast(Tensor, torch.func.jacrev(lambda v: forward(v).reshape(-1))(x))
        return 0.5 * torch.linalg.slogdet(jacobian.mT @ jacobian).logabsdet
    chart = _lower_triangle if kind == "positive_definite" else (lambda v: v)
    jacobian = cast(Tensor, torch.func.jacrev(lambda v: chart(forward(v)))(x))
    return torch.linalg.slogdet(jacobian).logabsdet


def _oracle(case: str) -> tuple[Tensor, float]:
    """The observed value of a case and its log joint at ``s = SCALE``.

    Parameters
    ----------
    case : str
        The case.

    Returns
    -------
    tuple[Tensor, float]
        ``y = f(x)`` at the known coordinates ``x``, and
        ``log N(s; 0, 1) + log p(x) - log vol f'(x)``.
    """
    _, _, bijector, kind = CASES[case]
    x = torch.tensor(COORDINATES, dtype=torch.float64)
    base = torch.distributions.MultivariateNormal(
        torch.tensor(LOC, dtype=torch.float64),
        scale_tril=torch.tensor(SCALE_TRIL, dtype=torch.float64),
    )
    prior = torch.distributions.Normal(
        torch.tensor(0.0, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64)
    )
    joint = (
        prior.log_prob(torch.tensor(SCALE, dtype=torch.float64))
        + base.log_prob(x)
        - _volume(bijector.forward, x, kind)
    )
    return bijector.forward(x).detach(), float(joint)


def _checked(case: str) -> QiecModule:
    """The checked module of a case.

    Parameters
    ----------
    case : str
        The case.

    Returns
    -------
    QiecModule
        The module.
    """
    transform, value_type, _, _ = CASES[case]
    lowered = lower_flat_to_qiec(
        interpret_source(_source(transform, value_type)),
        module_name=case,
        file_path=f"{case}.qvr",
    )
    validate_module(lowered)
    return lowered


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_reference_machine_scores_the_pushforward(case: str) -> None:
    """The reference machine gives the oracle's log joint to float64 rounding."""
    y, expected = _oracle(case)
    run = run_program(
        _checked(case),
        "observed",
        data={"y": y.tolist(), "m": list(LOC)},
        sites={"s": SCALE},
    )
    assert float(run.log_joint) == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_compiled_runtime_scores_the_pushforward(case: str) -> None:
    """The compiled runtime gives the oracle's log joint to float64 rounding."""
    transform, value_type, _, _ = CASES[case]
    y, expected = _oracle(case)
    trace = (
        Model(_source(transform, value_type), entry="observed")
        .bind({"y": y, "m": torch.tensor(LOC, dtype=torch.float64)})
        .trace({"s": torch.tensor(SCALE, dtype=torch.float64)})
    )
    assert trace.log_joint is not None
    assert float(trace.log_joint.sum()) == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("case", ["cayley", "symmetric_exp", "cholesky_product"])
def test_a_draw_lands_on_the_manifold_and_replays_to_its_density(case: str) -> None:
    """A reference draw is a frame or a positive-definite matrix, and its
    score is the oracle's density at its coordinates."""
    _, _, bijector, kind = CASES[case]
    module = _checked(case)
    base = torch.distributions.MultivariateNormal(
        torch.tensor(LOC, dtype=torch.float64),
        scale_tril=torch.tensor(SCALE_TRIL, dtype=torch.float64),
    )
    for _ in range(3):
        run = sample_program(module, "drawn", data={"m": list(LOC)})
        value = torch.as_tensor(run.value, dtype=torch.float64)  # type: ignore[arg-type]
        if kind == "stiefel":
            assert value.shape == (3, 2)
            torch.testing.assert_close(
                value.mT @ value,
                torch.eye(2, dtype=torch.float64),
                rtol=0.0,
                atol=1e-12,
            )
        else:
            assert value.shape == (2, 2)
            torch.testing.assert_close(value, value.mT, rtol=0.0, atol=1e-12)
            assert bool((torch.linalg.eigvalsh(value) > 0.0).all())
        x = bijector.inverse(value)
        expected = float(base.log_prob(x) - _volume(bijector.forward, x, kind))
        assert float(run.log_joint) == pytest.approx(expected, rel=1e-10, abs=1e-10)


REFUSALS = {
    "cayley-dimension": ("Cayley(n=4, k=2)", "Real[Fin 4, Fin 2]", "5 entries"),
    "cayley-frame": ("Cayley(n=2, k=3)", "Real[Fin 2, Fin 3]", "1 <= k <= n"),
    "cayley-static": ("Cayley(n=t, k=2)", "Real[Fin 3, Fin 2]", "integer literal"),
    "symmetric-exp-order": ("SymmetricExp(n=3)", "Real[Fin 3, Fin 3]", "6 entries"),
    "cholesky-product-order": (
        "CholeskyProduct(n=1)",
        "Real[Fin 1, Fin 1]",
        "1 entries",
    ),
    "householder-length": (
        "Householder(vectors=[[1.0, 0.0], [0.0, 1.0]])",
        "Real[Fin D]",
        "normals' length",
    ),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_an_ill_shaped_manifold_map_is_refused(case: str) -> None:
    """A map whose sizes do not fit the base's coordinates is refused when
    the module is checked."""
    transform, value_type, message = REFUSALS[case]
    source = _source(transform, value_type).replace("(y : ", "(t : Int, y : ", 1)
    with pytest.raises(QiecDiagnosticError, match=message):
        lower_flat_to_qiec(interpret_source(source), module_name="b", file_path="b.qvr")


@pytest.mark.parametrize("target", available_targets())
@pytest.mark.parametrize("case", sorted(CASES))
def test_every_target_refuses_a_manifold_pushforward(case: str, target: str) -> None:
    """No transpile target renders a pushforward through a manifold map."""
    transform, value_type, _, _ = CASES[case]
    with pytest.raises(UnsupportedConstruct) as caught:
        transpile(parse(_source(transform, value_type)), target=target)
    (kind,) = caught.value.kinds
    assert kind.startswith("pushforward:event-bijector:")
