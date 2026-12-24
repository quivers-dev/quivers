"""Nested ``marginalize`` blocks under an enclosing block without ``over``.

An inner block nested in an ungrouped block adds its marginal, one log
weight, to the enclosing block's weight, whether the inner block is itself
ungrouped or grouped over a plate. Each run is checked against the
closed-form sum over both latents.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_HANDLER = """\
handler weigh[A : Type] for Score : A -> A * Real with (total : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return (x, total)
    add(w : LogWeight) resumes 1 =>
        resume() with (total + weight_value(w))
"""

_UNGROUPED = f"""\
object Trial : FinSet 1
object Pair : FinSet 4

{_HANDLER}
object Flags : Bool

program joint(first : Real[Fin 4], second : Real[Fin 4], value : Real[Fin 4], outcome : Bool) : Trial -> Flags
    marginalize a : Pair <- Categorical(probs=first)
        marginalize b : Pair <- Categorical(probs=second)
            let above = select(value[a] + value[b] > 1.0, 1.0, 0.0)
            observe outcome <- Bernoulli(probs=above)
    return outcome

define weighed() : Bool * Real !{{}} =
    handle score with weigh[Bool](0.0) in
        joint([0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25], [0.0, 0.4, 0.6, 1.2], true)

define total() : Real !{{}} =
    let run <- weighed()
    return run[1]
"""

_GROUPED = f"""\
object Row : FinSet 5
object G : FinSet 2
object K1 : FinSet 2
object K2 : FinSet 3

{_HANDLER}
object Values : Real 1

program joint(first : Real[Fin 2], second : Real[Fin 3], shift : Real[Fin 2], level : Real[Fin 3], ys : Real[Fin 5], group_idx : Int[Fin 5]) : Row -> Values
    marginalize a : K1 <- Categorical(probs=first)
        marginalize b : K2 <- Categorical(probs=second)INNER
            let m = shift[a] + level[b]
            observe ys : Row <- Normal(loc=m, scale=1.0) [via=group_idx]
    return ys

define weighed() : Real[Fin 5] * Real !{{}} =
    handle score with weigh[Real[Fin 5]](0.0) in
        joint([0.3, 0.7], [0.2, 0.3, 0.5], [-0.5, 0.75], [0.0, 0.3, -1.1], [0.4, -0.2, 1.3, 0.9, -0.7], [0, 1, 1, 0, 1])

define total() : Real !{{}} =
    let run <- weighed()
    return run[1]
"""

_FIRST = (0.3, 0.7)
_SECOND = (0.2, 0.3, 0.5)
_SHIFT = (-0.5, 0.75)
_LEVEL = (0.0, 0.3, -1.1)
_YS = (0.4, -0.2, 1.3, 0.9, -0.7)
_GROUPS = (0, 1, 1, 0, 1)


def _total(source: str) -> float:
    """Run a module's ``total`` and return its value.

    Parameters
    ----------
    source : str
        The module's source.

    Returns
    -------
    float
        The accumulated log weight.
    """
    value = loads(source).run("total").value
    assert isinstance(value, torch.Tensor) and value.dtype == torch.float64
    return value.item()


def _normal(y: float, mean: float) -> float:
    """Return the unit-scale normal log density.

    Parameters
    ----------
    y : float
        The observation.
    mean : float
        The location.

    Returns
    -------
    float
        ``log N(y; mean, 1)``.
    """
    return -0.5 * (y - mean) ** 2 - 0.5 * math.log(2.0 * math.pi)


def test_an_ungrouped_block_nested_in_an_ungrouped_block_sums_both_latents() -> None:
    """The inner marginal joins the outer block's weight as one log weight."""
    first = (0.1, 0.2, 0.3, 0.4)
    value = (0.0, 0.4, 0.6, 1.2)
    mass = sum(
        first[a] * 0.25 for a in range(4) for b in range(4) if value[a] + value[b] > 1.0
    )
    assert mass == pytest.approx(0.625, abs=1e-15)
    assert _total(_UNGROUPED) == pytest.approx(math.log(mass), abs=1e-12)


def test_a_grouped_block_nested_in_an_ungrouped_block_sums_its_groups() -> None:
    """The inner block's per-group marginals sum into the outer log weight."""
    per_outer = []
    for a, weight in enumerate(_FIRST):
        groups = 0.0
        for group in (0, 1):
            rows = [y for y, g in zip(_YS, _GROUPS, strict=True) if g == group]
            groups += torch.logsumexp(
                torch.tensor(
                    [
                        math.log(_SECOND[b])
                        + sum(_normal(y, _SHIFT[a] + _LEVEL[b]) for y in rows)
                        for b in range(3)
                    ],
                    dtype=torch.float64,
                ),
                0,
            ).item()
        per_outer.append(math.log(weight) + groups)
    expected = torch.logsumexp(torch.tensor(per_outer, dtype=torch.float64), 0)
    observed = _total(_GROUPED.replace("INNER", " [over=G]"))
    assert observed == pytest.approx(expected.item(), abs=1e-12)


def test_an_ungrouped_block_nested_in_a_grouped_block_is_refused() -> None:
    """A block grouped over a plate takes only grouped inner blocks."""
    source = _GROUPED.replace(
        "Categorical(probs=first)", "Categorical(probs=first) [over=G]"
    ).replace("INNER", "")
    with pytest.raises(QiecDiagnosticError, match="must be grouped itself"):
        loads(source)
