"""A program inlined twice keeps one marginal helper per inlining.

Inlining renames a latent ``z`` of the inlined program to ``x$z`` for the
binder ``x``. The helper a ``marginalize`` step generates is named by that
path, ``caller.x.z_marginal``, so two inlinings of one program elaborate
side by side and each adds its own marginal.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.program_elaboration import marginal_helper_name

_SOURCE = """\
object Once : FinSet 1

handler weigh[A : Type] for Score : A -> A * Real with (total : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return (x, total)
    add(w : LogWeight) resumes 1 =>
        resume() with (total + weight_value(w))

object Values : Real 1

program one(log_frequency : Real[Fin 2], row : Real[Fin 2]) : Once -> Values
    marginalize a <- Categorical(logits=log_frequency)
        score evidence = row[a]
    return log_frequency

program frequencies(log_frequency : Real[Fin 2], log_evidence : Real[Fin 2, Fin 2]) : Once -> Values
    let row0 = log_evidence[0]
    let row1 = log_evidence[1]
    let first <- program one(log_frequency, row0)
    let second <- program one(log_frequency, row1)
    return log_frequency

define weighed() : Real[Fin 2] * Real !{} =
    handle score with weigh[Real[Fin 2]](0.0) in
        frequencies([log(3.0), 0.0], [[log(0.8), log(0.2)], [log(0.1), log(0.7)]])

define total() : Real !{} =
    let run <- weighed()
    return run[1]
"""


def test_two_inlinings_of_a_marginalizing_program_each_add_their_marginal() -> None:
    """Each inlined block sums its own latent out of its own row."""
    value = loads(_SOURCE).run("total").value
    assert isinstance(value, torch.Tensor) and value.dtype == torch.float64
    first = 0.75 * 0.8 + 0.25 * 0.2
    second = 0.75 * 0.1 + 0.25 * 0.7
    assert (first, second) == pytest.approx((0.65, 0.25), abs=1e-15)
    assert value.item() == pytest.approx(math.log(first * second), abs=1e-12)


def test_an_inlined_latent_names_its_helper_by_its_binder_path() -> None:
    """The helper of ``first$a`` is the member ``first.a_marginal``."""
    assert marginal_helper_name("frequencies", "a") == "frequencies.a_marginal"
    assert (
        marginal_helper_name("frequencies", "first$a") == "frequencies.first.a_marginal"
    )
    assert marginal_helper_name("outer", "x$y$z") == "outer.x.y.z_marginal"
    module = loads(_SOURCE).qiec
    assert module is not None
    names = {item.name for item in module.computations}
    assert {"frequencies.first.a_marginal", "frequencies.second.a_marginal"} <= names
