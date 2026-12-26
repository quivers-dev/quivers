"""The translation cache holds no module alive.

The cache of first-order translations is keyed by the identity of the
source module and guarded by a weak reference to it, so an entry must not
hold that module strongly: a module the caller drops is collected, and its
entry goes with it.
"""

from __future__ import annotations

import gc
import weakref

import pytest

from quivers.dsl import loads
from quivers.qiec.elimination import Strategy, eliminate, is_first_order

FIRST_ORDER = "define f(x : Int) : Int !{} =\n    return x + 1\n"

HIGHER_ORDER = """\
define fold_steps(xs : Real[Fin 3], init : Real, step : Real * Real -> Real !{}) : Real !{} =
    let a <- step(init, xs[0])
    let b <- step(a, xs[1])
    let c <- step(b, xs[2])
    return c

define scaled_sum(xs : Real[Fin 3], scale : Real) : Real !{} =
    let total <- fold_steps(xs, 0.0, p -> p[0] + scale * p[1])
    return total
"""


@pytest.mark.parametrize("strategy", ["specialize", "defunctionalize"])
def test_a_first_order_module_is_collected_after_its_translation(
    strategy: Strategy,
) -> None:
    module = loads(FIRST_ORDER).qiec
    assert is_first_order(module)
    translation = eliminate(module, strategy=strategy)
    assert translation.module is module
    assert eliminate(module, strategy=strategy).module is module
    reference = weakref.ref(module)
    del module, translation
    gc.collect()
    assert reference() is None


def test_a_higher_order_module_is_collected_after_its_translation() -> None:
    module = loads(HIGHER_ORDER).qiec
    assert not is_first_order(module)
    translation = eliminate(module)
    assert translation.module is not module
    assert eliminate(module) is translation
    reference = weakref.ref(module)
    del module, translation
    gc.collect()
    assert reference() is None
