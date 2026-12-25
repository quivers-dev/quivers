"""Every target refuses the complex constructs it has no form for.

Pyro, NumPyro, Stan, Turing and Gen carry complex values; every other
target computes them as pairs of reals (see `test_complex_pairs`), and
every target draws a complex normal vector through the multivariate
normal of its coordinates (see `test_complex_laws`). A complex Wishart
matrix has no real family it is drawn through, so every target refuses
``ComplexWishart``, naming it, as it refuses any kernel without a host
function of the same meaning.
"""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.transpile import UnsupportedConstruct
from quivers.transpile._entry import transpile

_TARGETS = (
    "pyro",
    "numpyro",
    "stan",
    "turing",
    "gen",
    "pymc",
    "edward2",
    "jags",
    "bugs",
    "church",
    "webppl",
)

_FAMILY = """object Dim : FinSet 2
object One : FinSet 1
object ComplexValues : Complex 1

program p(scale : Complex[Fin Dim, Fin Dim]) : One -> ComplexValues
    let w <- sample ComplexWishart(df=4.5, covariance_matrix=scale) [over=[Dim, Dim]]
    return w
export p
"""

_FILTER = """object One : FinSet 1
object Values : Real 1

program p(x : Real[Fin 8]) : One -> Values
    let m = sum(convolve(x, [0.25, 0.5, 0.25]))
    observe y <- Normal(loc=m, scale=1.0)
    return y
export p
"""


@pytest.mark.parametrize("target", _TARGETS)
def test_every_target_refuses_the_complex_wishart_family_by_name(target: str) -> None:
    with pytest.raises(UnsupportedConstruct) as refused:
        transpile(parse(_FAMILY), target=target)
    kinds = refused.value.kinds
    assert any(
        kind.startswith("family:") and "ComplexWishart" in kind for kind in kinds
    ), kinds


@pytest.mark.parametrize("target", _TARGETS)
def test_every_target_refuses_a_kernel_it_has_no_function_for(target: str) -> None:
    with pytest.raises(UnsupportedConstruct, match="convolve"):
        transpile(parse(_FILTER), target=target)
