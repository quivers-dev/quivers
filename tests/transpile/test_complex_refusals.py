"""Every transpile target refuses complex numbers and the spectral kernels.

No target declares the ``complex`` QIEC capability or a spelling of a
spectral kernel or a complex family, so a module using any of them is
refused with an error that names the construct, never rendered with the
imaginary parts dropped.
"""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.transpile import UnsupportedConstruct
from quivers.transpile._entry import transpile

_TARGETS = (
    "stan",
    "pyro",
    "numpyro",
    "pymc",
    "turing",
    "edward2",
    "gen",
    "jags",
    "bugs",
    "church",
    "webppl",
)

_COMPUTATION = """define f(x : Real) : Real !{} =
    let z = complex(x, x)
    return re(z * z)
"""

_FAMILY = """object Dim : FinSet 2
object One : FinSet 1
program p(mu : Real[Fin Dim]) : One -> One
    let z <- sample ComplexNormal(loc=mu, covariance_matrix=[[2.0, 0.5], [0.5, 1.0]]) [over=Dim]
    return z
export p
"""

_SPECTRAL = """object One : FinSet 1
program p(x : Real[Fin 8]) : One -> One
    let m = sum(abs(rdft(x)))
    observe y <- Normal(loc=m, scale=1.0)
    return y
export p
"""


@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize(
    ("source", "construct"),
    [
        (_COMPUTATION, "complex"),
        (_FAMILY, "ComplexNormal"),
        (_SPECTRAL, "rdft"),
    ],
)
def test_targets_refuse_complex_constructs(
    target: str, source: str, construct: str
) -> None:
    with pytest.raises(UnsupportedConstruct, match=construct):
        transpile(parse(source), target=target)
