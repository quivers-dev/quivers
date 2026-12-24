"""What a declared distribution may state and what may name its binders.

The grammar is unchanged for a ``distribution`` declaration, and forms
v0.97.0 refused gain a meaning. A sampler whose row names a ``Random``
instance may perform nothing, and is then a point mass at the value it
returns; v0.97.0 refused the body for performing less than its row, and
refused to sample a sampler with an empty row. A draw may write the sizes of
a declared distribution's static binders, ``Placed[3](rate)``; v0.97.0
refused static arguments on every draw from a distribution, and refused a
declaration with a binder that no shape fixes. Every declaration v0.97.0
accepted keeps its meaning: the probe holds one whose sampler draws and one
whose binder its value's shape fixes, and both are drawn from and observed.
No word becomes a keyword, and the hop has nothing to rewrite.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

_RELEASED = b"""instance random : Random

object Row : FinSet 3

distribution Shifted(loc : Real, scale : Real) [scale=positive] : Real
    define log_density(y : Real) : Real !{} =
        let z = (y - loc) / scale
        return -0.5 * z * z - log(scale) - 0.9189385332046727
    define sample() : Real !{random} =
        let e <- perform random.sample[Real](site("e"), Normal(loc=0.0, scale=1.0))
        return loc + scale * e

distribution Flat[n : Nat](loc : Real[Fin n]) : Real[Fin n]
    define log_density(y : Real[Fin n]) : Real !{} =
        return 0.0 - sum((y - loc) * (y - loc))

program score(y : Real[Fin Row], x : Real[Fin 2]) : Row -> Row
    let mu <- sample Shifted(loc=0.0, scale=1.0)
    observe y : Row <- Shifted(loc=mu, scale=2.0)
    observe x <- Flat(loc=[0.0, 1.0])
    return y

export score
"""


FEATURE = Feature(
    name="declared_distributions",
    probes=(IdentityProbe(name="declarations-that-draw", source=_RELEASED),),
)
