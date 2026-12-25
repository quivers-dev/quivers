"""A program's let step that states its type.

The grammar extends one rule and drops nothing. A let step may state the
type of its value, ``let s : Real = 2``, read as ``let s = (2 : Real)``;
at v0.97.0 the colon was a syntax error. A released let step states no
type, parses to the same tree at both revisions and keeps its meaning, as
the probe shows for a computed value and a constructor, beside the draw
binder ``let x : Row <-``, which names a plate and is another rule. No word becomes a keyword, and the hop has
nothing to rewrite.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

_RELEASED = b"""object Row : FinSet 1
object Out : Real 1

family Coin : Type
    constructor Heads : Coin
    constructor Tails : Coin

program out(a : Real) : Row -> Out
    let s = a + 1.0
    let c = Coin.Heads
    let x : Row <- sample Normal(loc=0.0, scale=1.0)
    let t = s + x
    return t
"""


FEATURE = Feature(
    name="program_let_types",
    probes=(IdentityProbe(name="let-steps-without-types", source=_RELEASED),),
)
