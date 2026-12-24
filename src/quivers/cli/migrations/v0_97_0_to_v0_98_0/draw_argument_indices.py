"""An index in a draw's argument, which takes any index expression.

The grammar reads the index of a draw argument, ``loc=w[i]``, with the rule
a `let` expression's index has, so ``w[2]``, ``w[i + 1]``, ``w[int(i)]`` and
``t[1, j]`` are indices of an argument too. v0.97.0 read the index with the
object rule and its parser refused every index but a bare name, so a
released index is one name. It parses to a variable where it parsed to an
object atom, names the same index and keeps its meaning, as the probe
shows. No word becomes a keyword, and this row has nothing to rewrite. A
class position in a draw argument's index is `class_draw_positions`' to
rewrite.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

_RELEASED = b"""object Item : FinSet 3
object Out : Real 1

program out : Item -> Out
    let w = [0.0, 1.0, 2.0]
    let s = [1.0, 2.0, 3.0]
    let i : Item <- sample Categorical(probs=[0.2, 0.3, 0.5])
    let x : Item <- sample Normal(loc=w[i], scale=s[i])
    return x
"""


FEATURE = Feature(
    name="draw_argument_indices",
    probes=(
        IdentityProbe(
            name="draw-argument-indices-by-name",
            source=_RELEASED,
            reshaped=(
                "a bare name in a draw argument's index is a variable of the "
                "let index rule instead of an object atom, at the same span"
            ),
        ),
    ),
)
