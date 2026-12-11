"""A text relation source that tests of relation members share.

`RELATIONS` declares a two-tape edit channel ``edit`` over a two-symbol
alphabet, the derived relations ``twice`` (the channel composed with
itself), ``heard`` and ``said`` (its projections), and ``weights``, which
builds the channel's weights record from four arc weights.
"""

from __future__ import annotations

RELATIONS = """import std.strings as S

object Sigma : {a, b}

relation edit [algebra=markov, states=1]
    input Sigma
    output Sigma
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=copy]
    arc 0 -> 0 [labels=(1, 1), weight=copy]
    arc 0 -> 0 [labels=(0, 1), weight=sub]
    arc 0 -> 0 [labels=(1, 0), weight=sub]
    arc 0 -> 0 [labels=(0, eps), weight=del]
    arc 0 -> 0 [labels=(1, eps), weight=del]
    arc 0 -> 0 [labels=(eps, 0), weight=ins]
    arc 0 -> 0 [labels=(eps, 1), weight=ins]
    final 0 [weight=stop]

relation twice = compose(edit, edit)
relation heard = project(twice, (1))
relation said = project(twice, (0))

define weights(copy : Real, sub : Real, del : Real, ins : Real) : edit.Weights !{} =
    return {one = 1.0, copy = copy, sub = sub, del = del, ins = ins, stop = 0.9}
"""
