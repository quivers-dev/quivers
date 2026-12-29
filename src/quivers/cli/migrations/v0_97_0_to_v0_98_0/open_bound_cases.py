"""A case over an open deduction bound's items is judged at the definition.

In ``define f(module K : Deduction extends S, x : K.Item)``, a deduction
the caller passes may add constructors to ``S``, so ``K.Item`` holds values
no branch written against ``S`` names. A case over such a value is now
judged once, at the definition, against the bound: its last ``_ =>`` case
is required, and it is never redundant at an instance.

v0.97.0 judged the case at each instance instead. Its ``qvr test`` and its
loader ran a case with no last case wherever every instance added nothing
to the bound, while its ``qvr check`` refused the same file. The hop cannot
write the value an author's last case returns, so it refuses the file at
the case the compiler refuses, and the author adds the last case. A case
with a last case, which v0.97.0 refused as redundant at an instance adding
nothing, now checks and migrates unchanged.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe
from quivers.cli.migrations.v0_97_0_to_v0_98_0._refusals import (
    NewRefusal,
    no_sites,
    refused_at,
)

__all__: list[str] = []

_REFUSAL = NewRefusal(
    kinds=("qiec_case_computation",),
    codes=("qiec-coverage",),
    change=(
        "a case over the items of an open deduction bound is now judged once, "
        "at the definition, against the bound, and v0.97.0 ran this one at "
        "each instance, where no instance added a constructor"
    ),
    remedy="add a last `_ =>` case, which the definition's bound requires",
    exact=True,
)

FEATURE = Feature(
    name="open_bound_cases",
    handles=("qiec-coverage",),
    unit_collectors=(refused_at(_REFUSAL),),
    site_bound=no_sites,
    probes=(
        IdentityProbe(
            name="open-bound-case-with-a-last-case",
            source=b"""import std.semiring

object Domain : FinSet 1

deduction signature Core
    atoms need, done
    constructor leaf : String -> Item
    constructor wrap : Item -> Item
    rule demand : need(X) |- done(X)

deduction Plain[W = std.semiring.Boolean] : Domain -> Domain
    extends Core

deduction Marked[W = std.semiring.Boolean] : Domain -> Domain
    extends Core
    constructor mark : String -> Item
    rule marked : need(mark(S)) |- done(mark(S))

define depth(module K : Deduction[W = std.semiring.Boolean] extends Core, x : K.Item) : Int !{} =
    case x
        K.leaf(_) =>
            return 1
        K.wrap(inner) =>
            let d <- depth(K, inner)
            return d + 1
        K.need(_) =>
            return 0
        K.done(_) =>
            return 0
        _ =>
            return 0

test "the case at the bound's own constructors" =
    expect depth(Plain, Plain.wrap(Plain.leaf("a"))) == 2

test "the same case at a constructor that only the extension has" =
    expect depth(Marked, Marked.wrap(Marked.mark("m"))) == 1
""",
        ),
    ),
)
