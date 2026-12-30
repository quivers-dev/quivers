"""A written argument lies in the set its family's record names.

A family's record states one set for each parameter, and for some families a
relation between two. The compiler now refuses a written argument that names
no law: a zero scale, a probability above one, a low endpoint above the high
one. v0.97.0 accepted such a source when it was checked, and what followed
depended on the consumer. The compiled runtime refused most of them at the
first call. The reference machine refused some, and scored others with the
formula, so ``Bernoulli(probs=1.5)`` observed at ``true`` had log density
``0.405...``. Transpilation wrote the argument into the target program.

No law corresponds to such an argument, so no rewrite keeps a meaning, and
the hop refuses the file at the argument.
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
    kinds=("named_draw_arg", "let_named_argument"),
    codes=("qiec-parameter",),
    change=(
        "a written argument must now lie in its parameter's set, and v0.97.0 "
        "left one outside it to each consumer"
    ),
    remedy="write an argument for which the family has a law",
    enclosing=True,
)

_MEMBERS = b"""object One : FinSet 1

program seen : One -> One
    let z <- sample Normal(loc=0.0, scale=1.0)
    let u <- sample Uniform(low=0.0, high=1.0)
    observe y <- Normal(loc=z, scale=2.0)
    return z

export seen
"""

FEATURE = Feature(
    name="parameter_sets",
    handles=("qiec-parameter",),
    unit_collectors=(refused_at(_REFUSAL),),
    site_bound=no_sites,
    probes=(IdentityProbe(name="arguments-inside-their-sets", source=_MEMBERS),),
)
