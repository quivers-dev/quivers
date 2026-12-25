"""An effect law may be assumed rather than checked.

An ``effect_law`` declaration may carry the bare option ``assumed``: the law
is recorded as an assumption of the code that relies on it, and no handler
is checked against it. The grammar is unchanged: an option block already
held bare options. At v0.97.0 the compiler refused ``assumed`` as an
unknown effect law option ("unexpected effect law option 'assumed'"), so
no released program that loads writes it, and every released law keeps its
options, its tree and its check. The probe pins a released local-theory
law.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe

FEATURE = Feature(
    name="effect_law_assumptions",
    probes=(
        IdentityProbe(
            name="checked-local-law",
            source=b"""effect World
    holds : Bool -> Bool

instance world : World

define read_twice(f : Bool) : Bool !{world} =
    let first <- perform world.holds(f)
    let second <- perform world.holds(f)
    if first then
        return second
    else
        return true

define agreed(f : Bool) : Bool !{} =
    return true

effect_law stable_reading [instance=world, operations=[holds], left=read_twice, right=agreed]
""",
        ),
    ),
)

__all__: list[str] = []
