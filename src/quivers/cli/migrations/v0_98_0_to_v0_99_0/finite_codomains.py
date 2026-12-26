"""Retarget the finite factors that served only to name a plate in 0.98.

The compiler compares the element returned at each factor with its object.
Keep the draw's plate intact. The preceding hop already knows how to name
objects of the reported element type and retarget any shared signatures.
"""

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import Edit, Feature, IdentityProbe
from quivers.cli.migrations._unit import FileContext
from quivers.cli.migrations.v0_97_0_to_v0_98_0.codomain_objects import (
    retargeted_codomains,
    site_bound,
)
from quivers.cli.migrations.v0_97_0_to_v0_98_0.codomain_sized_draws import (
    stated_lengths,
)


def finite_codomains(view: SchemaView, context: FileContext) -> list[Edit]:
    """Select only the finite factors newly compared by this hop."""
    edits = retargeted_codomains(view, context, finite=True)
    if not edits:
        return []
    # A scalar argument to a vector family can take its event length from
    # the old codomain. Keep that length explicit in the same rewrite.
    checked = context.unit.checked(context.path)
    first = min(
        factor.program_line
        for factor in checked.codomains
        if factor.finite and not factor.fits and not factor.counted
    )
    if any(draw.codomain_length is not None for draw in checked.draws):
        edits.extend(stated_lengths(view, context, program_line=first))
    return edits


FEATURE = Feature(
    name="finite_codomains",
    unit_collectors=(finite_codomains,),
    site_bound=site_bound,
    reads_settled=True,
    semantic="the retargeted codomain names the object of the returned elements",
    probes=(
        IdentityProbe(
            name="finite-identity",
            source=b"""object Row : FinSet 4

program echo(x) : Row -> Row
    return x
""",
        ),
    ),
)
