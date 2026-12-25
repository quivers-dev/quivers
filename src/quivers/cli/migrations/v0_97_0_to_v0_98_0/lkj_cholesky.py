"""Keep the native meaning of the retired correlation-factor family.

The two names took the same concentration and denoted a distribution
over lower triangular factors. Some backends emitted a law on correlation
matrices for the old name. A migration note asks the author to regenerate
the target programs, even when the QVR program made no use of a density.
"""

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
)
from quivers.cli.migrations._unit import FileContext

__all__: list[str] = []

_OLD = "LKJCorrelationFactor"
_NEW = "LKJCholesky"
_SLOTS = {
    "sample_step": "morphism",
    "observe_step": "morphism",
    "marginalize_step": "morphism",
    "let_call": "func",
    "morphism_decl": "init",
    "morphism_init_family": "family",
    "family_call_arg": "family",
}


def _rename(view: SchemaView, context: FileContext) -> list[Edit]:
    """Rename family references, leaving user declarations and their uses alone."""
    if _OLD.encode() not in view.source:
        return []
    edits: list[Edit] = []
    for vertex in view.schema.vertices:
        field = _SLOTS.get(view.kind(vertex.id))
        if field is None:
            continue
        name = view.field(vertex.id, field)
        if name is None or view.text(name) != _OLD:
            continue
        start, end = view.span(name)
        if context.unit.referent(context.path, start) is not None:
            continue
        edits.append(
            Edit(
                start=start,
                end=end,
                replacement=_NEW,
                note=(
                    "LKJCholesky preserves the law on Cholesky factors. "
                    "Regenerate any transpiled programs. Some v0.97.0 targets "
                    "used the density of a full correlation matrix."
                ),
            )
        )
    return edits


_DRAW = b"""object Dim : FinSet 3
program p : Dim -> Dim
    let eta <- sample HalfNormal(scale=1.0)
    let c : Dim <- sample LKJCorrelationFactor(concentration=eta)
    return c
export p
"""

FEATURE = Feature(
    name="lkj_cholesky",
    unit_collectors=(_rename,),
    site_bound=lambda view: view.source.count(_OLD.encode()),
    emits=(_NEW,),
    semantic=(
        "the checked family identity changes. LKJCholesky scores the "
        "normalized Cholesky-factor density also on the reference machine"
    ),
    probes=(
        IdentityProbe(
            name="declared-morphism",
            source=b"""object Obs : Real 1
morphism LKJCorrelationFactor : Obs -> Obs [role=kernel] ~ Normal
program p : Obs -> Obs
    let x <- sample LKJCorrelationFactor
    return x
export p
""",
        ),
    ),
    rewrites=(
        RewriteExample(
            name="computed-concentration",
            source=_DRAW,
            expected=_DRAW.replace(_OLD.encode(), _NEW.encode()),
        ),
    ),
)
