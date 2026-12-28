"""Retarget the finite factors that served only to name a plate in 0.98.

The compiler compares the element returned at each factor with its object.
Keep the draw's plate intact. The preceding hop already knows how to name
objects of the reported element type and retarget any shared signatures.
"""

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    line_column,
    replace_span,
)
from quivers.cli.migrations._unit import FileContext, LocatedCodomain, MigrationUnit
from quivers.dsl.program_elaboration import READING_098_CODOMAINS
from quivers.cli.migrations.v0_97_0_to_v0_98_0.codomain_objects import (
    retargeted_codomains,
    site_bound,
)
from quivers.cli.migrations.v0_97_0_to_v0_98_0.codomain_sized_draws import (
    stated_lengths,
)


def _positions(view: SchemaView, factors: list[LocatedCodomain]) -> list[Edit]:
    """Read each data-sized class as an integer only at the return."""
    if not any(item.data_sized for factor in factors for item in factor.elements):
        return []
    first = factors[0].program_line
    program = next(
        vertex.id
        for vertex in view.schema.vertices
        if view.kind(vertex.id) == "program_decl"
        and line_column(view.source, view.span(vertex.id)[0])[0] == first
    )
    start, end = view.span(program)
    returns = [
        term
        for vertex in view.schema.vertices
        if view.kind(vertex.id) == "return_step"
        and start <= view.span(vertex.id)[0] < end
        and (term := view.field(vertex.id, "return")) is not None
    ]
    if len(returns) == 1 and view.kind(returns[0]) == "let_tuple":
        returns = view.fields(returns[0], "items")
    edits: list[Edit] = []
    for factor in factors:
        if not any(item.data_sized for item in factor.elements):
            continue
        if (
            len(factor.elements) != 1
            or factor.position >= len(returns)
            or view.kind(returns[factor.position]) == "return_labeled_tuple"
        ):
            raise MigrationError(
                f"line {first}: the number of classes is given by data; "
                "read the returned class's position with int before assembling the product"
            )
        value = returns[factor.position]
        edits.append(replace_span(view, value, f"int({view.text(value)})"))
    return edits


def _check_callers(before: MigrationUnit, after: MigrationUnit) -> list[str]:
    """Refuse a rewrite that invalidates a caller checked under 0.98."""
    if before.files == after.files:
        return []
    prior = before.with_sources((item.path, item.source) for item in before.files)
    problems: list[str] = []
    for item in after.files:
        failure = after.checked(item.path).failure
        if failure is not None:
            with READING_098_CODOMAINS.set(True):
                if prior.checked(item.path).failure is None:
                    problems.append(
                        f"{item.path}: retargeting a finite return invalidates a "
                        f"previously checked program or caller: {failure}"
                    )
    return problems


def finite_codomains(view: SchemaView, context: FileContext) -> list[Edit]:
    """Select only the finite factors newly compared by this hop."""
    edits = retargeted_codomains(view, context, finite=True)
    if not edits:
        return []
    # A scalar argument to a vector family can take its event length from
    # the old codomain. Keep that length explicit in the same rewrite.
    checked = context.unit.checked(context.path)
    pending = [
        factor
        for factor in checked.codomains
        if factor.finite and not factor.fits and not factor.counted
    ]
    first = min(factor.program_line for factor in pending)
    edits.extend(
        _positions(view, [factor for factor in pending if factor.program_line == first])
    )
    if any(draw.codomain_length is not None for draw in checked.draws):
        edits.extend(stated_lengths(view, context, program_line=first))
    return edits


FEATURE = Feature(
    name="finite_codomains",
    unit_collectors=(finite_codomains,),
    site_bound=site_bound,
    verifiers=(_check_callers,),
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
