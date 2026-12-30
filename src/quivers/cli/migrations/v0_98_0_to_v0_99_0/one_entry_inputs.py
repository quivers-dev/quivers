"""An input that sizes a vector returned at one number is declared.

At v0.98.0 a program that returned a draw at ``Real 1`` or ``Complex 1`` gave
the axes of the draw one entry each, where only the input data sized them::

    program m : Row -> Real 1
        let x <- sample MultivariateNormal(loc=mu, scale_tril=L)
        return x

read ``mu`` at ``Real[Fin 1]`` and ``L`` at ``Real[Fin 1, Fin 1]``. A
returned vector may lead with plates, so the codomain now says nothing of its
length, and a law the compiled runtime builds only at a known length is
refused.

The hop declares each input that shares such an axis with the draw, at the
type v0.98.0 read it at. A law of points of a simplex is built at any length
and keeps its undeclared input: at the one entry v0.98.0 admitted, its draw and
its density are the same.

A header that names its domain parameters without types cannot declare
another, and an input with a further open axis has no type to write. Both are
refused.
"""

from collections.abc import Sequence

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
    insert_at,
    line_column,
)
from quivers.cli.migrations._unit import (
    FileContext,
    LocatedCodomain,
    LocatedDraw,
    LocatedInput,
)
from quivers.cli.migrations.v0_97_0_to_v0_98_0.codomain_objects import (
    _programs,
    _shared_headers,
)

__all__: list[str] = []


def _sized(
    factors: Sequence[LocatedCodomain], draws: Sequence[LocatedDraw]
) -> dict[str, tuple[LocatedInput, frozenset[str]]]:
    """The inputs v0.98.0 gave one entry, of the laws that need a length.

    Parameters
    ----------
    factors : Sequence[LocatedCodomain]
        The compared factors of one program.
    draws : Sequence[LocatedDraw]
        Its draws.

    Returns
    -------
    dict[str, tuple[LocatedInput, frozenset[str]]]
        Each input by its name, in the order the program reads them, with
        the axes that have one entry.
    """
    single = frozenset(axis for factor in factors for axis in factor.open_axes)
    return {
        item.name: (item, single)
        for draw in draws
        if draw.fixed_event
        and not single.isdisjoint(draw.extents[len(draw.extents) - draw.event_rank :])
        for item in draw.inputs
        if not single.isdisjoint(item.open_axes)
    }


def _declared(place: str, item: LocatedInput, single: frozenset[str]) -> str:
    """The declaration of an input at the type v0.98.0 read it at.

    Parameters
    ----------
    place : str
        The program's line and column, for the refusal.
    item : LocatedInput
        The input.
    single : frozenset[str]
        The axes that have one entry.

    Returns
    -------
    str
        ``mu : Real[Fin 1]``, say.

    Raises
    ------
    MigrationError
        If only the data fix another axis of the input.
    """
    if not single.issuperset(item.open_axes):
        raise MigrationError(
            f"{place}: this program's codomain gave the input {item.name!r} one "
            "entry along an axis, and only the input data size another of its "
            "axes; declare its type among the program's parameters, with a "
            "static parameter for that size"
        )
    axes = ", ".join(
        "Fin 1" if extent in single else f"Fin {extent}" for extent in item.extents
    )
    return f"{item.name} : {item.element}[{axes}]"


def _insertion(view: SchemaView, header: str, place: str, text: str) -> Edit:
    """Add value parameters to a program header.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    header : str
        A program declaration, or a program a signature states.
    place : str
        The program's line and column, for the refusal.
    text : str
        The parameters, joined by commas.

    Returns
    -------
    Edit
        Their insertion after the typed parameters, or a list of them where
        the header has none.

    Raises
    ------
    MigrationError
        If the header names its domain parameters without types.
    """
    if view.fields(header, "params"):
        raise MigrationError(
            f"{place}: this program's codomain gave inputs it does not declare one "
            f"entry, and they have to be declared, as `{text}`, which a list of "
            "parameters without types cannot do; write the type of each parameter"
        )
    declared = view.fields(header, "parameters")
    if declared:
        return insert_at(max(view.span(item)[1] for item in declared), f", {text}")
    domain = view.field(header, "domain")
    assert domain is not None
    start = view.span(header)[0]
    colon = view.source.rindex(b":", start, view.span(domain)[0])
    written = view.source[start:colon].rstrip()
    return insert_at(start + len(written), f"({text})")


def one_entry_inputs(view: SchemaView, context: FileContext) -> list[Edit]:
    """Declare each input the codomain of a program gave one entry.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    context : FileContext
        The file's place in the unit, through which the compiler checks it.

    Returns
    -------
    list[Edit]
        The declarations, in each header of the program.

    Raises
    ------
    MigrationError
        At a program whose header cannot declare the input.
    """
    checked = context.unit.checked(context.path)
    edits: dict[int, Edit] = {}
    for program in _programs(view):
        line, column = line_column(view.source, view.span(program)[0])
        factors = [item for item in checked.codomains if item.program_line == line]
        names = {item.program for item in factors}
        sized = _sized(
            factors, [draw for draw in checked.draws if draw.program in names]
        )
        if not sized:
            continue
        place = f"line {line}, column {column}"
        text = ", ".join(_declared(place, *item) for item in sized.values())
        for header in (program, *_shared_headers(view, program)):
            edit = _insertion(view, header, place, text)
            edits[edit.start] = edit
    return list(edits.values())


_RELEASED = b"""object Row : FinSet 1

program m : Row -> Real 1
    let x <- sample MultivariateNormal(loc=mu, scale_tril=L)
    return x
"""

FEATURE = Feature(
    name="one_entry_inputs",
    unit_collectors=(one_entry_inputs,),
    site_bound=lambda view: len(_programs(view)),
    reads_settled=True,
    semantic=(
        "an input's type is part of a program's checked core, and the rewrite "
        "declares the one the source release inferred from the codomain"
    ),
    probes=(
        IdentityProbe(
            name="simplex-of-any-length",
            source=_RELEASED.replace(
                b"MultivariateNormal(loc=mu, scale_tril=L)",
                b"Dirichlet(concentration=alpha)",
            ),
        ),
        IdentityProbe(
            name="length-of-a-wider-codomain",
            source=_RELEASED.replace(b"Real 1", b"Real 3"),
        ),
    ),
    rewrites=(
        RewriteExample(
            name="location-and-scale-of-one-entry",
            source=_RELEASED,
            expected=_RELEASED.replace(
                b"program m :",
                b"program m(mu : Real[Fin 1], L : Real[Fin 1, Fin 1]) :",
            ),
        ),
    ),
)
