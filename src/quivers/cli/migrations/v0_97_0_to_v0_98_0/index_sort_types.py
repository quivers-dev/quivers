"""A finite index sort read as the type of its elements.

The grammar is unchanged. An index sort whose constructors take no
arguments, ``index Dir = Fwd | Bwd``, now also denotes a type wherever a
type stands, and an axis written with its name ranges over that type. A
released axis ``Real[Dir]`` keeps its elements, their order and the
selections that name them, as the probe shows and as the values recorded
with the released package confirm.

A bare constructor name that v0.97.0 settled by precedence has more than
one reading in the working compiler, which refuses it where it is written.
Where a family and an index sort both declare the name and no type is
expected, the released reading was the family's constructor. Where two
axes of one tensor both have the name, the released reading was the first
such axis, and `selection_order` refuses the selection. The hop refuses
the file at the name with the compiler's finding, and the qualified name states the reading meant. The compiler is
asked about the first form only where a family and a finite index sort of
the files migrated together share a constructor's name, since only there
can it arise among them. A sort another file declares does not compete
with a family of the file itself, which keeps its released reading. A
search of the repository's sources found
neither form.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import Cut, Edit, Feature, IdentityProbe
from quivers.cli.migrations._unit import FileContext
from quivers.cli.migrations.v0_97_0_to_v0_98_0._refusals import (
    NewRefusal,
    no_sites,
    refused_at,
)

__all__: list[str] = []

_REMEDY = (
    "qualify the constructor: v0.97.0 read a name a family and an index sort "
    "both declare as the family's"
)

_refuse_ambiguous = refused_at(
    NewRefusal(
        kinds=("identifier",),
        codes=("qiec-ambiguous",),
        change="a constructor of an index sort is now also a value",
        remedy=_REMEDY,
        exact=True,
    )
)


_INDEX_SORT = re.compile(rb"^[ \t]*(?:export[ \t]+)?index[ \t]+\w+[ \t]*=(.*)$", re.M)
_FAMILY_CONSTRUCTOR = re.compile(rb"^[ \t]*constructor[ \t]+(\w+)", re.M)


def shared_constructors(sources: Iterable[bytes]) -> frozenset[bytes]:
    """The names both a family and an index sort of some sources declare.

    The names are read from the text, so an index sort that is not finite
    counts too. A name found here only has the compiler asked; the compiler
    decides whether it is ambiguous anywhere.

    Parameters
    ----------
    sources : Iterable[bytes]
        The sources of the files migrated together.

    Returns
    -------
    frozenset[bytes]
        The shared names.
    """
    families: set[bytes] = set()
    sorts: set[bytes] = set()
    for source in sources:
        families.update(_FAMILY_CONSTRUCTOR.findall(source))
        for constructors in _INDEX_SORT.findall(source):
            sorts.update(re.findall(rb"\w+", constructors))
    return frozenset(families & sorts)


def refuse_shared_constructors(view: SchemaView, context: FileContext) -> list[Edit]:
    """Refuse a bare constructor name a family and an index sort both declare.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the migrated file.
    context : FileContext
        The file's place in the unit, through which the target compiler
        checks it.

    Returns
    -------
    list[Edit]
        Nothing: the name is never rewritten.

    Raises
    ------
    MigrationError
        If the compiler refuses such a name of the file as ambiguous.
    """
    unit = context.unit
    if not shared_constructors(item.source for item in (*unit.files, *unit.context)):
        return []
    return _refuse_ambiguous(view, context)


_RELEASED = b"""index Dir = Fwd | Bwd

define weights() : Real[Dir] !{} =
    return for d : Dir. 1.5

define total(w : Real[Dir]) : Real !{} =
    return w[Fwd] + 2.0 * w[Bwd]
"""

_CONSTRUCTOR = b"""index Dir = Fwd | Bwd

family Mode : Type
    constructor Fwd : Mode
    constructor Rev : Mode

define code(m : Mode) : Real !{} =
    case m
        Fwd =>
            return 1.0
        Rev =>
            return 2.0

define main() : Real !{} =
    let m = Fwd
    let r <- code(m)
    return r
"""

_SELECTION = b"""index Dir = Fwd | Bwd
index Way = Up | Fwd

define pick(t : Real[Dir, Way]) : Real[Way] !{} =
    return t[Fwd]
"""


FEATURE = Feature(
    name="index_sort_types",
    handles=("qiec-ambiguous",),
    unit_collectors=(refuse_shared_constructors,),
    site_bound=no_sites,
    probes=(IdentityProbe(name="axes-over-an-index-sort", source=_RELEASED),),
    cuts=(
        Cut(
            name="constructor-of-a-family-and-a-sort",
            source=_CONSTRUCTOR,
            line=15,
            column=13,
            replacement="it is declared as Mode.Fwd, Dir.Fwd; qualify it",
        ),
        Cut(
            name="constructor-of-two-axes",
            source=_SELECTION,
            line=5,
            column=12,
            replacement="qualify it with its object",
        ),
    ),
)
