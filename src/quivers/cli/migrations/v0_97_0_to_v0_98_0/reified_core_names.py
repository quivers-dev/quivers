"""A reified categorial signature's item family lists ``span`` before the slashes.

A signature that derives a class for its items, such as
``std.grammar.ccg.Reified``, has one item family for each way an extension
fixes the slots its own rules leave open, and the family's name lists those
sorts atom by atom, in the order the signature reaches the atoms:
``Reified.at_Fwd_item_item_Bwd_item_item_span_int_int_item``. The standard
signatures now take ``S`` and ``span`` from ``std.grammar.Chart``, which
they extend, so ``span`` comes before the atoms ``Fwd`` and ``Bwd`` they
declare. The family and its constructors are unchanged; its name is
``Reified.at_span_int_int_item_Fwd_item_item_Bwd_item_item``.

The hop finds the names from the deductions of the unit. For each signature
a deduction extends, it asks the compiler for the family's name twice, with
the signature's atoms in the order of v0.97.0 and in today's, and renames
the first to the second where a source writes it after the signature's name.
A name that a renamed signature and another one of the same name both have is
refused, since the hop reads a signature by the last part of its path.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    RewriteExample,
    is_identifier_kind,
    refusal,
)
from quivers.cli.migrations._unit import FileContext, MigrationUnit
from quivers.dsl.ast_nodes import DeductionCore, DeductionDecl
from quivers.dsl.deduction_composition import CompositionError, assemble_deductions
from quivers.dsl.deduction_reification import (
    ReificationError,
    core_instantiation,
    slot_sorts,
)
from quivers.dsl.modules.interpret import interpret
from quivers.qiec.names import split_module

__all__: list[str] = []

_CHART = "std.grammar:Chart"
_ITEM = "span"
_SLASHES = ("Fwd", "Bwd")
"""The atoms each standard signature declared in one ``atoms`` line with, and before, ``span``."""

_INSTANCE = re.compile(rb"([A-Za-z_][A-Za-z0-9_]*)\s*\.\s*(at_[A-Za-z0-9_]+)")


def _released_core(core: DeductionCore) -> DeductionCore | None:
    """A signature with its atoms in the order of v0.97.0.

    Parameters
    ----------
    core : DeductionCore
        A signature a deduction extends, as it is composed today.

    Returns
    -------
    DeductionCore | None
        The signature with ``span`` moved after the slashes, or None when
        its atoms are in the order they were: it reaches no standard chart
        signature, or no slash directly after ``span``.
    """
    if _CHART not in core.includes or _ITEM not in core.symbols:
        return None
    place = core.symbols.index(_ITEM)
    after = place + 1 + len(_SLASHES)
    if core.symbols[place + 1 : after] != _SLASHES:
        return None
    return core.with_(
        symbols=(
            *core.symbols[:place],
            *_SLASHES,
            _ITEM,
            *core.symbols[after:],
        )
    )


def _families(unit: MigrationUnit, path: str) -> Iterator[tuple[tuple[str, str], str]]:
    """The released and current family names of the program rooted at one file.

    Parameters
    ----------
    unit : MigrationUnit
        The unit.
    path : str
        The program's root.

    Yields
    ------
    tuple[tuple[str, str], str]
        A signature's name in its module with the released name of one of
        its families, and that family's name today; the two are equal for a
        signature whose atoms are in the order they were.

    Raises
    ------
    MigrationError
        If a deduction of the program does not compose.
    """
    flat = interpret(unit.graph(path))
    try:
        composed = assemble_deductions(flat.module)
        for statement in composed.statements:
            if not isinstance(statement, DeductionDecl):
                continue
            for core in statement.cores:
                released = _released_core(core) or core
                sorts = slot_sorts(statement)
                old = core_instantiation(released, statement, sorts)
                new = core_instantiation(core, statement, sorts)
                owner = split_module(core.name)[1]
                yield (
                    (owner.rpartition(".")[2], old.rpartition(".")[2]),
                    new.rpartition(".")[2],
                )
    except (CompositionError, ReificationError) as error:
        raise MigrationError(
            f"{path}: the hop reads the names of reified signatures from the "
            f"composed deductions, and one does not compose: {error}"
        ) from error


def _written(view: SchemaView) -> list[tuple[int, int, str, str]]:
    """Each ``SIGNATURE.at_...`` a file writes in code.

    Parameters
    ----------
    view : SchemaView
        A parse of the file.

    Returns
    -------
    list[tuple[int, int, str, str]]
        The span of each ``at_...`` component, its signature, and itself.
    """
    code: list[tuple[int, int]] = []
    for vertex in view.schema.vertices:
        if is_identifier_kind(vertex.kind):
            consts = view.consts(vertex.id)
            if "start-byte" in consts and "end-byte" in consts:
                code.append((int(consts["start-byte"]), int(consts["end-byte"])))
    return [
        (match.start(2), match.end(2), match[1].decode(), match[2].decode())
        for match in _INSTANCE.finditer(view.source)
        if any(start <= match.start(2) and match.end(2) <= end for start, end in code)
    ]


def site_bound(view: SchemaView) -> int:
    """The names this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        The number of ``SIGNATURE.at_...`` names the file writes.
    """
    return len(_written(view))


def family_names(view: SchemaView, context: FileContext) -> list[Edit]:
    """Rename the item families whose signatures now reach ``span`` first.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    context : FileContext
        The unit, whose deductions instantiate the families.

    Returns
    -------
    list[Edit]
        One edit per released family name the file writes.

    Raises
    ------
    MigrationError
        If a program of the unit does not resolve or compose, or a name is
        one a renamed signature and another signature of its name both have.
    """
    written = _written(view)
    if not written:
        return []
    names: dict[tuple[str, str], set[str]] = {}
    for item in context.unit.files:
        if b"deduction" not in item.source:
            continue
        for released, current in _families(context.unit, item.path):
            names.setdefault(released, set()).add(current)
    edits: list[Edit] = []
    for start, end, owner, family in written:
        current = names.get((owner, family), {family})
        if len(current) > 1:
            raise refusal(
                view,
                start,
                f"two signatures named {owner!r} have a family {family!r}, and "
                f"it is now {' for one and '.join(map(repr, sorted(current)))} "
                "for the other",
                f"another name for the {owner!r} this file declares",
            )
        (name,) = current
        if name != family:
            edits.append(Edit(start=start, end=end, replacement=name))
    return edits


_SOURCE = b"""import std.semiring
import std.grammar.ccg as C

object Word : FinSet 4

meta define quoted : Morph !{} =
    let clauses <- C.atoms("G", SeqCons("NP", SeqCons("kim", SeqNil)))
    return Morph(clauses)

deduction G[W = std.semiring.Boolean] : Word -> Word [start=S] deriving (Quote[C.Category via quoted])
    extends C.Application, C.Reified
    atoms NP, kim
    lexicon
        "kim" : NP = kim

define left(x : C.Reified.@.Item) : Int !{} =
    case x
        C.Reified.@.span(i, j, c) =>
            return i
        _ =>
            return 0
"""

FEATURE = Feature(
    name="reified_core_names",
    unit_collectors=(family_names,),
    site_bound=site_bound,
    semantic=(
        "the atoms `S` and `span` of the standard categorial signatures are "
        "declared by `std.grammar.Chart`, so a deduction extending one records "
        "another declaration for them"
    ),
    rewrites=(
        RewriteExample(
            name="a-reified-signature-reaches-span-first",
            source=_SOURCE.replace(
                b"@", b"at_Fwd_item_item_Bwd_item_item_span_int_int_item"
            ),
            expected=_SOURCE.replace(
                b"@", b"at_span_int_int_item_Fwd_item_item_Bwd_item_item"
            ),
        ),
    ),
)
