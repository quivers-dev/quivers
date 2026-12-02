"""Reading dotted name tokens: references and member accesses.

A QVR name token may be a dotted path. Name resolution decides how much of
it names a declaration (a module member, a generated declaration such as
``G.Item``, a constructor qualified by its family) and how many trailing
segments select members of a value instead: the method of a chart in
``chart.goal_weight()``, the postfix form of a morphism in ``f.dagger``.
The walkers read that decision through `split_member_path`.

A file parsed on its own is read through `local_name_view`, which decides
from the file alone: a path whose first segment a local binder binds, or
whose first segment names a morphism-valued declaration of the file in a
morphism expression, selects members of that value; so does a method of a
declaration whose value has a fixed interface (`VALUE_METHODS`), such as a
decoder's ``D.log_prob``. Every other path is a qualified reference. The
module system (`quivers.dsl.modules`) replaces this view with one that also
resolves imported names, deciding members by the same `value_members`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType

from quivers.dsl.parser._registry import NameUse, NameView, _Tree
from quivers.dsl.parser.scopes import VALUE_DECLARATION_KINDS, FileNames, Occurrence

VALUE_METHODS: Mapping[str, frozenset[str]] = MappingProxyType(
    {"decoder": frozenset({"log_prob", "sample"})}
)
"""Declaration kinds whose values have a fixed method interface, mapped to it.

A decoder's value has the interface of a distribution over terms
(`quivers.structural.decoder.Decoder`): ``D.log_prob(term, code)`` and
``D.sample(code)`` call its methods. Any other segment after a decoder's
name names a member it generates, such as ``D.law`` or ``D.nll``."""


def value_members(
    position: str, kinds: Iterable[str], remainder: tuple[str, ...]
) -> int:
    """How many of the segments after a declaration's name select members of its value.

    Parameters
    ----------
    position : str
        The reference position of the dotted path.
    kinds : Iterable[str]
        The declaration kinds of the name the path starts with.
    remainder : tuple[str, ...]
        The segments after that name.

    Returns
    -------
    int
        Every segment of ``remainder`` in a morphism expression when the
        declaration is morphism-valued (`VALUE_DECLARATION_KINDS`); one when
        ``remainder`` is a single method of the interface every kind of the
        declaration has (`VALUE_METHODS`); zero otherwise, so the segments
        name a generated member.
    """
    found = frozenset(kinds)
    if not remainder or not found or position not in ("morphism", "value"):
        return 0
    if position == "morphism" and found <= VALUE_DECLARATION_KINDS:
        return len(remainder)
    if len(remainder) == 1 and all(
        remainder[0] in VALUE_METHODS.get(kind, frozenset()) for kind in found
    ):
        return 1
    return 0


def split_member_path(tree: _Tree, vid: str) -> tuple[str, tuple[str, ...]]:
    """Split a name token into its reference and its member accesses.

    Parameters
    ----------
    tree : _Tree
        The parsed tree, with its name view.
    vid : str
        A vertex spanning exactly one name token.

    Returns
    -------
    tuple[str, tuple[str, ...]]
        The reference, as resolution reads it, and the member segments
        that follow it, outermost first (empty when the whole token is a
        reference).
    """
    use = tree.name_use(vid)
    if use is None:
        return tree.text(vid), ()
    consts = tree.consts(vid)
    original = tree.source[int(consts["start-byte"]) : int(consts["end-byte"])].decode(
        "utf-8"
    )
    segments = original.split(".")
    members = tuple(segments[len(segments) - use.members :]) if use.members else ()
    return use.reference, members


def split_request_target(tree: _Tree, vid: str) -> tuple[str, str]:
    """Split a ``perform`` target into its instance and its operation.

    Parameters
    ----------
    tree : _Tree
        The parsed tree, with its name view.
    vid : str
        The target token of an effect request.

    Returns
    -------
    tuple[str, str]
        The instance, as resolution reads it, and the operation, the last
        segment.

    Raises
    ------
    ValueError
        If the target has a single segment, so names no operation.
    """
    text = tree.text(vid)
    instance, separator, operation = text.rpartition(".")
    if not separator or not instance:
        raise ValueError(
            f"`perform {text}` names no operation; write `perform instance.operation(...)`"
        )
    return instance, operation


def _member_count(occurrence: Occurrence, names: FileNames) -> int:
    """How many trailing segments of a reference select value members."""
    segments = occurrence.segments
    if len(segments) == 1 or occurrence.role != "reference":
        return 0
    if occurrence.position not in ("morphism", "value"):
        return 0
    if occurrence.local:
        return len(segments) - 1
    return value_members(occurrence.position, names.kinds_of(segments[0]), segments[1:])


def local_name_view(names: FileNames) -> NameView:
    """The name view of a file read without its imports.

    Parameters
    ----------
    names : FileNames
        The file's name occurrences.

    Returns
    -------
    NameView
        A view that marks the member accesses decidable from the file
        alone and renames nothing.
    """
    uses: list[NameUse] = []
    for occurrence in names.occurrences:
        members = _member_count(occurrence, names)
        if members:
            segments = occurrence.segments
            uses.append(
                NameUse(
                    start=occurrence.start,
                    end=occurrence.end,
                    reference=".".join(segments[: len(segments) - members]),
                    members=members,
                )
            )
    return NameView(uses=tuple(uses))


__all__ = [
    "VALUE_METHODS",
    "local_name_view",
    "split_member_path",
    "split_request_target",
    "value_members",
]
