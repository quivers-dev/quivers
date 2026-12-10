"""Rewrite released text relation queries to the record-typed members.

A released relation over single-character alphabets generated
``R.pair_weight(o..., W, S, K)``, ``R.conditional_log_prob(o..., W, S, K)``,
and ``R.expected_edit_count(o..., W, S, K, E)``, where ``W`` is the vector
of the relation's weights in slot order (the weights of its initial marks,
then of its arcs, then of its final marks, each name at its first use),
``S`` and ``K`` bound its states and work, and ``E`` gives each arc's edit
count. The working surface names them ``R.weight``, ``R.log_prob``, and
``R.expected_arc_counts``, which take a weights record and a
``std.strings.Limits`` record:

- ``W`` becomes the record ``{n0 = W[0], n1 = W[1], ...}`` over the slot
  names, or ``{n0 = e0, ...}`` when ``W`` is a list literal;
- ``S, K`` become ``{states = S, work = K, closure = 0}``, where
  ``closure = 0`` keeps the released refusal of a productive epsilon cycle;
- the expected edit count is the expected traversal count of each arc
  weighted by its edit count, ``sum(R.expected_arc_counts(...) * E)``, so a
  bound call ``let x <- R.expected_edit_count(...)`` becomes the bound
  counts and ``let x = sum(counts * E)``, and a call in tail position binds
  the counts and returns that sum.

A call whose relation is not declared in the file, whose arguments do not
match the relation's tapes, or whose weights list has another length is
refused, as is an expected edit count inside an expression, which has no
statement to bind its counts in.
"""

from __future__ import annotations

from collections.abc import Iterator

import didactic.api as dx

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    RewriteExample,
    is_identifier_kind,
    refusal,
)

_RENAMED = {
    "pair_weight": "weight",
    "conditional_log_prob": "log_prob",
    "expected_edit_count": "expected_arc_counts",
}
"""Each released member and the member that replaces it."""

_CALLS = ("qiec_call_computation", "let_call")
"""The rules of a call: a statement's and an expression's."""

_ATOMS = ("let_var", "let_list", "let_literal")
"""Argument rules that need no parentheses under indexing or a product."""


class _Relation(dx.Model):
    """A relation declared in the file, as its released queries read it.

    Parameters
    ----------
    tapes : int
        The number of tapes.
    slots : tuple of str
        The weight names in slot order.
    """

    tapes: int
    slots: tuple[str, ...]


def _walk(view: SchemaView, vid: str) -> Iterator[tuple[str, str | None]]:
    """Every vertex below a vertex, with its parent.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The root.

    Yields
    ------
    tuple
        Each vertex and its parent, the root with None.
    """
    stack: list[tuple[str, str | None]] = [(vid, None)]
    while stack:
        current, parent = stack.pop()
        yield current, parent
        stack.extend(
            (child, current) for child in reversed(view.outgoing_vids(current))
        )


def _weight(view: SchemaView, vid: str) -> str:
    """The weight name of an arc or a boundary mark.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The entry.

    Returns
    -------
    str
        Its weight, the entry's last identifier.
    """
    names = [
        child for child in view.outgoing_vids(vid) if view.kind(child) == "identifier"
    ]
    return view.text(names[-1])


def _relations(view: SchemaView) -> dict[str, _Relation]:
    """The relations declared in the file with their slots.

    Parameters
    ----------
    view : SchemaView
        The parse.

    Returns
    -------
    dict
        Each relation by name.
    """
    relations: dict[str, _Relation] = {}
    for vid in view.top_level_decls():
        if view.kind(vid) != "relation_decl":
            continue
        children = view.outgoing_vids(vid)
        name = view.text(children[0])
        tapes = sum(view.kind(child) == "relation_tape_decl" for child in children)
        initial: list[str] = []
        arcs: list[str] = []
        final: list[str] = []
        for child in children:
            kind = view.kind(child)
            if kind == "relation_arc_decl":
                arcs.append(_weight(view, child))
            elif kind == "relation_boundary_decl":
                (mark,) = [
                    item
                    for item in view.outgoing_vids(child)
                    if view.kind(item) == "relation_boundary_kind"
                ]
                (initial if view.text(mark) == "initial" else final).append(
                    _weight(view, child)
                )
        relations[name] = _Relation(
            tapes=tapes, slots=tuple(dict.fromkeys((*initial, *arcs, *final)))
        )
    return relations


def _source(view: SchemaView, vid: str) -> str:
    """A vertex's source text without trailing layout.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The vertex.

    Returns
    -------
    str
        The text, without the newline a statement's span ends with.
    """
    start, end = view.span(vid)
    return view.source[start:end].decode("utf-8").rstrip()


def _operand(view: SchemaView, vid: str) -> str:
    """An argument's text, parenthesized unless it is atomic.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The argument.

    Returns
    -------
    str
        The text, safe to index or multiply.
    """
    text = _source(view, vid)
    return text if view.kind(vid) in _ATOMS else f"({text})"


def _record(view: SchemaView, weights: str, relation: _Relation) -> str:
    """The weights record a released weights vector reads as.

    Parameters
    ----------
    view : SchemaView
        The parse.
    weights : str
        The weights argument.
    relation : _Relation
        The relation.

    Returns
    -------
    str
        The record literal over the relation's slots.

    Raises
    ------
    MigrationError
        If a weights list has another length than the relation's slots.
    """
    if view.kind(weights) == "let_list":
        elements = view.outgoing_vids(weights)
        if len(elements) != len(relation.slots):
            raise refusal(
                view,
                view.span(weights)[0],
                f"the weights list has {len(elements)} entries but the relation "
                f"has {len(relation.slots)} weights",
                "a weights record {"
                + ", ".join(f"{name} = ..." for name in relation.slots)
                + "}",
            )
        values = [_source(view, element) for element in elements]
    else:
        vector = _operand(view, weights)
        values = [f"{vector}[{index}]" for index in range(len(relation.slots))]
    return (
        "{"
        + ", ".join(
            f"{name} = {value}"
            for name, value in zip(relation.slots, values, strict=True)
        )
        + "}"
    )


def _fresh(taken: set[str], base: str) -> str:
    """A name no identifier of the file spells.

    Parameters
    ----------
    taken : set of str
        The file's identifiers, extended with each name returned.
    base : str
        The preferred name.

    Returns
    -------
    str
        ``base``, or ``base`` with the least numeric suffix free.
    """
    name = base
    suffix = 2
    while name in taken:
        name = f"{base}{suffix}"
        suffix += 1
    taken.add(name)
    return name


def _indent(source: bytes, position: int) -> str:
    """The indentation of the line holding a byte offset.

    Parameters
    ----------
    source : bytes
        The source.
    position : int
        The offset.

    Returns
    -------
    str
        The leading whitespace of the line.
    """
    start = source.rfind(b"\n", 0, position) + 1
    line = source[start:position].decode("utf-8")
    return line[: len(line) - len(line.lstrip(" \t"))]


def _rewrite(view: SchemaView) -> Iterator[Edit]:
    """Rewrite every released text relation query call of the file.

    Parameters
    ----------
    view : SchemaView
        The parse at the source revision.

    Yields
    ------
    Edit
        One edit per call, and one per renamed binding.

    Raises
    ------
    MigrationError
        If a call cannot be rewritten mechanically.
    """
    relations: dict[str, _Relation] | None = None
    taken: set[str] | None = None
    for root in view.top_level_decls():
        for vid, parent in _walk(view, root):
            if view.kind(vid) not in _CALLS:
                continue
            children = view.outgoing_vids(vid)
            callee = _source(view, children[0])
            owner, _, member = callee.rpartition(".")
            if member not in _RENAMED or not owner:
                continue
            if relations is None:
                relations = _relations(view)
                taken = {
                    view.text(vertex.id)
                    for vertex in view.schema.vertices
                    if is_identifier_kind(vertex.kind)
                }
            assert taken is not None
            start, _ = view.span(vid)
            relation = relations.get(owner)
            if relation is None:
                raise refusal(
                    view,
                    start,
                    f"{callee} names a relation not declared in this file, so its "
                    "weights vector has no slot names here",
                    f"{owner}.{_RENAMED[member]}(..., a weights record, a "
                    "std.strings Limits record)",
                )
            arguments = children[1:]
            counted = member == "expected_edit_count"
            arity = relation.tapes + 3 + counted
            if len(arguments) != arity:
                raise refusal(
                    view,
                    start,
                    f"{callee} takes {arity} arguments for a relation of "
                    f"{relation.tapes} tapes, got {len(arguments)}",
                    f"{owner}.{_RENAMED[member]}(...) with one observation per tape",
                )
            words = [_source(view, item) for item in arguments[: relation.tapes]]
            weights, states, work = arguments[relation.tapes : relation.tapes + 3]
            record = _record(view, weights, relation)
            limits = (
                f"{{states = {_source(view, states)}, "
                f"work = {_source(view, work)}, closure = 0}}"
            )
            call = f"{owner}.{_RENAMED[member]}({', '.join((*words, record, limits))})"
            end = start + len(_source(view, vid).encode("utf-8"))
            if not counted:
                yield Edit(start=start, end=end, replacement=call)
                continue
            costs = _operand(view, arguments[-1])
            bound = (
                parent is not None
                and view.kind(parent) == "qiec_bind_computation"
                and view.outgoing_vids(parent)[1] == vid
            )
            if bound:
                assert parent is not None
                binding = view.outgoing_vids(parent)[0]
                name = _source(view, binding).partition(":")[0].strip()
                counts = _fresh(taken, f"{name}_arc_counts")
                low, high = view.span(binding)
                high = low + len(_source(view, binding).encode("utf-8"))
                yield Edit(start=low, end=high, replacement=counts)
                indent = _indent(view.source, view.span(parent)[0])
                yield Edit(
                    start=start,
                    end=end,
                    replacement=(
                        f"{call}\n{indent}let {_source(view, binding)} = "
                        f"sum({counts} * {costs})"
                    ),
                )
                continue
            tail = view.kind(vid) == "qiec_call_computation" and (
                parent is None
                or view.kind(parent) != "qiec_bind_computation"
                or view.outgoing_vids(parent)[-1] == vid
            )
            if not tail:
                raise refusal(
                    view,
                    start,
                    f"{callee} inside an expression has no statement to bind its "
                    "arc counts in",
                    f"let x <- {callee}(...) on its own line first",
                )
            counts = _fresh(taken, "arc_counts")
            indent = _indent(view.source, start)
            yield Edit(
                start=start,
                end=end,
                replacement=(
                    f"let {counts} <- {call}\n{indent}return sum({counts} * {costs})"
                ),
            )


_CHANNEL = b"""object Letters : {a, b}

relation channel [algebra=markov, states=1]
    input Letters
    output Letters
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=keep]
    arc 0 -> 0 [labels=(0, 1), weight=change]
    arc 0 -> 0 [labels=(1, 1), weight=keep]
    final 0 [weight=stop]
"""

FEATURE = Feature(
    name="text_relation_queries",
    file_collectors=(_rewrite,),
    rewrites=(
        RewriteExample(
            name="vector-weights-bound-and-tail",
            source=_CHANNEL
            + b"""
define score(a : channel.Tape0, b : channel.Tape1, w : Real[Fin 4]) : Real * LogWeight !{} =
    let pair <- channel.pair_weight(a, b, w, 64, 128)
    let edits <- channel.expected_edit_count(a, b, w, 64, 128, [0, 1, 0])
    let both = (pair, edits)
    channel.conditional_log_prob(a, b, w, 64, 128)
""",
            expected=_CHANNEL
            + b"""
define score(a : channel.Tape0, b : channel.Tape1, w : Real[Fin 4]) : Real * LogWeight !{} =
    let pair <- channel.weight(a, b, {one = w[0], keep = w[1], change = w[2], stop = w[3]}, {states = 64, work = 128, closure = 0})
    let edits_arc_counts <- channel.expected_arc_counts(a, b, {one = w[0], keep = w[1], change = w[2], stop = w[3]}, {states = 64, work = 128, closure = 0})
    let edits = sum(edits_arc_counts * [0, 1, 0])
    let both = (pair, edits)
    channel.log_prob(a, b, {one = w[0], keep = w[1], change = w[2], stop = w[3]}, {states = 64, work = 128, closure = 0})
""",
        ),
        RewriteExample(
            name="list-weights-in-a-lambda-and-a-tail-count",
            source=_CHANNEL
            + b"""
define scores(xs : String[Fin 2], p : Real, e : Int[Fin 3]) : Real !{} =
    let ls <- traverse([0, 1], i -> channel.conditional_log_prob(channel.tape0(xs[i]), channel.tape1(xs[i]), [1.0, p, 1.0 - p, 1.0], 32, 64))
    channel.expected_edit_count(channel.tape0(xs[0]), channel.tape1(xs[1]), [1.0, p, 1.0 - p, 1.0], 32, 64, e)
""",
            expected=_CHANNEL
            + b"""
define scores(xs : String[Fin 2], p : Real, e : Int[Fin 3]) : Real !{} =
    let ls <- traverse([0, 1], i -> channel.log_prob(channel.tape0(xs[i]), channel.tape1(xs[i]), {one = 1.0, keep = p, change = 1.0 - p, stop = 1.0}, {states = 32, work = 64, closure = 0}))
    let arc_counts <- channel.expected_arc_counts(channel.tape0(xs[0]), channel.tape1(xs[1]), {one = 1.0, keep = p, change = 1.0 - p, stop = 1.0}, {states = 32, work = 64, closure = 0})
    return sum(arc_counts * e)
""",
        ),
    ),
    cuts=(
        Cut(
            name="relation-from-another-module",
            source=b"""import lib.words as W

define score(a : W.channel.Tape0, b : W.channel.Tape1, w : Real[Fin 4]) : Real !{} =
    W.channel.pair_weight(a, b, w, 64, 128)
""",
            line=4,
            column=5,
            replacement="W.channel.weight(..., a weights record, a std.strings Limits record)",
        ),
        Cut(
            name="weights-list-of-another-length",
            source=_CHANNEL
            + b"""
define score(a : channel.Tape0, b : channel.Tape1) : Real !{} =
    channel.pair_weight(a, b, [1.0, 0.5], 64, 128)
""",
            line=13,
            column=31,
            replacement="a weights record {one = ..., keep = ..., change = ..., stop = ...}",
        ),
        Cut(
            name="expected-edit-count-inside-an-expression",
            source=_CHANNEL
            + b"""
define score(a : channel.Tape0, b : channel.Tape1, w : Real[Fin 4]) : Real !{} =
    let total <- traverse([0], i -> channel.expected_edit_count(a, b, w, 64, 128, [0, 1, 0]))
    return total[0]
""",
            line=13,
            column=37,
            replacement="let x <- channel.expected_edit_count(...) on its own line first",
        ),
    ),
    semantic=(
        "the calls name the record-typed members that replace the released "
        "vector-typed ones, so the checked core of a rewritten computation "
        "changes while the value it computes does not"
    ),
)

__all__: list[str] = []
