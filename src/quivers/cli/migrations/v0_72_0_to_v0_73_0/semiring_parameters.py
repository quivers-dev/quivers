"""A deduction's semiring is a parameter of its header naming a semiring instance.

At v0.72.0 a deduction chose its semiring with the option
``[semiring=X, ...]``, ``X`` one of ``LogProb``, ``Viterbi``, ``Boolean``,
``Counting``, and ran in ``LogProb`` without one. At the target the
semirings are instances declared in the standard library module
``std.semiring`` (``semiring LogProb : Semiring = algebra LogProb on
LogWeight``, ...), and a deduction names the instance it runs in with a
header parameter, ``deduction G[S = std.semiring.X] : A -> B``, or is
generic over a theory, ``deduction G[S : std.semiring.Semiring]``. The
``semiring`` option is cut.

Hop kind: rewriting. Each deduction whose option block holds
``semiring=X`` gets the parameter ``[S = std.semiring.X]`` inserted after
its name, and the entry is deleted from the option block together with
the comma that separates it from a neighbour; an option block left empty
is deleted with the space before it. A file with such a deduction gets
``import std.semiring`` and a blank line before its first top-level
node (imports precede declarations), so the qualified name resolves; a
cumulative Markdown page migrates prefix-stably when its first block
holds the deduction, as every such page of the corpus does. The instance ``std.semiring.X`` is realized by the
same algebra on the same carrier the option selected (``LogProb`` the log
semiring on ``LogWeight``, ``Viterbi`` max-plus on ``LogWeight``,
``Boolean`` on ``Bool``, ``Counting`` on ``Int``), so the deduction's
handlers carry the same kernel semiring and its computations are
unchanged. A deduction without the option keeps running in the log
semiring and is not touched. The feature is declared semantic only
because a deduction's structure declaration now refers to the instance it
runs in, so its structure hash and the module's change with the spelling.

A deduction whose rules may derive an item from itself now needs an
instance whose theory guarantees the fixpoint (``Boolean``, ``Tropical``,
``Godel``) or a declared ``tolerance``; a deduction the target refuses on
that ground ran at v0.72.0 only until its fuel was spent, so the hop does
not rewrite it into anything else.

Probe: ``deduction_decl`` survives with one new optional field
(``semiring``, a ``deduction_semiring`` vertex) between ``name`` and
``domain``; every v0.72.0 header parses unchanged at the target, with and
without an option block, and with the option first,
middle, last, and alone. ``option_block`` and ``option_entry`` are
unchanged.

Keywords: ``semiring`` (declaration start; also exported by name through
``_declaration_word``), ``algebra`` and ``on`` (inside a ``semiring``
declaration only) are contextual; every corpus occurrence
(``keyword_collisions.py``: the option key ``semiring``, 17 ``algebra``
option keys and names, 8 ``on`` names) still parses as an identifier.

Cuts: a ``semiring`` option whose value is not one of the instances of
``std.semiring`` (``LogProb``, ``Viterbi``, ``Boolean``, ``Counting``,
``Tropical``, ``Godel``) is refused at the value with the instances
listed; so is a value that is not a name.
"""

from __future__ import annotations

from collections.abc import Iterable

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    Keyword,
    RewriteExample,
    insert_at,
    refusal,
)

__all__: list[str] = []

INSTANCES: tuple[str, ...] = (
    "LogProb",
    "Viterbi",
    "Boolean",
    "Counting",
    "Tropical",
    "Godel",
)
"""The instances ``std.semiring`` declares at the target."""

MODULE = "std.semiring"
"""The module that declares them."""

PARAMETER = "S"
"""The name the inserted header parameter is given."""


def _semiring_entry(view: SchemaView, vid: str) -> tuple[str, str, list[str]] | None:
    """The ``semiring`` option entry of a deduction, if it has one.

    Parameters
    ----------
    view : SchemaView
        The v0.72.0 parse of the file.
    vid : str
        A ``deduction_decl`` vertex.

    Returns
    -------
    tuple or None
        The option block, the entry, and every entry of the block in
        order; ``None`` without a ``semiring`` entry.
    """
    block = view.field(vid, "options")
    if block is None:
        return None
    entries = [
        child
        for child in view.outgoing_vids(block)
        if view.kind(child) == "option_entry"
    ]
    for entry in entries:
        children = view.outgoing_vids(entry)
        if children and view.text(children[0]) == "semiring":
            return block, entry, entries
    return None


def _instance(view: SchemaView, entry: str) -> str:
    """The instance a ``semiring`` entry names.

    Parameters
    ----------
    view : SchemaView
        The parse.
    entry : str
        The ``option_entry`` vertex.

    Returns
    -------
    str
        Its value.

    Raises
    ------
    MigrationError
        If the value is not the name of an instance of ``std.semiring``.
    """
    children = view.outgoing_vids(entry)
    value = children[1] if len(children) > 1 else None
    position = view.span(value if value is not None else entry)[0]
    text = view.text(value) if value is not None else ""
    if value is None or view.kind(value) != "identifier" or text not in INSTANCES:
        raise refusal(
            view,
            position,
            f"the semiring {text!r} is no instance of {MODULE}; the instances are "
            + ", ".join(INSTANCES),
            f"deduction G[{PARAMETER} = {MODULE}.<instance>] with one of them",
        )
    return text


def _option_edit(view: SchemaView, block: str, entry: str, entries: list[str]) -> Edit:
    """Delete one entry from an option block, or the block when it is the only one.

    Parameters
    ----------
    view : SchemaView
        The parse.
    block : str
        The ``option_block`` vertex.
    entry : str
        The entry to delete.
    entries : list of str
        Every entry of the block, in order.

    Returns
    -------
    Edit
        The deletion.
    """
    if len(entries) == 1:
        start, end = view.span(block)
        while start > 0 and view.source[start - 1 : start] in (b" ", b"\t"):
            start -= 1
        return Edit(start=start, end=end, replacement="")
    position = entries.index(entry)
    if position + 1 < len(entries):
        start = view.span(entry)[0]
        end = view.span(entries[position + 1])[0]
        return Edit(start=start, end=end, replacement="")
    start = view.span(entries[position - 1])[1]
    end = view.span(entry)[1]
    return Edit(start=start, end=end, replacement="")


def _collect_deduction(view: SchemaView, vid: str) -> Iterable[Edit]:
    """Move one deduction's ``semiring`` option into its header.

    Parameters
    ----------
    view : SchemaView
        The v0.72.0 parse of the file.
    vid : str
        A ``deduction_decl`` vertex.

    Returns
    -------
    Iterable[Edit]
        The header insertion and the option deletion; none without the
        option.

    Raises
    ------
    MigrationError
        If the option names no instance of ``std.semiring``.
    """
    found = _semiring_entry(view, vid)
    if found is None:
        return ()
    block, entry, entries = found
    instance = _instance(view, entry)
    name = view.field(vid, "name")
    assert name is not None
    return (
        insert_at(view.span(name)[1], f"[{PARAMETER} = {MODULE}.{instance}]"),
        _option_edit(view, block, entry, entries),
    )


def _collect_import(view: SchemaView) -> Iterable[Edit]:
    """Import ``std.semiring`` in a file where a deduction names an instance.

    Imports come before every declaration of a module, so the import goes
    at the start of the line of the file's first top-level node.

    Parameters
    ----------
    view : SchemaView
        The v0.72.0 parse of the file.

    Returns
    -------
    Iterable[Edit]
        The insertion, or nothing when no deduction has the option.
    """
    declarations = view.top_level_decls()
    if not any(
        view.kind(vid) == "deduction_decl" and _semiring_entry(view, vid)
        for vid in declarations
    ):
        return ()
    start = view.span(declarations[0])[0]
    line_start = view.source.rfind(b"\n", 0, start) + 1
    newline = "\r\n" if b"\r\n" in view.source else "\n"
    return (insert_at(line_start, f"import {MODULE}{newline}{newline}"),)


_GRAMMAR = b"""object Term : FinSet 4

deduction PCFG : Term -> Term [semiring=Viterbi, start=S, depth=4]
    atoms S, NP, VP, span, a, b
    rule s : span(I, K, NP), span(K, J, VP) |- span(I, J, S) #[learnable]
    lexicon
        "a" : NP = a
        "b" : VP = b
"""

_GRAMMAR_EXPECTED = b"""import std.semiring

object Term : FinSet 4

deduction PCFG[S = std.semiring.Viterbi] : Term -> Term [start=S, depth=4]
    atoms S, NP, VP, span, a, b
    rule s : span(I, K, NP), span(K, J, VP) |- span(I, J, S) #[learnable]
    lexicon
        "a" : NP = a
        "b" : VP = b
"""

_ALONE = b"""object Term : FinSet 4

#! Recognition only.
deduction R : Term -> Term [semiring=Boolean]
    atoms A, B
    rule ab : A |- B

deduction C : Term -> Term [start=B, semiring=Counting]
    atoms A, B
    rule ab : A |- B

deduction L : Term -> Term [start=B]
    atoms A, B
    rule ab : A |- B
"""

_ALONE_EXPECTED = b"""import std.semiring

object Term : FinSet 4

#! Recognition only.
deduction R[S = std.semiring.Boolean] : Term -> Term
    atoms A, B
    rule ab : A |- B

deduction C[S = std.semiring.Counting] : Term -> Term [start=B]
    atoms A, B
    rule ab : A |- B

deduction L : Term -> Term [start=B]
    atoms A, B
    rule ab : A |- B
"""

_DERIVING = b"""deduction D : Term -> Term [start=S, semiring=LogProb, depth=2]
    atoms S, A
    rule a : A |- S
"""

_DERIVING_EXPECTED = b"""import std.semiring

deduction D[S = std.semiring.LogProb] : Term -> Term [start=S, depth=2]
    atoms S, A
    rule a : A |- S
"""

_NAMES = b"""define algebra(on : Int) : Int !{} =
    let semiring = on + 1
    return semiring

deduction L : Term -> Term [start=B, algebra=on]
    atoms A, B
    rule ab : A |- B

program on : Term -> Term
    let semiring <- algebra(1)
    return semiring

export semiring
"""


FEATURE = Feature(
    name="semiring_parameters",
    vertex_collectors={"deduction_decl": _collect_deduction},
    file_collectors=(_collect_import,),
    source_rule_coverage=frozenset(),
    probes=(
        IdentityProbe(name="semiring-algebra-on-as-names", source=_NAMES),
        IdentityProbe(
            name="deduction-without-semiring",
            source=b"deduction L : Term -> Term [start=B, depth=3]\n"
            b"    atoms A, B\n    rule ab : A |- B\n",
        ),
    ),
    rewrites=(
        RewriteExample(
            name="option-first", source=_GRAMMAR, expected=_GRAMMAR_EXPECTED
        ),
        RewriteExample(
            name="option-alone-and-last", source=_ALONE, expected=_ALONE_EXPECTED
        ),
        RewriteExample(
            name="option-middle",
            source=_DERIVING,
            expected=_DERIVING_EXPECTED,
        ),
    ),
    cuts=(
        Cut(
            name="unknown-instance",
            source=b"deduction G : Term -> Term [semiring=Inside, start=S]\n"
            b"    atoms S\n    rule s : S |- S\n",
            line=1,
            column=38,
            replacement="deduction G[S = std.semiring.<instance>]",
        ),
        Cut(
            name="instance-not-a-name",
            source=b'deduction G : Term -> Term [semiring="LogProb"]\n'
            b"    atoms S\n    rule s : S |- S\n",
            line=1,
            column=38,
            replacement="deduction G[S = std.semiring.<instance>]",
        ),
    ),
    keywords=(
        Keyword(word="semiring", policy="contextual"),
        Keyword(word="algebra", policy="contextual"),
        Keyword(word="on", policy="contextual"),
    ),
    semantic=(
        "a deduction's structure declaration refers to the semiring instance it "
        "runs in, so its structure hash follows the header parameter while its "
        "computations are unchanged"
    ),
)
