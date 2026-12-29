"""Compose per-feature span rewrites into one release migration hop.

A release that changes several parts of the QVR surface migrates through one
hop. The hop is a package whose modules each describe one language feature as
a `Feature`: the edit collectors that rewrite that feature's released surface,
the released source rules they translate, the old forms that must survive
unchanged, the rewrites and refusals it promises, and the keywords it adds.
`discover_features` loads every feature module of the package, and
`migrate_with` runs all of them over one parse of the source.

Every collector reads the same parse of the source revision and returns byte
span edits. The edits of all features are checked pairwise before any is
applied: two edits that touch the same bytes, or insert at the same offset,
raise `MigrationError` naming both features, so the composition never depends
on an ordering choice. The output must parse at the target revision without
recovery vertices and must not end a line in whitespace that the source did
not.
"""

from __future__ import annotations

import importlib
import pkgutil
import re
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Literal

import didactic.api as dx
import panproto

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.cli.migrations._findings import run_findings
from quivers.cli.migrations._unit import (
    FileContext,
    FileMigrationError,
    MigrationNote,
    MigrationUnit,
    UnitMigration,
    changed_draws,
)
from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.cli.migrations._grammar import HistoricalGrammarUnavailable
from quivers.dsl.parser import ParseError
from quivers.dsl.parser.core import file_names, parse_tree


_IDENTIFIER_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_FEATURE_NAME_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
_TRAILING_WHITESPACE = re.compile(rb"[ \t]+(?=\r?\n|\Z)")
_ROOT_VERTEX = "parse_emit_lens"


class Edit(dx.Model):
    """Replace one byte span of the source with new text.

    Parameters
    ----------
    start : int
        The first byte replaced.
    end : int
        One past the last byte replaced; ``start == end`` inserts.
    replacement : str
        The text written in place of the span, encoded as UTF-8.
    note : str
        What the edit drops or changes, printed with the migration's other
        notes; empty when there is nothing to say. A syntactic edit's note
        stands at ``start`` in the source, and a unit collector's at the
        place the edit has in the output.
    """

    start: int
    end: int
    replacement: str
    note: str = ""

    @dx.model_validator()
    def _validate_span(self) -> None:
        """Require an ordered, non-negative span.

        Raises
        ------
        ValueError
            If ``start`` is negative or exceeds ``end``.
        """
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"edit span [{self.start}, {self.end}) is not ordered")


VertexCollector = Callable[[SchemaView, str], Iterable[Edit]]
"""Edits for one source vertex, called as ``collector(view, vertex_id)``."""

FileCollector = Callable[[SchemaView], Iterable[Edit]]
"""Edits that need the whole file, called as ``collector(view)``."""

UnitCollector = Callable[[SchemaView, FileContext], Iterable[Edit]]
"""Edits that need what the unit's source means, called as
``collector(view, context)`` on the target revision's parse of a file
whose source-revision surface every syntactic edit has already rewritten."""

SiteBound = Callable[[SchemaView], int]
"""An upper bound on the sites a feature's unit collectors can ever rewrite
in a file, read from the target revision's parse."""

UnitVerifier = Callable[[MigrationUnit, MigrationUnit], Iterable[str]]
"""A check of a whole migrated unit, called as ``verifier(before, after)``
with the unit after the syntactic edits and the finished unit; it returns
one located problem per site the rewrite did not settle."""


class IdentityProbe(dx.Model):
    """A released form that keeps its spelling and its meaning.

    Parameters
    ----------
    name : str
        A short name for the case.
    source : bytes
        A complete file in the source revision's surface.
    renamed_kinds : dict[str, str]
        Source rule names that the target grammar spells differently for
        the same construct, mapped to their target names.
    reshaped : str
        Empty when the source and target parse trees must be identical.
        Otherwise the argument that the reshaped tree keeps the meaning;
        the tree comparison is then not made.
    """

    name: str
    source: bytes
    renamed_kinds: dict[str, str] = {}
    reshaped: str = ""


class RewriteExample(dx.Model):
    """Released source and the exact bytes the hop must produce from it.

    Parameters
    ----------
    name : str
        A short name for the case.
    source : bytes
        A complete file in the source revision's surface.
    expected : bytes
        The complete migrated file.
    """

    name: str
    source: bytes
    expected: bytes


class Cut(dx.Model):
    """A released construct the hop refuses, with where and what to write.

    Parameters
    ----------
    name : str
        A short name for the case.
    source : bytes
        A complete file in the source revision's surface that uses the
        construct.
    line : int
        The 1-based line of the refusal.
    column : int
        The 1-based character column of the refusal.
    replacement : str
        The text the refusal tells the author to write instead.
    """

    name: str
    source: bytes
    line: int
    column: int
    replacement: str


class Keyword(dx.Model):
    """A word the target grammar treats as a keyword.

    Parameters
    ----------
    word : str
        The keyword.
    policy : {"contextual", "reserved"}
        ``"contextual"`` when the word still lexes as an identifier
        wherever the new rule cannot start; ``"reserved"`` when it can
        no longer be an identifier anywhere.
    rename_to : str
        For a reserved word, the identifier that released source spelling
        the word as a name is renamed to. Empty for a contextual word.
    """

    word: str
    policy: Literal["contextual", "reserved"]
    rename_to: str = ""

    @dx.model_validator()
    def _validate_policy(self) -> None:
        """Require a rename exactly for reserved words.

        Raises
        ------
        ValueError
            If the word or its rename is not an identifier, if a reserved
            word has no rename, or if a contextual word has one.
        """
        if _IDENTIFIER_PATTERN.fullmatch(self.word) is None:
            raise ValueError(f"keyword {self.word!r} is not identifier-shaped")
        if self.policy == "reserved":
            if _IDENTIFIER_PATTERN.fullmatch(self.rename_to) is None:
                raise ValueError(
                    f"reserved keyword {self.word!r} needs an identifier to "
                    "rename released uses to"
                )
            if self.rename_to == self.word:
                raise ValueError(f"reserved keyword {self.word!r} renames to itself")
        elif self.rename_to:
            raise ValueError(
                f"contextual keyword {self.word!r} keeps released identifiers "
                "and takes no rename"
            )


class Feature(ValueModel):
    """One language feature's contribution to a release hop.

    Parameters
    ----------
    name : str
        The feature module's name.
    vertex_collectors : dict[str, VertexCollector]
        Collectors keyed by source-revision rule name, called once for
        every vertex of that kind in document order.
    file_collectors : tuple[FileCollector, ...]
        Collectors called once per file.
    unit_collectors : tuple[UnitCollector, ...]
        Collectors that read what the unit means, run after every syntactic
        edit on the target revision's parse, round by round until no
        collector of the hop has an edit left.
    site_bound : SiteBound or None
        For a feature with unit collectors, an upper bound on the sites
        they can ever rewrite in a file; each round must rewrite at least
        one site, so the rounds of a unit are bounded by the sum.
    reads_settled : bool
        Whether the unit collectors read a verdict of the whole migrated
        program that other features' unit edits can change, so that the
        feature's edits are taken only from a round in which no other unit
        collector has an edit.
    once_per_file : bool
        Whether a collector rewrites all its sites in one edit set and
        its result has the same spelling as a source form with another
        meaning. Only an edit set actually applied counts.
    verifiers : tuple[UnitVerifier, ...]
        Checks of the finished unit.
    source_rule_coverage : frozenset[str]
        The source-revision rules the collectors translate.
    probes : tuple[IdentityProbe, ...]
        Released forms that keep their spelling and meaning.
    rewrites : tuple[RewriteExample, ...]
        Released forms and their exact migrated bytes.
    cuts : tuple[Cut, ...]
        Released constructs the hop refuses.
    keywords : tuple[Keyword, ...]
        Words the feature makes keywords.
    handles : tuple[str, ...]
        The compiler's diagnostic codes for the decisions the feature
        migrates. Its collectors have read every form of them they know, so
        a finished file refused with one, at a place in it, is not written
        (`quivers.cli.migrations._finished`).
    emits : tuple[str, ...]
        Library names the feature's rewrites write (``int``, say). A unit
        in which a written occurrence would name a declaration of the
        unit's own, rather than the library's, is refused.
    redraws : str
        Empty when the unit collectors keep every draw of a program: its
        family, element type, plate and event. The hop refuses a file in
        which a round of their rewrites does not. Otherwise the reason a
        rewrite changes a draw.
    semantic : str
        Empty when every rewrite keeps the checked meaning of the source,
        so that a migrated declaration has the content hash of its
        source. Otherwise the reason the feature's rewrites change it.
    """

    name: str
    vertex_collectors: dict[str, VertexCollector] = dx.field(
        default={}, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    file_collectors: tuple[FileCollector, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    unit_collectors: tuple[UnitCollector, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    site_bound: SiteBound | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    reads_settled: bool = False
    once_per_file: bool = False
    verifiers: tuple[UnitVerifier, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    source_rule_coverage: frozenset[str] = frozenset()
    probes: tuple[IdentityProbe, ...] = ()
    rewrites: tuple[RewriteExample, ...] = ()
    cuts: tuple[Cut, ...] = ()
    keywords: tuple[Keyword, ...] = ()
    handles: tuple[str, ...] = ()
    emits: tuple[str, ...] = ()
    redraws: str = ""
    semantic: str = ""

    @dx.model_validator()
    def _validate_feature(self) -> None:
        """Require a module-shaped name and distinct case names.

        Raises
        ------
        ValueError
            If the name is not a lowercase identifier, if two cases of one
            kind share a name, if two keywords share a word, or if unit
            collectors come without a site bound.
        """
        if _FEATURE_NAME_PATTERN.fullmatch(self.name) is None:
            raise ValueError(f"feature name {self.name!r} is not a module name")
        if self.unit_collectors and self.site_bound is None:
            raise ValueError(
                f"feature {self.name!r} reads the unit and must bound the sites "
                "its unit collectors rewrite"
            )
        for label, names in (
            ("probe", [probe.name for probe in self.probes]),
            ("rewrite", [example.name for example in self.rewrites]),
            ("cut", [cut.name for cut in self.cuts]),
            ("keyword", [keyword.word for keyword in self.keywords]),
        ):
            repeated = sorted(name for name, n in Counter(names).items() if n > 1)
            if repeated:
                raise ValueError(
                    f"feature {self.name!r} repeats {label} names {repeated!r}"
                )


# ---------------------------------------------------------------------------
# Locations and refusals
# ---------------------------------------------------------------------------


def line_column(source: bytes, position: int) -> tuple[int, int]:
    """Return the 1-based line and character column of a byte offset.

    Parameters
    ----------
    source : bytes
        The UTF-8 source.
    position : int
        A byte offset into ``source``.

    Returns
    -------
    tuple[int, int]
        The line and the column, both counted from 1.
    """
    line_start = source.rfind(b"\n", 0, position) + 1
    line = source.count(b"\n", 0, position) + 1
    column = len(source[line_start:position].decode("utf-8", errors="replace")) + 1
    return line, column


def declaration_line(view: SchemaView, vid: str) -> int:
    """The line the compiler reports for a declaration.

    A declaration's docs are part of it, so a documented one is reported on
    the first line of its docs. Docs above ``export`` belong to the exporting
    declaration, and the exported one is reported on its own line.

    Parameters
    ----------
    view : SchemaView
        The parse of the declaration's file.
    vid : str
        The declaration's vertex.

    Returns
    -------
    int
        The 1-based line.
    """
    return line_column(view.source, view.span(vid)[0])[0]


def named_declaration_lines(view: SchemaView) -> dict[int, int]:
    """The line the compiler reports for the declaration of each name.

    The compiler's table of a file's names holds where each name is written,
    which is below the docs of its declaration.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.

    Returns
    -------
    dict[int, int]
        The `declaration_line` of each vertex with a name, by the byte
        offset of the name.
    """
    return {
        view.span(name)[0]: declaration_line(view, vertex.id)
        for vertex in view.schema.vertices
        for name in view.fields(vertex.id, "name")
    }


def written_start(view: SchemaView, vid: str) -> int:
    """The byte offset a declaration's own text starts at, below its docs.

    Parameters
    ----------
    view : SchemaView
        The parse of the declaration's file.
    vid : str
        The declaration's vertex.

    Returns
    -------
    int
        The offset.
    """
    start, end = view.span(vid)
    docs = view.field(vid, "docs")
    if docs is None:
        return start
    below = view.span(docs)[1]
    text = view.source[below:end]
    return below + len(text) - len(text.lstrip())


def refusal(
    view: SchemaView, position: int, message: str, replacement: str
) -> MigrationError:
    """Build the error that refuses a construct at a source position.

    Parameters
    ----------
    view : SchemaView
        The parse being migrated.
    position : int
        The byte offset of the refused token.
    message : str
        What the construct is and why it has no mechanical rewrite.
    replacement : str
        What the author writes instead.

    Returns
    -------
    MigrationError
        The error, to be raised by the caller.
    """
    line, column = line_column(view.source, position)
    return MigrationError(
        f"line {line}, column {column}: {message}; write {replacement} instead"
    )


# ---------------------------------------------------------------------------
# Edit helpers
# ---------------------------------------------------------------------------


def replace_span(view: SchemaView, vid: str, text: str) -> Edit:
    """Replace a vertex's whole span.

    Parameters
    ----------
    view : SchemaView
        The parse being migrated.
    vid : str
        The vertex.
    text : str
        The replacement text.

    Returns
    -------
    Edit
        The edit.
    """
    start, end = view.span(vid)
    return Edit(start=start, end=end, replacement=text)


def insert_at(position: int, text: str) -> Edit:
    """Insert text at a byte offset.

    Parameters
    ----------
    position : int
        The byte offset.
    text : str
        The inserted text.

    Returns
    -------
    Edit
        The zero-width edit.
    """
    return Edit(start=position, end=position, replacement=text)


def token_edit(
    view: SchemaView,
    vid: str,
    token: str,
    replacement: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> Edit:
    """Replace one anonymous token of a vertex's own production.

    The search covers the vertex's interstitial runs only, so a named
    child spelled like the token cannot match. An alphabetic token
    matches on word boundaries.

    Parameters
    ----------
    view : SchemaView
        The parse being migrated.
    vid : str
        The vertex whose production contains the token.
    token : str
        The token text.
    replacement : str
        The text written in its place (empty deletes it).
    lo : int or None
        The first byte offset the token may start at.
    hi : int or None
        One past the last byte offset the token may start at.

    Returns
    -------
    Edit
        The edit of the first matching occurrence.

    Raises
    ------
    MigrationError
        If the vertex has no such token in the window.
    """
    start, end = view.span(vid)
    lower = start if lo is None else lo
    upper = end if hi is None else hi
    pattern = re.compile(
        rf"\b{re.escape(token)}\b" if token.isidentifier() else re.escape(token)
    )
    for run_start, text in view.interstitials(vid):
        for match in pattern.finditer(text):
            offset = run_start + len(text[: match.start()].encode("utf-8"))
            if lower <= offset < upper:
                length = len(match.group(0).encode("utf-8"))
                return Edit(start=offset, end=offset + length, replacement=replacement)
    line, column = line_column(view.source, start)
    raise MigrationError(
        f"line {line}, column {column}: {view.kind(vid)} has no token {token!r} "
        f"between bytes {lower} and {upper}; the source is not the surface "
        "this migration reads"
    )


def is_identifier_kind(kind: str) -> bool:
    """Whether a rule name denotes an identifier occurrence.

    Parameters
    ----------
    kind : str
        A grammar rule name.

    Returns
    -------
    bool
        True for ``identifier`` and the rules named ``*_identifier`` or
        ``*_name``.
    """
    return kind == "identifier" or kind.endswith(("_identifier", "_name"))


def _identifier_occurrences(view: SchemaView) -> list[tuple[int, int, str]]:
    """Every identifier vertex of the parse as ``(start, end, text)``."""
    occurrences: list[tuple[int, int, str]] = []
    for vertex in view.schema.vertices:
        if not is_identifier_kind(vertex.kind):
            continue
        consts = view.consts(vertex.id)
        if "start-byte" not in consts or "end-byte" not in consts:
            continue
        start, end = int(consts["start-byte"]), int(consts["end-byte"])
        occurrences.append(
            (start, end, view.source[start:end].decode("utf-8")),
        )
    occurrences.sort()
    return occurrences


def rename_identifiers(view: SchemaView, renames: dict[str, str]) -> list[Edit]:
    """Rename every identifier occurrence spelled as a key of ``renames``.

    Only identifier vertices are renamed; strings, comments, and keyword
    tokens are not.

    Parameters
    ----------
    view : SchemaView
        The parse being migrated.
    renames : dict[str, str]
        Each old spelling mapped to its new spelling.

    Returns
    -------
    list[Edit]
        One edit per renamed occurrence, in document order.

    Raises
    ------
    MigrationError
        If a new spelling already occurs as an identifier in the file, so
        the rename would merge two names.
    """
    occurrences = _identifier_occurrences(view)
    used = {text: start for start, _end, text in reversed(occurrences)}
    for old, new in renames.items():
        if new in used and any(text == old for _s, _e, text in occurrences):
            raise refusal(
                view,
                used[new],
                f"the name {new!r} is already used, so {old!r} cannot be renamed "
                "to it without merging two names",
                f"a different name for this {new!r} before migrating",
            )
    return [
        Edit(start=start, end=end, replacement=renames[text])
        for start, end, text in occurrences
        if text in renames
    ]


def _keyword_rename_collector(keywords: tuple[Keyword, ...]) -> FileCollector:
    renames = {
        keyword.word: keyword.rename_to
        for keyword in keywords
        if keyword.policy == "reserved"
    }

    def collect(view: SchemaView) -> list[Edit]:
        """Rename released identifiers spelled like a reserved keyword.

        Parameters
        ----------
        view : SchemaView
            The parse being migrated.

        Returns
        -------
        list[Edit]
            The rename edits.
        """
        return rename_identifiers(view, renames)

    return collect


def file_collectors_of(feature: Feature) -> tuple[FileCollector, ...]:
    """Return a feature's file collectors, with its reserved-word renames.

    Parameters
    ----------
    feature : Feature
        The feature.

    Returns
    -------
    tuple[FileCollector, ...]
        The declared collectors, followed by the rename of released
        identifiers that reserved keywords displace.
    """
    if any(keyword.policy == "reserved" for keyword in feature.keywords):
        return (*feature.file_collectors, _keyword_rename_collector(feature.keywords))
    return feature.file_collectors


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def discover_features(package: str, path: Iterable[str]) -> tuple[Feature, ...]:
    """Load the `Feature` of every public module of a hop package.

    Parameters
    ----------
    package : str
        The hop package's dotted name.
    path : Iterable[str]
        The package's ``__path__``.

    Returns
    -------
    tuple[Feature, ...]
        The features, ordered by module name.

    Raises
    ------
    MigrationError
        If a public module defines no ``FEATURE``, defines something other
        than a `Feature`, or names the feature differently from itself.
    """
    features: list[Feature] = []
    for info in sorted(pkgutil.iter_modules(list(path)), key=lambda item: item.name):
        if info.name.startswith("_"):
            continue
        module = importlib.import_module(f"{package}.{info.name}")
        feature = getattr(module, "FEATURE", None)
        if not isinstance(feature, Feature):
            raise MigrationError(
                f"migration feature module {module.__name__} must define "
                "FEATURE = Feature(...)"
            )
        if feature.name != info.name:
            raise MigrationError(
                f"migration feature module {module.__name__} declares the "
                f"feature {feature.name!r}; name it after its module"
            )
        features.append(feature)
    return tuple(features)


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------


class TaggedEdit(dx.Model):
    """An edit with the feature that produced it.

    Parameters
    ----------
    feature : str
        The producing feature's name.
    edit : Edit
        The edit.
    """

    feature: str
    edit: Edit


def _document_order(view: SchemaView) -> list[str]:
    keyed: list[tuple[int, int, str]] = []
    for vertex in view.schema.vertices:
        consts = view.consts(vertex.id)
        if "start-byte" not in consts or "end-byte" not in consts:
            continue
        keyed.append((int(consts["start-byte"]), -int(consts["end-byte"]), vertex.id))
    keyed.sort()
    return [vid for _start, _end, vid in keyed]


def _collector_fault(feature: Feature, error: Exception) -> str:
    """The refusal of a source a collector fails on.

    Parameters
    ----------
    feature : Feature
        The collector's feature.
    error : Exception
        What the collector raised.

    Returns
    -------
    str
        The feature, and the error's type and message.
    """
    return f"feature {feature.name!r} fails on this source: {type(error).__name__}: {error}"


def collect_edits(
    features: tuple[Feature, ...], view: SchemaView
) -> tuple[TaggedEdit, ...]:
    """Run every feature's collectors over one parse.

    Parameters
    ----------
    features : tuple[Feature, ...]
        The features, in their composition order.
    view : SchemaView
        The source-revision parse.

    Returns
    -------
    tuple[TaggedEdit, ...]
        Every edit with its feature, in collection order.

    Raises
    ------
    MigrationError
        If a collector refuses the source, fails on it, or returns an edit
        outside it.
    """
    collected: list[TaggedEdit] = []
    order = _document_order(view)
    for feature in features:
        if feature.vertex_collectors:
            for vid in order:
                collector = feature.vertex_collectors.get(view.kind(vid))
                if collector is None:
                    continue
                try:
                    edits = collector(view, vid)
                except MigrationError, HistoricalGrammarUnavailable:
                    raise
                except Exception as error:
                    line, column = line_column(view.source, view.span(vid)[0])
                    raise MigrationError(
                        f"line {line}, column {column}: "
                        f"{_collector_fault(feature, error)}"
                    ) from error
                collected.extend(
                    TaggedEdit(feature=feature.name, edit=edit) for edit in edits
                )
        for file_collector in file_collectors_of(feature):
            try:
                edits = file_collector(view)
            except MigrationError, HistoricalGrammarUnavailable:
                raise
            except Exception as error:
                raise MigrationError(_collector_fault(feature, error)) from error
            collected.extend(
                TaggedEdit(feature=feature.name, edit=edit) for edit in edits
            )
    size = len(view.source)
    for tagged in collected:
        if tagged.edit.end > size:
            raise MigrationError(
                f"feature {tagged.feature!r} returned an edit ending at byte "
                f"{tagged.edit.end}, past the end of the {size}-byte source"
            )
    return tuple(collected)


def _overlap(left: Edit, right: Edit) -> bool:
    if left.start == left.end and right.start == right.end:
        return left.start == right.start
    if left.start == left.end:
        return right.start < left.start < right.end
    if right.start == right.end:
        return left.start < right.start < left.end
    return left.start < right.end and right.start < left.end


def check_overlaps(source: bytes, edits: tuple[TaggedEdit, ...]) -> None:
    """Refuse any two edits that touch the same bytes or insertion point.

    Parameters
    ----------
    source : bytes
        The source the edits apply to.
    edits : tuple[TaggedEdit, ...]
        The tagged edits of every feature.

    Raises
    ------
    MigrationError
        If two edits intersect with positive length, insert at one
        offset, or one inserts strictly inside the other, naming both
        features and the location.
    """
    ordered = sorted(edits, key=lambda item: (item.edit.start, item.edit.end))
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            if right.edit.start > left.edit.end:
                break
            if _overlap(left.edit, right.edit):
                line, column = line_column(source, right.edit.start)
                raise MigrationError(
                    f"line {line}, column {column}: edits from features "
                    f"{left.feature!r} and {right.feature!r} overlap "
                    f"([{left.edit.start}, {left.edit.end}) -> "
                    f"{left.edit.replacement!r} and [{right.edit.start}, "
                    f"{right.edit.end}) -> {right.edit.replacement!r}); "
                    "make the edits token-local so they compose"
                )


def apply_edits(source: bytes, edits: Iterable[Edit]) -> bytes:
    """Apply non-overlapping edits to the source.

    Parameters
    ----------
    source : bytes
        The source.
    edits : Iterable[Edit]
        Edits already checked by `check_overlaps`.

    Returns
    -------
    bytes
        The edited source.
    """
    output = bytearray(source)
    for edit in sorted(edits, key=lambda item: (item.start, item.end), reverse=True):
        output[edit.start : edit.end] = edit.replacement.encode("utf-8")
    return bytes(output)


def _check_trailing_whitespace(source: bytes, output: bytes) -> None:
    before = Counter(
        source[source.rfind(b"\n", 0, match.start()) + 1 : match.end()]
        for match in _TRAILING_WHITESPACE.finditer(source)
    )
    for match in _TRAILING_WHITESPACE.finditer(output):
        line_text = output[output.rfind(b"\n", 0, match.start()) + 1 : match.end()]
        if before[line_text]:
            before[line_text] -= 1
            continue
        line, _column = line_column(output, match.start())
        raise MigrationError(
            f"line {line} of the migration output ends in whitespace, which "
            "the QVR layout rules reject; a collector emitted it"
        )


def collect_unit_edits(
    features: tuple[Feature, ...], view: SchemaView, context: FileContext
) -> tuple[tuple[TaggedEdit, ...], tuple[MigrationError, ...]]:
    """Run every feature's unit collectors over one file of a unit.

    A collector that refuses the file is set aside, so that the edits of
    the others are still collected: a refusal may read a state of the unit
    that another feature's pending edit changes. A collector that fails on
    the file refuses it too.

    Parameters
    ----------
    features : tuple[Feature, ...]
        The features, in their composition order.
    view : SchemaView
        The target revision's parse of the file as the unit holds it.
    context : FileContext
        The unit, the file, and the notes the collectors attach.

    Returns
    -------
    tuple[tuple[TaggedEdit, ...], tuple[MigrationError, ...]]
        Every edit with its feature, in collection order, from the
        collectors that did not refuse; and the refusals of those that
        refused the file as the unit holds it, in feature order.

    Raises
    ------
    MigrationError
        If a collector returns an edit outside the source.
    """
    collected: list[TaggedEdit] = []
    refusals: list[MigrationError] = []
    for feature in features:
        for collector in feature.unit_collectors:
            try:
                edits = collector(view, context)
            except MigrationError as error:
                refusals.append(error)
                continue
            except HistoricalGrammarUnavailable:
                raise
            except Exception as error:
                fault = MigrationError(_collector_fault(feature, error))
                fault.__cause__ = error
                refusals.append(fault)
                continue
            collected.extend(
                TaggedEdit(feature=feature.name, edit=edit) for edit in edits
            )
    size = len(view.source)
    for tagged in collected:
        if tagged.edit.end > size:
            raise MigrationError(
                f"feature {tagged.feature!r} returned an edit ending at byte "
                f"{tagged.edit.end}, past the end of the {size}-byte source"
            )
    return tuple(collected), tuple(refusals)


def rewrite_syntax(
    features: tuple[Feature, ...],
    source: bytes,
    *,
    source_revision: str,
    target_revision: str,
) -> tuple[bytes, tuple[TaggedEdit, ...]]:
    """Apply the composed syntactic edits of the given features to one file.

    Parameters
    ----------
    features : tuple[Feature, ...]
        The features, in composition order.
    source : bytes
        A complete file in the source revision's surface.
    source_revision : str
        The grammar revision the source is written in.
    target_revision : str
        The grammar revision the output must parse at; a code quotation
        whose contents parse there and not at ``source_revision`` is left
        as written.

    Returns
    -------
    tuple[bytes, tuple[TaggedEdit, ...]]
        The file with every vertex and file collector's edits applied, and
        the edits.

    Raises
    ------
    MigrationError
        If the source does not parse at the source revision, a collector
        refuses a construct, or two edits overlap.
    """
    schema = parse_validated_source(source_revision, source)
    view = SchemaView(schema, source)
    edits = syntactic_edits(
        features,
        view,
        source_revision=source_revision,
        target_revision=target_revision,
    )
    return apply_edits(source, (tagged.edit for tagged in edits)), edits


def syntactic_edits(
    features: tuple[Feature, ...],
    view: SchemaView,
    *,
    source_revision: str,
    target_revision: str,
) -> tuple[TaggedEdit, ...]:
    """Every syntactic edit of one parse, the code its quotations quote included.

    A code quotation (``[| ... |]`` annotated with a quoted-syntax family)
    is one token of the grammar, but its contents are QVR, read as a
    declaration, a computation, a value, a type or a pattern when the
    quotation is checked. The collectors therefore also run on each
    quotation's contents, read in the source revision inside a carrier of
    their category, and each edit they make is moved back into the
    quotation (`_quotation_edits`). Contents that parse in the target
    revision and not in the source revision are already migrated and are
    left as written, as a whole file is.

    Parameters
    ----------
    features : tuple[Feature, ...]
        The features, in composition order.
    view : SchemaView
        The source-revision parse.
    source_revision : str
        The grammar revision the source is written in.
    target_revision : str
        The grammar revision the output must parse at.

    Returns
    -------
    tuple[TaggedEdit, ...]
        Every edit, checked pairwise for overlap.

    Raises
    ------
    MigrationError
        If a collector refuses a construct, two edits overlap, or a code
        quotation's contents cannot be read or rewritten in place.
    """
    edits = list(collect_edits(features, view))
    for vid in _code_quotations(view):
        edits.extend(
            _quotation_edits(
                features,
                view,
                vid,
                source_revision=source_revision,
                target_revision=target_revision,
            )
        )
    found = tuple(edits)
    check_overlaps(view.source, found)
    return found


_CODE_CARRIERS: dict[str, tuple[bytes, bytes, bool, bytes]] = {
    "SynDecl": (b"", b"", False, b"\n"),
    "SynComp": (b"define __quoted_carrier() : Int !{} =\n", b"    ", False, b"\n"),
    "SynValue": (
        b"define __quoted_carrier() : Int !{} =\n    let __quoted_value = ",
        b"        ",
        True,
        b"\n    return 0\n",
    ),
    "SynType": (
        b"define __quoted_carrier(__quoted_value : ",
        b"        ",
        True,
        b") : Int !{} =\n    return 0\n",
    ),
    "SynPattern": (
        b"define __quoted_carrier(__quoted_value : Int) : Int !{} =\n"
        b"    case __quoted_value\n        ",
        b"            ",
        True,
        b" =>\n            return 0\n",
    ),
}
"""For each quoted-syntax family, the module its contents are read in:
the text before them, the indentation of each content line, whether the
first line follows that text on its own line, and the text after them."""

_ANTIQUOTE_STEM = "__antiquote_"
"""The stem of the names an antiquotation stands as while contents parse."""

_PARSE_POSITION = re.compile(r"at line (\d+), column (\d+)")
"""Where a parse refusal places its first error, 1-based."""


def _code_quotations(view: SchemaView) -> list[str]:
    """The code quotations of a parse not quoted inside another one.

    A quotation inside another's contents is migrated with them; one inside
    an antiquotation of another is part of this parse's own code.

    Parameters
    ----------
    view : SchemaView
        A parse.

    Returns
    -------
    list[str]
        The quotation vertices, in document order.
    """
    found: list[tuple[str, int, int]] = []
    antiquotes: list[tuple[int, int]] = []
    for vid in _document_order(view):
        kind = view.kind(vid)
        if kind == "antiquotation":
            antiquotes.append(view.span(vid))
        if kind != "qiec_annotated_value":
            continue
        value = view.field(vid, "value")
        family = view.field(vid, "type")
        if (
            value is None
            or family is None
            or view.kind(value) != "quotation"
            or view.text(family) not in _CODE_CARRIERS
        ):
            continue
        start, end = view.span(value)
        found.append((value, start, end))

    def quoted(start: int, end: int) -> bool:
        for _other, outer_start, outer_end in found:
            if (
                outer_start < start
                and end <= outer_end
                and not any(
                    outer_start <= a_start <= start and end <= a_end
                    for a_start, a_end in antiquotes
                )
            ):
                return True
        return False

    return [vid for vid, start, end in found if not quoted(start, end)]


def _quotation_family(view: SchemaView, quotation: str) -> str:
    """The quoted-syntax family a code quotation is annotated with."""
    for vertex in view.schema.vertices:
        if (
            view.kind(vertex.id) == "qiec_annotated_value"
            and view.field(vertex.id, "value") == quotation
        ):
            family = view.field(vertex.id, "type")
            if family is not None:
                return view.text(family)
    raise MigrationError(f"quotation {quotation} has no quoted-syntax annotation")


def _quotation_edits(
    features: tuple[Feature, ...],
    view: SchemaView,
    quotation: str,
    *,
    source_revision: str,
    target_revision: str,
) -> list[TaggedEdit]:
    """The edits the collectors make to one code quotation's contents.

    The contents are read as the compiler reads them: a multi-line
    quotation's first line, after ``[|``, is empty, and its lines are
    dedented by their common indentation; each antiquotation stands as a
    placeholder name. They are placed in their family's carrier, parsed in
    the source revision, and rewritten by the same collectors (and their
    own quotations, recursively). Each edit is moved back to the bytes of
    the quotation it was made on, its new lines indented as the
    quotation's lines are and its placeholders written as the
    antiquotations they stand for. Contents that do not parse in the
    source revision but parse in the target revision are already migrated:
    they have no edit, so migrating migrated text is the identity here as
    it is for a file.

    Parameters
    ----------
    features : tuple[Feature, ...]
        The features, in composition order.
    view : SchemaView
        The parse holding the quotation.
    quotation : str
        The quotation vertex.
    source_revision : str
        The grammar revision the source is written in.
    target_revision : str
        The grammar revision the output must parse at.

    Returns
    -------
    list[TaggedEdit]
        The edits, in the parse's offsets; none for contents already in
        the target revision's surface.

    Raises
    ------
    MigrationError
        If a multi-line quotation has content on the line of ``[|``, if its
        contents parse in their carrier in neither revision, or if an edit
        reaches the carrier or part of an antiquotation.
    """
    source = view.source
    q_start, q_end = view.span(quotation)
    line, column = line_column(source, q_start)
    where = f"line {line}, column {column}"
    family = _quotation_family(view, quotation)
    prefix, indent, inline, suffix = _CODE_CARRIERS[family]
    inner_start, inner_end = q_start + 2, q_end - 2
    antiquotes = sorted(
        view.span(vertex.id)
        for vertex in view.schema.vertices
        if view.kind(vertex.id) == "antiquotation"
        and inner_start <= view.span(vertex.id)[0]
        and view.span(vertex.id)[1] <= inner_end
    )
    inner = source[inner_start:inner_end]
    lines: list[tuple[int, int]] = []
    if b"\n" not in inner:
        stripped = inner.strip()
        if not stripped:
            return []
        first = inner_start + inner.index(stripped[:1])
        lines.append((first, first + len(stripped)))
        common = b""
    else:
        head = inner.index(b"\n")
        if inner[:head].strip():
            raise MigrationError(
                f"{where}: a multi-line quotation starts on the line after `[|`"
            )
        cursor = inner_start + head + 1
        while cursor <= inner_end:
            stop = source.find(b"\n", cursor, inner_end)
            stop = inner_end if stop < 0 else stop
            lines.append((cursor, stop))
            cursor = stop + 1
        while lines and not source[lines[-1][0] : lines[-1][1]].strip():
            lines.pop()
        if not lines:
            return []
        indents = [
            source[a:b][: len(source[a:b]) - len(source[a:b].lstrip(b" \t"))]
            for a, b in lines
            if source[a:b].strip()
        ]
        common = indents[0]
        for item in indents[1:]:
            while not item.startswith(common):
                common = common[:-1]
    carrier = bytearray(prefix)
    start_of: list[int | None] = [None] * len(prefix)
    end_of: list[int | None] = [None] * len(prefix)
    spliced: dict[str, str] = {}
    previous: int | None = None
    for position, (a, b) in enumerate(lines):
        if previous is not None:
            carrier += b"\n"
            start_of.append(previous)
            end_of.append(previous + 1)
        previous = b
        if not source[a:b].strip():
            continue
        if position > 0 or not inline:
            carrier += indent
            start_of.extend([None] * len(indent))
            end_of.extend([None] * len(indent))
        cursor = a + len(common)
        while cursor < b:
            hit = next(((s, e) for s, e in antiquotes if s == cursor), None)
            if hit is not None:
                name = f"{_ANTIQUOTE_STEM}{len(spliced)}"
                spliced[name] = source[hit[0] : hit[1]].decode("utf-8")
                encoded = name.encode()
                carrier += encoded
                start_of.extend([hit[0]] + [None] * (len(encoded) - 1))
                end_of.extend([None] * (len(encoded) - 1) + [hit[1]])
                cursor = hit[1]
                continue
            carrier.append(source[cursor])
            start_of.append(cursor)
            end_of.append(cursor + 1)
            cursor += 1
    carrier += suffix
    start_of.extend([None] * len(suffix))
    end_of.extend([None] * len(suffix))
    text = bytes(carrier)
    try:
        inner_view = SchemaView(parse_validated_source(source_revision, text), text)
    except MigrationError as error:
        if _parses_at(target_revision, text):
            return []
        found = _PARSE_POSITION.search(str(error))
        place = ""
        if found is not None:
            row, col = int(found.group(1)), int(found.group(2))
            offset = sum(len(item) + 1 for item in text.split(b"\n")[: row - 1])
            offset += col - 1
            mapped = next(
                (item for item in start_of[offset:] if item is not None), None
            )
            if mapped is not None:
                at_line, at_column = line_column(source, mapped)
                place = f" at line {at_line}, column {at_column}"
        raise MigrationError(
            f"{where}: the hop reads this {family} quotation's contents as "
            f"{source_revision} source, and they do not parse{place}, nor at "
            f"{target_revision}"
        ) from error
    moved: list[TaggedEdit] = []
    for tagged in syntactic_edits(
        features,
        inner_view,
        source_revision=source_revision,
        target_revision=target_revision,
    ):
        edit = tagged.edit
        if edit.start < edit.end:
            begin = start_of[edit.start]
            finish = end_of[edit.end - 1]
        else:
            begin = start_of[edit.start] if edit.start < len(start_of) else None
            if begin is None and edit.start > 0:
                begin = end_of[edit.start - 1]
            finish = begin
        if begin is None or finish is None:
            raise MigrationError(
                f"{where}: feature {tagged.feature!r} rewrites the {family} "
                "quotation's contents at the edge of an antiquotation or past "
                "them, so the edit has no place in the quotation"
            )
        replacement = edit.replacement
        for name, original in spliced.items():
            replacement = re.sub(
                rf"\b{name}\b", lambda _match, text=original: text, replacement
            )
        if "\n" in replacement:
            parts = replacement.split("\n")
            margin = common.decode("utf-8")
            pad = indent.decode("utf-8")
            replacement = "\n".join(
                [parts[0]]
                + [
                    part
                    if not part
                    else margin + (part[len(pad) :] if part.startswith(pad) else part)
                    for part in parts[1:]
                ]
            )
        moved.append(
            TaggedEdit(
                feature=tagged.feature,
                edit=Edit(
                    start=begin, end=finish, replacement=replacement, note=edit.note
                ),
            )
        )
    return moved


def _parses_at(revision: str, source: bytes) -> bool:
    """Whether a source parses, without error vertices, at a revision.

    Parameters
    ----------
    revision : str
        The grammar revision.
    source : bytes
        The source.

    Returns
    -------
    bool
        True when the revision's grammar reads the source.
    """
    try:
        parse_validated_source(revision, source)
    except MigrationError:
        return False
    return True


def _target_view(source: bytes, target_revision: str) -> SchemaView:
    schema = parse_validated_source(
        target_revision, source, role="the syntactic rewrite's output"
    )
    return SchemaView(schema, source)


def _located_edits(
    unit: MigrationUnit, pending: dict[str, tuple[TaggedEdit, ...]]
) -> list[str]:
    located: list[str] = []
    for item in unit.files:
        for tagged in pending.get(item.path, ()):
            line, column = line_column(item.source, tagged.edit.start)
            located.append(f"{item.path}:{line}:{column} ({tagged.feature})")
    return located


def _moved(offset: int, edits: Iterable[TaggedEdit]) -> int:
    """Where a byte of a source stands once a round's edits are applied.

    Parameters
    ----------
    offset : int
        A byte offset of the source.
    edits : Iterable[TaggedEdit]
        The round's edits of it.

    Returns
    -------
    int
        The offset in the edited source; that of the replacement for a byte
        inside a replaced span.
    """
    moved = offset
    for edit in (tagged.edit for tagged in edits):
        if edit.start < offset:
            moved -= min(edit.end, offset) - edit.start
            if edit.end <= offset:
                moved += len(edit.replacement.encode("utf-8"))
    return moved


def _placed(
    unit: MigrationUnit, written: Iterable[tuple[str, int, str]]
) -> tuple[MigrationNote, ...]:
    """The notes of the edits, at their places in the settled files."""
    notes: list[MigrationNote] = []
    for path, offset, message in written:
        line, column = line_column(unit.source(path), offset)
        notes.append(
            MigrationNote(path=path, line=line, column=column, message=message)
        )
    return tuple(notes)


def _settle(
    readers: tuple[Feature, ...],
    unit: MigrationUnit,
    source_revision: str,
    target_revision: str,
) -> tuple[MigrationUnit, tuple[MigrationNote, ...]]:
    """Run the unit collectors round by round until none has an edit.

    Every file of a round is read from the same state of the unit, and the
    round's edits are applied together, so the result does not depend on
    the order the unit lists its files or a collector finds its sites. A
    round with an edit rewrites at least one site, and the features bound
    the sites they can rewrite, so a unit needing more rounds than that
    bound is refused with the sites still being rewritten. A collector's
    refusal is final only in a round with no edit anywhere in the unit,
    since an edit still pending may be what it reads; the first such
    refusal, in the unit's order, refuses the unit. For the same reason a
    feature that reads settled verdicts has its edits taken only in a round
    in which no other feature has an edit anywhere in the unit.

    The notes are those of the last round, after those of the edits, each at
    the place its edit has once the later rounds have moved it.
    """
    settled = frozenset(feature.name for feature in readers if feature.reads_settled)
    bound = 0
    for item in unit.files:
        try:
            view = _target_view(item.source, target_revision)
            bound += sum(
                feature.site_bound(view)
                for feature in readers
                if feature.site_bound is not None
            )
        except MigrationError as error:
            raise FileMigrationError.located(item.path, error) from error
    rounds = 0
    written: list[tuple[str, int, str]] = []
    single = {feature.name for feature in readers if feature.once_per_file}
    done: set[tuple[str, str]] = set()
    while True:
        pending: dict[str, tuple[TaggedEdit, ...]] = {}
        notes: list[MigrationNote] = []
        refused: list[tuple[str, tuple[MigrationError, ...]]] = []
        for item in unit.files:
            try:
                view = _target_view(item.source, target_revision)
                context = FileContext(unit=unit, path=item.path, notes=[])
                active = tuple(
                    feature
                    for feature in readers
                    if (item.path, feature.name) not in done
                )
                edits, refusals = collect_unit_edits(active, view, context)
            except MigrationError as error:
                raise FileMigrationError.located(item.path, error) from error
            if refusals:
                refused.append((item.path, refusals))
            if edits:
                pending[item.path] = edits
            notes.extend(context.notes)
        if any(
            tagged.feature not in settled
            for edits in pending.values()
            for tagged in edits
        ):
            pending = {
                path: kept
                for path, edits in pending.items()
                if (
                    kept := tuple(
                        tagged for tagged in edits if tagged.feature not in settled
                    )
                )
            }
        for item in unit.files:
            try:
                check_overlaps(item.source, pending.get(item.path, ()))
            except MigrationError as error:
                raise FileMigrationError.located(item.path, error) from error
        if not pending:
            if refused:
                raise FileMigrationError.joined(
                    [_joined_refusal(path, errors) for path, errors in refused]
                )
            return unit, (*_placed(unit, written), *notes)
        if rounds == bound:
            raise FileMigrationError(
                next(iter(pending)),
                f"the hop's rewrites did not settle within {bound} round(s), "
                "the number of sites its features can rewrite; still "
                "rewriting " + ", ".join(_located_edits(unit, pending)),
            )
        rounds += 1
        done.update(
            (path, tagged.feature)
            for path, edits in pending.items()
            for tagged in edits
            if tagged.feature in single
        )
        written = [
            (path, _moved(offset, pending.get(path, ())), message)
            for path, offset, message in written
        ]
        written.extend(
            (path, _moved(tagged.edit.start, edits), tagged.edit.note)
            for path, edits in pending.items()
            for tagged in edits
            if tagged.edit.note
        )
        rewritten = unit.with_sources(
            (
                item.path,
                apply_edits(
                    item.source,
                    (tagged.edit for tagged in pending.get(item.path, ())),
                ),
            )
            for item in unit.files
        )
        _require_kept_draws(readers, unit, rewritten, pending, source_revision)
        unit = rewritten


def _require_kept_draws(
    readers: tuple[Feature, ...],
    before: MigrationUnit,
    after: MigrationUnit,
    pending: dict[str, tuple[TaggedEdit, ...]],
    source_revision: str,
) -> None:
    """Refuse a round of rewrites that changes what a program draws.

    The target compiler reads the unit before and after the round, and each
    program's draws are compared by family, element type, plate and event.
    A rewrite may move a program's codomain, or an expression, that a draw
    takes its size from, and the rewritten program then checks and runs
    another model, so the difference is read from the compiler and not left
    to each feature. A draw the target compiler reads at another type than
    the source release did is kept when the rewritten program draws it as the
    release did. Every file is compared, since a program may draw one that
    another file declares.

    Parameters
    ----------
    readers : tuple[Feature, ...]
        The hop's features with unit collectors.
    before : MigrationUnit
        The unit the round read.
    after : MigrationUnit
        The rewritten unit.
    pending : dict[str, tuple[TaggedEdit, ...]]
        The round's edits by file.
    source_revision : str
        The release the sources are in.

    Raises
    ------
    FileMigrationError
        At the first draw the rewritten unit does not keep, unless a feature
        of the round states in ``redraws`` that it changes one.
    """
    features = sorted(
        {tagged.feature for edits in pending.values() for tagged in edits}
    )
    if any(feature.redraws for feature in readers if feature.name in features):
        return
    for item in before.files:
        path = item.path
        drawn = before.checked(path)
        if not drawn.draws:
            continue
        changed = changed_draws(drawn, after.checked(path))
        if changed:
            released = changed_draws(
                before.at(source_revision).checked(path), after.checked(path)
            )
            sites = {(old.program, old.site) for old, _ in released}
            changed = tuple(
                item for item in changed if (item[0].program, item[0].site) in sites
            )
        if not changed:
            continue
        old, new = changed[0]
        place = f"line {old.line}, column {old.column + 1}: " if old.line else ""
        raise FileMigrationError(
            path,
            f"{place}the rewrite by {', '.join(features)} would change the draw "
            f"{old.site!r} of program {old.program!r} from {old.written()} to "
            + ("no draw" if new is None else new.written())
            + "; state the size at the draw, as `[over=...]`, or return a value "
            "that does not fix it, and migrate again",
        )


def _joined_refusal(
    path: str, errors: tuple[MigrationError, ...]
) -> FileMigrationError:
    """One refusal of a file stating every feature's refusal of it.

    Parameters
    ----------
    path : str
        The file the features refused.
    errors : tuple[MigrationError, ...]
        Their refusals, in feature order; at least one.

    Returns
    -------
    FileMigrationError
        The single refusal, or one whose message joins each distinct
        message located in ``path`` in order; refusals located in other
        files are carried in its ``others``.
    """
    located = [FileMigrationError.located(path, error) for error in errors]
    own = [error for error in located if error.path == path]
    elsewhere = [error for error in located if error.path != path]
    if len(own) > 1:
        messages = list(dict.fromkeys(str(error) for error in own))
        joined = FileMigrationError(path, "; and ".join(messages))
        joined.__cause__ = own[0]
        own = [joined]
    return FileMigrationError.joined([*own, *elsewhere])


def _name_tokens(view: SchemaView, name: str) -> list[int]:
    """The byte offsets of the identifier tokens spelled ``name``.

    Parameters
    ----------
    view : SchemaView
        A parse of a file.
    name : str
        The identifier.

    Returns
    -------
    list[int]
        The offsets, in document order.
    """
    return sorted(
        view.span(vertex.id)[0]
        for vertex in view.schema.vertices
        if view.kind(vertex.id) == "identifier" and view.text(vertex.id) == name
    )


def _declaration_names(path: str, source: bytes) -> frozenset[int]:
    """The byte offsets at which a file's declarations write their names.

    Parameters
    ----------
    path : str
        The file, for diagnostics.
    source : bytes
        Its text, in the target revision's surface.

    Returns
    -------
    frozenset[int]
        The offset of each declared name, top-level and nested.

    Raises
    ------
    FileMigrationError
        If the compiler cannot read the file's declarations.
    """
    text = source.decode("utf-8")
    try:
        names = file_names(parse_tree(text, path), path)
    except ParseError as error:
        raise FileMigrationError.located(
            path,
            MigrationError(
                "the hop checks that each library name it writes names the "
                f"library's declaration, and the compiler does not read the file: "
                f"{error}"
            ),
        ) from error
    declarations = (*names.declarations, *names.nested_declarations)
    return frozenset(item.start for item in declarations)


def _check_emitted_names(
    emitted: frozenset[str],
    unit: MigrationUnit,
    finished: MigrationUnit,
    source_revision: str,
    target_revision: str,
) -> None:
    """Refuse a unit in which a library name the hop wrote names a declaration.

    A file whose rewrite adds occurrences of an emitted name is resolved
    once finished; every occurrence must name the library's declaration
    (`MigrationUnit.referent` finds no declaration of the unit's own).

    Parameters
    ----------
    emitted : frozenset[str]
        The library names the hop's features write.
    unit : MigrationUnit
        The files as given, in the source revision's surface.
    finished : MigrationUnit
        The files the hop produced, in the target revision's surface.
    source_revision : str
        The revision the given files are written in.
    target_revision : str
        The revision the finished files are written in.

    Raises
    ------
    FileMigrationError
        If an occurrence of an emitted name in a file the hop added it to
        names a declaration of the unit, located at the occurrence; or if
        such a file does not resolve, so that the occurrence cannot be
        checked.
    """
    for original, item in zip(unit.files, finished.files, strict=True):
        if original.source == item.source:
            continue
        before = SchemaView(
            parse_validated_source(source_revision, original.source), original.source
        )
        after = SchemaView(
            parse_validated_source(target_revision, item.source), item.source
        )
        declared: frozenset[int] | None = None
        for name in sorted(emitted):
            offsets = _name_tokens(after, name)
            if len(offsets) <= len(_name_tokens(before, name)):
                continue
            if declared is None:
                declared = _declaration_names(item.path, item.source)
            for offset in offsets:
                if offset in declared:
                    continue
                try:
                    referent = finished.referent(item.path, offset)
                except MigrationError as error:
                    raise FileMigrationError.located(
                        item.path,
                        MigrationError(
                            f"the hop writes `{name}`, and checks that it names the "
                            f"library's `{name}`, but the file does not resolve: "
                            f"{error}"
                        ),
                    ) from error
                if referent is None:
                    continue
                line, column = line_column(item.source, offset)
                raise FileMigrationError.located(
                    item.path,
                    MigrationError(
                        f"line {line}, column {column}: the hop writes `{name}` for "
                        f"the library's `{name}`, and here `{name}` names the "
                        f"unit's own declaration in {referent.file} instead; "
                        "rename that declaration and every use of it first"
                    ),
                )


def migrate_unit_with(
    features: tuple[Feature, ...],
    unit: MigrationUnit,
    *,
    source_revision: str,
    target_revision: str,
) -> UnitMigration:
    """Migrate a whole unit through the composed edits of the given features.

    Every file is first rewritten by the syntactic collectors on its
    source-revision parse. When a feature reads the unit, its unit
    collectors then run on the target revision's parse of the rewritten
    unit, round by round, every round reading one state of the whole unit,
    until no collector has an edit left; the features' verifiers then check
    the finished unit. Nothing is written: the result holds every file, and
    a refusal anywhere refuses the unit.

    Parameters
    ----------
    features : tuple[Feature, ...]
        The features, in composition order.
    unit : MigrationUnit
        The files, in the source revision's surface.
    source_revision : str
        The grammar revision the files are written in.
    target_revision : str
        The grammar revision the output must parse at.

    Returns
    -------
    UnitMigration
        Every file at the target revision, in the unit's order, and the
        notes the features attached: what a syntactic edit dropped, located
        in the source, and those of the final round.

    Raises
    ------
    FileMigrationError
        If a file does not parse at the source revision, a collector
        refuses a construct, two edits overlap, the unit collectors do not
        settle within their features' bound, a verifier reports a site, an
        output line ends in whitespace, or an output does not parse at the
        target revision; the error names the file.
    """
    staged: list[tuple[str, bytes]] = []
    unread: list[FileMigrationError] = []
    dropped: list[MigrationNote] = []
    for item in unit.files:
        try:
            rewritten, edits = rewrite_syntax(
                features,
                item.source,
                source_revision=source_revision,
                target_revision=target_revision,
            )
        except MigrationError as error:
            unread.append(FileMigrationError.located(item.path, error))
            continue
        staged.append((item.path, rewritten))
        for tagged in edits:
            if tagged.edit.note:
                line, column = line_column(item.source, tagged.edit.start)
                dropped.append(
                    MigrationNote(
                        path=item.path,
                        line=line,
                        column=column,
                        message=tagged.edit.note,
                    )
                )
    if unread:
        raise FileMigrationError.joined(unread)
    rewritten_unit = unit.with_sources(staged).at(target_revision)
    finished = rewritten_unit
    notes: tuple[MigrationNote, ...] = ()
    readers = tuple(feature for feature in features if feature.unit_collectors)
    if readers:
        settled: list[MigrationNote] = []
        with run_findings(settled):
            finished, notes = _settle(
                readers, rewritten_unit, source_revision, target_revision
            )
        notes = (*notes, *settled)
    problems = [
        problem
        for feature in features
        for verifier in feature.verifiers
        for problem in verifier(rewritten_unit, finished)
    ]
    if problems:
        raise FileMigrationError(
            unit.files[0].path if unit.files else "<unit>",
            "the hop's rewrite leaves sites whose meaning changes: "
            + "; ".join(problems),
        )
    emitted = frozenset(name for feature in features for name in feature.emits)
    if emitted:
        _check_emitted_names(emitted, unit, finished, source_revision, target_revision)
    for original, item in zip(unit.files, finished.files, strict=True):
        try:
            _check_trailing_whitespace(original.source, item.source)
            parse_validated_source(
                target_revision, item.source, role="migration output"
            )
        except MigrationError as error:
            raise FileMigrationError.located(item.path, error) from error
    return UnitMigration(
        files=finished.files, notes=(*dropped, *notes), finished=finished
    )


def migrate_with(
    features: tuple[Feature, ...],
    source: bytes,
    *,
    source_revision: str,
    target_revision: str,
) -> bytes:
    """Migrate one file, as a unit of its own, through the given features.

    Parameters
    ----------
    features : tuple[Feature, ...]
        The features, in composition order.
    source : bytes
        A complete file in the source revision's surface.
    source_revision : str
        The grammar revision the source is written in.
    target_revision : str
        The grammar revision the output must parse at.

    Returns
    -------
    bytes
        The complete migrated file.

    Raises
    ------
    MigrationError
        As `migrate_unit_with` raises for a unit of this one file.
    """
    migrated = migrate_unit_with(
        features,
        MigrationUnit.of((("<source>", source),)),
        source_revision=source_revision,
        target_revision=target_revision,
    )
    return migrated.files[0].source


# ---------------------------------------------------------------------------
# Identity proofs
# ---------------------------------------------------------------------------


def tree_signature(
    schema: panproto.Schema, renamed_kinds: dict[str, str] | None = None
) -> frozenset[tuple[str, str, int, int, str, int, int]]:
    """Summarize a parse tree as its labelled, located edges.

    Parameters
    ----------
    schema : panproto.Schema
        A parse.
    renamed_kinds : dict[str, str] or None
        Rule names to rewrite before comparing.

    Returns
    -------
    frozenset[tuple[str, str, int, int, str, int, int]]
        One ``(edge kind, parent kind, parent start, parent end, child kind,
        child start, child end)`` row per edge, plus one row per vertex
        with an empty edge kind and the vertex as its own parent.
    """
    renames = renamed_kinds or {}
    located: dict[str, tuple[str, int, int]] = {}
    for vertex in schema.vertices:
        if vertex.id == _ROOT_VERTEX:
            located[vertex.id] = ("source_file", -1, -1)
            continue
        consts = {c.sort: c.value for c in schema.constraints_for(vertex.id)}
        start = int(consts.get("start-byte", "-1"))
        end = int(consts.get("end-byte", "-1"))
        located[vertex.id] = (renames.get(vertex.kind, vertex.kind), start, end)
    rows: set[tuple[str, str, int, int, str, int, int]] = {
        ("", *where, *where) for where in located.values()
    }
    for edge in schema.edges:
        rows.add((edge.kind, *located[edge.src], *located[edge.tgt]))
    return frozenset(rows)


__all__ = [
    "Cut",
    "Edit",
    "Feature",
    "FileCollector",
    "IdentityProbe",
    "Keyword",
    "RewriteExample",
    "TaggedEdit",
    "VertexCollector",
    "apply_edits",
    "SiteBound",
    "UnitCollector",
    "UnitVerifier",
    "check_overlaps",
    "collect_edits",
    "collect_unit_edits",
    "discover_features",
    "declaration_line",
    "file_collectors_of",
    "insert_at",
    "is_identifier_kind",
    "line_column",
    "migrate_unit_with",
    "migrate_with",
    "refusal",
    "rename_identifiers",
    "replace_span",
    "rewrite_syntax",
    "token_edit",
    "tree_signature",
]
