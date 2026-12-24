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
from quivers.cli.migrations._unit import (
    FileContext,
    FileMigrationError,
    MigrationNote,
    MigrationUnit,
    UnitMigration,
)
from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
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
    """

    start: int
    end: int
    replacement: str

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
    emits : tuple[str, ...]
        Library names the feature's rewrites write (``int``, say). A unit
        in which a written occurrence would name a declaration of the
        unit's own, rather than the library's, is refused.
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
    verifiers: tuple[UnitVerifier, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    source_rule_coverage: frozenset[str] = frozenset()
    probes: tuple[IdentityProbe, ...] = ()
    rewrites: tuple[RewriteExample, ...] = ()
    cuts: tuple[Cut, ...] = ()
    keywords: tuple[Keyword, ...] = ()
    emits: tuple[str, ...] = ()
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
        If a collector refuses the source or returns an edit outside it.
    """
    collected: list[TaggedEdit] = []
    order = _document_order(view)
    for feature in features:
        if feature.vertex_collectors:
            for vid in order:
                collector = feature.vertex_collectors.get(view.kind(vid))
                if collector is None:
                    continue
                collected.extend(
                    TaggedEdit(feature=feature.name, edit=edit)
                    for edit in collector(view, vid)
                )
        for file_collector in file_collectors_of(feature):
            collected.extend(
                TaggedEdit(feature=feature.name, edit=edit)
                for edit in file_collector(view)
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
    that another feature's pending edit changes.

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
    features: tuple[Feature, ...], source: bytes, *, source_revision: str
) -> bytes:
    """Apply the composed syntactic edits of the given features to one file.

    Parameters
    ----------
    features : tuple[Feature, ...]
        The features, in composition order.
    source : bytes
        A complete file in the source revision's surface.
    source_revision : str
        The grammar revision the source is written in.

    Returns
    -------
    bytes
        The file with every vertex and file collector's edits applied.

    Raises
    ------
    MigrationError
        If the source does not parse at the source revision, a collector
        refuses a construct, or two edits overlap.
    """
    schema = parse_validated_source(source_revision, source)
    view = SchemaView(schema, source)
    edits = collect_edits(features, view)
    check_overlaps(source, edits)
    return apply_edits(source, (tagged.edit for tagged in edits))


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


def _settle(
    readers: tuple[Feature, ...], unit: MigrationUnit, target_revision: str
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
    refusal, in the unit's order, refuses the unit.
    """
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
    while True:
        pending: dict[str, tuple[TaggedEdit, ...]] = {}
        notes: list[MigrationNote] = []
        refused: list[tuple[str, tuple[MigrationError, ...]]] = []
        for item in unit.files:
            try:
                view = _target_view(item.source, target_revision)
                context = FileContext(unit=unit, path=item.path, notes=[])
                edits, refusals = collect_unit_edits(readers, view, context)
                check_overlaps(item.source, edits)
            except MigrationError as error:
                raise FileMigrationError.located(item.path, error) from error
            if refusals:
                refused.append((item.path, refusals))
            if edits:
                pending[item.path] = edits
            notes.extend(context.notes)
        if not pending:
            if refused:
                path, errors = refused[0]
                raise _joined_refusal(path, errors)
            return unit, tuple(notes)
        if rounds == bound:
            raise FileMigrationError(
                next(iter(pending)),
                f"the hop's rewrites did not settle within {bound} round(s), "
                "the number of sites its features can rewrite; still "
                "rewriting " + ", ".join(_located_edits(unit, pending)),
            )
        rounds += 1
        unit = unit.with_sources(
            (
                item.path,
                apply_edits(
                    item.source,
                    (tagged.edit for tagged in pending.get(item.path, ())),
                ),
            )
            for item in unit.files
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
        The single refusal located in ``path``, or one whose message joins
        each distinct message in order.
    """
    if len(errors) == 1:
        return FileMigrationError.located(path, errors[0])
    messages = list(dict.fromkeys(str(error) for error in errors))
    joined = FileMigrationError(path, "; and ".join(messages))
    joined.__cause__ = errors[0]
    return joined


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
        notes the features attached in the final round.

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
    for item in unit.files:
        try:
            rewritten = rewrite_syntax(
                features, item.source, source_revision=source_revision
            )
        except MigrationError as error:
            raise FileMigrationError.located(item.path, error) from error
        staged.append((item.path, rewritten))
    rewritten_unit = unit.with_sources(staged)
    finished = rewritten_unit
    notes: tuple[MigrationNote, ...] = ()
    readers = tuple(feature for feature in features if feature.unit_collectors)
    if readers:
        finished, notes = _settle(readers, rewritten_unit, target_revision)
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
    return UnitMigration(files=finished.files, notes=notes)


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
