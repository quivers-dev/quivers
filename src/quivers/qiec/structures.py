"""Structure declarations: the checked core of a program's non-computational parts.

A QVR module says more than its computations. It declares the objects its
programs map between and their sizes, the domain and codomain of every
program and deduction, the rules of a deduction with their weights and
learnability, the arcs of a weighted relation, losses, encoders, decoders,
contractions, categories, schemas, bundles, and signatures. The compiled
runtime and every transpile target read these declarations, so they are
part of what the module means, and the checked core records them.

Each such declaration is one [`StructureDecl`][quivers.qiec.structures.StructureDecl]:
a stable identity, the declaration's kind and name, and a *structure term*
holding its whole content. A structure term is a first-order tree:

- a [`TermNode`][quivers.qiec.structures.TermNode] is a record of the
  declaration language, with a head naming the record's form, labelled
  content fields, and labelled metadata fields (source positions and
  documentation, which never affect meaning);
- a [`TermRef`][quivers.qiec.structures.TermRef] refers to another
  declaration of the module by its stable identity, so a reference survives
  a renaming and denotes exactly one declaration;
- a [`TermBinder`][quivers.qiec.structures.TermBinder] binds a name within
  the declaration (a rule's schematic variable, a deduction's atom, a
  program's local), and a [`TermName`][quivers.qiec.structures.TermName] is
  an occurrence of a bound name or a free data name of a program;
- [`TermSelf`][quivers.qiec.structures.TermSelf] is the declaration's own
  name;
- the remaining forms are literal content: text, integers, reals, booleans,
  the absent value, sequences, and keyed mappings.

The term is total over the declaration language: every field of a declared
record is either content or metadata, so a structure term records everything
the declaration says. Its interpretation (the compiled objects, morphisms,
deduction systems, relations, and losses) is computed from the term, never
from a second copy of the source, which is what makes a mismatch between the
runtime and the checked core impossible.

The core checks that structure identities are distinct and derive from the
module, that every reference names a declaration of the module, and that
each term is well formed: field labels are distinct within a record and every
name occurrence is a valid identifier spelling.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.identifiers import StableId


class StructureId(StableId):
    """Stable identity of a structure declaration."""

    namespace = "structure"


type StructureKind = Literal[
    "object",
    "morphism",
    "define",
    "export",
    "program",
    "deduction",
    "syntax",
    "encoder",
    "decoder",
    "loss",
    "category",
    "rule",
    "schema",
    "bundle",
    "contraction",
    "composition",
    "judgment",
    "relation",
    "relation-composition",
    "relation-transform",
    "string-graph",
    "theory",
    "view",
    "model",
    "semiring",
]
"""What a structure declaration declares."""

STRUCTURE_KINDS: tuple[StructureKind, ...] = (
    "object",
    "morphism",
    "define",
    "export",
    "program",
    "deduction",
    "syntax",
    "encoder",
    "decoder",
    "loss",
    "category",
    "rule",
    "schema",
    "bundle",
    "contraction",
    "composition",
    "judgment",
    "relation",
    "relation-composition",
    "relation-transform",
    "string-graph",
    "theory",
    "view",
    "model",
    "semiring",
)
"""Every structure kind, in the order a module lists them."""

type StructureTarget = StructureId
"""What a structure term may refer to: another structure declaration of the
module. Computations, families, and constructors are named by content, since
a module derived from a checked one (a target's selected scope, its
first-order translation) may drop computations its structures mention."""

_SPELLING = re.compile(r"[^\s]+")


class TermText(QiecModel):
    """Literal text content: a string literal, a keyword, or a builtin name.

    Parameters
    ----------
    value : str
        The text.
    """

    value: str
    tag: Literal["text"] = "text"


class TermInt(QiecModel):
    """An integer literal.

    Parameters
    ----------
    value : int
        The integer.
    """

    value: int
    tag: Literal["int"] = "int"


class TermReal(QiecModel):
    """A real literal.

    Parameters
    ----------
    value : float
        The real, finite.
    """

    value: float
    tag: Literal["real"] = "real"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Reject a non-finite real.

        Raises
        ------
        ValueError
            If the value is infinite or not a number.
        """
        if self.value != self.value or self.value in (float("inf"), float("-inf")):
            raise ValueError("a structure term real must be finite")


class TermNonFinite(QiecModel):
    """A real literal with no finite value.

    A declaration may hold one, as a weight the checker goes on to refuse,
    and the wire format admits only finite numbers, so the three non-finite
    reals are a form of their own.

    Parameters
    ----------
    value : {"infinity", "negative-infinity", "nan"}
        Which non-finite real.
    """

    value: Literal["infinity", "negative-infinity", "nan"]
    tag: Literal["non_finite"] = "non_finite"


class TermBool(QiecModel):
    """A boolean literal.

    Parameters
    ----------
    value : bool
        The boolean.
    """

    value: bool
    tag: Literal["bool"] = "bool"


class TermNone(QiecModel):
    """The absent value of an optional field.

    Parameters
    ----------
    tag : Literal["none"]
        The serialization discriminator.
    """

    tag: Literal["none"] = "none"


class TermBinder(QiecModel):
    """A binding occurrence of a name within the declaration.

    Parameters
    ----------
    spelling : str
        The bound name.
    """

    spelling: str
    tag: Literal["binder"] = "binder"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Reject an empty or blank spelling.

        Raises
        ------
        ValueError
            If the spelling is not a single non-blank token.
        """
        if _SPELLING.fullmatch(self.spelling) is None:
            raise ValueError(f"invalid bound name {self.spelling!r}")


class TermName(QiecModel):
    """An occurrence of a name: one the declaration binds, or a free data name.

    Parameters
    ----------
    spelling : str
        The name.
    bound : bool
        Whether the declaration binds the name. A deduction rule's schematic
        variables are bound by occurring in the rule, with no separate
        binding occurrence, so a bound name need not have a `TermBinder`.
    """

    spelling: str
    bound: bool = False
    tag: Literal["name"] = "name"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Reject an empty or blank spelling.

        Raises
        ------
        ValueError
            If the spelling is not a single non-blank token.
        """
        if _SPELLING.fullmatch(self.spelling) is None:
            raise ValueError(f"invalid name {self.spelling!r}")


class TermRef(QiecModel):
    """A reference to another declaration of the module.

    Parameters
    ----------
    target : StructureTarget
        The referenced declaration's identity.
    """

    target: StructureTarget = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["ref"] = "ref"


class TermSelf(QiecModel):
    """The declaration's own name.

    Parameters
    ----------
    tag : Literal["self"]
        The serialization discriminator.
    """

    tag: Literal["self"] = "self"


class TermSequence(QiecModel):
    """An ordered sequence of terms.

    Parameters
    ----------
    items : tuple of StructureTerm
        The items, in order.
    """

    items: tuple[StructureTerm, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["sequence"] = "sequence"


class TermEntry(QiecModel):
    """One entry of a keyed mapping.

    Parameters
    ----------
    key : str
        The entry's key, which is content.
    value : StructureTerm
        Its value.
    """

    key: str
    value: StructureTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["entry"] = "entry"


class TermMapping(QiecModel):
    """A mapping from text keys to terms, in key order.

    Parameters
    ----------
    entries : tuple of TermEntry
        The entries, sorted by key with no key repeated.
    """

    entries: tuple[TermEntry, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["mapping"] = "mapping"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Require distinct keys in sorted order.

        Raises
        ------
        ValueError
            If keys repeat or are out of order, so one mapping has exactly
            one term.
        """
        keys = [entry.key for entry in self.entries]
        if keys != sorted(set(keys)):
            raise ValueError("a structure term mapping needs distinct sorted keys")


class TermField(QiecModel):
    """One labelled field of a record.

    Parameters
    ----------
    label : str
        The field's label.
    value : StructureTerm
        Its value.
    """

    label: str
    value: StructureTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["field"] = "field"


class TermNode(QiecModel):
    """A record of the declaration language.

    Fields equal to the record form's default are omitted, so one record
    has one term.

    Parameters
    ----------
    head : str
        The record's form.
    fields : tuple of TermField
        Its content fields, in the form's field order.
    metadata : tuple of TermField
        Its metadata fields: source positions and documentation. They are
        kept so the declaration can be reported where it was written, and
        never enter its content identity.
    """

    head: str
    fields: tuple[TermField, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    metadata: tuple[TermField, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["node"] = "node"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Require a head and distinct labels.

        Raises
        ------
        ValueError
            If the head is empty or a label repeats across content and
            metadata.
        """
        if not self.head:
            raise ValueError("a structure term record needs a head")
        labels = [field.label for field in (*self.fields, *self.metadata)]
        if len(labels) != len(set(labels)):
            raise ValueError(f"record {self.head!r} repeats a field label")


type StructureTerm = (
    TermText
    | TermInt
    | TermReal
    | TermNonFinite
    | TermBool
    | TermNone
    | TermBinder
    | TermName
    | TermRef
    | TermSelf
    | TermSequence
    | TermMapping
    | TermNode
)
"""A structure term: the content of one structure declaration."""


class StructureDecl(QiecModel):
    """One structure declaration of a module.

    Parameters
    ----------
    id : StructureId
        Its identity, derived from the module, kind, name, and the number of
        earlier declarations of the same kind and name.
    kind : StructureKind
        What it declares.
    name : str
        Its name; an export, which declares no name, is named by its
        position among the module's exports.
    term : StructureTerm
        Its content.
    order : int or None
        Its position among the module's exports, for an export, whose order
        is meaning (the first export is the module's primary entry); None
        for every other kind, whose position is not.
    """

    id: StructureId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    kind: StructureKind
    name: str
    term: StructureTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    order: int | None = None
    tag: Literal["structure_decl"] = "structure_decl"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Require a name, and an order exactly on exports.

        Raises
        ------
        ValueError
            If the name is empty, or an export lacks its order, or another
            kind carries one.
        """
        if not self.name:
            raise ValueError("a structure declaration needs a name")
        if (self.kind == "export") != (self.order is not None):
            raise ValueError(
                "exactly the export structure declarations record their order"
            )

    @classmethod
    def identity(
        cls, module: str, kind: StructureKind, name: str, occurrence: int
    ) -> StructureId:
        """The identity of a structure declaration.

        Parameters
        ----------
        module : str
            The module's name.
        kind : StructureKind
            The declaration's kind.
        name : str
            Its name.
        occurrence : int
            How many declarations of the same kind and name precede it.

        Returns
        -------
        StructureId
            The derived identity.
        """
        return StructureId.owned(module, name, "structure", kind, name, occurrence)


def term_children(term: StructureTerm) -> tuple[StructureTerm, ...]:
    """The terms directly inside a term, metadata included.

    Parameters
    ----------
    term : StructureTerm
        The term.

    Returns
    -------
    tuple of StructureTerm
        Its immediate subterms, in order.
    """
    if isinstance(term, TermSequence):
        return term.items
    if isinstance(term, TermMapping):
        return tuple(entry.value for entry in term.entries)
    if isinstance(term, TermNode):
        return tuple(field.value for field in (*term.fields, *term.metadata))
    return ()


def walk_term(term: StructureTerm) -> Iterator[StructureTerm]:
    """Every term inside a term, the term included, in preorder.

    Parameters
    ----------
    term : StructureTerm
        The term.

    Yields
    ------
    StructureTerm
        Each subterm.
    """
    pending: list[StructureTerm] = [term]
    while pending:
        current = pending.pop()
        yield current
        pending.extend(reversed(term_children(current)))


def structure_references(term: StructureTerm) -> tuple[StructureTarget, ...]:
    """The declarations a structure term refers to, in preorder.

    Parameters
    ----------
    term : StructureTerm
        The term.

    Returns
    -------
    tuple of StructureTarget
        The target of every reference, repeats included.
    """
    return tuple(item.target for item in walk_term(term) if isinstance(item, TermRef))


def validate_structures(module: str, structures: tuple[StructureDecl, ...]) -> None:
    """Check a module's structure declarations against the module.

    Parameters
    ----------
    module : str
        The module's name.
    structures : tuple of StructureDecl
        Its structure declarations, in source order.

    Raises
    ------
    ValueError
        If an identity repeats or was not derived from the module, a kind
        and name occur in an order other than the identities record, the
        exports are not numbered in order from zero, or a reference names a
        structure declaration the module does not have.
    """
    identities = {item.id for item in structures}
    if len(identities) != len(structures):
        raise ValueError("structure declaration identities must be distinct")
    occurrences: dict[tuple[str, str], int] = {}
    exports = 0
    for item in structures:
        key = (item.kind, item.name)
        occurrence = occurrences.get(key, 0)
        occurrences[key] = occurrence + 1
        if item.id != StructureDecl.identity(module, item.kind, item.name, occurrence):
            raise ValueError(
                f"structure {item.kind} {item.name!r} has an identity not derived "
                f"from module {module!r}"
            )
        if item.kind == "export":
            if item.order != exports:
                raise ValueError("exports must be numbered in order from zero")
            exports += 1
    for item in structures:
        for target in structure_references(item.term):
            if target not in identities:
                raise ValueError(
                    f"structure {item.kind} {item.name!r} refers to {target}, "
                    "which the module does not declare"
                )


__all__ = [
    "STRUCTURE_KINDS",
    "StructureDecl",
    "StructureId",
    "StructureKind",
    "StructureTarget",
    "StructureTerm",
    "TermBinder",
    "TermBool",
    "TermEntry",
    "TermField",
    "TermInt",
    "TermMapping",
    "TermName",
    "TermNode",
    "TermNonFinite",
    "TermNone",
    "TermReal",
    "TermRef",
    "TermSelf",
    "TermSequence",
    "TermText",
    "structure_references",
    "term_children",
    "validate_structures",
    "walk_term",
]
