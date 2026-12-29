"""Content identity of checked QIEC declarations.

Every declaration of a checked [`QiecModule`][quivers.qiec.module.QiecModule]
has a content hash: a BLAKE3 digest of its *core form*, which is its stable
wire encoding (the language [`qiec-json`][quivers.qiec.serialization] admits)
after alpha-normalization. The core form keeps everything that determines
what a declaration means and drops everything that only names or locates it:

- **Local binders become de Bruijn levels.** A value binder (a computation or
  handler parameter, a ``bind``, ``let``, comprehension, or case-branch binder)
  records only its type, and each occurrence of the local records the level of
  its binder. Checked QIEC never rebinds a local within a body, so a level is
  unambiguous.
- **Names become ordinals.** A static binder name (a telescope binder) and
  every name the core resolves by spelling (a site label, a plate axis, a
  program parameter, an index-sort constructor, the owner and member path of
  a learned parameter's name) becomes the ordinal of its first
  occurrence. Static names bound inside the declaration take ordinals in one
  space; names free in the declaration take ordinals in a second space, which is
  the declaration's *free-name interface*.
- **References become hashes.** A reference to another declaration of the
  module (a computation, a family or one of its constructors, an effect or one
  of its operations, a handler, a custom distribution family) becomes that
  declaration's hash together with the substitution of the caller's ordinals for
  the callee's free names, so the correspondence of names across declarations
  is part of the caller's identity while their spelling is not.
- **Generative identities become ordinals.** An effect instance is generative:
  two instances of one interface are distinct even though their declarations
  agree. Instance identities are therefore free names, not content.
- **Structure declarations are declarations.** Each
  [`StructureDecl`][quivers.qiec.structures.StructureDecl] (an object, a
  program, a deduction, a relation, a loss, ...) is hashed like any other
  declaration: the names its term binds become ordinals, a reference to
  another structure becomes that structure's hash, and every other string
  and number is content. A structure the core also elaborates (a program,
  whose parameters, steps, and returns are its entry) is hashed by a
  reference to that elaboration and its remaining fields, so how the
  elaborated fields are spelled does not enter its hash.
- **Names, comments, and positions are metadata.** Declaration names,
  display names that duplicate an identity, source protocols, and file
  positions are dropped. Comments and layout never reach QIEC.

Mutually recursive declarations are hashed as one strongly connected
component. Its members are ordered canonically: first by the hash each member
has with references into the component erased, then by iterated refinement
over the component's reference structure, with any remaining symmetry broken
by trying each candidate and keeping the least serialization. Member ``n`` of a
component with hash ``h`` has the hash ``h.n``.

Every digest is domain-separated by [`CONTENT_HASH_FORMAT`][quivers.qiec.content_hash.CONTENT_HASH_FORMAT]
and the kernel ABI [`QIEC_ABI`][quivers.qiec.identifiers.QIEC_ABI], never by
the source format, so a change of source syntax that elaborates to the same
core leaves every hash unchanged.

[`alpha_hash`][quivers.qiec.content_hash.alpha_hash] and
[`alpha_hashes`][quivers.qiec.content_hash.alpha_hashes] hash individual terms
modulo alpha-equivalence with the algorithm of Maziarz, Ellis, Lawrence,
Fitzgibbon, and Peyton Jones ([2021](https://doi.org/10.1145/3453483.3454088)),
so a normalizer can memoize by subterm; [`HashConsTable`][quivers.qiec.content_hash.HashConsTable]
shares alpha-equivalent subterms.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from enum import Enum
import json
import math
from typing import Literal, cast


import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.digests import digest_bytes, digest_json
from quivers.qiec.effects import (
    ArgumentDef,
    EffectDef,
    EffectRow,
    HandlerClauseDef,
    HandlerDef,
    HandlerReturnClauseDef,
    OperationDef,
    RowVariable,
)
from quivers.qiec.families import DistributionFamily
from quivers.qiec.foreign import DeductionChart
from quivers.qiec.identifiers import (
    QIEC_ABI,
    AttachmentId,
    DynamicAddressFrame,
    EffectInstanceId,
    EqualityId,
    RowVariableId,
    SiteId,
    SourceOrigin,
    StableId,
    StaticScopeId,
    StaticVariableId,
)
from quivers.qiec.kinds import EffectBinder, IndexBinder, TypeBinder, UserIndexSort
from quivers.qiec.module import NamedComputation, NamedEffectInstance, QiecModule
from quivers.qiec.programs import ProgramEntry, ProgramParameter, ProgramSite
from quivers.qiec.rules import Rule
from quivers.qiec.serialization import _ENUMS, _IDS, _NODES, _class_tag
from quivers.qiec.structures import (
    StructureDecl,
    TermBinder,
    TermField,
    TermName,
    TermNode,
    TermText,
)
from quivers.qiec.substitution import StaticSubstitution
from quivers.qiec.terms import (
    Bind,
    Call,
    Case,
    CaseBranch,
    Comprehension,
    Traverse,
    Loop,
    IndexFold,
    IndexScan,
    DistributionValue,
    HoleValue,
    Lambda,
    LetBinding,
    LetRec,
    LetValue,
    Local,
    PlateAxis,
    RecursiveBinding,
    ParameterName,
    SiteValue,
    Var,
    SumBranch,
    VariantBranch,
    VariantRest,
)
from quivers.qiec.types import (
    EffectRef,
    EffectVariable,
    IndexConstructor,
    AxisExtent,
    AbstractAxisExtent,
    IndexLiteral,
    IndexVariable,
    TypeConstructorRef,
    TypeVariable,
)

CONTENT_HASH_FORMAT = "qiec-core-hash/v1"
"""The domain tag every content digest is computed under, beside the kernel ABI."""

type CoreJson = None | bool | int | float | str | list[CoreJson] | dict[str, CoreJson]
"""A core form: JSON data as `json.dumps` serializes it."""

type QiecDatum = (
    None
    | bool
    | int
    | float
    | str
    | bytes
    | Enum
    | StableId
    | dx.Model
    | tuple[QiecDatum, ...]
    | Mapping[str, QiecDatum]
)
"""A value of the stable QIEC graph: a record, an identifier, an enum, a scalar,
or a tuple or string-keyed mapping of those."""

type DeclarationKind = Literal[
    "family",
    "effect",
    "handler",
    "computation",
    "entry",
    "distribution",
    "bijector",
    "instance",
    "index-sort",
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
"""What a hashed declaration is: a kernel declaration, or a structure
declaration of one of the kinds in
[`STRUCTURE_KINDS`][quivers.qiec.structures.STRUCTURE_KINDS]."""


class ContentHashError(ValueError):
    """A value has no core form, so it cannot be content addressed."""


def content_digest(data: bytes) -> str:
    """The BLAKE3 digest every content identity is built from.

    Parameters
    ----------
    data : bytes
        The bytes to digest.

    Returns
    -------
    str
        The 64-character lowercase hexadecimal BLAKE3 digest, the hash
        function panproto addresses its objects with.
    """
    return digest_bytes(data, algorithm="blake3")


def _head(kind: str) -> str:
    """The text a content hash digests before its canonical form.

    Parameters
    ----------
    kind : str
        What the form is.

    Returns
    -------
    str
        ``CONTENT_HASH_FORMAT``, ``QIEC_ABI``, and ``kind``, each followed by
        a NUL character.
    """
    return f"{CONTENT_HASH_FORMAT}\x00{QIEC_ABI}\x00{kind}\x00"


def canonical_json(form: CoreJson) -> str:
    """Serialize a core form deterministically.

    Parameters
    ----------
    form : CoreJson
        The form to serialize.

    Returns
    -------
    str
        Compact, key-sorted JSON. Floats use the shortest representation that
        reads back to the same double, so the text is the same on every run
        and every platform.

    Raises
    ------
    ContentHashError
        If the form contains a non-finite float, which has no JSON form.
    """
    try:
        return json.dumps(
            form,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except ValueError as error:
        raise ContentHashError(str(error)) from error


def tagged_digest(kind: str, form: CoreJson) -> str:
    """Digest a core form under the content-hash domain.

    Parameters
    ----------
    kind : str
        What the form is (``"unit"``, ``"module"``, ``"subterm"``, ...). It is
        part of the digested bytes, so forms of different kinds never share a
        digest.
    form : CoreJson
        The form.

    Returns
    -------
    str
        The digest of ``CONTENT_HASH_FORMAT``, ``QIEC_ABI``, ``kind``, and the
        canonical serialization of ``form``, separated by NUL bytes.

    Raises
    ------
    ContentHashError
        If the form cannot be serialized.
    """
    return digest_json(canonical_json(form), head=_head(kind), algorithm="blake3")


class DeclarationHash(dx.Model):
    """The content identity of one declaration of a module.

    Parameters
    ----------
    kind : DeclarationKind
        What the declaration is.
    name : str
        Its name in the module. A name is metadata: it does not enter the hash.
    hash : str
        The declaration's content hash: the hash of its component when the
        component has one member, else ``<component>.<member>``.
    component : str
        The hash of the strongly connected component holding the declaration.
    member : int
        The declaration's position among the component's canonically ordered
        members.
    size : int
        How many declarations the component has.
    names : tuple[str, ...]
        The declaration's free names in ordinal order: the spellings the core
        resolves by name that the declaration does not bind (site labels,
        program parameters, plate axes, returned names). They are metadata of
        the hash but the observable vocabulary of the declaration, which is why
        a stored run is keyed by them as well as by the hash.
    """

    kind: DeclarationKind
    name: str
    hash: str
    component: str
    member: int
    size: int
    names: tuple[str, ...] = ()


class ModuleHashes(dx.Model):
    """The content identities of a checked module.

    Parameters
    ----------
    module : str
        The module digest: the digest of the multiset of its declarations'
        kinds and hashes. It is invariant under renaming and reordering, like
        every declaration hash.
    declarations : tuple[DeclarationHash, ...]
        One identity per declaration, in module order.
    """

    module: str
    declarations: tuple[DeclarationHash, ...] = ()

    def declaration(self, kind: DeclarationKind, name: str) -> DeclarationHash:
        """Look up one declaration's identity.

        Parameters
        ----------
        kind : DeclarationKind
            The declaration's kind.
        name : str
            The declaration's name.

        Returns
        -------
        DeclarationHash
            The identity.

        Raises
        ------
        KeyError
            If the module declares no such declaration.
        """
        for declaration in self.declarations:
            if declaration.kind == kind and declaration.name == name:
                return declaration
        raise KeyError(f"no {kind} named {name!r} in the module")

    def hashes(self, kind: DeclarationKind) -> dict[str, str]:
        """The hash of every declaration of one kind, by name.

        Parameters
        ----------
        kind : DeclarationKind
            The kind to select.

        Returns
        -------
        dict[str, str]
            Each declaration's name mapped to its hash.
        """
        return {
            declaration.name: declaration.hash
            for declaration in self.declarations
            if declaration.kind == kind
        }


# ---------------------------------------------------------------------------
# Field roles
# ---------------------------------------------------------------------------

type _FieldRole = Literal["metadata", "name", "family-name", "set", "token"]
"""How a field enters the core form when it is not plain content.

``metadata`` fields are dropped; ``name`` fields hold one name, a tuple of
names, or ``(name, value)`` pairs, each name becoming an ordinal;
``family-name`` fields hold the name of a distribution family, which resolves
to a reference when the module declares that family; ``set`` fields hold a
tuple the kernel sorts by identifier, which is a set whose order derives from
names, so its elements are sorted by their own core forms instead; ``token``
fields hold an identifier the elaborator derives from a source position (the
code of a closure), which becomes an ordinal local to the declaration."""

_FIELD_ROLES: dict[type[dx.Model], dict[str, _FieldRole]] = {
    # Declarations: the name is display metadata, the identity is the id.
    NamedComputation: {"name": "metadata"},
    HandlerDef: {"name": "metadata"},
    FamilyDecl: {"name": "metadata"},
    ConstructorDecl: {"name": "metadata"},
    EffectDef: {},
    OperationDef: {"name": "metadata"},
    NamedEffectInstance: {"name": "metadata"},
    ProgramEntry: {
        "name": "metadata",
        "return_names": "name",
        "return_labels": "name",
    },
    DistributionFamily: {"name": "metadata"},
    # Positional fields and arguments: the core addresses them by position.
    FieldDef: {"name": "metadata"},
    ArgumentDef: {"name": "metadata"},
    # References that restate their target's display name or signature.
    TypeConstructorRef: {"name": "metadata", "telescope": "metadata"},
    EffectRef: {"name": "metadata"},
    Call: {"name": "metadata"},
    Lambda: {"name": "metadata", "code": "token"},
    # A typed hole's name relates its occurrences and is what a filling is
    # keyed by, so it is a name: renaming a hole consistently keeps the hash.
    HoleValue: {"name": "name"},
    DistributionValue: {"name": "metadata"},
    # Names the core resolves by spelling.
    SiteValue: {"label": "name"},
    ParameterName: {"owner": "name", "member": "name"},
    ProgramSite: {"name": "name", "family": "family-name"},
    ProgramParameter: {"name": "name", "axes": "name"},
    PlateAxis: {"name": "name"},
    UserIndexSort: {"name": "name", "constructors": "name"},
    IndexConstructor: {"name": "name"},
    IndexLiteral: {"value": "name"},
    # An axis's label is display: the extent is identified by its type,
    # which also determines an abstract extent's size polynomial.
    AxisExtent: {"value": "name", "label": "metadata"},
    AbstractAxisExtent: {"label": "metadata", "size": "metadata"},
    TypeBinder: {"name": "name"},
    IndexBinder: {"name": "name"},
    EffectBinder: {"name": "name"},
    TypeVariable: {"name": "name"},
    IndexVariable: {"name": "name"},
    EffectVariable: {"name": "name"},
    RowVariable: {"name": "name", "lacks": "set"},
    EffectRow: {"entries": "set"},
    DynamicAddressFrame: {"key": "name"},
    StaticSubstitution: {"types": "name", "indices": "name", "effects": "name"},
    # Structure declarations: a name bound in the declaration, or a free data
    # name, resolves by spelling; positions and documentation are metadata.
    StructureDecl: {"name": "metadata"},
    TermBinder: {"spelling": "name"},
    TermName: {"spelling": "name"},
    TermNode: {"metadata": "metadata"},
    # A weight names the variables its rule binds, as the rule's terms do.
    DeductionChart: {"rule_weights": "name"},
}
"""The fields of each record class that are not plain content. A field not
listed is content and enters the core form as itself, which is always sound:
an unlisted name can only make the hash change on a rename it could ignore."""


_ELABORATED_FIELDS: dict[str, frozenset[str]] = {
    "ProgramDecl": frozenset(
        {
            "params",
            "type_params",
            "binders",
            "value_parameters",
            "draws",
            "return_vars",
            "return_labels",
        }
    ),
}
"""The fields of a structure term record whose meaning the checked core
records in the declaration the structure elaborates to: a program's
parameters, static binders, steps, and returns are its entry and the
computation the entry names. A structure that has an elaboration is hashed by
a reference to that declaration and its remaining fields, so its hash does not
depend on how the elaborated fields are spelled (a type written with or
without parentheses, keyword arguments in either order)."""

_CORE_IDENTIFIER_FIELDS: dict[str, frozenset[str]] = {
    "ExprIdent": frozenset({"name"}),
}
"""The fields of a structure term record that hold an identifier expression.
A structure term refers to another structure by identity, but to a kernel
declaration (a computation) by its spelling, as text; in these positions a
text that names a computation of the module is that computation's hash, so
renaming the computation and its uses together keeps the hash."""

_CORE_IDENTIFIER_KINDS: tuple[DeclarationKind, ...] = ("computation",)
"""The kernel declaration kinds an identifier expression of a structure term
may name."""

_ELABORATIONS: dict[str, DeclarationKind] = {"program": "entry"}
"""The kernel declaration a structure kind elaborates to, which carries the
structure's own name."""


def _field_roles(class_: type[dx.Model]) -> dict[str, _FieldRole]:
    """The roles of a record class's fields, inherited through its bases.

    Parameters
    ----------
    class_ : type[dx.Model]
        The record class.

    Returns
    -------
    dict[str, _FieldRole]
        The roles of the most specific listed class in its method resolution
        order, or none when no base is listed.
    """
    for base in class_.__mro__:
        roles = _FIELD_ROLES.get(base)
        if roles is not None:
            return roles
    return {}


class _BindingForm(dx.Model):
    """Where a record binds locals.

    Parameters
    ----------
    binders : str
        The field holding the bound local, or a tuple of them.
    scope : tuple[str, ...]
        The fields the binders are in scope over. Every other field is outside
        their scope.
    sequential : bool
        Whether ``binders`` holds `LetBinding` records, each of which binds
        over the values of the bindings after it and over ``scope``.
    recursive : bool
        Whether ``binders`` holds `RecursiveBinding` records, every one of
        which binds over every binding's function and over ``scope``.
    """

    binders: str
    scope: tuple[str, ...]
    sequential: bool = False
    recursive: bool = False


_BINDING_FORMS: dict[type[dx.Model], _BindingForm] = {
    NamedComputation: _BindingForm(binders="parameters", scope=("body",)),
    HandlerDef: _BindingForm(binders="parameters", scope=("clauses", "return_clause")),
    HandlerClauseDef: _BindingForm(binders="parameters", scope=("body",)),
    HandlerReturnClauseDef: _BindingForm(binders="binder", scope=("body",)),
    Bind: _BindingForm(binders="binder", scope=("then",)),
    Comprehension: _BindingForm(binders="binder", scope=("body",)),
    CaseBranch: _BindingForm(binders="fields", scope=("body",)),
    LetValue: _BindingForm(binders="bindings", scope=("body",), sequential=True),
    Lambda: _BindingForm(binders="parameter", scope=("body",)),
    VariantBranch: _BindingForm(binders="binder", scope=("body",)),
    SumBranch: _BindingForm(binders="binder", scope=("body",)),
    VariantRest: _BindingForm(binders="binder", scope=("body",)),
    LetRec: _BindingForm(binders="bindings", scope=("body",), recursive=True),
    Traverse: _BindingForm(binders="binder", scope=("body",)),
    IndexFold: _BindingForm(binders="binders", scope=("body",)),
    IndexScan: _BindingForm(binders="binders", scope=("body",)),
    Loop: _BindingForm(binders="binders", scope=("body",)),
}
"""The value-binding structure of the core: which field of each record binds
locals and over which fields, as the kernel checker scopes them."""


def _binding_form(class_: type[dx.Model]) -> _BindingForm | None:
    """The binding form of a record class, inherited through its bases.

    Parameters
    ----------
    class_ : type[dx.Model]
        The record class.

    Returns
    -------
    _BindingForm or None
        The form of the most specific listed base, or None when the class
        binds no locals.
    """
    for base in class_.__mro__:
        form = _BINDING_FORMS.get(base)
        if form is not None:
            return form
    return None


_GENERATIVE_IDS: tuple[type[StableId], ...] = (EffectInstanceId, AttachmentId)
"""Identifier classes that name generative or external things: an effect
instance, a host attachment. They are free names of a declaration."""

_LOCAL_TOKEN_IDS: tuple[type[StableId], ...] = (
    SiteId,
    StaticScopeId,
    StaticVariableId,
    RowVariableId,
    EqualityId,
)
"""Identifier classes derived from source paths and names that only ever
relate positions within one declaration: they become ordinals local to it."""


def _node_tag(value: dx.Model) -> str:
    """The wire tag of an allowlisted record.

    Parameters
    ----------
    value : dx.Model
        The record.

    Returns
    -------
    str
        Its ``$type`` tag in the wire format.

    Raises
    ------
    ContentHashError
        If the record's class is not in the stable wire language, so it has no
        checked serialization to hash.
    """
    tag = _class_tag(type(value))
    if tag not in _NODES:
        raise ContentHashError(f"{tag!r} is not a stable QIEC record")
    return tag


def _fields(value: dx.Model) -> Iterator[tuple[str, QiecDatum]]:
    """The content fields of a record, in declaration order.

    Parameters
    ----------
    value : dx.Model
        The record.

    Yields
    ------
    tuple[str, QiecDatum]
        Each field name with its value. The literal ``tag`` discriminator is
        skipped, since the record's wire tag already names its class.
    """
    for name in type(value).__field_specs__:
        if name == "tag":
            continue
        if (
            isinstance(value, UserIndexSort)
            and name
            in (
                "nat_fields",
                "text_fields",
                "int_fields",
                "variable_sorts",
                "binding_fields",
                "variable_constructors",
                "reference_fields",
            )
            and not getattr(value, name)
        ):
            # Preserve the canonical encoding of homogeneous index sorts.
            continue
        if isinstance(value, QiecModule) and name == "erasure" and not value.erasure:
            # Preserve the canonical encoding of modules that are not erased.
            continue
        if isinstance(value, Rule) and name == "scopes" and not value.scopes:
            # Preserve the canonical encoding of rules without scopes.
            continue
        if isinstance(value, Case) and name == "otherwise" and value.otherwise is None:
            # Preserve the canonical encoding of cases that name every constructor.
            continue
        if (
            isinstance(value, DistributionValue)
            and name == "static_arguments"
            and not value.static_arguments
        ):
            # Preserve the canonical encoding of laws whose shapes fix them.
            continue
        field = cast(QiecDatum, getattr(value, name))
        if isinstance(value, DistributionFamily) and name == "targets":
            field = tuple(sorted(value.targets.items()))
        yield name, field


def _children(value: QiecDatum) -> Iterator[QiecDatum]:
    """The values directly inside a value, metadata fields excluded.

    Parameters
    ----------
    value : QiecDatum
        The value.

    Yields
    ------
    QiecDatum
        Each field of a record that is not metadata, each item of a tuple,
        and each value of a mapping.
    """
    if isinstance(value, StableId | Enum):
        return
    if isinstance(value, dx.Model):
        roles = _field_roles(type(value))
        for name, field in _fields(value):
            if roles.get(name) != "metadata":
                yield field
        return
    if isinstance(value, tuple):
        yield from value
        return
    if isinstance(value, Mapping):
        yield from value.values()


def _walk(root: QiecDatum) -> Iterator[QiecDatum]:
    """Every value inside a value, the value included, metadata excluded.

    Parameters
    ----------
    root : QiecDatum
        The value to walk.

    Yields
    ------
    QiecDatum
        Each value reached, in an unspecified order. A record or a tuple
        that occurs at several places is one object there, and it is yielded
        and entered once.
    """
    # each entered value is kept alive, so a later one cannot have its id
    entered: dict[int, QiecDatum] = {}
    pending: list[QiecDatum] = [root]
    while pending:
        value = pending.pop()
        if isinstance(value, dx.Model | tuple):
            if id(value) in entered:
                continue
            entered[id(value)] = value
        yield value
        pending.extend(_children(value))


def _static_binder_names(root: QiecDatum) -> frozenset[str]:
    """The names of every static binder inside a declaration.

    Parameters
    ----------
    root : QiecDatum
        The declaration.

    Returns
    -------
    frozenset[str]
        The names of its type, index, and effect binders, the names a
        structure term binds, and the names of a program entry's domain
        parameters. The kernel rejects a shadowed static binder within a
        declaration, so a static name that equals one of these denotes that
        binder; a structure term's binders scope over the whole declaration.
        A domain parameter takes the value the program is applied to by
        position, so its name is the entry's own binder, not a label a run or
        a composite program addresses: two entries whose domain parameters
        share a spelling share nothing.
    """
    found: set[str] = set()
    for value in _walk(root):
        if isinstance(value, TypeBinder | IndexBinder | EffectBinder):
            found.add(value.name)
        elif isinstance(value, ProgramParameter) and value.role == "domain":
            found.add(value.name)
        elif isinstance(value, TermBinder) or (
            isinstance(value, TermName) and value.bound
        ):
            found.add(value.spelling)
    return frozenset(found)


# ---------------------------------------------------------------------------
# Declarations and their dependency graph
# ---------------------------------------------------------------------------


class _Declaration(ValueModel):
    """One hashed declaration of a module.

    Parameters
    ----------
    kind : DeclarationKind
        What it is.
    name : str
        Its name in the module.
    parts : tuple[QiecDatum, ...]
        Its records: a family with its constructors, or one record.
    """

    kind: DeclarationKind
    name: str
    parts: tuple[QiecDatum, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class _Target(dx.Model):
    """What a declared identifier refers to.

    Parameters
    ----------
    declaration : int
        The index of the declaration.
    part : int or None
        The constructor or operation within it, or None for the declaration
        itself.
    """

    declaration: int
    part: int | None = None


class _Unit(dx.Model):
    """A hashed strongly connected component.

    Parameters
    ----------
    hash : str
        The component hash.
    members : tuple[int, ...]
        Its declarations in canonical order.
    free : tuple[tuple[str, ...], ...]
        Its free-name interface: the key of each free ordinal, in order.
    """

    hash: str
    members: tuple[int, ...]
    free: tuple[tuple[str, ...], ...] = ()


def _declarations(module: QiecModule) -> tuple[_Declaration, ...]:
    """Split a module into its hashed declarations.

    Parameters
    ----------
    module : QiecModule
        The checked module.

    Returns
    -------
    tuple[_Declaration, ...]
        One declaration per family (with its constructors, in the family's
        order), effect, handler, computation, entry, custom distribution
        family, effect instance, index sort, and structure declaration.

    Raises
    ------
    ContentHashError
        If a family lists a constructor the module does not declare.
    """
    constructors = {constructor.id: constructor for constructor in module.constructors}
    declarations: list[_Declaration] = []
    for family in module.families:
        missing = [item for item in family.constructors if item not in constructors]
        if missing:
            raise ContentHashError(
                f"family {family.name!r} lists undeclared constructors"
            )
        declarations.append(
            _Declaration(
                kind="family",
                name=family.name,
                parts=(family, *(constructors[item] for item in family.constructors)),
            )
        )
    declarations.extend(
        _Declaration(kind="effect", name=effect.ref.name, parts=(effect,))
        for effect in module.effects
    )
    declarations.extend(
        _Declaration(kind="handler", name=handler.name, parts=(handler,))
        for handler in module.handlers
    )
    declarations.extend(
        _Declaration(kind="computation", name=computation.name, parts=(computation,))
        for computation in module.computations
    )
    declarations.extend(
        _Declaration(kind="entry", name=entry.name, parts=(entry,))
        for entry in module.entries
    )
    declarations.extend(
        _Declaration(kind="distribution", name=family.name, parts=(family,))
        for family in module.distribution_families
    )
    declarations.extend(
        _Declaration(kind="distribution", name=family.name, parts=(family,))
        for family in module.declared_families
    )
    declarations.extend(
        _Declaration(kind="bijector", name=bijector.name, parts=(bijector,))
        for bijector in module.declared_bijectors
    )
    declarations.extend(
        _Declaration(kind="instance", name=instance.name, parts=(instance,))
        for instance in module.instances
    )
    declarations.extend(
        _Declaration(kind="index-sort", name=sort.name, parts=(sort,))
        for sort in module.index_sorts
    )
    declarations.extend(
        _Declaration(kind=structure.kind, name=structure.name, parts=(structure,))
        for structure in module.structures
    )
    return tuple(declarations)


def _targets(declarations: tuple[_Declaration, ...]) -> dict[StableId, _Target]:
    """Index every identifier a declaration introduces.

    Parameters
    ----------
    declarations : tuple[_Declaration, ...]
        The module's declarations.

    Returns
    -------
    dict[StableId, _Target]
        Each family's identity and type constructor, each constructor, each
        effect and operation, each handler, each computation, and each custom
        distribution family, mapped to its declaration and part.
    """
    targets: dict[StableId, _Target] = {}
    for index, declaration in enumerate(declarations):
        head = declaration.parts[0]
        if isinstance(head, FamilyDecl):
            targets[head.id] = _Target(declaration=index)
            targets[head.type_constructor.id] = _Target(declaration=index)
            for part, constructor in enumerate(head.constructors):
                targets[constructor] = _Target(declaration=index, part=part)
        elif isinstance(head, EffectDef):
            targets[head.ref.id] = _Target(declaration=index)
            for part, operation in enumerate(head.operations):
                targets[operation.id] = _Target(declaration=index, part=part)
        elif isinstance(head, HandlerDef):
            targets[head.id] = _Target(declaration=index)
        elif isinstance(head, NamedComputation):
            targets[head.id] = _Target(declaration=index)
        elif isinstance(head, DistributionFamily):
            targets[head.id] = _Target(declaration=index)
        elif isinstance(head, StructureDecl):
            targets[head.id] = _Target(declaration=index)
    return targets


def _elaborations(declarations: tuple[_Declaration, ...]) -> dict[int, int]:
    """The declaration each structure declaration elaborates to.

    Parameters
    ----------
    declarations : tuple[_Declaration, ...]
        The module's declarations.

    Returns
    -------
    dict[int, int]
        For each structure declaration of a kind in `_ELABORATIONS` whose
        elaboration the module holds, the index of that kernel declaration of
        the same name. A structure the module holds no elaboration of (a
        program the lowering recorded as a gap) has none, and every field of
        its term is then content: the term is its only record.
    """
    by_name = {
        (declaration.kind, declaration.name): index
        for index, declaration in enumerate(declarations)
    }
    found: dict[int, int] = {}
    for index, declaration in enumerate(declarations):
        if not isinstance(declaration.parts[0], StructureDecl):
            continue
        kind = _ELABORATIONS.get(declaration.kind)
        if kind is None:
            continue
        target = by_name.get((kind, declaration.name))
        if target is not None:
            found[index] = target
    return found


def _core_identifier(
    node: TermNode, field: TermField, names: Mapping[str, int]
) -> int | None:
    """The kernel declaration an identifier field of a structure term names.

    Parameters
    ----------
    node : TermNode
        The record holding the field.
    field : TermField
        The field.
    names : Mapping[str, int]
        The module's computations by name.

    Returns
    -------
    int or None
        The index of the computation the field's text names, when the field
        is listed in `_CORE_IDENTIFIER_FIELDS`; otherwise None, and the text
        is content.
    """
    labels = _CORE_IDENTIFIER_FIELDS.get(node.head)
    if labels is None or field.label not in labels:
        return None
    if not isinstance(field.value, TermText):
        return None
    return names.get(field.value.value)


def _without_elaborated_fields(part: QiecDatum) -> QiecDatum:
    """A structure declaration with its elaborated fields made metadata.

    Parameters
    ----------
    part : QiecDatum
        A part of a declaration.

    Returns
    -------
    QiecDatum
        For a structure declaration whose term's record lists fields in
        `_ELABORATED_FIELDS`, the declaration with those fields moved from
        the term's content to its metadata, which the core form drops; any
        other part unchanged. The fields stay in the checked term itself,
        where the runtime decodes them.
    """
    if not isinstance(part, StructureDecl) or not isinstance(part.term, TermNode):
        return part
    elaborated = _ELABORATED_FIELDS.get(part.term.head)
    if elaborated is None:
        return part
    kept = tuple(field for field in part.term.fields if field.label not in elaborated)
    moved = tuple(field for field in part.term.fields if field.label in elaborated)
    return part.with_(
        term=part.term.with_(fields=kept, metadata=(*part.term.metadata, *moved))
    )


def _dependencies(
    declarations: tuple[_Declaration, ...],
    targets: Mapping[StableId, _Target],
    distributions: Mapping[str, int],
    elaborations: Mapping[int, int],
    core_names: Mapping[str, int],
) -> tuple[tuple[int, ...], ...]:
    """The declarations each declaration refers to.

    Parameters
    ----------
    declarations : tuple[_Declaration, ...]
        The module's declarations.
    targets : Mapping[StableId, _Target]
        The declared identifiers.
    distributions : Mapping[str, int]
        The declared custom distribution families by name.
    elaborations : Mapping[int, int]
        The declaration each elaborated structure declaration elaborates to.
    core_names : Mapping[str, int]
        The computations an identifier field of a structure term may name.

    Returns
    -------
    tuple[tuple[int, ...], ...]
        For each declaration, the sorted indices of the declarations its core
        form references, itself included when it is recursive.
    """
    edges: list[tuple[int, ...]] = []
    for index, declaration in enumerate(declarations):
        found: set[int] = set()
        elaboration = elaborations.get(index)
        parts = declaration.parts
        if elaboration is not None:
            found.add(elaboration)
            parts = tuple(_without_elaborated_fields(part) for part in parts)
        for value in _walk(parts):
            if isinstance(value, TermNode):
                for field in value.fields:
                    named = _core_identifier(value, field, core_names)
                    if named is not None:
                        found.add(named)
            if isinstance(value, StableId):
                target = targets.get(value)
                if target is not None:
                    found.add(target.declaration)
            elif isinstance(value, ProgramSite) and value.family in distributions:
                found.add(distributions[value.family])
        edges.append(tuple(sorted(found)))
    return tuple(edges)


def _components(edges: tuple[tuple[int, ...], ...]) -> list[list[int]]:
    """Tarjan's strongly connected components, dependencies first.

    Parameters
    ----------
    edges : tuple[tuple[int, ...], ...]
        The successors of each node.

    Returns
    -------
    list[list[int]]
        The components in reverse topological order: every component comes
        after the components it refers to.
    """
    index_of: dict[int, int] = {}
    low: dict[int, int] = {}
    on_stack: set[int] = set()
    stack: list[int] = []
    components: list[list[int]] = []
    counter = 0
    for root in range(len(edges)):
        if root in index_of:
            continue
        work: list[tuple[int, int]] = [(root, 0)]
        while work:
            node, position = work.pop()
            if position == 0:
                index_of[node] = low[node] = counter
                counter += 1
                stack.append(node)
                on_stack.add(node)
            successors = edges[node]
            if position < len(successors):
                work.append((node, position + 1))
                successor = successors[position]
                if successor not in index_of:
                    work.append((successor, 0))
                elif successor in on_stack:
                    low[node] = min(low[node], index_of[successor])
                continue
            if low[node] == index_of[node]:
                component: list[int] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(sorted(component))
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
    return components


# ---------------------------------------------------------------------------
# The core form of one component
# ---------------------------------------------------------------------------


type _SetField = tuple[tuple[QiecDatum, ...], list[CoreJson], tuple[str, ...], int]
"""A ``set`` field met while its declaration is encoded: its elements, the
list in the core form that is to hold theirs, the locals in scope at it, and
how many references into the component come before it."""


class _Encoder:
    """Builds the core form of the declarations of one component.

    Parameters
    ----------
    declarations : tuple[_Declaration, ...]
        Every declaration of the module.
    targets : Mapping[StableId, _Target]
        The declared identifiers.
    distributions : Mapping[str, int]
        The declared custom distribution families by name.
    units : Mapping[int, _Unit]
        The already hashed component of every declaration outside this one.
    positions : Mapping[int, int] or None
        The canonical position of each member of this component, or None to
        erase references into the component (the cycle-free form).
    members : frozenset[int]
        The declarations of this component.
    elaborations : Mapping[int, int]
        For each structure declaration that has an elaboration, the index of
        the declaration it elaborates to.
    core_names : Mapping[str, int]
        The computations an identifier field of a structure term may name.
    """

    def __init__(
        self,
        declarations: tuple[_Declaration, ...],
        targets: Mapping[StableId, _Target],
        distributions: Mapping[str, int],
        units: Mapping[int, _Unit],
        positions: Mapping[int, int] | None,
        members: frozenset[int],
        elaborations: Mapping[int, int],
        core_names: Mapping[str, int],
    ) -> None:
        self._core_names = core_names
        self._elaborations = elaborations
        self._declarations = declarations
        self._targets = targets
        self._distributions = distributions
        self._units = units
        self._positions = positions
        self._members = members
        self.free: dict[tuple[str, ...], int] = {}
        self.internal: list[int] = []
        self._tokens: dict[tuple[str, str], int] = {}
        self._bound: dict[str, int] = {}
        self._binder_names: frozenset[str] = frozenset()
        self._locals: list[str] = []
        self._sets: list[_SetField] | None = None

    def declaration(self, index: int) -> CoreJson:
        """The core form of one declaration of the component.

        Parameters
        ----------
        index : int
            The declaration's index in the module.

        Returns
        -------
        CoreJson
            Its kind and the core forms of its records.

        Raises
        ------
        ContentHashError
            If a record has no core form.
        """
        declaration = self._declarations[index]
        parts = declaration.parts
        elaboration = self._elaborations.get(index)
        if elaboration is not None:
            parts = tuple(_without_elaborated_fields(part) for part in parts)
        self._binder_names = _static_binder_names(parts)
        self._bound = {}
        form: dict[str, CoreJson] = {
            "kind": declaration.kind,
            "parts": self._whole(parts),
        }
        if elaboration is not None:
            form["elaboration"] = self._reference(_Target(declaration=elaboration))
        return form

    def _whole(self, value: QiecDatum) -> CoreJson:
        """The core form of a declaration's records, or of a value on its own.

        Parameters
        ----------
        value : QiecDatum
            The records or the value.

        Returns
        -------
        CoreJson
            The core form.

        Raises
        ------
        ContentHashError
            If the value has no core form, or a ``set`` field in it does not
            hold a tuple.

        Notes
        -----
        The elements of a set, whose order the kernel derives from names, are
        sorted by their core forms, which use the ordinals of the names in
        them. So the value is encoded with every ``set`` field left open, and
        every name that occurs outside a set takes its ordinal from the
        ordered structure; then the open fields are filled in the order they
        were met. ``internal`` lists the references into the component in
        the order they occur in the value, so those of a set go where the set
        is.
        """
        internal = self.internal
        outside: list[int] = []
        fields: list[_SetField] = []
        self.internal, self._sets, self._locals = outside, fields, []
        form = self.encode(value)
        self.internal, self._sets = internal, None
        done = 0
        for elements, encoded, scope, before in fields:
            internal.extend(outside[done:before])
            done = before
            self._locals = list(scope)
            encoded.extend(self._set(elements))
        internal.extend(outside[done:])
        self._locals = []
        return form

    def _set(self, elements: tuple[QiecDatum, ...]) -> list[CoreJson]:
        """The core forms of a set's elements, in the order of their text.

        Parameters
        ----------
        elements : tuple[QiecDatum, ...]
            The elements.

        Returns
        -------
        list[CoreJson]
            Their core forms, sorted.
        """
        return sorted((self.encode(item) for item in elements), key=canonical_json)

    def standalone(self, value: QiecDatum) -> CoreJson:
        """The core form of a value outside the module's declarations.

        Parameters
        ----------
        value : QiecDatum
            A value that may refer to the module's declarations, such as an
            interpretation binding that accompanies a checked module.

        Returns
        -------
        CoreJson
            Its core form, with its own static binders and locals scoped to
            it alone.

        Raises
        ------
        ContentHashError
            If the value has no core form.
        """
        self._binder_names = _static_binder_names(value)
        self._bound = {}
        return self._whole(value)

    def _free(self, key: tuple[str, ...]) -> int:
        """The ordinal of a free name, allocating it on first occurrence.

        Parameters
        ----------
        key : tuple[str, ...]
            What the name is: ``("name", spelling)`` or ``("id", namespace,
            digest)``.

        Returns
        -------
        int
            Its ordinal in the component's free-name interface.
        """
        ordinal = self.free.get(key)
        if ordinal is None:
            ordinal = self.free[key] = len(self.free)
        return ordinal

    def _token(self, key: tuple[str, str]) -> int:
        """The ordinal of a declaration-local identity token.

        Parameters
        ----------
        key : tuple[str, str]
            The identifier's namespace and digest.

        Returns
        -------
        int
            Its ordinal among the component's local tokens.
        """
        ordinal = self._tokens.get(key)
        if ordinal is None:
            ordinal = self._tokens[key] = len(self._tokens)
        return ordinal

    def _name(self, spelling: str) -> CoreJson:
        """The core form of a name the core resolves by spelling.

        Parameters
        ----------
        spelling : str
            The name.

        Returns
        -------
        CoreJson
            ``{"$s": n}`` for the ``n``-th static name the declaration binds,
            else ``{"$n": n}`` for the ``n``-th free name of the component.
        """
        if spelling in self._binder_names:
            ordinal = self._bound.get(spelling)
            if ordinal is None:
                ordinal = self._bound[spelling] = len(self._bound)
            return {"$s": ordinal}
        return {"$n": self._free(("name", spelling))}

    def _names(self, value: QiecDatum) -> CoreJson:
        """The core form of a field holding names.

        Parameters
        ----------
        value : QiecDatum
            A name, a tuple of names, or a tuple of ``(name, value)`` pairs.
            Non-string scalars in a name field (an integer index literal) are
            content.

        Returns
        -------
        CoreJson
            The same shape with every name replaced by its ordinal.
        """
        if isinstance(value, str):
            return self._name(value)
        if isinstance(value, tuple):
            if all(
                isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)
                for item in value
            ):
                return [
                    [self._name(cast(str, item[0])), self.encode(item[1])]
                    for item in cast(tuple[tuple[str, QiecDatum], ...], value)
                ]
            return [self._names(item) for item in value]
        return self.encode(value)

    def _reference(self, target: _Target) -> CoreJson:
        """The core form of a reference to a declared identifier.

        Parameters
        ----------
        target : _Target
            The declaration and part referred to.

        Returns
        -------
        CoreJson
            ``{"$self": position, "part": p}`` for a member of this component
            (position None in the cycle-free form), else ``{"$ref": hash,
            "member": m, "part": p, "names": [...]}``, where ``names`` gives
            this component's ordinal for each free name of the target's
            component, in the target's order.
        """
        if target.declaration in self._members:
            self.internal.append(target.declaration)
            position = (
                None if self._positions is None else self._positions[target.declaration]
            )
            return {"$self": position, "part": target.part}
        unit = self._units[target.declaration]
        return {
            "$ref": unit.hash,
            "member": unit.members.index(target.declaration),
            "part": target.part,
            "names": [self._free(key) for key in unit.free],
        }

    def _identifier(self, value: StableId) -> CoreJson:
        """The core form of an identifier.

        Parameters
        ----------
        value : StableId
            The identifier.

        Returns
        -------
        CoreJson
            A reference for a declared identifier, a free name for a
            generative one, a local ordinal for a path-derived token, and the
            identifier itself for a global one (a builtin type, primitive,
            effect, or distribution family), which is the same in every module.

        Raises
        ------
        ContentHashError
            If the identifier's class is not in the stable wire language.
        """
        target = self._targets.get(value)
        if target is not None:
            return self._reference(target)
        if isinstance(value, _GENERATIVE_IDS):
            return {"$n": self._free(("id", value.namespace, value.digest))}
        if isinstance(value, _LOCAL_TOKEN_IDS):
            return {"$t": self._token((value.namespace, value.digest))}
        tag = _class_tag(type(value))
        if tag not in _IDS:
            raise ContentHashError(f"unregistered QIEC identifier class {tag!r}")
        return {"$id": str(value)}

    def _bind(self, binder: QiecDatum) -> CoreJson:
        """Bind one local and return its binder form.

        Parameters
        ----------
        binder : QiecDatum
            The `Local` being bound.

        Returns
        -------
        CoreJson
            ``{"$bind": type}``: the binder keeps only its type.

        Raises
        ------
        ContentHashError
            If the value is not a local.
        """
        if not isinstance(binder, Local):
            raise ContentHashError(f"expected a bound local, got {binder!r}")
        form: CoreJson = {"$bind": self.encode(binder.type)}
        self._locals.append(binder.name)
        return form

    def _binders(self, value: QiecDatum) -> CoreJson:
        """Bind a field of locals: one local or a tuple of them.

        Parameters
        ----------
        value : QiecDatum
            The field.

        Returns
        -------
        CoreJson
            The binder forms, in order; each binds before the next.
        """
        if isinstance(value, tuple):
            return [self._bind(item) for item in value]
        return self._bind(value)

    def _bound_record(self, value: dx.Model, form: _BindingForm) -> CoreJson:
        """The core form of a record that binds locals.

        Parameters
        ----------
        value : dx.Model
            The record.
        form : _BindingForm
            Where it binds.

        Returns
        -------
        CoreJson
            Its fields, with fields outside the binders' scope encoded before
            the binders and fields inside after them, so a local is resolved
            against exactly the binders in scope at its occurrence.
        """
        roles = _field_roles(type(value))
        depth = len(self._locals)
        encoded: dict[str, CoreJson] = {"$type": _node_tag(value)}
        fields = [
            (name, field)
            for name, field in _fields(value)
            if roles.get(name) != "metadata"
        ]
        for name, field in fields:
            if name != form.binders and name not in form.scope:
                encoded[name] = self._field(field, roles.get(name))
        binders = dict(fields)[form.binders]
        if form.sequential:
            bindings: list[CoreJson] = []
            for binding in cast(tuple[LetBinding, ...], binders):
                bound_value = self.encode(binding.value)
                bindings.append(
                    {
                        "$type": _node_tag(binding),
                        "value": bound_value,
                        "binder": self._bind(binding.binder),
                    }
                )
            encoded[form.binders] = bindings
        elif form.recursive:
            recursive = cast(tuple[RecursiveBinding, ...], binders)
            bound = [self._bind(binding.binder) for binding in recursive]
            encoded[form.binders] = [
                {
                    "$type": _node_tag(binding),
                    "binder": binder,
                    "function": self.encode(binding.function),
                }
                for binding, binder in zip(recursive, bound, strict=True)
            ]
        else:
            encoded[form.binders] = self._binders(binders)
        for name, field in fields:
            if name in form.scope:
                encoded[name] = self._field(field, roles.get(name))
        del self._locals[depth:]
        return encoded

    def _field(self, value: QiecDatum, role: _FieldRole | None) -> CoreJson:
        """The core form of one field under its role.

        Parameters
        ----------
        value : QiecDatum
            The field's value.
        role : _FieldRole or None
            The field's role, None for content.

        Returns
        -------
        CoreJson
            The encoded field.

        Raises
        ------
        ContentHashError
            If a ``set`` field does not hold a tuple, or the value has no
            core form.
        """
        if role == "name":
            return self._names(value)
        if role == "token":
            if not isinstance(value, StableId):
                raise ContentHashError(
                    f"a token field holds {type(value).__qualname__}"
                )
            return {"$t": self._token((value.namespace, value.digest))}
        if role == "set":
            if not isinstance(value, tuple):
                raise ContentHashError(f"a set field holds {type(value).__qualname__}")
            if self._sets is None:
                return self._set(value)
            encoded: list[CoreJson] = []
            scope = tuple(self._locals)
            self._sets.append((value, encoded, scope, len(self.internal)))
            return encoded
        if role == "family-name" and isinstance(value, str):
            declaration = self._distributions.get(value)
            if declaration is not None:
                return self._reference(_Target(declaration=declaration))
        return self.encode(value)

    def _local(self, value: Var) -> CoreJson:
        """The core form of an occurrence of a local.

        Parameters
        ----------
        value : Var
            The occurrence.

        Returns
        -------
        CoreJson
            ``{"$l": level}`` with the de Bruijn level of the innermost binder
            of that name, and the occurrence's type. A local no binder in
            scope binds is a free name of the component.
        """
        name = value.local.name
        for level in range(len(self._locals) - 1, -1, -1):
            if self._locals[level] == name:
                reference: CoreJson = {"$l": level}
                break
        else:
            reference = {"$n": self._free(("local", name))}
        return {
            "$type": _node_tag(value),
            "local": reference,
            "type": self.encode(value.local.type),
        }

    def _rigid_variable(
        self, value: IndexVariable | TypeVariable | EffectVariable
    ) -> CoreJson:
        """The core form of a rigid static variable.

        Parameters
        ----------
        value : IndexVariable or TypeVariable or EffectVariable
            A variable with an identity: a skolem a case branch introduces.

        Returns
        -------
        CoreJson
            Its fields with the name left out. The kernel resolves a rigid
            variable by its identity; its name is the display name of the
            constructor binder it was introduced for, which may coincide with
            an unrelated binder of the declaration, so hashing it by spelling
            would merge two distinct variables.
        """
        encoded: dict[str, CoreJson] = {"$type": _node_tag(value)}
        for name, field in _fields(value):
            if name != "name":
                encoded[name] = self.encode(field)
        return encoded

    def _identifier_node(self, value: TermNode) -> CoreJson:
        """The core form of a structure term record holding identifiers.

        Parameters
        ----------
        value : TermNode
            A record whose head is listed in `_CORE_IDENTIFIER_FIELDS`.

        Returns
        -------
        CoreJson
            The record's core form, as for any record, except that an
            identifier field whose text names a computation of the module is
            that computation's reference instead of the text.
        """
        fields: list[CoreJson] = []
        for field in value.fields:
            named = _core_identifier(value, field, self._core_names)
            if named is None:
                fields.append(self.encode(field))
            else:
                fields.append(
                    {
                        "$type": _node_tag(field),
                        "label": field.label,
                        "value": self._reference(_Target(declaration=named)),
                    }
                )
        return {"$type": _node_tag(value), "head": value.head, "fields": fields}

    def encode(self, value: QiecDatum) -> CoreJson:
        """The core form of any value of a declaration.

        Parameters
        ----------
        value : QiecDatum
            The value.

        Returns
        -------
        CoreJson
            Its core form.

        Raises
        ------
        ContentHashError
            If the value, or anything inside it, has no core form: a record
            or enum outside the stable wire language, a non-finite float, a
            host object, or a local outside a binder or occurrence.
        """
        if value is None or isinstance(value, bool | int | str):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ContentHashError("non-finite floats have no core form")
            return value
        if isinstance(value, bytes):
            return {"$bytes": value.hex()}
        if isinstance(value, StableId):
            return self._identifier(value)
        if isinstance(value, Enum):
            tag = _class_tag(type(value))
            if tag not in _ENUMS:
                raise ContentHashError(f"unregistered QIEC enum class {tag!r}")
            return {"$enum": tag, "value": cast(str, value.value)}
        if isinstance(value, tuple):
            return [self.encode(item) for item in value]
        if isinstance(value, SourceOrigin):
            return {"$origin": self._token(("site", value.site_id().digest))}
        if isinstance(value, Var):
            return self._local(value)
        if isinstance(value, TermNode) and value.head in _CORE_IDENTIFIER_FIELDS:
            return self._identifier_node(value)
        if (
            isinstance(value, IndexVariable | TypeVariable | EffectVariable)
            and value.identity is not None
        ):
            return self._rigid_variable(value)
        if isinstance(value, Local):
            raise ContentHashError(
                f"local {value.name!r} appears outside a binder or an occurrence"
            )
        if isinstance(value, dx.Model):
            form = _binding_form(type(value))
            if form is not None:
                return self._bound_record(value, form)
            roles = _field_roles(type(value))
            encoded: dict[str, CoreJson] = {"$type": _node_tag(value)}
            for name, field in _fields(value):
                role = roles.get(name)
                if role != "metadata":
                    encoded[name] = self._field(field, role)
            return encoded
        if isinstance(value, Mapping):
            return {
                "$map": [
                    [key, self.encode(item)] for key, item in sorted(value.items())
                ]
            }
        raise ContentHashError(
            f"a value of type {type(value).__qualname__} has no core form"
        )


class _ModuleHasher:
    """Hashes every component of one module, dependencies first.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    """

    def __init__(self, module: QiecModule) -> None:
        self.declarations = _declarations(module)
        self.targets = _targets(self.declarations)
        self.distributions = {
            declaration.name: index
            for index, declaration in enumerate(self.declarations)
            if declaration.kind == "distribution"
        }
        self.units: dict[int, _Unit] = {}
        self.elaborations = _elaborations(self.declarations)
        self.core_names = {
            declaration.name: index
            for index, declaration in enumerate(self.declarations)
            if declaration.kind in _CORE_IDENTIFIER_KINDS
        }
        self._edges = _dependencies(
            self.declarations,
            self.targets,
            self.distributions,
            self.elaborations,
            self.core_names,
        )

    def run(self) -> tuple[_Unit, ...]:
        """Hash every component.

        Returns
        -------
        tuple[_Unit, ...]
            The hashed components in dependency order.
        """
        hashed: list[_Unit] = []
        for component in _components(self._edges):
            unit = self._unit(component)
            for member in unit.members:
                self.units[member] = unit
            hashed.append(unit)
        return tuple(hashed)

    def _encoder(
        self, members: list[int], positions: Mapping[int, int] | None
    ) -> _Encoder:
        """A fresh encoder for one component.

        Parameters
        ----------
        members : list[int]
            The component's declarations.
        positions : Mapping[int, int] or None
            Their canonical positions, or None for the cycle-free form.

        Returns
        -------
        _Encoder
            The encoder.
        """
        return _Encoder(
            self.declarations,
            self.targets,
            self.distributions,
            self.units,
            positions,
            frozenset(members),
            self.elaborations,
            self.core_names,
        )

    def _serialize(self, order: list[int]) -> tuple[str, _Encoder]:
        """The canonical serialization of a component in one member order.

        Parameters
        ----------
        order : list[int]
            The members in the order to serialize them.

        Returns
        -------
        tuple[str, _Encoder]
            The serialization and the encoder that built it, which holds the
            component's free-name interface.
        """
        encoder = self._encoder(order, {member: i for i, member in enumerate(order)})
        forms: list[CoreJson] = [encoder.declaration(member) for member in order]
        return canonical_json(forms), encoder

    def _unit(self, component: list[int]) -> _Unit:
        """Hash one component.

        Parameters
        ----------
        component : list[int]
            Its declarations.

        Returns
        -------
        _Unit
            Its hash, canonical member order, and free-name interface.
        """
        order = component if len(component) == 1 else self._canonical_order(component)
        text, encoder = self._serialize(order)
        digest = digest_json(text, head=_head("unit"), algorithm="blake3")
        free = sorted(encoder.free.items(), key=lambda item: item[1])
        return _Unit(
            hash=digest,
            members=tuple(order),
            free=tuple(key for key, _ in free),
        )

    def _canonical_order(self, component: list[int]) -> list[int]:
        """Order the members of a recursive component canonically.

        Parameters
        ----------
        component : list[int]
            The members, in module order.

        Returns
        -------
        list[int]
            The members ordered by their cycle-free hashes refined over the
            component's references; members the refinement cannot tell apart
            are individualized in turn and the order giving the least
            serialization is kept, so the order does not depend on module
            order.
        """
        colors: dict[int, str] = {}
        successors: dict[int, tuple[int, ...]] = {}
        for member in component:
            encoder = self._encoder(component, None)
            colors[member] = tagged_digest("cycle-free", encoder.declaration(member))
            successors[member] = tuple(encoder.internal)
        return canonical_order(
            component,
            colors,
            successors,
            lambda order: self._serialize(order)[0],
        )


def canonical_order(
    members: list[int],
    colors: Mapping[int, str],
    successors: Mapping[int, tuple[int, ...]],
    serialize: Callable[[list[int]], str],
) -> list[int]:
    """Order the members of a recursive component canonically.

    Parameters
    ----------
    members : list[int]
        The members, in any order.
    colors : Mapping[int, str]
        Each member's digest with its references into the component erased.
    successors : Mapping[int, tuple[int, ...]]
        Each member's references into the component, in occurrence order.
    serialize : Callable[[list[int]], str]
        The component's serialization in a given member order.

    Returns
    -------
    list[int]
        The members ordered by their colors refined over the component's
        references until no class splits. Members the refinement cannot tell
        apart are individualized in turn, each choice refined again, and the
        order whose serialization is least is kept. The result is a canonical
        labeling: it depends only on the component's structure, never on the
        order the members were given in.
    """
    return _individualize(
        members, _refine(dict(colors), successors), successors, serialize
    )


def _individualize(
    members: list[int],
    colors: dict[int, str],
    successors: Mapping[int, tuple[int, ...]],
    serialize: Callable[[list[int]], str],
) -> list[int]:
    """Break the remaining ties of a refined coloring.

    Parameters
    ----------
    members : list[int]
        The members.
    colors : dict[int, str]
        A stable refined coloring.
    successors : Mapping[int, tuple[int, ...]]
        Each member's references into the component, in occurrence order.
    serialize : Callable[[list[int]], str]
        The component's serialization in a given member order.

    Returns
    -------
    list[int]
        The canonical order.
    """
    classes: dict[str, list[int]] = {}
    for member in members:
        classes.setdefault(colors[member], []).append(member)
    tied = sorted(color for color, group in classes.items() if len(group) > 1)
    if not tied:
        return sorted(members, key=lambda member: colors[member])
    best: tuple[str, list[int]] | None = None
    for candidate in classes[tied[0]]:
        individualized = dict(colors)
        individualized[candidate] = tagged_digest("individualized", [colors[candidate]])
        order = _individualize(
            members, _refine(individualized, successors), successors, serialize
        )
        text = serialize(order)
        if best is None or text < best[0]:
            best = (text, order)
    assert best is not None
    return best[1]


def _refine(
    colors: dict[int, str], successors: Mapping[int, tuple[int, ...]]
) -> dict[int, str]:
    """Refine a coloring of a component by its reference structure.

    Parameters
    ----------
    colors : dict[int, str]
        The initial color of each member.
    successors : Mapping[int, tuple[int, ...]]
        Each member's references into the component, in occurrence order.

    Returns
    -------
    dict[int, str]
        The stable coloring: each member's color combined with the colors of
        the members it refers to, iterated until no class splits further.
    """
    current = dict(colors)
    while True:
        refined = {
            member: tagged_digest(
                "refined",
                [color, [current[target] for target in successors[member]]],
            )
            for member, color in current.items()
        }
        if len(set(refined.values())) == len(set(current.values())):
            return current
        current = refined


class ModuleContent:
    """The hashed declarations of one checked module.

    Hashing a module walks every component once; this object keeps the
    result, so a caller that needs the module's hashes, a declaration's
    normal form, and the hash of a value that refers to the module pays for
    one walk.

    Parameters
    ----------
    module : QiecModule
        The checked module, as the lowering returns it.

    Raises
    ------
    ContentHashError
        If the module holds a value with no core form.
    """

    def __init__(self, module: QiecModule) -> None:
        self._hasher = _ModuleHasher(module)
        self._hasher.run()
        identities: list[DeclarationHash] = []
        for index, declaration in enumerate(self._hasher.declarations):
            unit = self._hasher.units[index]
            member = unit.members.index(index)
            identities.append(
                DeclarationHash(
                    kind=declaration.kind,
                    name=declaration.name,
                    hash=unit.hash
                    if len(unit.members) == 1
                    else f"{unit.hash}.{member}",
                    component=unit.hash,
                    member=member,
                    size=len(unit.members),
                    names=tuple(key[1] for key in unit.free if key[0] == "name"),
                )
            )
        digest = tagged_digest(
            "module",
            cast(
                CoreJson,
                sorted([identity.kind, identity.hash] for identity in identities),
            ),
        )
        self.hashes = ModuleHashes(module=digest, declarations=tuple(identities))
        """The module digest and one identity per declaration."""

    def normal_form(self, kind: DeclarationKind, name: str) -> str:
        """The canonical serialization a declaration's component is hashed from.

        Parameters
        ----------
        kind : DeclarationKind
            The declaration's kind.
        name : str
            The declaration's name.

        Returns
        -------
        str
            The JSON text of the component's core forms in canonical member
            order, which is what its hash digests. Useful for seeing why two
            declarations hash apart.

        Raises
        ------
        KeyError
            If the module has no such declaration.
        """
        for index, declaration in enumerate(self._hasher.declarations):
            if declaration.kind == kind and declaration.name == name:
                text, _ = self._hasher._serialize(
                    list(self._hasher.units[index].members)
                )
                return text
        raise KeyError(f"no {kind} named {name!r} in the module")

    def value_hash(self, kind: str, value: QiecDatum) -> str:
        """The content hash of a value that refers to the module's declarations.

        Parameters
        ----------
        kind : str
            What the value is; it separates the digest's domain.
        value : QiecDatum
            The value, such as the interpretation bindings that accompany a
            checked entry.

        Returns
        -------
        str
            The digest of the value's core form, in which references to the
            module's declarations are their hashes, exactly as inside a
            declaration.

        Raises
        ------
        ContentHashError
            If the value has no core form.
        """
        encoder = _Encoder(
            self._hasher.declarations,
            self._hasher.targets,
            self._hasher.distributions,
            self._hasher.units,
            None,
            frozenset(),
            self._hasher.elaborations,
            self._hasher.core_names,
        )
        form = encoder.standalone(value)
        return tagged_digest(
            kind,
            [
                form,
                [
                    list(key)
                    for key in sorted(encoder.free, key=encoder.free.__getitem__)
                ],
            ],
        )


def module_hashes(module: QiecModule) -> ModuleHashes:
    """Content identities of every declaration of a checked module.

    Parameters
    ----------
    module : QiecModule
        The checked module, as the lowering returns it.

    Returns
    -------
    ModuleHashes
        The module digest and one identity per declaration.

    Raises
    ------
    ContentHashError
        If the module holds a value with no core form.
    """
    return ModuleContent(module).hashes


def normal_form(module: QiecModule, kind: DeclarationKind, name: str) -> str:
    """The canonical serialization a declaration's component is hashed from.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    kind : DeclarationKind
        The declaration's kind.
    name : str
        The declaration's name.

    Returns
    -------
    str
        The JSON text of the component's core forms in canonical member
        order, which is what `module_hashes` digests.

    Raises
    ------
    KeyError
        If the module has no such declaration.
    ContentHashError
        If the module holds a value with no core form.
    """
    return ModuleContent(module).normal_form(kind, name)


# ---------------------------------------------------------------------------
# Subterm hashing modulo alpha-equivalence
# ---------------------------------------------------------------------------


class SubtermHash(dx.Model):
    """The alpha-invariant hash of one subterm.

    Parameters
    ----------
    path : tuple[str | int, ...]
        The field names and tuple positions leading from the root to the
        subterm.
    hash : str
        The subterm's hash modulo alpha-equivalence. Two subterms share it
        exactly when they are alpha-equivalent as open terms with the same
        free locals.
    """

    path: tuple[str | int, ...]
    hash: str


class _Summary:
    """The e-summary of a subterm: its structure and its free-variable map.

    Parameters
    ----------
    structure : str
        The digest of the subterm's shape with its locals anonymized, every
        binder carrying the position tree of the local it binds.
    variables : dict[str, str]
        Each free local's name mapped to the digest of its position tree,
        which records every position where the local occurs.
    """

    def __init__(self, structure: str, variables: dict[str, str]) -> None:
        self.structure = structure
        self.variables = variables

    def hash(self) -> str:
        """The subterm's hash.

        Returns
        -------
        str
            The digest of the structure together with the variable map's
            digest, which is the XOR of one digest per entry and so does not
            depend on the order the entries were found in.
        """
        combined = 0
        for name, tree in self.variables.items():
            combined ^= int(tagged_digest("variable", [name, tree]), 16)
        return tagged_digest("subterm", [self.structure, f"{combined:064x}"])


def _join(children: list[tuple[CoreJson, _Summary]]) -> dict[str, str]:
    """The variable map of a node from its children's maps.

    Parameters
    ----------
    children : list[tuple[CoreJson, _Summary]]
        Each child's position within the node (a field name, a tuple index,
        or a tag of a binding form's part) with its summary.

    Returns
    -------
    dict[str, str]
        Each local free in some child mapped to the digest of its position
        tree at this node: the positions of the children it occurs in, each
        with the local's position tree there.
    """
    occurrences: dict[str, list[CoreJson]] = {}
    for position, summary in children:
        for name, tree in summary.variables.items():
            occurrences.setdefault(name, []).append([position, tree])
    return {
        name: tagged_digest("node", cast(CoreJson, items))
        for name, items in occurrences.items()
    }


def _leaf(value: QiecDatum) -> CoreJson:
    """The core form of a leaf of a term.

    Parameters
    ----------
    value : QiecDatum
        A scalar, bytes, identifier, enum, or string-keyed mapping.

    Returns
    -------
    CoreJson
        The value itself for a JSON scalar, a tagged form otherwise.
        Identifiers are kept as they are: subterm hashes compare terms
        within one module, where an identifier means the same everywhere.

    Raises
    ------
    ContentHashError
        If the value is a non-finite float, an unregistered identifier or
        enum, or a host object.
    """
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContentHashError("non-finite floats have no core form")
        return value
    if isinstance(value, bytes):
        return {"$bytes": value.hex()}
    if isinstance(value, StableId):
        if _class_tag(type(value)) not in _IDS:
            raise ContentHashError(
                f"unregistered QIEC identifier class {_class_tag(type(value))!r}"
            )
        return {"$id": str(value)}
    if isinstance(value, Enum):
        tag = _class_tag(type(value))
        if tag not in _ENUMS:
            raise ContentHashError(f"unregistered QIEC enum class {tag!r}")
        return {"$enum": tag, "value": cast(str, value.value)}
    if isinstance(value, Mapping):
        return {"$map": [[key, _leaf(item)] for key, item in sorted(value.items())]}
    raise ContentHashError(
        f"a value of type {type(value).__qualname__} has no core form"
    )


class _AlphaHasher:
    """Computes e-summaries bottom-up over a QIEC term.

    The scheme is the e-summary of Maziarz et al.: a subterm is summarized by
    its structure, in which locals are anonymous, and by a map from each free
    local to a position tree of its occurrences. A binder removes its local
    from the map and records the local's position tree in the structure, so
    alpha-equivalent subterms get equal summaries wherever they occur, and
    the map of a subterm can be compared without renaming. Source origins and
    the display names an identifier already determines are metadata here as
    in declaration hashes, so equal terms at different source positions
    share a hash.

    Parameters
    ----------
    record : Callable[[tuple[str | int, ...], str], None] or None
        Called with the path and hash of every record subterm, or None to
        record nothing.
    """

    def __init__(
        self, record: Callable[[tuple[str | int, ...], str], None] | None
    ) -> None:
        self._record = record

    def summary(self, value: QiecDatum, path: tuple[str | int, ...]) -> _Summary:
        """The e-summary of a value.

        Parameters
        ----------
        value : QiecDatum
            The value.
        path : tuple[str | int, ...]
            Its path from the root.

        Returns
        -------
        _Summary
            Its summary.

        Raises
        ------
        ContentHashError
            If the value has no core form.
        """
        if isinstance(value, SourceOrigin):
            result = _Summary(tagged_digest("origin", None), {})
        elif isinstance(value, Var):
            local_type = self.summary(value.local.type, (*path, "local", "type"))
            result = _Summary(
                tagged_digest("var", [local_type.structure]),
                {value.local.name: tagged_digest("here", None)},
            )
        elif isinstance(value, Local):
            raise ContentHashError(
                f"local {value.name!r} appears outside a binder or an occurrence"
            )
        elif isinstance(value, dx.Model) and not isinstance(value, StableId):
            form = _binding_form(type(value))
            result = (
                self._record_summary(value, path)
                if form is None
                else self._binding_summary(value, form, path)
            )
        elif isinstance(value, tuple):
            children = [
                (index, self.summary(item, (*path, index)))
                for index, item in enumerate(value)
            ]
            result = _Summary(
                tagged_digest(
                    "tuple", cast(CoreJson, [child.structure for _, child in children])
                ),
                _join(cast(list[tuple[CoreJson, _Summary]], children)),
            )
        else:
            result = _Summary(tagged_digest("leaf", _leaf(value)), {})
        if (
            self._record is not None
            and isinstance(value, dx.Model)
            and not isinstance(value, StableId)
        ):
            self._record(path, result.hash())
        return result

    def _content_fields(self, value: dx.Model) -> list[tuple[str, QiecDatum]]:
        """The fields of a record that enter its summary.

        Parameters
        ----------
        value : dx.Model
            The record.

        Returns
        -------
        list[tuple[str, QiecDatum]]
            Its fields without the metadata ones and the position-derived
            identity tokens, in declaration order, so equal terms at
            different source positions share a hash.
        """
        roles = _field_roles(type(value))
        return [
            (name, field)
            for name, field in _fields(value)
            if roles.get(name) not in {"metadata", "token"}
        ]

    def _record_summary(self, value: dx.Model, path: tuple[str | int, ...]) -> _Summary:
        """The e-summary of a record that binds nothing.

        Parameters
        ----------
        value : dx.Model
            The record.
        path : tuple[str | int, ...]
            Its path from the root.

        Returns
        -------
        _Summary
            Its summary.
        """
        children = [
            (name, self.summary(field, (*path, name)))
            for name, field in self._content_fields(value)
        ]
        return _Summary(
            tagged_digest(
                "record",
                cast(
                    CoreJson,
                    [
                        _node_tag(value),
                        [[name, child.structure] for name, child in children],
                    ],
                ),
            ),
            _join(cast(list[tuple[CoreJson, _Summary]], children)),
        )

    def _binding_summary(
        self, value: dx.Model, form: _BindingForm, path: tuple[str | int, ...]
    ) -> _Summary:
        """The e-summary of a record that binds locals.

        Parameters
        ----------
        value : dx.Model
            The record.
        form : _BindingForm
            Where it binds.
        path : tuple[str | int, ...]
            Its path from the root.

        Returns
        -------
        _Summary
            Its summary: the fields in the binders' scope are joined, each
            bound local's position tree is moved from the map into the
            structure (absent when the local is unused), and the fields
            outside the scope and the binders' types are joined in after.
            A sequential form binds one binding at a time from the last,
            joining each bound value in once the later binders are removed.
        """
        fields = self._content_fields(value)
        by_name = dict(fields)
        raw = by_name[form.binders]
        functions: list[tuple[CoreJson, _Summary]] = []
        if form.sequential:
            bindings = list(cast(tuple[LetBinding, ...], raw))
            binders = [binding.binder for binding in bindings]
        elif form.recursive:
            bindings = []
            recursive = cast(tuple[RecursiveBinding, ...], raw)
            binders = [binding.binder for binding in recursive]
            functions = [
                (
                    f"function-{index}",
                    self.summary(
                        binding.function, (*path, form.binders, index, "function")
                    ),
                )
                for index, binding in enumerate(recursive)
            ]
        else:
            bindings = []
            binders = (
                list(cast(tuple[Local, ...], raw))
                if isinstance(raw, tuple)
                else [cast(Local, raw)]
            )
        scope = [
            (name, self.summary(by_name[name], (*path, name)))
            for name in form.scope
            if name in by_name
        ]
        scope = [*functions, *scope]
        variables = _join(cast(list[tuple[CoreJson, _Summary]], scope))
        structure: list[CoreJson] = [
            _node_tag(value),
            [[name, child.structure] for name, child in scope],
        ]
        for index in range(len(binders) - 1, -1, -1):
            structure.append(variables.pop(binders[index].name, None))
            if form.sequential:
                bound = self.summary(
                    bindings[index].value, (*path, form.binders, index, "value")
                )
                structure.append(bound.structure)
                variables = _join([("scope", _Summary("", variables)), (index, bound)])
        types = [
            (
                f"binder-{index}",
                self.summary(binder.type, (*path, form.binders, index, "type")),
            )
            for index, binder in enumerate(binders)
        ]
        outer = [
            (name, self.summary(field, (*path, name)))
            for name, field in fields
            if name != form.binders and name not in form.scope
        ]
        structure.append([[name, child.structure] for name, child in (*outer, *types)])
        return _Summary(
            tagged_digest("binding", structure),
            _join(
                cast(
                    list[tuple[CoreJson, _Summary]],
                    [("scope", _Summary("", variables)), *outer, *types],
                )
            ),
        )


def alpha_hash(term: QiecDatum) -> str:
    """Hash a term modulo alpha-equivalence.

    Parameters
    ----------
    term : QiecDatum
        A value, computation, or any record of the stable QIEC graph.

    Returns
    -------
    str
        A digest shared by exactly the terms alpha-equivalent to ``term`` as
        open terms: bound locals are compared by binding structure, free
        locals by name, and everything else by content.

    Raises
    ------
    ContentHashError
        If the term holds a value with no core form.
    """
    return _AlphaHasher(None).summary(term, ()).hash()


def alpha_hashes(term: QiecDatum) -> tuple[SubtermHash, ...]:
    """Hash every record subterm of a term modulo alpha-equivalence.

    Parameters
    ----------
    term : QiecDatum
        The term.

    Returns
    -------
    tuple[SubtermHash, ...]
        The hash of every record inside ``term`` (``term`` included), children
        before parents, all from one bottom-up pass.

    Raises
    ------
    ContentHashError
        If the term holds a value with no core form.
    """
    found: list[SubtermHash] = []
    _AlphaHasher(
        lambda path, digest: found.append(SubtermHash(path=path, hash=digest))
    ).summary(term, ())
    return tuple(found)


class HashConsTable:
    """A table sharing alpha-equivalent terms.

    `intern` returns, for each record term, the first alpha-equivalent term
    the table has seen, so a normalizer that interns the terms it builds
    shares their alpha-equivalent pieces, and can memoize a result by
    `alpha_hash` and reuse it for every term alpha-equivalent to the one it
    computed it for.
    """

    def __init__(self) -> None:
        self._representatives: dict[str, dx.Model] = {}

    def __len__(self) -> int:
        """The number of distinct terms interned.

        Returns
        -------
        int
            How many alpha-equivalence classes the table holds.
        """
        return len(self._representatives)

    def intern[T: dx.Model](self, term: T) -> T:
        """The table's representative of a term.

        Parameters
        ----------
        term : T
            A record term.

        Returns
        -------
        T
            The first term the table saw with the same alpha hash, which is
            ``term`` itself when it is new. Alpha-equivalent records are of
            one class, so the representative has the term's type.

        Raises
        ------
        ContentHashError
            If the term holds a value with no core form.
        """
        digest = alpha_hash(term)
        return cast(T, self._representatives.setdefault(digest, term))


__all__ = [
    "CONTENT_HASH_FORMAT",
    "ContentHashError",
    "CoreJson",
    "DeclarationHash",
    "DeclarationKind",
    "HashConsTable",
    "ModuleContent",
    "ModuleHashes",
    "QiecDatum",
    "SubtermHash",
    "alpha_hash",
    "alpha_hashes",
    "canonical_json",
    "canonical_order",
    "content_digest",
    "module_hashes",
    "normal_form",
    "tagged_digest",
]
