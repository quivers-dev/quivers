"""Stable identifiers and source provenance for the QIEC kernel.

Identifiers in the kernel are content-derived references, not process-local
object identities.  This keeps the serialized core independent of Python
objects and gives migrations a stable target when source locations move.
"""

from __future__ import annotations

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.digests import digest_text
from quivers.qiec.names import declaration_of, split_module, within_module

import json
import re
from enum import Enum
from functools import cached_property, total_ordering
from typing import Literal, Self, cast

import didactic.api as dx

_DIGEST = re.compile(r"[0-9a-f]{64}")

QIEC_ABI = "qiec-core/v1alpha2"
"""The kernel ABI tag a module records, so a reader can reject a module built against another kernel."""


def _canonical_value(value: object) -> object:
    """Reduce a value to the JSON shape identifier derivation hashes.

    Parameters
    ----------
    value : object
        The value to encode. Scalars pass through, bytes become a tagged
        hex string, identifiers and enums become their wire forms,
        sequences and mappings recurse, and a kernel model becomes its
        fields under a tag naming its type.

    Returns
    -------
    object
        A JSON-encodable value. Mappings are key-sorted and kernel models
        carry their qualified type name, so structurally distinct values
        cannot collide once encoded.

    Raises
    ------
    TypeError
        If the value is of a class with no canonical encoding. This is
        deliberate: silently stringifying an unknown value would make two
        different values hash alike and give them one identity.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return {"$bytes": value.hex()}
    if isinstance(value, StableId):
        return value.to_data()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (tuple, list)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _canonical_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, QiecModel):
        return {
            "$type": f"{type(value).__module__}.{type(value).__qualname__}",
            **{
                name: _canonical_value(getattr(value, name))
                for name in type(value).__field_specs__
            },
        }
    raise TypeError(f"value has no canonical QIEC encoding: {value!r}")


def _canonical_bytes(parts: tuple[object, ...]) -> bytes:
    """Encode identifier inputs in the canonical QIEC representation.

    Parameters
    ----------
    parts : tuple[object, ...]
        The values contributing to an identifier, in order.

    Returns
    -------
    bytes
        Their UTF-8 JSON encoding, compact and key-sorted so the same
        inputs produce the same bytes on every run and every platform.

    Raises
    ------
    TypeError
        If any part has no canonical encoding.
    """
    return json.dumps(
        _canonical_value(parts),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _within[T](module: str, part: T) -> T:
    """Write the names in an identity's part as a module writes them.

    Parameters
    ----------
    module : str
        The module.
    part : T
        A part given to `StableId.owned`: a text, a tuple of parts, or a
        value that spells no name.

    Returns
    -------
    T
        The part with the module's own names bare.
    """
    if type(part) is str:
        return cast(T, within_module(module, part))
    if type(part) is tuple:
        return cast(T, tuple(_within(module, item) for item in part))
    return part


def owning_module[*Parts](
    module: str, declaration: str, parts: tuple[*Parts]
) -> tuple[str, tuple[*Parts]]:
    """The module a declaration belongs to, with names as that module writes them.

    Parameters
    ----------
    module : str
        The program's root module, which declares every bare name.
    declaration : str
        The declaration's flat name; the empty string stands for one of the
        root's.
    parts : tuple[*Parts]
        Values that may spell flat names.

    Returns
    -------
    tuple[str, tuple[*Parts]]
        The declaring module, and the parts with its own names bare.
    """
    owner, _ = split_module(declaration)
    if owner is None:
        return module, parts
    return owner, _within(owner, parts)


@total_ordering
class StableId(dx.Model):
    """A namespaced, SHA-256-derived kernel identifier.

    The human-readable declaration name is intentionally not stored in the
    identifier.  Renaming display labels must not silently alter equality;
    callers choose the declaration path supplied to :meth:`derive` and record
    renames explicitly in a migration map.

    Parameters
    ----------
    digest
        The 64-character lowercase hex SHA-256 digest; usually produced by
        :meth:`derive` rather than written by hand.

    Raises
    ------
    didactic.api.ValidationError
        If the digest is not 64 lowercase hexadecimal characters.
    """

    digest: str
    namespace = "id"

    @dx.model_validator()
    def _validate_digest(self) -> None:
        """Reject a digest that is not 64 lowercase hex characters.

        Raises
        ------
        ValueError
            If the digest is the wrong length or contains a character
            outside ``0-9a-f``.
        """
        if _DIGEST.fullmatch(self.digest) is None:
            raise ValueError(f"invalid {self.namespace} digest: {self.digest!r}")

    @classmethod
    def derive(cls, *parts: object) -> Self:
        """Derive an identifier from the values that determine it.

        Parameters
        ----------
        parts : object
            The determining values, in order. Order matters, so two
            identifiers built from the same values differently arranged
            are distinct.

        Returns
        -------
        Self
            The derived identifier. The ABI version and the namespace are
            mixed in, so an identifier from one namespace can never equal
            one from another, and a future ABI change re-derives rather
            than silently reusing.

        Raises
        ------
        TypeError
            If a part has no canonical encoding.
        """
        payload = (QIEC_ABI, cls.namespace, *parts)
        return cls(digest=digest_text(_canonical_bytes(payload).decode("utf-8")))

    @classmethod
    def owned(cls, module: str, declaration: str, *parts: object) -> Self:
        """Derive the identifier of an entity that belongs to a declaration.

        A flat program names the declarations of the modules it imports by
        their module and its own by their bare names. The identity derives
        from the module that declares the entity and from the names as that
        module writes them, so it is the same in every program the
        declaration is part of.

        Parameters
        ----------
        module : str
            The program's root module, which declares every bare name.
        declaration : str
            The flat name of the module-level declaration the entity is, or
            lies under. The empty string stands for one of the root's.
        parts : object
            The values that determine the entity within its module, in order.

        Returns
        -------
        Self
            ``derive`` of the declaring module and the parts, with the
            declaring module's own names bare.

        Raises
        ------
        TypeError
            If a part has no canonical encoding.
        """
        owner, own = owning_module(module, declaration, parts)
        return cls.derive(owner, *own)

    @classmethod
    def parse(cls, text: str) -> Self:
        """Read an identifier back from its wire form.

        Parameters
        ----------
        text : str
            The wire form, ``qiec:<namespace>:<digest>``.

        Returns
        -------
        Self
            The parsed identifier.

        Raises
        ------
        ValueError
            If the text carries another namespace's prefix, or the
            remainder is not a valid digest. Parsing is namespace-checked
            so a handler identifier cannot be read as an effect one.
        """
        prefix = f"qiec:{cls.namespace}:"
        if not text.startswith(prefix):
            raise ValueError(f"expected {prefix!r} identifier, got {text!r}")
        try:
            return cls(digest=text.removeprefix(prefix))
        except dx.ValidationError as error:
            raise ValueError(str(error)) from error

    def __lt__(self, other: StableId) -> bool:
        """Order identifiers by digest within the same concrete namespace.

        Parameters
        ----------
        other : StableId
            The identifier to compare.

        Returns
        -------
        bool
            Whether this digest precedes the other, or NotImplemented
            for identifiers of different classes.
        """
        if type(other) is not type(self):
            return NotImplemented
        return self.digest < other.digest

    def __str__(self) -> str:
        """The wire form of this identifier.

        Returns
        -------
        str
            ``qiec:<namespace>:<digest>``, which `parse` accepts.
        """
        return f"qiec:{self.namespace}:{self.digest}"

    def to_data(self) -> str:
        """Return the stable wire representation.

        Returns
        -------
        str
            The same string as `__str__`, named for the serialization
            protocol the rest of the kernel uses.
        """
        return str(self)


class TypeId(StableId):
    """Stable identity of a type."""

    namespace = "type"


class FamilyId(StableId):
    """Stable identity of an indexed type family."""

    namespace = "family"


class ConstructorId(StableId):
    """Stable identity of a family constructor."""

    namespace = "constructor"

    @classmethod
    def declared(cls, family: FamilyId, name: str) -> Self:
        """Derive the identifier of a constructor a family declares.

        Parameters
        ----------
        family : FamilyId
            The family's identity.
        name : str
            The constructor's flat name, declared in the family's module.

        Returns
        -------
        Self
            The identity, from the family's and the name in its module.
        """
        return cls.derive(family, "constructor", split_module(name)[1])


class EffectId(StableId):
    """Stable identity of an effect interface."""

    namespace = "effect"


class OperationId(StableId):
    """Stable identity of an effect operation."""

    namespace = "operation"


class EffectInstanceId(StableId):
    """Stable identity of an effect instance."""

    namespace = "effect-instance"


class ComputationId(StableId):
    """Stable identity of a named computation."""

    namespace = "computation"


class HandlerId(StableId):
    """Stable identity of a handler."""

    namespace = "handler"


class AttachmentId(StableId):
    """Stable identity of a runtime attachment."""

    namespace = "attachment"


class SiteId(StableId):
    """Stable identity of a source site."""

    namespace = "site"

    @classmethod
    def at(
        cls,
        source_protocol: str,
        module: str,
        structural_path: tuple[str | int, ...],
        role: str,
    ) -> Self:
        """Derive the identifier of the site at a structural path.

        Parameters
        ----------
        source_protocol : str
            The source language or protocol the path is expressed in.
        module : str
            The program's root module.
        structural_path : tuple[str | int, ...]
            The path from the module root to the site.
        role : str
            What the site is.

        Returns
        -------
        Self
            The identity, derived in the module that declares what the path
            lies under.
        """
        owner, path = owning_module(
            module, declaration_of(structural_path), structural_path
        )
        return cls.derive(source_protocol, owner, path, role)


class EqualityId(StableId):
    """Stable identity of an equality proposition."""

    namespace = "equality"


class StaticScopeId(StableId):
    """Stable identity of a static scope."""

    namespace = "static-scope"


class StaticVariableId(StableId):
    """Stable identity of a static variable."""

    namespace = "static-variable"


class RowVariableId(StableId):
    """Stable identity of a row variable."""

    namespace = "row-variable"


class PrimitiveId(StableId):
    """Stable identity of a pure primitive."""

    namespace = "primitive"


class DistributionId(StableId):
    """Stable identity of a distribution family."""

    namespace = "distribution"


class SourceOrigin(QiecModel):
    """Stable structural source origin with optional diagnostic coordinates.

    ``structural_path`` is the protocol path after parsing and name
    resolution.  Line and column are diagnostic metadata and therefore do not
    participate in :meth:`site_id`.

    Parameters
    ----------
    module
        The module the site belongs to.
    structural_path
        The path of names and positions from the module root to the site.
    role
        What the site is, such as ``"sample"`` or ``"call"``.
    source_protocol
        The source language or protocol the path is expressed in.
    file
        The file the site was read from, if any.
    line
        The one-based line of the site, if known.
    column
        The one-based column of the site, if known.
    """

    module: str
    structural_path: tuple[str | int, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    role: str
    source_protocol: str
    file: str | None = None
    line: int | None = None
    column: int | None = None

    def site_id(self) -> SiteId:
        """The stable identity of the source site this origin describes.

        Returns
        -------
        SiteId
            An identity derived from the protocol, module, structural
            path, and role. The file, line, and column are deliberately
            excluded, so reformatting a source file does not change the
            identity of the sites within it.
        """
        return self._site_id

    @cached_property
    def _site_id(self) -> SiteId:
        """The identity `site_id` returns, derived on the first request.

        Returns
        -------
        SiteId
            The identity.
        """
        return SiteId.at(
            self.source_protocol, self.module, self.structural_path, self.role
        )

    def to_data(self) -> dict[str, object]:
        """Return the serializable form of this origin.

        Returns
        -------
        dict[str, object]
            Every field, including the diagnostic coordinates. Those do
            not enter `site_id` but are carried here so a deserialized
            origin can still point at a line.
        """
        return {
            "module": self.module,
            "structural_path": list(self.structural_path),
            "role": self.role,
            "source_protocol": self.source_protocol,
            "file": self.file,
            "line": self.line,
            "column": self.column,
        }


type AddressRelation = Literal[
    "preserve",
    "split",
    "duplicate",
    "eliminate",
]
"""How an effect request relates to its source site.

``"preserve"`` marks the request as written; ``"split"`` and
``"duplicate"`` mark a request a handler derived from it; ``"eliminate"``
marks one a handler discharged.
"""


class DynamicAddressFrame(QiecModel):
    """One serializable component of a dynamic effect address.

    Parameters
    ----------
    scope
        What kind of frame this is, such as a call, a handler clause, a
        resumption, or a local instance.
    key
        The frame's position within its scope: a name or an ordinal.
    """

    scope: str
    key: str | int


_CLAUSE_SCOPE = "handler-clause"
_RETURN_SCOPE = "handler-return"


def _clause_address(
    site: SiteId,
    captured_frames: tuple[SiteId | int | DynamicAddressFrame, ...] = (),
) -> DynamicAddressFrame:
    """Address an operation clause relative to the request that entered it.

    Parameters
    ----------
    site : SiteId
        The static site of the answered request. The surrounding dynamic
        frames and shot path identify its activation.
    captured_frames : tuple[SiteId or int or DynamicAddressFrame, ...]
        The captured address components, outermost first. Acyclic calls
        contribute source sites and recurrent tail calls contribute run
        ordinals. A captured instance or return clause contributes its activation.

    Returns
    -------
    DynamicAddressFrame
        A relative clause frame, ordered after its enclosing context.
    """
    # A site identifier starts with qiec: and cannot contain the separator.
    # The tags distinguish runtime call, instance, and return components.
    path = []
    for item in captured_frames:
        if isinstance(item, int):
            path.append(f"runtime-call:{item}")
        elif isinstance(item, DynamicAddressFrame):
            path.append(f"{item.scope}:{item.key}")
        else:
            path.append(str(item))
    return DynamicAddressFrame(scope=_CLAUSE_SCOPE, key="/".join((str(site), *path)))


class SiteProvenance(QiecModel):
    """Static and dynamic provenance of an effect request.

    Parameters
    ----------
    origin
        The source site the request was written at.
    dynamic_path
        The address frames entered to reach this occurrence of the site,
        outermost first. A handler-clause frame left by discharge is relative
        to the active caller's dynamic path.
    resumption_path
        The ordinal of each resumption taken to reach this occurrence, so a
        site reached twice under a multi-shot handler yields two keys.
    relation
        How this request relates to the source site: ``"preserve"`` for the
        request as written, ``"split"`` or ``"duplicate"`` for a request a
        handler derived from it, and ``"eliminate"`` for one it discharged.
    parents
        The static sites a derived request was generated from.
    """

    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    dynamic_path: tuple[DynamicAddressFrame, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    resumption_path: tuple[int, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    relation: AddressRelation = dx.field(
        default="preserve", opaque=True, extras=OPAQUE_BY_VALUE
    )
    parents: tuple[SiteId, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    @property
    def static_site(self) -> SiteId:
        """The source site this request was written at.

        Returns
        -------
        SiteId
            The static identity, shared by every dynamic occurrence of
            the request.
        """
        return self.origin.site_id()

    def dynamic_key(
        self,
    ) -> tuple[str, tuple[tuple[str, str | int], ...], tuple[int, ...]]:
        """A hashable key distinguishing occurrences of one static site.

        Returns
        -------
        tuple[str, tuple[tuple[str, str | int], ...], tuple[int, ...]]
            The static site, the dynamic address frames, and the
            resumption path. One site reached twice, under a loop or
            under a resumed continuation, yields two keys, which is what
            lets a trace name each occurrence separately.
        """
        return (
            str(self.static_site),
            tuple((frame.scope, frame.key) for frame in self.dynamic_path),
            self.resumption_path,
        )

    def to_data(self) -> dict[str, object]:
        """Return the serializable form of this provenance.

        Returns
        -------
        dict[str, object]
            The origin, the static site, and the dynamic address. The
            static site is written out alongside the origin it derives
            from so a reader need not re-derive it.
        """
        return {
            "origin": self.origin.to_data(),
            "static_site": self.static_site.to_data(),
            "dynamic_path": [
                {"scope": frame.scope, "key": frame.key} for frame in self.dynamic_path
            ],
            "resumption_path": list(self.resumption_path),
            "relation": self.relation,
            "parents": [parent.to_data() for parent in self.parents],
        }


__all__ = [
    "AddressRelation",
    "AttachmentId",
    "ComputationId",
    "ConstructorId",
    "DistributionId",
    "DynamicAddressFrame",
    "EffectId",
    "EffectInstanceId",
    "EqualityId",
    "FamilyId",
    "HandlerId",
    "OperationId",
    "PrimitiveId",
    "QIEC_ABI",
    "RowVariableId",
    "SiteId",
    "SiteProvenance",
    "SourceOrigin",
    "StableId",
    "StaticScopeId",
    "StaticVariableId",
    "TypeId",
]
