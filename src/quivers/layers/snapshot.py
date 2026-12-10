"""Read validated Layers snapshots with the optional Lairs dependency.

A `LayersSnapshot` is the portable form of Layers records a program reads:
the original record JSON keyed by AT-URI, the Lairs revision it was read at,
and the hash of the lexicon tree that validated it, all fixed by one BLAKE3
digest. Experiments bind snapshots as data (`quivers.experiments`), and
packages pin them as data dependencies (`quivers.packages.data`).
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import didactic.api as dx

from quivers.layers._views import (
    LayersSnapshotError,
    TokenAlignment,
    TokenAxis,
    TokenCoordinate,
    TokenizationView,
    TokenSpace,
    UnresolvedLayersReference,
)
from quivers.qiec.content_hash import content_digest
from quivers.qiec.serialization import JsonValue


if TYPE_CHECKING:
    from lairs._aturi import is_valid_rkey
    from lairs.atproto._car import record_cid
    from lairs.atproto.pds import RecordEnvelope, decode
    from lairs.data.snapshot import read_pin, read_pin_records, verify_pin
    from lairs.records import alignment, judgment, segmentation
    from lairs.records._generated.defs import ObjectRef as _ObjectRef
    from lairs.records._generated.judgment import RegionResponse as _RegionResponse
    from lairs.store.repository import Repository
    from lairs.records import _generated as _record_modules

    _LAIRS_UNAVAILABLE = None
else:
    try:
        from lairs._aturi import is_valid_rkey
        from lairs.atproto._car import record_cid
        from lairs.atproto.pds import RecordEnvelope, decode
        from lairs.data.snapshot import read_pin, read_pin_records, verify_pin
        from lairs.records import alignment, judgment, segmentation
        from lairs.records._generated.defs import ObjectRef as _ObjectRef
        from lairs.records._generated.judgment import RegionResponse as _RegionResponse
        from lairs.store.repository import Repository
        from lairs.records import _generated as _record_modules
    except ModuleNotFoundError as error:
        if error.name != "lairs":
            raise
        _LAIRS_UNAVAILABLE: ModuleNotFoundError | None = error
        _ObjectRef = _RegionResponse = dx.Model
    else:
        _LAIRS_UNAVAILABLE = None


def _require_lairs() -> None:
    """Refuse to read Layers records without the optional Lairs dependency.

    Raises
    ------
    LayersSnapshotError
        If Lairs is not installed.
    """
    if _LAIRS_UNAVAILABLE is not None:
        raise LayersSnapshotError(
            "install quivers[layers] to read a Layers snapshot"
        ) from _LAIRS_UNAVAILABLE


__all__ = [
    "SNAPSHOT_SUFFIX",
    "LayersSnapshot",
    "LayersSnapshotError",
    "TokenAlignment",
    "TokenAxis",
    "TokenCoordinate",
    "TokenSpace",
    "TokenizationView",
    "UnresolvedLayersReference",
]


SNAPSHOT_SUFFIX = ".layers.json"
"""The suffix of a file holding a portable snapshot, which selects its reader."""

_FORMAT = "quivers-layers-snapshot/v1"
_DIGEST = re.compile(r"[0-9a-f]{64}")


def schema_digest() -> str:
    """The lexicon tree hash of the installed Lairs.

    Returns
    -------
    str
        The 64-character hexadecimal tree hash Lairs records for its
        bundled Layers lexicons.

    Raises
    ------
    LayersSnapshotError
        If Lairs is not installed, or its lexicon manifest has no valid
        tree hash.
    """
    _require_lairs()
    manifest = files("lairs").joinpath("lexicons", "MANIFEST.toml")
    provenance = tomllib.loads(manifest.read_text(encoding="utf-8"))["provenance"]
    digest = provenance["lexicon_tree_hash"]
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise LayersSnapshotError(
            "the installed Lairs lexicons have no valid tree hash"
        )
    return digest


def _unique_fields(entries: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    fields = dict(entries)
    if len(fields) != len(entries):
        raise LayersSnapshotError("a portable snapshot contains a duplicate JSON key")
    return fields


_RECORD_COLLECTION = re.compile(
    r"pub\.layers\.([a-z][A-Za-z0-9]*)\.([a-z][A-Za-z0-9]*)"
)


@cache
def record_model(collection: str) -> type[dx.Model] | None:
    """The generated Lairs model of a Layers record collection.

    A collection is a record type when the lexicon Lairs vendors for it
    declares its main definition a ``record``. Lairs generates one module
    per lexicon namespace and names each record's model after the
    lexicon's last segment, so ``pub.layers.segmentation.segmentation`` is
    ``Segmentation`` in the ``segmentation`` module.

    Parameters
    ----------
    collection : str
        The collection NSID.

    Returns
    -------
    type[dx.Model] | None
        The model, or ``None`` when the NSID names no Layers record
        lexicon.

    Raises
    ------
    LayersSnapshotError
        If Lairs is not installed, or a record lexicon it vendors has no
        generated model.
    """
    _require_lairs()
    match = _RECORD_COLLECTION.fullmatch(collection)
    if match is None:
        return None
    namespace, name = match.groups()
    lexicon = files("lairs").joinpath(
        "lexicons", "pub", "layers", namespace, f"{name}.json"
    )
    if not lexicon.is_file():
        return None
    document = json.loads(lexicon.read_text(encoding="utf-8"))
    main = document.get("defs", {}).get("main", {})
    if not isinstance(main, dict) or main.get("type") != "record":
        return None
    model = getattr(
        getattr(_record_modules, namespace, None), name[0].upper() + name[1:], None
    )
    if not isinstance(model, type) or not issubclass(model, dx.Model):
        raise LayersSnapshotError(
            f"the installed Lairs has a {collection} lexicon but no generated model"
        )
    return model


def decode_record(uri: str, value: JsonValue) -> dx.Model:
    """Validate one Layers record against its collection's lexicon.

    Parameters
    ----------
    uri : str
        The record's AT-URI, in DID form.
    value : JsonValue
        The record's JSON value.

    Returns
    -------
    dx.Model
        The generated Lairs model of the record.

    Raises
    ------
    LayersSnapshotError
        If the AT-URI is malformed, names a collection with no Layers
        lexicon, or the value does not validate against it.
    """
    _require_lairs()
    parts = uri.removeprefix("at://").split("/")
    if (
        not uri.startswith("at://")
        or len(parts) != 3
        or not parts[0].startswith("did:")
        or not is_valid_rkey(parts[2])
    ):
        raise LayersSnapshotError(f"invalid record AT-URI {uri!r}")
    collection = parts[1]
    model = record_model(collection)
    if model is None:
        raise LayersSnapshotError(f"{uri}: no Layers lexicon for {collection!r}")
    if not isinstance(value, dict) or value.get("$type", collection) != collection:
        raise LayersSnapshotError(f"{uri}: record type disagrees with its collection")
    try:
        return decode(RecordEnvelope(uri=uri, cid="", value=value), model)
    except dx.ValidationError as error:
        raise LayersSnapshotError(f"{uri}: {error}") from error


def _unresolved_reference(endpoint: _ObjectRef) -> UnresolvedLayersReference:
    identifier = endpoint.objectId or endpoint.localId
    knowledge = endpoint.knowledgeRef
    return UnresolvedLayersReference(
        endpoint.recordRef,
        identifier.value if identifier is not None else None,
        (knowledge.sourceUri or knowledge.source, knowledge.identifier)
        if knowledge is not None
        else None,
    )


def pinned_corpus(path: Path) -> str | None:
    """The corpus a Lairs dataset directory's pin names.

    Parameters
    ----------
    path : Path
        The dataset directory.

    Returns
    -------
    str | None
        The AT-URI of the corpus its ``lairs-pin.json`` pins, or ``None``
        when the directory has no pin.

    Raises
    ------
    LayersSnapshotError
        If Lairs is not installed.
    """
    _require_lairs()
    pin = read_pin(path)
    return None if pin is None else pin.corpus_uri


@dataclass(frozen=True)
class LayersSnapshot:
    """A validated local snapshot and the schema used to interpret its records.

    The byte representation preserves the original record JSON, including
    record identity, the spelling of references, and fields Lairs decodes
    into richer values. The record map holds the corresponding generated
    Lairs models keyed by AT-URI.
    """

    schema: str
    revision: str | None
    digest: str
    records: Mapping[str, dx.Model]
    _payload: bytes

    @classmethod
    def from_records(
        cls, records: Mapping[str, JsonValue], *, revision: str | None = None
    ) -> LayersSnapshot:
        """Validate materialized AT-URI keyed records with the installed lexicons."""
        payload = json.dumps(
            {
                "format": _FORMAT,
                "schema": schema_digest(),
                "revision": revision,
                "records": dict(records),
            },
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return cls.from_bytes(payload, digest=content_digest(payload))

    @classmethod
    def from_repository(
        cls, path: Path, *, revision: str | None = None
    ) -> LayersSnapshot:
        """Read an immutable Lairs commit, or use and verify the dataset pin."""
        schema_digest()
        if revision is not None:
            repository = Repository.open(path)
            if revision != repository.resolve(revision):
                raise LayersSnapshotError("a repository source needs a full commit ID")
            return cls.from_records(repository.content_at(revision), revision=revision)

        pin = read_pin(path)
        if pin is None or pin.revision is None or not pin.complete:
            raise LayersSnapshotError(f"{path} has no complete Lairs dataset pin")
        listing = read_pin_records(path)
        verdict = verify_pin(path, pin=pin)
        if not verdict.ok:
            details = (
                *verdict.problems,
                *verdict.missing,
                *verdict.unexpected,
                *verdict.changed,
            )
            raise LayersSnapshotError(
                f"{path} does not match its Lairs dataset pin: {details}"
            )
        repository = Repository.open(path)
        content = repository.content_at(pin.revision)
        if len(listing) != verdict.record_count or any(
            uri not in content or record_cid(content[uri]) != cid
            for uri, cid in listing.items()
        ):
            raise LayersSnapshotError(
                f"{path}: the record listing changed during verification"
            )
        records = {uri: content[uri] for uri in listing}
        return cls.from_records(records, revision=pin.revision)

    @classmethod
    def from_bytes(cls, payload: bytes, *, digest: str) -> LayersSnapshot:
        """Verify a portable snapshot's byte pin and validate each record."""
        if digest != content_digest(payload):
            raise LayersSnapshotError(
                "portable Layers snapshot does not match its content pin"
            )
        try:
            body = json.loads(payload, object_pairs_hook=_unique_fields)
        except (UnicodeError, json.JSONDecodeError) as error:
            raise LayersSnapshotError(
                f"invalid portable Layers snapshot: {error}"
            ) from error
        if not isinstance(body, dict) or set(body) != {
            "format",
            "schema",
            "revision",
            "records",
        }:
            raise LayersSnapshotError("invalid portable Layers snapshot envelope")
        if body["format"] != _FORMAT or not isinstance(body["records"], dict):
            raise LayersSnapshotError(
                "invalid portable Layers snapshot format or records"
            )
        schema = schema_digest()
        if body["schema"] != schema:
            raise LayersSnapshotError(
                f"snapshot lexicon tree {body['schema']!r} differs from installed tree {schema}"
            )
        revision = body["revision"]
        if revision is not None and (
            not isinstance(revision, str) or not _DIGEST.fullmatch(revision)
        ):
            raise LayersSnapshotError("invalid Layers snapshot revision")
        records = {uri: decode_record(uri, raw) for uri, raw in body["records"].items()}
        return cls(schema, revision, digest, MappingProxyType(records), payload)

    def to_bytes(self) -> bytes:
        """Return the portable snapshot exactly as its digest pins it."""
        return self._payload

    def tokenization(
        self, record: str, tokenization: str
    ) -> TokenizationView | UnresolvedLayersReference:
        """Resolve a tokenization by segmentation AT-URI and local UUID."""
        source = self.records.get(record)
        if source is None:
            return UnresolvedLayersReference(record, tokenization)
        if not isinstance(source, segmentation.Segmentation):
            raise LayersSnapshotError(f"{record}: expected a segmentation record")
        matches = [
            item for item in source.tokenizations if item.uuid.value == tokenization
        ]
        if not matches:
            return UnresolvedLayersReference(record, tokenization)
        if len(matches) != 1:
            raise LayersSnapshotError(
                f"{record}: repeated tokenization UUID {tokenization!r}"
            )
        (match,) = matches
        return TokenizationView(
            TokenSpace(self.digest, record, tokenization),
            match.expressionRef or source.expression,
            match,
        )

    def token_alignment(
        self, record: str, *, segmentation_context: str | None = None
    ) -> TokenAlignment | UnresolvedLayersReference | None:
        """Read a tokenization alignment, including absent or unresolved endpoints.

        A local UUID is resolved in the segmentation explicitly passed as context.
        """
        source = self.records.get(record)
        if source is None:
            return UnresolvedLayersReference(record)
        if not isinstance(source, alignment.Alignment):
            raise LayersSnapshotError(f"{record}: expected an alignment record")
        left = source.source
        right = source.target
        if left is None or right is None:
            return None
        left_view = self._alignment_endpoint(record, left, segmentation_context)
        if isinstance(left_view, UnresolvedLayersReference):
            return left_view
        right_view = self._alignment_endpoint(record, right, segmentation_context)
        if isinstance(right_view, UnresolvedLayersReference):
            return right_view
        return TokenAlignment(left_view, right_view, source)

    def _alignment_endpoint(
        self, alignment: str, endpoint: _ObjectRef, segmentation_context: str | None
    ) -> TokenizationView | UnresolvedLayersReference:
        if endpoint.knowledgeRef is not None:
            return _unresolved_reference(endpoint)
        if endpoint.recordRef is not None and endpoint.localId is None:
            uri = endpoint.recordRef
            object_id = endpoint.objectId
        elif endpoint.recordRef is None and endpoint.objectId is None:
            uri = segmentation_context
            object_id = endpoint.localId
        else:
            raise LayersSnapshotError(
                f"{alignment}: alignment endpoint has conflicting identities"
            )
        if object_id is None:
            raise LayersSnapshotError(
                f"{alignment}: selecting a tokenization requires its UUID"
            )
        if uri is None:
            return UnresolvedLayersReference(None, object_id.value)
        return self.tokenization(uri, object_id.value)

    def region_responses(
        self, record: str, judgment_index: int, coordinate: TokenCoordinate
    ) -> (
        tuple[_RegionResponse | UnresolvedLayersReference, ...]
        | UnresolvedLayersReference
    ):
        """Select responses in an explicitly chosen presentation tokenization."""
        space = coordinate.space
        if space.snapshot != self.digest:
            raise LayersSnapshotError("coordinate belongs to a different snapshot")
        presented = self.tokenization(space.record, space.tokenization)
        if isinstance(presented, UnresolvedLayersReference):
            return presented
        presented.token(coordinate)
        source = self.records.get(record)
        if source is None:
            return UnresolvedLayersReference(record)
        if not isinstance(source, judgment.JudgmentSet):
            raise LayersSnapshotError(f"{record}: expected a judgment set")
        if type(judgment_index) is not int or not 0 <= judgment_index < len(
            source.judgments
        ):
            raise LayersSnapshotError(
                f"{record}: no judgment at index {judgment_index!r}"
            )
        selected = source.judgments[judgment_index]
        if selected.item.recordRef not in self.records:
            return _unresolved_reference(selected.item)
        if not self._presentation_reference(selected.item, presented):
            raise LayersSnapshotError(
                "judgment item lies outside the presentation coordinate space"
            )
        responses: list[_RegionResponse | UnresolvedLayersReference] = []
        for response in selected.regionResponses or ():
            if response.regionIndex != coordinate.index:
                continue
            target = response.region
            if target.recordRef not in self.records:
                responses.append(_unresolved_reference(target))
                continue
            if not self._presentation_reference(target, presented):
                raise LayersSnapshotError(
                    "judgment region lies outside the presentation coordinate space"
                )
            responses.append(response)
        return tuple(responses)

    @staticmethod
    def _presentation_reference(
        reference: _ObjectRef, presented: TokenizationView
    ) -> bool:
        if reference.localId is not None or reference.knowledgeRef is not None:
            return False
        if reference.recordRef == presented.expression:
            return reference.objectId is None
        return (
            reference.recordRef == presented.space.record
            and reference.objectId is not None
            and reference.objectId.value == presented.space.tokenization
        )
