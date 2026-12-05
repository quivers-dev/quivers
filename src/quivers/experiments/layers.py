"""Read validated Layers snapshots with the optional Lairs dependency."""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType

import didactic.api as dx

from quivers.experiments.data import file_digest
from quivers.qiec.serialization import JsonValue


__all__ = ["LayersSnapshot", "LayersSnapshotError"]


_FORMAT = "quivers-layers-snapshot/v1"
_DIGEST = re.compile(r"[0-9a-f]{64}")


class LayersSnapshotError(ValueError):
    """A Layers snapshot or its provenance could not be validated."""


def _schema_digest() -> str:
    try:
        manifest = files("lairs").joinpath("lexicons", "MANIFEST.toml")
    except ModuleNotFoundError as error:
        raise LayersSnapshotError(
            "install quivers[layers] to read a Layers snapshot"
        ) from error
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


def _record(uri: str, value: JsonValue) -> dx.Model:
    from lairs._aturi import is_valid_rkey
    from lairs.atproto.pds import RecordEnvelope, decode
    from lairs.tui.registry import RECORD_MODELS

    parts = uri.removeprefix("at://").split("/")
    if (
        not uri.startswith("at://")
        or len(parts) != 3
        or not parts[0].startswith("did:")
        or not is_valid_rkey(parts[2])
    ):
        raise LayersSnapshotError(f"invalid record AT-URI {uri!r}")
    collection = parts[1]
    model = RECORD_MODELS.get(collection)
    if model is None:
        raise LayersSnapshotError(f"{uri}: no Layers lexicon for {collection!r}")
    if not isinstance(value, dict) or value.get("$type", collection) != collection:
        raise LayersSnapshotError(f"{uri}: record type disagrees with its collection")
    try:
        return decode(RecordEnvelope(uri=uri, cid="", value=value), model)
    except dx.ValidationError as error:
        raise LayersSnapshotError(f"{uri}: {error}") from error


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
                "schema": _schema_digest(),
                "revision": revision,
                "records": dict(records),
            },
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return cls.from_bytes(payload, digest=file_digest(payload))

    @classmethod
    def from_repository(
        cls, path: Path, *, revision: str | None = None
    ) -> LayersSnapshot:
        """Read an immutable Lairs commit, or use and verify the dataset pin."""
        _schema_digest()
        from lairs.atproto._car import record_cid
        from lairs.data.snapshot import read_pin, read_pin_records, verify_pin
        from lairs.store.repository import Repository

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
        if digest != file_digest(payload):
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
        schema = _schema_digest()
        if body["schema"] != schema:
            raise LayersSnapshotError(
                f"snapshot lexicon tree {body['schema']!r} differs from installed tree {schema}"
            )
        revision = body["revision"]
        if revision is not None and (
            not isinstance(revision, str) or not _DIGEST.fullmatch(revision)
        ):
            raise LayersSnapshotError("invalid Layers snapshot revision")
        records = {uri: _record(uri, raw) for uri, raw in body["records"].items()}
        return cls(schema, revision, digest, MappingProxyType(records), payload)

    def to_bytes(self) -> bytes:
        """Return the portable snapshot exactly as its digest pins it."""
        return self._payload
