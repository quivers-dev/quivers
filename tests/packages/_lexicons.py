"""The repository's lexicons, read from the top-level tree, and record validation.

Each lexicon lives at ``lexicons/<nsid with dots as slashes>.json``. Records are
validated with panproto: every Quivers lexicon and atproto's
``com.atproto.repo.strongRef`` are parsed as one bundle (so a reference into
another document resolves to its real definition), and each record is read as
an instance of its collection's record vertex and validated under the builtin
``atproto`` protocol.

panproto's atproto validation enforces required properties, undeclared
properties, string lengths and grapheme counts, integer bounds, closed enums,
and string formats. It does not check the JSON type of a value whose
definition carries no value constraint (a string where a boolean, an array,
or an object belongs, a float or a boolean where an integer belongs) or the
length bounds of arrays. `record_problems` adds exactly those checks, walking
the record against its definition, so every constraint a lexicon states is
validated. `tests/packages/test_lexicons.py` proves, per constraint kind, that a
record violating it is rejected.
"""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Iterator, Mapping
from functools import cache
from pathlib import Path

import panproto

from quivers.packages.atrepo import JsonValue

LEXICONS = Path(__file__).resolve().parents[2] / "lexicons"
"""The repository's lexicon tree."""

STRONG_REF: dict[str, JsonValue] = {
    "lexicon": 1,
    "id": "com.atproto.repo.strongRef",
    "description": "A URI with a content-hash fingerprint.",
    "defs": {
        "main": {
            "type": "object",
            "required": ["uri", "cid"],
            "properties": {
                "uri": {"type": "string", "format": "at-uri"},
                "cid": {"type": "string", "format": "cid"},
            },
        }
    },
}
"""atproto's ``com.atproto.repo.strongRef`` lexicon, which every strong reference uses."""


def content_cid(value: JsonValue) -> str:
    """A CIDv1 (dag-cbor, sha2-256, base32) over a value's canonical JSON.

    The test network gives records CIDs of the real shape, so record
    validation checks strong references with the ``cid`` format. The digest
    is taken over sorted-key JSON rather than DAG-CBOR: tests compare CIDs,
    they never recompute a PDS's.

    Parameters
    ----------
    value : JsonValue
        The record value.

    Returns
    -------
    str
        ``b`` followed by the lowercase, unpadded base32 of the CID bytes.
    """
    digest = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).digest()
    raw = bytes((0x01, 0x71, 0x12, 0x20)) + digest
    return "b" + base64.b32encode(raw).decode().lower().rstrip("=")


def lexicon_path(nsid: str) -> Path:
    """The file a lexicon lives in.

    Parameters
    ----------
    nsid : str
        The lexicon's NSID.

    Returns
    -------
    Path
        ``lexicons/<nsid with dots as slashes>.json``.
    """
    return LEXICONS.joinpath(*nsid.split(".")).with_suffix(".json")


def lexicon(nsid: str) -> dict[str, JsonValue]:
    """Read one lexicon document.

    Parameters
    ----------
    nsid : str
        The lexicon's NSID.

    Returns
    -------
    dict[str, JsonValue]
        The document.

    Raises
    ------
    AssertionError
        If the document's ``id`` is not the NSID its path names.
    """
    document = json.loads(lexicon_path(nsid).read_text(encoding="utf-8"))
    assert document["id"] == nsid, f"{lexicon_path(nsid)} declares {document['id']}"
    return document


def lexicon_files() -> Iterator[Path]:
    """Every lexicon file of the tree.

    Returns
    -------
    Iterator[Path]
        The files, sorted.
    """
    return iter(sorted(LEXICONS.rglob("*.json")))


def nsids() -> tuple[str, ...]:
    """Every NSID the tree holds, from the file paths.

    Returns
    -------
    tuple[str, ...]
        The NSIDs, sorted.
    """
    return tuple(
        ".".join(path.relative_to(LEXICONS).with_suffix("").parts)
        for path in lexicon_files()
    )


def definitions(nsid: str) -> dict[str, JsonValue]:
    """The ``defs`` of one lexicon.

    Parameters
    ----------
    nsid : str
        The lexicon's NSID.

    Returns
    -------
    dict[str, JsonValue]
        Its definitions by name.
    """
    defs = lexicon(nsid)["defs"]
    assert isinstance(defs, dict)
    return defs


@cache
def _bundle() -> panproto.Schema:
    documents = [
        json.dumps(STRONG_REF),
        *(json.dumps(lexicon(nsid)) for nsid in nsids()),
    ]
    return panproto.parse_schema_bundle("atproto", documents)


@cache
def _protocol() -> panproto.Protocol:
    return panproto.get_builtin_protocol("atproto")


def _definition(reference: str, home: str) -> Mapping[str, JsonValue]:
    """The definition a lexicon reference names.

    Parameters
    ----------
    reference : str
        ``#name`` (in the home lexicon), ``nsid#name``, or ``nsid`` (its
        ``main``).
    home : str
        The NSID of the lexicon the reference appears in.

    Returns
    -------
    Mapping[str, JsonValue]
        The definition.
    """
    nsid, _, name = reference.partition("#")
    document = STRONG_REF if (nsid or home) == STRONG_REF["id"] else None
    defs = document["defs"] if document is not None else definitions(nsid or home)
    assert isinstance(defs, dict)
    found = defs[name or "main"]
    assert isinstance(found, dict)
    return found


def _shape_problems(
    definition: Mapping[str, JsonValue], value: JsonValue, where: str, home: str
) -> Iterator[str]:
    """What panproto leaves unchecked: JSON types and array length bounds.

    Parameters
    ----------
    definition : Mapping[str, JsonValue]
        The lexicon definition the value must satisfy.
    value : JsonValue
        The value.
    where : str
        The value's path in the record, for messages.
    home : str
        The NSID whose definitions local references name.

    Returns
    -------
    Iterator[str]
        One message per violation.
    """
    kind = definition.get("type")
    if kind == "ref":
        reference = definition["ref"]
        assert isinstance(reference, str)
        target_home = reference.partition("#")[0] or home
        yield from _shape_problems(
            _definition(reference, home), value, where, target_home
        )
        return
    if kind == "record":
        body = definition["record"]
        assert isinstance(body, dict)
        yield from _shape_problems(body, value, where, home)
        return
    if kind == "boolean":
        if not isinstance(value, bool):
            yield f"{where}: {value!r} is not a boolean"
        return
    if kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            yield f"{where}: {value!r} is not an integer"
        return
    if kind == "string":
        if not isinstance(value, str):
            yield f"{where}: {value!r} is not a string"
        return
    if kind == "array":
        if not isinstance(value, list | tuple):
            yield f"{where}: {value!r} is not an array"
            return
        low = definition.get("minLength")
        high = definition.get("maxLength")
        if isinstance(low, int) and len(value) < low:
            yield f"{where}: {len(value)} items, fewer than minLength {low}"
        if isinstance(high, int) and len(value) > high:
            yield f"{where}: {len(value)} items, more than maxLength {high}"
        items = definition["items"]
        assert isinstance(items, dict)
        for index, item in enumerate(value):
            yield from _shape_problems(items, item, f"{where}[{index}]", home)
        return
    if kind == "object":
        if not isinstance(value, dict):
            yield f"{where}: {value!r} is not an object"
            return
        properties = definition.get("properties", {})
        assert isinstance(properties, dict)
        for key, item in value.items():
            declared = properties.get(key)
            if isinstance(declared, dict):
                yield from _shape_problems(declared, item, f"{where}.{key}", home)
        return
    raise AssertionError(f"{where}: lexicon type {kind!r} has no shape check")


def record_problems(nsid: str, value: JsonValue) -> tuple[str, ...]:
    """Every way a record value breaks its collection's lexicon.

    Parameters
    ----------
    nsid : str
        The record's collection.
    value : JsonValue
        The record's value.

    Returns
    -------
    tuple[str, ...]
        The problems panproto reports, then those `_shape_problems` finds;
        empty when the record is valid.
    """
    problems: list[str] = []
    if isinstance(value, dict) and value.get("$type", nsid) != nsid:
        problems.append(f"$type {value['$type']!r} is not {nsid}")
    try:
        instance = panproto.Instance.from_json(_bundle(), nsid, json.dumps(value))
        report = instance.validate(_protocol())
    except (ValueError, panproto.PanprotoError) as error:
        problems.append(f"panproto: {error}")
    else:
        problems.extend(str(message) for message in report.messages)
    main = definitions(nsid)["main"]
    assert isinstance(main, dict)
    problems.extend(_shape_problems(main, value, "$", nsid))
    return tuple(problems)


def assert_valid(nsid: str, value: JsonValue) -> None:
    """Assert that a record satisfies its collection's lexicon.

    Parameters
    ----------
    nsid : str
        The record's collection.
    value : JsonValue
        The record's value.

    Raises
    ------
    AssertionError
        Naming every problem, if the record is invalid.
    """
    problems = record_problems(nsid, value)
    assert not problems, f"{nsid} record breaks its lexicon:\n" + "\n".join(problems)
