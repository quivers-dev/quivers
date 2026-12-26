"""The digest of what a checked value is, computed from its wire text alone."""

from __future__ import annotations

import json
from hashlib import sha256

from quivers._values import HeldValue
from quivers.qiec import dumps
from quivers.qiec.serialization import FINGERPRINT_FORMAT, QIEC_WIRE_FORMAT

type _Json = None | bool | int | float | str | list[_Json] | dict[str, _Json]

_ORIGIN = "identifiers.SourceOrigin"
_TERM = "structures.TermNode"
_PLACE = {"file", "line", "column"}


def _unplaced(value: _Json) -> _Json:
    """Blank every position and every term's metadata in a wire document.

    Parameters
    ----------
    value : _Json
        A part of the decoded wire text.

    Returns
    -------
    _Json
        The part, with each source origin's file, line, and column null and
        each structure term's metadata empty.
    """
    if isinstance(value, list):
        return [_unplaced(item) for item in value]
    if not isinstance(value, dict):
        return value
    kind = value.get("$type")
    fields = value.get("fields")
    if kind in (_ORIGIN, _TERM) and isinstance(fields, list):
        written: list[_Json] = []
        for field in fields:
            assert isinstance(field, dict)
            name = field["name"]
            if kind == _ORIGIN and name in _PLACE:
                field = {**field, "value": None}
            elif kind == _TERM and name == "metadata":
                field = {**field, "value": {"$tuple": []}}
            written.append(_unplaced(field))
        return {**value, "fields": written}
    return {key: _unplaced(item) for key, item in value.items()}


def content_digest(value: HeldValue) -> str:
    """The digest a content fingerprint must equal.

    Parameters
    ----------
    value : HeldValue
        A value with a wire form.

    Returns
    -------
    str
        The SHA-256 digest of its wire text without positions or metadata,
        under the fingerprint's tag in place of the wire format's.
    """
    document = _unplaced(json.loads(dumps(value)))
    assert isinstance(document, dict) and document["$schema"] == QIEC_WIRE_FORMAT
    text = json.dumps(
        {**document, "$schema": FINGERPRINT_FORMAT},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return sha256(text.encode()).hexdigest()
