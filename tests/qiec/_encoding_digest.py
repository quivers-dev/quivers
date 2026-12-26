"""The digest of a value's encoding, apart from the name of the wire format."""

from __future__ import annotations

from hashlib import sha256
import json

from quivers.qiec.serialization import (
    FINGERPRINT_FORMAT,
    HeldValue,
    QIEC_WIRE_FORMAT,
    dumps,
)


def encoding_digest(value: HeldValue) -> str:
    """Digest a value's canonical text with the wire tag held fixed.

    The text differs from what ``fingerprint`` digests in keeping source
    positions, so a pinned digest covers them too.

    Parameters
    ----------
    value : HeldValue
        A value ``dumps`` accepts.

    Returns
    -------
    str
        The SHA-256 hexadecimal digest.
    """
    data = json.loads(dumps(value))
    assert data["$schema"] == QIEC_WIRE_FORMAT
    data["$schema"] = FINGERPRINT_FORMAT
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return sha256(text.encode()).hexdigest()
