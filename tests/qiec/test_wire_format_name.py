"""The wire format's name is the envelope's; an identity is the value's."""

from __future__ import annotations

import json

import pytest

from quivers._values import HeldValue
from quivers.dsl import Compiler, parse
from quivers.qiec import QiecModule, serialization
from quivers.qiec.content_hash import module_hashes
from quivers.qiec.serialization import (
    QIEC_SHARED_FORMAT,
    QIEC_WIRE_FORMAT,
    SerializationError,
    dumps,
    fingerprint,
    from_data,
    from_shared_data,
    loads,
    to_data,
    to_shared_data,
)
from quivers.qiec.structures import TermInt
from quivers.qiec.types import REAL

_SOURCES: dict[str, str] = {
    "family": """\
family Coin : Type
    constructor Heads : Coin
    constructor Tails : Coin

define weigh(c : Coin) : Real !{} =
    case c
        Heads =>
            return 1.0
        Tails =>
            return 2.0
""",
    "handler": """\
effect Step
    advance : Real -> Real

instance step : Step

handler relay for Step : Real -> Real with (s : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x + s
    advance(v : Real) resumes 1 =>
        resume(v + 1.0) with (s + v)

define counted(v : Real) : Real !{} =
    handle step with relay(0.0) in
        perform step.advance(v)
""",
    "program": """\
object Item : FinSet 3
object R : Real 1

program p : Item -> R
    let s <- sample HalfNormal(scale=1.0)
    observe y : Item <- Normal(loc=0.0, scale=s)
    return y

export p
""",
}

_VALUES: dict[str, HeldValue] = {
    "scalars": ("tag", 1, (2.5, None, True)),
    "bytes": b"\x00\xff",
    "type": REAL,
    "term": TermInt(value=7),
}

#: Digests the release before the format's change gave the same values.
_FINGERPRINTS: dict[str, str] = {
    "family": "29f4ff08657d8e65edbda8ad7da4e728bd89b0e9cd4c214366c0184ac4f0e7de",
    "handler": "1cb9a58e1ab79ae03a375328a4aa323a78d94ed1f9dddce13635c965609e44b3",
    "program": "2c5750c97f389b501be45956f641140ce68eaf1a92ea581d6bdf05900ea0cb77",
    "scalars": "a95d09fe4ed8763d8396b5389affd4fa0f9f18795ed4cc5492648830c0055544",
    "bytes": "a86efda47b47b80658d08b8d60814ec583c05427aa3b63ba4a104d44a89a66e7",
    "type": "8fdce5343c1557868ae5f648290089a76e428f7ff7ee7c34efd1fe9a4e820596",
    "term": "c6388596b806d702dad226073cb132d3ba067c6aa0d7ac60538231c473cf7364",
}


def _module(name: str) -> QiecModule:
    """Check one of the sources.

    Parameters
    ----------
    name : str
        Its name.

    Returns
    -------
    QiecModule
        The checked module.
    """
    module = Compiler(parse(_SOURCES[name]), module_name="fixed").qiec_module
    assert module is not None
    return module


def _value(name: str) -> HeldValue:
    """One of the fixed values, a checked module for a source's name.

    Parameters
    ----------
    name : str
        The value's name.

    Returns
    -------
    HeldValue
        The value.
    """
    return _module(name) if name in _SOURCES else _VALUES[name]


@pytest.mark.parametrize("name", [*_SOURCES, *_VALUES])
def test_a_value_keeps_the_fingerprint_it_had(name: str) -> None:
    assert fingerprint(_value(name)) == _FINGERPRINTS[name]


@pytest.mark.parametrize("name", [*_SOURCES, *_VALUES])
def test_renaming_the_wire_format_moves_no_identity(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    value = _value(name)
    text, before = dumps(value), fingerprint(value)
    hashes = module_hashes(value) if isinstance(value, QiecModule) else None
    monkeypatch.setattr(serialization, "QIEC_WIRE_FORMAT", "qiec-json/other")
    assert dumps(value) != text
    fresh = _value(name)
    assert fingerprint(fresh) == before
    if isinstance(fresh, QiecModule):
        assert fresh == value
        assert module_hashes(fresh) == hashes


@pytest.mark.parametrize("name", [*_SOURCES, *_VALUES])
def test_text_under_the_last_name_is_refused_whole(name: str) -> None:
    text = dumps(_value(name))
    old = {**json.loads(text), "$schema": "qiec-json/v3"}
    assert loads(text) == _value(name)
    for read in (lambda: from_data(old), lambda: loads(json.dumps(old))):
        with pytest.raises(SerializationError) as refused:
            read()
        assert "'$schema'" in str(refused.value)
        assert "'qiec-json/v3'" in str(refused.value)
        assert repr(QIEC_WIRE_FORMAT) in str(refused.value)


def test_a_node_table_under_the_last_name_is_refused_whole() -> None:
    value = _module("handler")
    data = to_shared_data(value)
    assert from_shared_data(data) == value
    with pytest.raises(SerializationError) as refused:
        from_shared_data({**data, "$schema": "qiec-json-shared/v1"})
    assert "'$schema'" in str(refused.value)
    assert "'qiec-json-shared/v1'" in str(refused.value)
    assert repr(QIEC_SHARED_FORMAT) in str(refused.value)


def test_a_tree_and_a_node_table_are_not_read_for_each_other() -> None:
    value = _module("family")
    with pytest.raises(SerializationError):
        from_shared_data(to_data(value))
    with pytest.raises(SerializationError):
        from_data(to_shared_data(value))
