"""Stable QIEC round trips of families that declare a chain message algebra."""

from __future__ import annotations

import pytest

from quivers.qiec.chain_messages import (
    ChainMessages,
    FiniteMessages,
    GaussianMessages,
    GaussianSpread,
)
from quivers.qiec.families import DistributionFamily, family
from quivers.qiec.serialization import dumps, fingerprint, from_data, loads, to_data

_DECLARED = {
    "Normal": GaussianMessages(
        location="loc", spreads=(GaussianSpread(parameter="scale", form="scale"),)
    ),
    "MultivariateNormal": GaussianMessages(
        location="loc",
        spreads=(
            GaussianSpread(parameter="covariance_matrix", form="covariance"),
            GaussianSpread(parameter="precision_matrix", form="precision"),
            GaussianSpread(parameter="scale_tril", form="scale_tril"),
        ),
    ),
    "Categorical": FiniteMessages(probabilities="probs", logits="logits"),
}


def _round_trip(value: DistributionFamily) -> DistributionFamily:
    decoded = loads(dumps(value))
    assert isinstance(decoded, DistributionFamily)
    return decoded


@pytest.mark.parametrize("name", sorted(_DECLARED))
def test_a_standard_family_keeps_its_message_algebra_across_the_wire(
    name: str,
) -> None:
    declared = family(name)
    assert declared.chain_messages == _DECLARED[name]
    decoded = _round_trip(declared)
    assert decoded == declared
    assert decoded.chain_messages == _DECLARED[name]
    assert type(decoded.chain_messages) is type(_DECLARED[name])
    assert dumps(decoded) == dumps(declared)
    assert fingerprint(decoded) == fingerprint(declared)
    assert from_data(to_data(declared)) == declared


@pytest.mark.parametrize(
    "messages",
    [
        FiniteMessages(probabilities="weights", logits="scores"),
        GaussianMessages(
            location="center",
            spreads=(GaussianSpread(parameter="spread", form="precision"),),
        ),
    ],
)
def test_a_custom_family_carrying_a_message_algebra_round_trips(
    messages: ChainMessages,
) -> None:
    custom = family("Normal").with_(name="Custom", chain_messages=messages)
    decoded = _round_trip(custom)
    assert decoded == custom
    assert decoded.chain_messages == messages
    assert fingerprint(decoded) == fingerprint(custom)


@pytest.mark.parametrize("name", sorted(_DECLARED))
def test_the_fingerprint_reads_the_message_algebra(name: str) -> None:
    declared = family(name)
    without = declared.with_(chain_messages=None)
    assert fingerprint(without) != fingerprint(declared)
    assert _round_trip(without).chain_messages is None


def test_the_fingerprint_reads_each_spread_form() -> None:
    declared = family("MultivariateNormal")
    messages = declared.chain_messages
    assert isinstance(messages, GaussianMessages)
    first, *rest = messages.spreads
    swapped = GaussianMessages(
        location=messages.location,
        spreads=(GaussianSpread(parameter=first.parameter, form="precision"), *rest),
    )
    assert fingerprint(declared.with_(chain_messages=swapped)) != fingerprint(declared)
