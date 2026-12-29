"""The hash gate checks every feature-built hop at feature level."""

from __future__ import annotations

import importlib
import pkgutil

import pytest

from quivers.cli import migrations
from quivers.cli.migrations import CHAIN, FEATURE_HOPS, MIGRATORS, SEMANTIC_HOPS
from quivers.cli.migrations import v0_72_0_to_v0_73_0 as release
from quivers.cli.migrations import v0_97_0_to_v0_98_0 as following
from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import Edit, Feature
from quivers.cli.migrations._unit import FileContext
from quivers.incremental.migration_gate import GateHop, chain_hops, default_hops

_RELEASE = (release.SOURCE_REVISION, release.TARGET_REVISION)
_NEXT = (following.SOURCE_REVISION, following.TARGET_REVISION)
_RELEASE_SOURCE = b"""object Resp : FinSet 6

define shift(v : Real) : Real !{} =
    return v + 1.0
"""


def test_the_release_hop_steps_are_pinned() -> None:
    """The steps the gate builds for the chain as registered today."""
    steps = default_hops()
    whole = [(step.label, step.semantic) for step in steps if not step.feature]
    pairs = list(zip(CHAIN, CHAIN[1:]))
    assert [label for label, _ in whole] == [f"{a} -> {b}" for a, b in pairs]
    assert _RELEASE in FEATURE_HOPS
    assert FEATURE_HOPS[_RELEASE] == release.FEATURES
    assert _NEXT in FEATURE_HOPS
    assert FEATURE_HOPS[_NEXT] == following.FEATURES
    for (label, semantic), pair in zip(whole, pairs, strict=True):
        if pair in FEATURE_HOPS:
            assert semantic == "", label
        else:
            assert semantic == SEMANTIC_HOPS.get(pair, ""), label
    features = [
        (step.source, step.target, step.feature, step.semantic)
        for step in steps
        if step.feature
    ]
    assert features == [
        (*pair, item.name, item.semantic)
        for pair in pairs
        for item in FEATURE_HOPS.get(pair, ())
    ]


def test_every_hop_that_may_change_meaning_is_registered_with_its_reasons() -> None:
    """A hop package cannot hold a reason that the two tables leave out."""
    reasons: dict[tuple[str, str], str] = {}
    for info in pkgutil.iter_modules(migrations.__path__):
        if not info.ispkg or not info.name.startswith("v"):
            continue
        hop = importlib.import_module(f"{migrations.__name__}.{info.name}")
        stated = [
            f"{feature.name}: {feature.semantic}"
            for feature in hop.FEATURES
            if feature.semantic
        ]
        if stated:
            pair = (hop.SOURCE_REVISION, hop.TARGET_REVISION)
            assert FEATURE_HOPS[pair] == hop.FEATURES
            reasons[pair] = "; ".join(stated)
    assert reasons == SEMANTIC_HOPS
    assert ("v0.98.0", "v0.99.0") in reasons


def test_the_release_composite_applies_its_syntactic_features() -> None:
    (step,) = [
        item
        for item in default_hops()
        if (item.source, item.target) == _RELEASE and not item.feature
    ]
    assert step.migrate(_RELEASE_SOURCE) == _RELEASE_SOURCE


_OLDER = ("v0.96.0", "v0.97.0")
_FEATURED = ("v0.97.0", "HEAD")
_CHAIN = ("v0.96.0", "v0.97.0", "HEAD")


def _refuse(view: SchemaView, context: FileContext) -> list[Edit]:
    """A unit collector standing for a rewrite that changes meaning."""
    del view, context
    raise MigrationError("the semantic feature ran")


_SYNTACTIC = Feature(name="kept")
_SEMANTIC = Feature(
    name="changed",
    unit_collectors=(_refuse,),
    site_bound=lambda view: 0,
    semantic="the feature changes meaning",
)


def _hops(features: dict[tuple[str, str], tuple[Feature, ...]]) -> list[GateHop]:
    return list(
        chain_hops(
            chain=_CHAIN,
            migrators={_OLDER: MIGRATORS[_OLDER]},
            semantic={_FEATURED: "the hop changes meaning"},
            features=features,
        )
    )


def test_an_older_chain_crosses_a_feature_built_semantic_hop() -> None:
    steps = _hops({_FEATURED: (_SYNTACTIC, _SEMANTIC)})
    whole = {(step.source, step.target): step for step in steps if not step.feature}
    assert whole[_OLDER].semantic == ""
    assert whole[_FEATURED].semantic == ""
    assert whole[_OLDER].migrate(_RELEASE_SOURCE) == _RELEASE_SOURCE
    assert whole[_FEATURED].migrate(_RELEASE_SOURCE) == _RELEASE_SOURCE
    alone = [(step.feature, step.semantic) for step in steps if step.feature]
    assert alone == [("kept", ""), ("changed", "the feature changes meaning")]
    (changed,) = [step for step in steps if step.feature == "changed"]
    with pytest.raises(MigrationError, match="the semantic feature ran"):
        changed.migrate(_RELEASE_SOURCE)


def test_dropping_the_hop_from_the_feature_hops_hides_the_older_chain() -> None:
    """The mutant the first test kills: the hop is not read at feature level."""
    steps = _hops({})
    whole = {(step.source, step.target): step for step in steps if not step.feature}
    assert whole[_OLDER].semantic == "v0.97.0 -> HEAD: the hop changes meaning"
    assert whole[_FEATURED].semantic == "the hop changes meaning"
    assert not [step for step in steps if step.feature]


def test_every_registered_feature_hop_gates_feature_by_feature() -> None:
    steps = default_hops()
    for pair, features in FEATURE_HOPS.items():
        alone = [
            step.feature
            for step in steps
            if step.feature and (step.source, step.target) == pair
        ]
        assert alone == [item.name for item in features]
    whole = [step for step in steps if not step.feature]
    for step in whole:
        assert all(
            not step.semantic.startswith(f"{a} -> {b}:") for a, b in FEATURE_HOPS
        ), step.label
