"""The new family and estimator names keep released source unchanged.

``GroupLaplace`` and the methods ``proximal_map``, ``abc``, ``abc_smc`` and
``synthetic_likelihood`` are registry names with no grammar rule, so every
released file migrates byte for byte with an unchanged tree, and a
computation spelled ``GroupLaplace`` is still the computation it names.
"""

from __future__ import annotations

import pytest
import torch

from quivers.cli.migrations import v0_89_0_to_v0_90_0 as release
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.dsl import parse
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.experiments.methods import experiment_methods
from quivers.qiec.entries import invoke_entry
from quivers.qiec.families import FAMILIES

from tests.cli._migration_support import parse_at

_FEATURE = next(
    feature
    for feature in release.FEATURES
    if feature.name == "proximal_and_simulation_estimators"
)


def _probe(name: str) -> IdentityProbe:
    return next(probe for probe in _FEATURE.probes if probe.name == name)


@pytest.mark.parametrize("probe", _FEATURE.probes, ids=lambda item: item.name)
def test_every_probe_keeps_its_bytes_and_tree(probe: IdentityProbe) -> None:
    """A released source parses to the same tree and migrates unchanged.

    Parameters
    ----------
    probe : IdentityProbe
        The probe.
    """
    before = parse_at(release.SOURCE_REVISION, probe.source)
    after = parse_at(release.TARGET_REVISION, probe.source)
    assert tree_signature(before, probe.renamed_kinds) == tree_signature(after)
    assert release.migrate(probe.source) == probe.source


def test_the_feature_reserves_no_word() -> None:
    assert _FEATURE.keywords == ()


def test_the_names_the_feature_covers_are_registered() -> None:
    assert "GroupLaplace" in FAMILIES
    methods = {method.name for method in experiment_methods()}
    assert {"proximal_map", "abc", "abc_smc", "synthetic_likelihood"} <= methods


def test_a_computation_spelled_like_the_family_is_still_called() -> None:
    source = _probe("names-spelled-like-the-new-family-and-methods").source.decode()
    module = lower_qvr_to_qiec(parse(source + "export proximal_map\n"))
    value = invoke_entry(module, "proximal_map", (1.5,)).value
    assert isinstance(value, float | torch.Tensor)
    assert float(value) == 1.5
