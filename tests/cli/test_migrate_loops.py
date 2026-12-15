"""The loops feature of the open release hop keeps released source unchanged.

``scan`` is a new builtin with no grammar rule of its own, so every released
file migrates byte for byte with an unchanged tree, and a computation, a
local, and a call spelled ``scan`` keep the meaning they had. The checked
lowering gives a value-position ``scan`` and a ``let ys <- scan(...)``
statement their loop meaning, and still calls a computation named ``scan``.
"""

from __future__ import annotations

import pytest
import torch

from quivers.cli.migrations import v0_89_0_to_v0_90_0 as release
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.dsl import parse
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.entries import invoke_entry

from tests.cli._migration_support import parse_at

_FEATURE = next(feature for feature in release.FEATURES if feature.name == "loops")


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


def test_scan_is_a_contextual_keyword() -> None:
    assert [(item.word, item.policy) for item in _FEATURE.keywords] == [
        ("scan", "contextual")
    ]


def test_a_computation_named_scan_is_still_called() -> None:
    module = lower_qvr_to_qiec(parse(_probe("computation-named-scan").source.decode()))
    assert float(invoke_entry(module, "use", (1.5,)).value) == pytest.approx(3.5)


def test_a_local_named_scan_shadows_the_builtin() -> None:
    module = lower_qvr_to_qiec(parse(_probe("local-named-scan").source.decode()))
    value = invoke_entry(module, "use", ([1.0, 2.0, 3.0],)).value
    assert float(value) == pytest.approx(12.0)


def test_value_and_computation_scans_run_as_loops() -> None:
    module = lower_qvr_to_qiec(
        parse(_probe("value-and-computation-scans").source.decode())
    )
    value = invoke_entry(
        module, "use", ([1.0, 2.0, 3.0],), static_arguments=("n=3",)
    ).value
    sums = [1.0, 3.0, 6.0]
    expected = []
    acc = 0.0
    for item in sums:
        acc = 0.5 * acc + item
        expected.append(acc)
    assert isinstance(value, torch.Tensor)
    assert value.tolist() == pytest.approx(expected)
