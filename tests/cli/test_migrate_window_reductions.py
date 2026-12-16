"""The ordered-window name keeps existing binding and parse behavior."""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_89_0_to_v0_90_0 as release
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.dsl import loads
from quivers.qiec.kernels import TENSOR_KERNELS
from tests.cli._migration_support import parse_at

_FEATURE = next(
    feature for feature in release.FEATURES if feature.name == "window_reductions"
)


@pytest.mark.parametrize("probe", _FEATURE.probes, ids=lambda item: item.name)
def test_window_reductions_leave_existing_names_unchanged(probe: IdentityProbe) -> None:
    before = parse_at(release.SOURCE_REVISION, probe.source)
    after = parse_at(release.TARGET_REVISION, probe.source)
    assert tree_signature(before) == tree_signature(after)
    migrated = release.migrate(probe.source)
    assert migrated == probe.source
    program = loads(migrated.decode() + "export use\n")
    assert float(program.run("use", 2.0).value) == 4.0


def test_window_reductions_register_the_contextual_name() -> None:
    surface = {name for name, spec in TENSOR_KERNELS.items() if spec.family == "window"}
    assert {keyword.word for keyword in _FEATURE.keywords} == surface
    assert {keyword.policy for keyword in _FEATURE.keywords} == {"contextual"}
