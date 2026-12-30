"""The sparse and series builtins of the open release hop keep released source unchanged.

The builtins add no grammar, so every probe parses to the same tree at both
revisions and migrates byte for byte; the probes that call them check at the
working revision and were refused by the released checker only because no
builtin had the name.
"""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_89_0_to_v0_90_0 as release
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.dsl import loads
from quivers.qiec.kernels import TENSOR_KERNELS

from tests.cli._chain_support import at_head
from tests.cli._migration_support import parse_at

_FEATURE = next(
    feature for feature in release.FEATURES if feature.name == "structured_kernels"
)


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


@pytest.mark.parametrize("probe", _FEATURE.probes, ids=lambda item: item.name)
def test_every_probe_checks_with_the_working_builtins(probe: IdentityProbe) -> None:
    """Shadowing names keep their binding and builtin calls check.

    Parameters
    ----------
    probe : IdentityProbe
        The probe.
    """
    loads(at_head(probe.source))


def test_every_new_builtin_is_a_registered_kernel_and_a_contextual_keyword() -> None:
    words = {keyword.word for keyword in _FEATURE.keywords}
    structured = {
        name
        for name, spec in TENSOR_KERNELS.items()
        if spec.family in {"sparse", "series"}
    }
    assert words == structured
    assert all(keyword.policy == "contextual" for keyword in _FEATURE.keywords)
