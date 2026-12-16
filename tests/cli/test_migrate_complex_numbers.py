"""The complex-number feature of the open release hop keeps released meaning.

Every probe migrates byte for byte with an unchanged tree, a number written
directly before ``i`` is the new imaginary literal, and a local named like
one of the new builtins still reads the local.
"""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_89_0_to_v0_90_0 as release
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.cli.migrations.v0_89_0_to_v0_90_0.complex_numbers import BUILTIN_NAMES
from quivers.dsl import loads
from quivers.dsl.pure_builtins import BUILTIN_REGISTRY
from quivers.qiec.kernels import TENSOR_KERNELS

from tests.cli._migration_support import parse_at

_FEATURE = next(
    feature for feature in release.FEATURES if feature.name == "complex_numbers"
)
_PROBES = {probe.name: probe for probe in _FEATURE.probes}


@pytest.mark.parametrize("probe", _FEATURE.probes, ids=lambda item: item.name)
def test_every_probe_keeps_its_bytes_and_tree(probe: IdentityProbe) -> None:
    before = parse_at(release.SOURCE_REVISION, probe.source)
    after = parse_at(release.TARGET_REVISION, probe.source)
    assert tree_signature(before, probe.renamed_kinds) == tree_signature(after)
    assert release.migrate(probe.source) == probe.source


def test_every_declared_builtin_is_a_builtin_or_a_spectral_kernel() -> None:
    spectral = {
        name
        for name, spec in TENSOR_KERNELS.items()
        if spec.family == "spectral" and spec.surface
    }
    assert spectral <= set(BUILTIN_NAMES)
    assert all(name in BUILTIN_REGISTRY or name in spectral for name in BUILTIN_NAMES)
    assert {keyword.policy for keyword in _FEATURE.keywords} == {"contextual"}


def test_a_computation_named_segmented_fir_is_still_called() -> None:
    source = _PROBES["computation-named-segmented-fir"].source + b"export use\n"
    value = loads(release.migrate(source).decode()).run("use", 2.0).value
    assert float(value) == 3.0


def test_the_imaginary_literal_did_not_parse_at_the_released_revision() -> None:
    source = b"""define f(x : Real) : Complex !{} =
    return 2.5i * x
"""
    with pytest.raises(MigrationError, match="does not parse under v0.89.0"):
        parse_at(release.SOURCE_REVISION, source)
    parse_at(release.TARGET_REVISION, source)


def test_locals_named_like_builtins_keep_their_values() -> None:
    module = loads(_PROBES["locals-named-like-builtins"].source.decode())
    assert float(module.run("use", 1.5).value) == pytest.approx(3.0 + 1.0 - 1.5)
