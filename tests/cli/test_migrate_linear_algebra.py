"""The linear-algebra builtins of the open release hop keep released meaning.

The builtins add no grammar rule, so every probe migrates byte for byte
with an unchanged tree. A computation, parameter, local or local function
named like a builtin keeps its meaning: each probe is run, and its value is
the one its own definitions give, not the builtin's.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from quivers.cli.migrations import v0_89_0_to_v0_90_0 as release
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.dsl import loads
from quivers.qiec.kernels import TENSOR_KERNELS

from tests.cli._migration_support import parse_at

_FEATURE = next(
    feature for feature in release.FEATURES if feature.name == "linear_algebra"
)
_PROBES = {probe.name: probe for probe in _FEATURE.probes}


@pytest.mark.parametrize("probe", _FEATURE.probes, ids=lambda item: item.name)
def test_every_probe_keeps_its_bytes_and_tree(probe: IdentityProbe) -> None:
    before = parse_at(release.SOURCE_REVISION, probe.source)
    after = parse_at(release.TARGET_REVISION, probe.source)
    assert tree_signature(before, probe.renamed_kinds) == tree_signature(after)
    assert release.migrate(probe.source) == probe.source


def test_the_feature_declares_every_new_builtin_as_a_contextual_keyword() -> None:
    new = {
        name
        for name, spec in TENSOR_KERNELS.items()
        if spec.family == "linalg" and name != "cholesky"
    }
    assert {keyword.word for keyword in _FEATURE.keywords} == new
    assert {keyword.policy for keyword in _FEATURE.keywords} == {"contextual"}


def test_a_computation_named_solve_is_still_called() -> None:
    program = loads(_PROBES["computation-named-like-a-builtin"].source.decode())
    # The user's solve divides; the builtin would refuse two scalars.
    assert torch.as_tensor(program.run("use", 3.0).value).item() == 1.5


def test_parameters_locals_and_local_functions_shadow_the_builtins() -> None:
    source = _PROBES["parameters-and-locals-named-like-builtins"].source.decode()
    program = loads(source)
    # inverse = sum(det) = 6, outer(6) = 6 * trace, diagonal = 3.
    assert torch.as_tensor(program.run("use", 0.5, (1.0, 2.0, 3.0)).value).item() == 3.0


def test_the_new_calls_compute_their_documented_values() -> None:
    program = loads(_PROBES["linear-algebra-calls"].source.decode())
    a = np.array([[2.0, 0.3, 0.1], [0.3, 1.5, 0.2], [0.1, 0.2, 1.0]])
    v = np.array([1.0, 2.0, 3.0])
    expected = (
        np.linalg.slogdet(a)[1]
        + np.trace(np.linalg.pinv(a, rcond=1e-10))
        + np.linalg.solve(a, v).sum()
        + np.linalg.eigvalsh(a).sum()
        + np.linalg.svd(a, compute_uv=False).sum()
    )
    value = program.run("use", tuple(map(tuple, a.tolist())), tuple(v.tolist())).value
    torch.testing.assert_close(
        torch.as_tensor(value, dtype=torch.float64),
        torch.tensor(expected, dtype=torch.float64),
        rtol=0,
        atol=1e-10,
    )
