"""Size products and product-axis reshapes keep released meaning.

``nat_mul``, ``flatten`` and ``unflatten`` add no grammar rule, so every
probe migrates byte for byte with an unchanged tree. A computation,
parameter, local or lambda parameter named like a new builtin keeps its
meaning, as does an index constructor named ``nat_mul``.
"""

from __future__ import annotations

import pytest
import torch

from quivers.cli.migrations import v0_89_0_to_v0_90_0 as release
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.dsl import loads
from quivers.qiec.kernels import TENSOR_KERNELS

from tests.cli._migration_support import parse_at

_FEATURE = next(
    feature for feature in release.FEATURES if feature.name == "size_arithmetic"
)
_PROBES = {probe.name: probe for probe in _FEATURE.probes}


@pytest.mark.parametrize("probe", _FEATURE.probes, ids=lambda item: item.name)
def test_every_probe_keeps_its_bytes_and_tree(probe: IdentityProbe) -> None:
    before = parse_at(release.SOURCE_REVISION, probe.source)
    after = parse_at(release.TARGET_REVISION, probe.source)
    assert tree_signature(before, probe.renamed_kinds) == tree_signature(after)
    assert release.migrate(probe.source) == probe.source


def test_the_feature_declares_the_new_names_as_contextual_keywords() -> None:
    reshapes = {
        name for name, spec in TENSOR_KERNELS.items() if spec.family == "reshape"
    }
    assert {keyword.word for keyword in _FEATURE.keywords} == reshapes | {"nat_mul"}
    assert {keyword.policy for keyword in _FEATURE.keywords} == {"contextual"}


def test_a_computation_named_flatten_is_still_called() -> None:
    program = loads(_PROBES["computation-named-like-a-reshape"].source.decode())
    # The user's flatten multiplies; the builtin would refuse two scalars.
    assert torch.as_tensor(program.run("use", 3.0).value).item() == 6.0


def test_parameters_locals_and_lambda_parameters_shadow_the_builtins() -> None:
    source = _PROBES["parameters-and-locals-named-like-reshapes"].source.decode()
    program = loads(source)
    # total = 6, scale(6) = 6 * flatten = 3.
    value = program.run("use", 0.5, (1.0, 2.0, 3.0)).value
    assert torch.as_tensor(value).item() == 3.0


def test_an_index_constructor_named_nat_mul_stays_nominal() -> None:
    program = loads(_PROBES["index-constructor-named-nat-mul"].source.decode())
    assert program.qiec is not None
    assert "unwrap" in {entry.name for entry in program.qiec.computations}
