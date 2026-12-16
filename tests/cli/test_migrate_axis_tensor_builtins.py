"""The axis and compaction builtins of the open release hop keep released meaning.

The builtins add no grammar rule, so every probe migrates byte for byte
with an unchanged tree. A computation, parameter, local, or local function
named like a builtin keeps its meaning: each probe that ran at the released
revision is run, and its value is the one its own definitions give.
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
    feature for feature in release.FEATURES if feature.name == "axis_tensor_builtins"
)
_PROBES = {probe.name: probe for probe in _FEATURE.probes}


@pytest.mark.parametrize("probe", _FEATURE.probes, ids=lambda item: item.name)
def test_every_probe_keeps_its_bytes_and_tree(probe: IdentityProbe) -> None:
    before = parse_at(release.SOURCE_REVISION, probe.source)
    after = parse_at(release.TARGET_REVISION, probe.source)
    assert tree_signature(before, probe.renamed_kinds) == tree_signature(after)
    assert release.migrate(probe.source) == probe.source


def test_the_feature_declares_every_new_builtin_name_as_a_contextual_keyword() -> None:
    released_builtins = {
        "var",
        "std",
        "amax",
        "amin",
        "argmax",
        "argmin",
        "cumprod",
        "cummax",
        "cummin",
        "flip",
        "softmin",
        "glu",
    }
    new = {
        name
        for name, spec in TENSOR_KERNELS.items()
        if spec.family == "axis" and spec.surface and name not in released_builtins
    }
    assert {keyword.word for keyword in _FEATURE.keywords} == new
    assert {keyword.policy for keyword in _FEATURE.keywords} == {"contextual"}


def test_a_computation_named_median_is_still_called() -> None:
    source = (
        _PROBES["computation-named-like-a-builtin"].source.decode() + "export use\n"
    )
    value = loads(source).run("use", 4.0).value
    assert torch.as_tensor(value).item() == 3.0


def test_locals_named_like_builtins_keep_their_values() -> None:
    source = _PROBES["locals-named-like-builtins"].source.decode() + "export use\n"
    value = loads(source).run("use", (1.0, 2.0, 3.0)).value
    assert torch.as_tensor(value).item() == 12.0


def test_local_functions_named_like_option_builtins_are_applied() -> None:
    source = (
        _PROBES["local-function-named-like-an-option-builtin"].source.decode()
        + "export use\n"
    )
    value = torch.as_tensor(loads(source).run("use", (1.0, 2.0, 3.0)).value)
    torch.testing.assert_close(value, torch.tensor([3.0, 5.0, 7.0], dtype=value.dtype))


def test_a_local_function_named_like_slope_medians_is_applied() -> None:
    source = _PROBES["local-function-named-like-slope-medians"].source + b"export use\n"
    value = loads(release.migrate(source).decode()).run("use", 2.0).value
    assert float(value) == 4.0


def test_last_axis_calls_keep_their_values() -> None:
    source = _PROBES["last-axis-builtins"].source.decode() + "export use\n"
    v = tuple(float(item) for item in (5, 3, 8, 1, 9, 2, 7, 4))
    expected = torch.cumsum(torch.sort(torch.tensor(v[4:] + v[:4])).values, 0).sum()
    value = loads(source).run("use", v).value
    assert torch.as_tensor(value).item() == expected.item()
