"""The differential-equation feature of the open release hop.

Each probe keeps its bytes and tree, the builtins are contextual
keywords, and a computation or locals named like the builtins keep their
meaning, while a call of the builtins integrates.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.cli.migrations import v0_89_0_to_v0_90_0 as release
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.dsl import loads

from tests.cli._migration_support import parse_at

_FEATURE = next(
    feature for feature in release.FEATURES if feature.name == "differential_equations"
)
_PROBES = {probe.name: probe for probe in _FEATURE.probes}


@pytest.mark.parametrize("probe", _FEATURE.probes, ids=lambda item: item.name)
def test_every_probe_keeps_its_bytes_and_tree(probe: IdentityProbe) -> None:
    before = parse_at(release.SOURCE_REVISION, probe.source)
    after = parse_at(release.TARGET_REVISION, probe.source)
    assert tree_signature(before, probe.renamed_kinds) == tree_signature(after)
    assert release.migrate(probe.source) == probe.source


def test_the_feature_declares_both_builtins_contextual() -> None:
    assert {keyword.word for keyword in _FEATURE.keywords} == {"odeint", "sdeint"}
    assert {keyword.policy for keyword in _FEATURE.keywords} == {"contextual"}
    assert not _FEATURE.rewrites
    assert not _FEATURE.cuts


def test_a_computation_named_odeint_is_still_called() -> None:
    source = (
        _PROBES["computation-named-like-a-builtin"].source.decode() + "export use\n"
    )
    value = loads(source).run("use", 4.0).value
    assert torch.as_tensor(value).item() == 8.0


def test_locals_named_like_the_builtins_keep_their_values() -> None:
    source = _PROBES["locals-named-like-builtins"].source.decode() + "export use\n"
    value = loads(source).run("use", 2.0).value
    assert torch.as_tensor(value).item() == 6.0


def test_the_builtin_calls_integrate() -> None:
    source = (
        _PROBES["integrator-calls"].source.decode() + "export path\nexport noisy\n"
    )
    module = loads(source)
    x0 = torch.tensor([1.0], dtype=torch.float64)
    ts = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    path = torch.as_tensor(module.run("path", x0, ts).value)
    # One classical Runge-Kutta step of x' = -x multiplies by the
    # degree-four Taylor polynomial of exp(-h).
    factor = sum((-0.5) ** k / math.factorial(k) for k in range(5))
    torch.testing.assert_close(
        path[:, 0],
        torch.tensor([1.0, factor, factor**2], dtype=torch.float64),
        rtol=0.0,
        atol=1e-15,
    )
    z = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    noisy = torch.as_tensor(module.run("noisy", x0, ts, z).value)
    # The diffusion is constant, so Milstein is Euler-Maruyama:
    # x + h (-x) + sqrt(h) z / 2.
    first = 1.0 - 0.5 + math.sqrt(0.5) * 0.5
    second = first - 0.5 * first - math.sqrt(0.5) * 0.5
    torch.testing.assert_close(
        noisy[:, 0],
        torch.tensor([1.0, first, second], dtype=torch.float64),
        rtol=0.0,
        atol=1e-15,
    )
