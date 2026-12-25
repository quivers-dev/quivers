"""The state-space builtins of the open release hop keep released meaning.

The builtins add no grammar rule, so every probe migrates byte for byte
with an unchanged tree. A computation, parameter, local or local function
named like a builtin keeps its meaning: each probe is run, and its value is
the one its own definitions give, not the builtin's. The Gaussian chain
probe, refused at the released revision, now scores the Kalman filter's
log likelihood.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D

from quivers.cli.migrations import compose_migration
from quivers.cli.migrations import v0_89_0_to_v0_90_0 as release
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.dsl import loads
from quivers.qiec.kernels import TENSOR_KERNELS

from tests.cli._migration_support import parse_at

_FEATURE = next(feature for feature in release.FEATURES if feature.name == "statespace")
_PROBES = {probe.name: probe for probe in _FEATURE.probes}


@pytest.mark.parametrize("probe", _FEATURE.probes, ids=lambda item: item.name)
def test_every_probe_keeps_its_bytes_and_tree(probe: IdentityProbe) -> None:
    before = parse_at(release.SOURCE_REVISION, probe.source)
    after = parse_at(release.TARGET_REVISION, probe.source)
    assert tree_signature(before, probe.renamed_kinds) == tree_signature(after)
    assert release.migrate(probe.source) == probe.source


def test_the_feature_declares_every_surface_statespace_kernel() -> None:
    surface = {
        name
        for name, spec in TENSOR_KERNELS.items()
        if spec.family == "statespace" and spec.surface
    }
    assert {keyword.word for keyword in _FEATURE.keywords} == surface
    assert {keyword.policy for keyword in _FEATURE.keywords} == {"contextual"}


def test_a_computation_named_rts_step_is_still_called() -> None:
    source = _PROBES["computation-named-like-a-statespace-builtin"].source.decode()
    assert torch.as_tensor(loads(source).run("use", 3.0).value).item() == 6.0


def test_parameters_locals_and_local_functions_shadow_the_builtins() -> None:
    source = _PROBES["parameters-and-locals-named-like-statespace-builtins"]
    program = loads(source.source.decode())
    # kalman_update_factor = 6, kalman_predict_factor(6) = 6 * 0.5.
    value = program.run("use", 0.5, (1.0, 2.0, 3.0)).value
    assert torch.as_tensor(value).item() == 3.0


def test_the_kalman_calls_compute_one_step_of_the_filter() -> None:
    program = loads(_PROBES["kalman-calls"].source.decode())
    m = torch.tensor([0.2, -0.1], dtype=torch.float64)
    p = torch.tensor([[1.0, 0.2], [0.2, 0.5]], dtype=torch.float64)
    f = torch.tensor([[0.9, 0.1], [0.0, 0.8]], dtype=torch.float64)
    c = torch.tensor([0.1, 0.0], dtype=torch.float64)
    q = 0.3 * torch.eye(2, dtype=torch.float64)
    h = torch.tensor([[1.0, 0.5]], dtype=torch.float64)
    d = torch.tensor([0.2], dtype=torch.float64)
    r = torch.tensor([[0.4]], dtype=torch.float64)
    y = torch.tensor([0.7], dtype=torch.float64)
    mean, covariance = f @ m + c, f @ p @ f.T + q
    expected = D.Normal(
        (h @ mean + d)[0], (h @ covariance @ h.T + r)[0, 0].sqrt()
    ).log_prob(y[0])

    def host(value: torch.Tensor) -> float | tuple:
        return float(value) if value.dim() == 0 else tuple(host(row) for row in value)

    value = program.run(
        "use", *(host(item) for item in (m, p, f, c, q, y, h, d, r))
    ).value
    assert float(torch.as_tensor(value)) == pytest.approx(float(expected), abs=1e-12)


def test_the_gaussian_chain_scores_the_kalman_log_likelihood() -> None:
    probe = _PROBES["gaussian-marginalized-chain"].source
    program = loads(
        compose_migration(release.TARGET_REVISION, "HEAD")(probe).decode()
    )
    ys = torch.tensor([[1.0, -0.5], [0.3, 0.2], [-0.4, 0.9]], dtype=torch.float64)
    q = 0.7
    mean, variance, total = 0.0 * ys[0], torch.zeros(2, dtype=torch.float64), 0.0
    for y in ys:
        mean, variance = 0.5 * mean, 0.25 * variance + q * q
        total += float(D.Normal(mean, (variance + 1.0).sqrt()).log_prob(y).sum())
        gain = variance / (variance + 1.0)
        mean, variance = mean + gain * (y - mean), (1.0 - gain) * variance
    prior = float(
        D.HalfNormal(torch.tensor(1.0, dtype=torch.float64)).log_prob(
            torch.tensor(q, dtype=torch.float64)
        )
    )
    run = program.run(
        "ssm",
        data={"obs": tuple(tuple(row.tolist()) for row in ys)},
        sites={"q": q},
        seed=0,
    )
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(prior + total, abs=1e-10)
