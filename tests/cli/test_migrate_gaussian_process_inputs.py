"""The Gaussian-process feature of the open release hop.

An inline draw that names its locations and a ``~ GP`` morphism over real
locations keep their bytes and parse trees; a ``~ GP`` morphism over a
finite grid, which the two machines read differently at the released
revision, is refused at its declaration with the inline draw to write.
"""

from __future__ import annotations

import pytest
import torch

from quivers.cli.migrations import v0_89_0_to_v0_90_0 as release
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import (
    Cut,
    IdentityProbe,
    RewriteExample,
    tree_signature,
)
from quivers.dsl import loads
from quivers.qiec import RuntimeDistribution

from tests.cli._chain_support import at_head
from tests.cli._migration_support import parse_at

_FEATURE = next(
    feature for feature in release.FEATURES if feature.name == "gaussian_process_inputs"
)
_PROBES = {probe.name: probe for probe in _FEATURE.probes}


@pytest.mark.parametrize("probe", _FEATURE.probes, ids=lambda item: item.name)
def test_every_probe_keeps_its_bytes_and_tree(probe: IdentityProbe) -> None:
    before = parse_at(release.SOURCE_REVISION, probe.source)
    after = parse_at(release.TARGET_REVISION, probe.source)
    assert tree_signature(before, probe.renamed_kinds) == tree_signature(after)
    assert release.migrate(probe.source) == probe.source


@pytest.mark.parametrize("cut", _FEATURE.cuts, ids=lambda item: item.name)
def test_a_grid_morphism_is_refused_with_the_inline_draw(cut: Cut) -> None:
    with pytest.raises(MigrationError) as raised:
        release.migrate(cut.source)
    message = str(raised.value)
    assert message.startswith(f"line {cut.line}, column {cut.column}:")
    assert cut.replacement in message


def test_a_grid_morphism_over_an_object_of_a_list_is_refused() -> None:
    source = b"""object Idx, Other : FinSet 4
object Obs : Real 1
morphism gp_kernel : Other -> Obs [role=kernel] ~ GP
"""
    with pytest.raises(MigrationError, match=r"line 3, column 1:.*\[over=Other\]"):
        release.migrate(source)


def test_a_morphism_of_another_family_over_a_grid_keeps_its_bytes() -> None:
    source = b"""object Idx : FinSet 4
object Obs : Real 1
morphism k : Idx -> Obs [role=kernel] ~ Normal
"""
    assert release.migrate(source) == source


def test_the_inline_probe_draws_its_named_locations() -> None:
    program = loads(at_head(_PROBES["inline-draw-at-named-inputs"].source))
    inputs = ((0.0, 1.0), (0.5, -0.2), (1.5, 0.4))
    values = (0.3, 0.8, -0.4)
    reference = program.run("model", data={"x": inputs}, sites={"f": values})
    assert reference.log_joint is not None
    assert torch.isfinite(torch.as_tensor(reference.log_joint))


@pytest.mark.parametrize("example", _FEATURE.rewrites, ids=lambda item: item.name)
def test_a_materialized_gp_retains_its_covariance_and_source_trivia(
    example: RewriteExample,
) -> None:
    migrated = release.migrate(example.source)
    assert migrated == example.expected
    law = loads(migrated).run("law").value
    assert isinstance(law, RuntimeDistribution)
    mean = torch.tensor([0.1, -0.4], dtype=torch.float64)
    covariance = torch.tensor([[1.0, 0.2], [0.2, 2.0]], dtype=torch.float64)
    points = torch.tensor(
        [[0.0, 0.0], [1.25, -0.4], [-0.125, 0.75]], dtype=torch.float64
    )
    reference = torch.distributions.MultivariateNormal(
        mean, covariance_matrix=covariance
    )
    actual = torch.tensor(
        [float(law.log_prob(point)) for point in points], dtype=points.dtype
    )
    torch.testing.assert_close(
        actual, reference.log_prob(points), rtol=1e-12, atol=1e-12
    )


def test_qualified_laws_and_explicit_computations_keep_their_names() -> None:
    source = b"""import example.laws as Law
define local() : Sampleable[Real] !{} =
    return Law.GP(mean=0.0, kernel=1.0)

define GP(mean : Real, kernel : Real) : Real !{} =
    return mean + kernel

define caller() : Real !{} =
    GP(2.0, 3.0)
"""
    assert release.migrate(source) == source


@pytest.mark.parametrize(
    "imports",
    [b"import example.laws as Law\nopen Law (GP)\n", b"import example.laws (GP)\n"],
    ids=["open", "import"],
)
def test_a_family_brought_into_scope_keeps_its_name(imports: bytes) -> None:
    source = (
        imports
        + b"""define local() : Sampleable[Real] !{} =
    return GP(mean=0.0, kernel=1.0)
"""
    )
    assert release.migrate(source) == source


def test_the_replacement_cannot_capture_a_source_name() -> None:
    source = b"""import example.laws as Law
open Law (MultivariateNormal)
define local() : Sampleable[Real[Fin 2]] !{} =
    return GP(mean=[0.0, 0.0], kernel=[[1.0, 0.0], [0.0, 1.0]])
"""
    with pytest.raises(
        MigrationError, match="replacement would resolve to a source name"
    ):
        release.migrate(source)
