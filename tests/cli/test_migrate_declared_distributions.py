"""The hop keeps every declared distribution the released revision accepted."""

from __future__ import annotations

import math

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.cli.migrations.v0_97_0_to_v0_98_0.declared_distributions import FEATURE
from quivers.dsl import lower_flat_to_qiec
from quivers.dsl.modules import interpret_source
from quivers.qiec.program_runtime import run_program
from tests.cli._chain_support import at_head
from tests.cli._migration_support import parse_at

HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_a_released_declaration_keeps_its_source(probe: IdentityProbe) -> None:
    """Migrate declarations unchanged, with one tree at both revisions.

    Parameters
    ----------
    probe
        The released source.
    """
    assert hop.migrate(probe.source) == probe.source
    stop = probe.source.index(b"program score")
    released, working = (
        {
            entry
            for entry in tree_signature(parse_at(revision, probe.source))
            if entry[5] < stop
        }
        for revision in (hop.SOURCE_REVISION, hop.TARGET_REVISION)
    )
    assert released
    assert released == working


def test_a_released_declaration_keeps_its_density() -> None:
    """Score the probe's program by the densities it writes out."""
    module = lower_flat_to_qiec(
        interpret_source(at_head(FEATURE.probes[0].source)),
        module_name="probe",
        file_path="probe.qvr",
    )
    y, x = [1.5, -0.25, 4.0], [0.5, 0.0]
    run = run_program(module, "score", data={"y": y, "x": x}, sites={"mu": 0.3})
    expected = -0.5 * 0.3**2 - HALF_LOG_TWO_PI - (0.5**2 + 1.0**2)
    expected += sum(
        -0.5 * ((v - 0.3) / 2.0) ** 2 - math.log(2.0) - HALF_LOG_TWO_PI for v in y
    )
    assert float(run.log_joint) == pytest.approx(expected, rel=1e-12)
