"""Released theories, views and models beside signatures migrate unchanged."""

from __future__ import annotations

from quivers.cli.migrations import compose_migration
from quivers.cli.migrations.v0_97_0_to_v0_98_0.theory_signatures import FEATURE
from quivers.dsl import loads


def test_released_theories_and_models_keep_their_source_and_load() -> None:
    (probe,) = FEATURE.probes
    migrated = compose_migration("v0.97.0", "HEAD")(probe.source)
    assert migrated == probe.source
    module = loads(migrated.decode("utf-8")).qiec
    assert module is not None
