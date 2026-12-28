"""An object or a symbol named ``Complex`` is refused where it is used."""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut
from tests.cli._release_0_98_support import feature


@pytest.mark.parametrize(
    "cut", feature("complex_spaces").cuts, ids=lambda cut: cut.name
)
def test_an_object_named_complex_is_refused_where_it_is_used(cut: Cut) -> None:
    with pytest.raises(MigrationError) as caught:
        hop.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}:" in message
    assert cut.replacement in message
