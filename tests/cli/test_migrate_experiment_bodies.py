"""The hop refuses an experiment in the body of a module or a signature."""

from __future__ import annotations

import pytest

from quivers.cli.migrations import compose_migration
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut
from quivers.cli.migrations.v0_97_0_to_v0_98_0.experiment_bodies import FEATURE
from quivers.dsl import loads
from quivers.dsl.parser import ParseError


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=lambda cut: cut.name)
def test_an_experiment_in_a_body_is_refused_at_it(cut: Cut) -> None:
    with pytest.raises(MigrationError) as caught:
        compose_migration("v0.97.0", "HEAD")(cut.source)
    owner = cut.name.rpartition("-")[2]
    assert str(caught.value) == (
        f"line {cut.line}, column {cut.column}: experiment 'prior' is declared in "
        f"the body of a {owner}, where it was read and never run, and is now "
        "refused; declare it at the top level of the file, naming what it reads "
        "from there, or remove it"
    )
    # The compiler refuses the same source, so the hop refuses nothing it reads.
    with pytest.raises(ParseError, match="an experiment is declared at the top level"):
        loads(cut.source.decode("utf-8"))


def test_an_experiment_in_a_nested_module_is_refused() -> None:
    (cut, _) = FEATURE.cuts
    head, body = cut.source.split(b"module Runs\n")
    nested = b"module Outer\n" + b"".join(
        b"    " + line for line in (b"module Runs\n" + body).splitlines(keepends=True)
    )
    with pytest.raises(MigrationError, match=r"line 13, column 9: experiment 'prior'"):
        compose_migration("v0.97.0", "HEAD")(head + nested)


def test_an_experiment_at_the_top_level_keeps_its_source_and_loads() -> None:
    (probe,) = FEATURE.probes
    migrated = compose_migration("v0.97.0", "HEAD")(probe.source)
    assert migrated == probe.source
    loads(migrated.decode("utf-8"))
