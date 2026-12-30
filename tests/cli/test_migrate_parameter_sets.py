"""A written argument outside its parameter's set is refused at the argument."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Feature, migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.parameter_sets import FEATURE

_CHANGE = (
    "a written argument must now lie in its parameter's set, and v0.97.0 left "
    "one outside it to each consumer"
)
_REMEDY = "write an argument for which the family has a law"


def _migrate(path: Path, source: bytes, features: tuple[Feature, ...]) -> bytes:
    path.write_bytes(source)
    unit = MigrationUnit.of(((str(path), source),))
    result = migrate_unit_with(
        features, unit, source_revision="v0.97.0", target_revision="HEAD"
    )
    return result.files[0].source


def _drawn(law: str) -> bytes:
    return (
        "object One : FinSet 1\n\nprogram seen : One -> Real 1\n"
        f"    let y <- sample {law}\n    return y\n\nexport seen\n"
    ).encode()


def _scored(law: str) -> bytes:
    return (
        f"define mass() : Real !{{}} =\n    return weight_value(log_prob({law}, 0.5))\n"
    ).encode()


@pytest.mark.parametrize(
    ("source", "argument"),
    [
        (_drawn("Normal(loc=0.0, scale=0.0)"), "scale=0.0"),
        (_drawn("Normal(scale=-1.0, loc=0.0)"), "scale=-1.0"),
        (_drawn("Bernoulli(probs=1.5)"), "probs=1.5"),
        (_drawn("Uniform(low=1.0, high=0.0)"), "high=0.0"),
        (_scored("Normal(scale=-1.0, loc=0.0)"), "scale=-1.0"),
    ],
)
def test_the_file_is_refused_at_the_argument(
    source: bytes, argument: str, tmp_path: Path
) -> None:
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "m.qvr", source, hop.FEATURES)
    lines = source.decode().splitlines()
    line = next(number for number, text in enumerate(lines) if argument in text)
    column = lines[line].index(argument) + 1
    message = str(caught.value)
    assert f"line {line + 1}, column {column}: {_CHANGE}: " in message
    assert message.endswith(f"; {_REMEDY}")


def test_without_the_row_the_refusal_does_not_name_the_change(tmp_path: Path) -> None:
    others = tuple(item for item in hop.FEATURES if item.name != FEATURE.name)
    source = _drawn("Normal(loc=0.0, scale=0.0)")
    try:
        _migrate(tmp_path / "m.qvr", source, others)
    except MigrationError as error:
        assert _CHANGE not in str(error)


def test_a_file_of_members_is_unchanged(tmp_path: Path) -> None:
    source = _drawn("Normal(loc=0.0, scale=1.0)")
    assert _migrate(tmp_path / "m.qvr", source, hop.FEATURES) == source
