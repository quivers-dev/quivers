"""A library name the hop writes must name the library's declaration."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Feature, migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit

BEST = """\
define best(v : Real[Fin 3]) : Int !{} =
    return argmax(v)
"""

OWN_INT = (
    """\
define int(x : Int) : Int !{} =
    return x + 1

"""
    + BEST
)


def _migrate(
    path: Path, text: str, features: tuple[Feature, ...] = hop.FEATURES
) -> str:
    path.write_text(text, encoding="utf-8")
    unit = MigrationUnit.of(((str(path), path.read_bytes()),))
    result = migrate_unit_with(
        features, unit, source_revision="v0.97.0", target_revision="HEAD"
    )
    return result.files[0].source.decode("utf-8")


def test_a_written_int_names_the_library_conversion(tmp_path: Path) -> None:
    assert _migrate(tmp_path / "best.qvr", BEST) == BEST.replace(
        "argmax(v)", "int(argmax(v))"
    )


def test_a_written_int_the_unit_declares_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "own.qvr"
    with pytest.raises(MigrationError) as caught:
        _migrate(path, OWN_INT)
    message = str(caught.value)
    assert (
        "line 5, column 12: the hop writes `int` for the library's `int`, and here "
        f"`int` names the unit's own declaration in {path} instead; rename that "
        "declaration and every use of it first"
    ) in message


def test_without_the_emitted_names_the_capture_would_pass(tmp_path: Path) -> None:
    """The check reads `Feature.emits`, and nothing else refuses the capture."""
    stripped = tuple(feature.with_(emits=()) for feature in hop.FEATURES)
    migrated = _migrate(tmp_path / "own.qvr", OWN_INT, stripped)
    assert migrated == OWN_INT.replace("argmax(v)", "int(argmax(v))")


def test_the_hop_declares_what_it_writes() -> None:
    emits = {feature.name: feature.emits for feature in hop.FEATURES if feature.emits}
    assert emits == {
        "fin_binder_positions": ("int",),
        "fin_selections": ("int",),
        "kernel_draw_readings": ("int", "from_int"),
        "kron_products": ("reindex_axis",),
        "lkj_cholesky": ("LKJCholesky",),
        "order_statistic_positions": ("int",),
        "positional_concats": ("reindex_axis",),
        "positional_flattens": ("reindex_axis",),
        "simplex_literals": ("normalize",),
    }


def test_a_written_normalization_cannot_call_a_local_function(tmp_path: Path) -> None:
    text = """object Row : FinSet 3
object Class : FinSet 2
object Out : Real 1
define normalize(x : Real[Fin 2]) : Real[Fin 2] !{} =
    return x
program mixture : Row -> Out
    let pa : Class <- sample HalfNormal(scale=1.0)
    marginalize a : Class <- Categorical(probs=pa)
        observe y : Row <- Normal(loc=pa[a], scale=1.0)
    return pa
export mixture
"""
    with pytest.raises(MigrationError, match="the hop writes .normalize."):
        _migrate(tmp_path / "capture.qvr", text)
