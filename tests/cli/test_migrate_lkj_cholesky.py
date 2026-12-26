"""Only uses of the retired LKJ factor law acquire its new name."""

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations import v0_98_0_to_v0_99_0 as current
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.lkj_cholesky import FEATURE
from quivers.dsl import loads


def test_a_dynamic_concentration_still_draws_a_factor(tmp_path: Path) -> None:
    rewrite = FEATURE.rewrites[0]
    path = tmp_path / "draw.qvr"
    path.write_bytes(rewrite.source)
    result = hop.migrate_unit(MigrationUnit.of(((str(path), rewrite.source),)))
    assert result.files[0].source == rewrite.expected
    (note,) = result.notes
    assert (note.line, note.column) == (4, 27)
    assert "Regenerate" in note.message
    assert hop.migrate(rewrite.expected) == rewrite.expected
    checked = loads(current.migrate(rewrite.expected).decode()).qiec
    assert checked is not None
    assert checked.entries[0].sites[-1].family == "LKJCholesky"


@pytest.mark.parametrize(
    "occurrence",
    [
        "morphism corr : Dim -> Dim ~ LKJCorrelationFactor",
        "morphism corr : Dim -> Dim ~ LKJCorrelationFactor(concentration=2.0)",
        "program p : Dim -> Dim\n    observe y : Dim <- LKJCorrelationFactor(concentration=2.0)\n    return y",
        "define density(y : Real[Fin 3, Fin 3]) : LogWeight !{} =\n    return log_prob(LKJCorrelationFactor(concentration=2.0), y)",
    ],
)
def test_only_the_family_token_changes(occurrence: str) -> None:
    header = "# LKJCorrelationFactor\nobject Dim : " + (
        "Real 3\n" if occurrence.startswith("morphism") else "FinSet 3\n"
    )
    text = header + occurrence + "\n"
    assert (
        hop.migrate(text.encode()).decode()
        == header + occurrence.replace("LKJCorrelationFactor", "LKJCholesky") + "\n"
    )


def test_the_name_of_a_morphism_is_preserved() -> None:
    text = FEATURE.probes[0].source
    assert hop.migrate(text) == text


def test_the_replacement_cannot_refer_to_a_morphism() -> None:
    text = FEATURE.rewrites[0].source.replace(
        b"program p", b"morphism LKJCholesky : Dim -> Dim ~ Categorical\nprogram p"
    )
    with pytest.raises(MigrationError, match="the hop writes .LKJCholesky."):
        hop.migrate(text)
