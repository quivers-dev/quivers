"""A literal mass vector off the simplex is written as v0.97.0 normalized it."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations import v0_98_0_to_v0_99_0 as current
from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.cli.migrations._features import (
    IdentityProbe,
    apply_edits,
    migrate_unit_with,
)
from quivers.cli.migrations._unit import CheckedFile, FileContext, MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.simplex_literals import (
    FEATURE,
    normalized_literals,
)
from quivers.dsl import loads
from quivers.qiec import sample_program
from quivers.testing import run_module

LET = """define mass() : Real !{{}} =
    return exp(weight_value(log_prob(Categorical(probs=[{entries}]), 0)))

test "the mass at 0" [numbers=float64] =
    expect mass() == 0.5 within 1e-12
"""
DRAW = """object Trial : FinSet 1

program p : Trial -> Trial
    let c <- sample Categorical(probs=[{entries}])
    let z = 1
    return z
"""


def _refusing(text: str, path: Path, code: str = "qiec-simplex") -> CheckedFile:
    """The check refusing the file at its ``probs=`` argument."""
    offset = text.index("probs=")
    line = text.count("\n", 0, offset) + 1
    column = offset - (text.rfind("\n", 0, offset) + 1)
    return CheckedFile(
        observations=(),
        failure=f"{path.name}:{line}:{column}: [{code}] the masses sum to 2",
        failure_code=code,
        failure_file=str(path),
        failure_line=line,
        failure_column=column,
    )


def _normalized(path: Path, text: str, checked: CheckedFile | None = None) -> str:
    """Run the row once over a file whose check is given."""
    path.write_text(text, encoding="utf-8")
    source = text.encode("utf-8")
    unit = MigrationUnit.of(((str(path), source),))
    unit.reads[str(path)] = checked or _refusing(text, path)
    view = SchemaView(parse_validated_source("HEAD", source), source)
    edits = normalized_literals(view, FileContext(unit=unit, path=str(path), notes=[]))
    return apply_edits(source, edits).decode("utf-8")


def test_a_let_vector_becomes_the_vector_v0_97_0_normalized_it_to(
    tmp_path: Path,
) -> None:
    """v0.97.0 scored ``[1/4, 1/8, 1/8]`` at 0 as 1/2 (exact and float64)."""
    path = tmp_path / "mass.qvr"
    text = LET.format(entries="1.0 / 4.0, 1.0 / 8.0, 1.0 / 8.0")
    migrated = _normalized(path, text)
    assert migrated == LET.format(entries="0.5, 0.25, 0.25")
    path.write_text(migrated, encoding="utf-8")
    report = run_module(path, roots=(tmp_path,))
    assert report.error == ""
    assert [item.status for item in report.results] == ["passed"]


def test_a_share_without_a_decimal_is_written_as_a_quotient(tmp_path: Path) -> None:
    migrated = _normalized(tmp_path / "mass.qvr", LET.format(entries="1.0, 2.0"))
    assert migrated == LET.format(entries="1.0 / 3.0, 2.0 / 3.0")


def test_literal_arithmetic_is_read_exactly(tmp_path: Path) -> None:
    migrated = _normalized(
        tmp_path / "mass.qvr", LET.format(entries="(1.0 + 1.0) * 0.5, -(1.0) + 4.0")
    )
    assert migrated == LET.format(entries="0.25, 0.75")


def test_a_draw_vector_becomes_decimals(tmp_path: Path) -> None:
    migrated = _normalized(tmp_path / "draw.qvr", DRAW.format(entries="1, 3"))
    assert migrated == DRAW.format(entries="0.25, 0.75")


def test_a_draw_share_without_a_decimal_uses_the_new_expression_syntax(
    tmp_path: Path,
) -> None:
    assert _normalized(
        tmp_path / "draw.qvr", DRAW.format(entries="1, 1, 1")
    ) == DRAW.format(entries="1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0")


def test_an_entry_that_is_not_literal_is_refused(tmp_path: Path) -> None:
    text = LET.format(entries="1.0, half()")
    with pytest.raises(MigrationError) as caught:
        _normalized(tmp_path / "mass.qvr", text)
    message = str(caught.value)
    assert message.startswith("line 2, column ")
    assert "entry 2 is not" in message


@pytest.mark.parametrize("entries", ["1.0, -0.5", "0.0, 0.0"])
def test_a_vector_that_normalizes_to_no_distribution_is_refused(
    tmp_path: Path, entries: str
) -> None:
    with pytest.raises(MigrationError, match="no distribution"):
        _normalized(tmp_path / "mass.qvr", LET.format(entries=entries))


@pytest.mark.parametrize(
    "text,expected",
    [
        (LET.format(entries="1.0, 1.0"), LET.format(entries="0.5, 0.5")),
        (
            LET.format(entries="1.0 / 2.0, 1.0 / 2.0"),
            LET.format(entries="1.0 / 2.0, 1.0 / 2.0"),
        ),
        (LET.format(entries="1.0 / 4.0, 1.0 / 4.0"), LET.format(entries="0.5, 0.5")),
        (
            DRAW.format(entries="1, 3"),
            DRAW.format(entries="0.25, 0.75"),
        ),
    ],
)
def test_the_hop_normalizes_without_a_synthetic_refusal(
    text: str, expected: str
) -> None:
    actual = hop.migrate(text.encode())
    assert actual == expected.encode()
    assert hop.migrate(actual) == actual


def test_each_row_of_a_mass_matrix_is_normalized_independently(tmp_path: Path) -> None:
    text = LET.format(entries="[1.0, 3.0], [0.5, 0.5]")
    assert _normalized(tmp_path / "matrix.qvr", text) == LET.format(
        entries="[0.25, 0.75], [0.5, 0.5]"
    )


@pytest.mark.parametrize("argument", ["logits=[1.0, 1.0]", "probs=[1.0, half()]"])
def test_no_rewrite_for_logits_or_open_expressions(
    tmp_path: Path, argument: str
) -> None:
    path = tmp_path / "mass.qvr"
    text = LET.format(entries="1.0, 1.0").replace("probs=[1.0, 1.0]", argument)
    assert _normalized(path, text, CheckedFile(observations=())) == text


@pytest.mark.parametrize("probe", FEATURE.probes, ids=lambda probe: probe.name)
def test_a_vector_on_the_simplex_migrates_unchanged(
    tmp_path: Path, probe: IdentityProbe
) -> None:
    path = tmp_path / "mass.qvr"
    path.write_bytes(probe.source)
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), probe.source),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    assert result.files[0].source == probe.source


def test_the_row_declares_its_meaning_change() -> None:
    assert FEATURE.semantic
    assert not FEATURE.keywords


WEIGHTS = """object Row : FinSet 4
object Class : FinSet 2
object Out : Real 1

program mixture : Row -> Out
    let pa : Class <- sample HalfNormal(scale=1.0)
    let pb : Class <- sample HalfNormal(scale=1.0)
    marginalize a : Class <- Categorical(probs=pa)
        marginalize b : Class <- Categorical(probs=pb)
            observe y : Row <- Normal(loc=pa[a] + pb[b], scale=1.0)
    return pa
export mixture
"""


def test_normalization_stays_at_the_class_draw(tmp_path: Path) -> None:
    path = tmp_path / "mix.qvr"
    checked = CheckedFile(observations=())
    normalized = _normalized(path, WEIGHTS, checked)
    assert normalized == WEIGHTS.replace("probs=pa", "probs=normalize(pa)").replace(
        "probs=pb", "probs=normalize(pb)"
    )
    assert _normalized(path, normalized, checked) == normalized


def test_a_gather_of_weights_is_normalized_along_the_class_axis(tmp_path: Path) -> None:
    source = """object Row : FinSet 5
object Kind : FinSet 3
object Class : FinSet 4
object Out : Real 4
program predict : Row -> Out
    let e : Kind <- sample Normal(loc=0.0, scale=1.0)
    let table = factor k : Kind, c : Class in sigmoid(e[k] + real(c))
    let probs = table[idx]
    observe y : Row <- Categorical(probs=probs)
    return table
export predict
"""
    path = tmp_path / "predict.qvr"
    path.write_text(source)
    result = hop.migrate_unit(MigrationUnit.of(((str(path), source.encode()),)))
    assert result.files[0].source.decode() == source.replace(
        "probs=probs", "probs=normalize(probs)"
    )

    module = loads(result.files[0].source.decode()).qiec
    assert module is not None
    effects = torch.tensor([-1.0, 0.25, 2.0], dtype=torch.double)
    indices, labels = torch.tensor([0, 1, 2, 1, 0]), torch.tensor([1, 2, 3, 0, 3])
    run = sample_program(
        module, "predict", data={"idx": indices, "y": labels}, sites={"e": effects}
    )
    table = torch.sigmoid(effects[:, None] + torch.arange(4))
    prior = torch.distributions.Normal(0.0, 1.0).log_prob(effects).sum()
    observed = torch.distributions.Categorical(probs=table[indices])
    torch.testing.assert_close(torch.as_tensor(run.value), table)
    torch.testing.assert_close(
        torch.as_tensor(run.log_joint), prior + observed.log_prob(labels).sum()
    )


def test_a_draw_from_the_simplex_is_left_alone(tmp_path: Path) -> None:
    text = WEIGHTS.replace("HalfNormal(scale=1.0)", "Dirichlet(concentration=1.0)")
    assert _normalized(tmp_path / "mix.qvr", text, CheckedFile(observations=())) == text


def test_weights_are_scored_once_and_returned_unnormalized(tmp_path: Path) -> None:
    source = """object Row : FinSet 3
object Class : FinSet 2
object Out : Real 1
program mixture : Row -> Out
    let pa : Class <- sample HalfNormal(scale=1.0)
    marginalize a : Class <- Categorical(probs=pa)
        observe y : Row <- Normal(loc=pa[a], scale=1.0)
    return pa
export mixture
"""
    path = tmp_path / "mix.qvr"
    path.write_text(source)
    result = hop.migrate_unit(MigrationUnit.of(((str(path), source.encode()),)))
    module = loads(result.files[0].source.decode()).qiec
    assert module is not None
    weights = torch.tensor([1.0, 2.0], dtype=torch.float64)
    y = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64)
    run = sample_program(module, "mixture", data={"y": y}, sites={"pa": weights})
    torch.testing.assert_close(torch.as_tensor(run.value), weights)
    prior = (
        torch.distributions.HalfNormal(weights.new_tensor(1.0)).log_prob(weights).sum()
    )
    scores = torch.distributions.Normal(weights, 1.0).log_prob(y[:, None])
    expected = prior + torch.logsumexp(
        scores.sum(0) + (weights / weights.sum()).log(), 0
    )
    torch.testing.assert_close(torch.as_tensor(run.log_joint), expected)


FORWARDED = """import std.weights as Weights

object Trial : FinSet 1

program respond(cells : Real[Fin 2], bin : Fin 2) : Trial -> Trial
    let position = int(bin)
    observe bin <- Categorical(probs=cells)
    return position

define weighed(cells : Real[Fin 2], bin : Int) : Int * LogWeight !{} =
    handle score with Weights.weigh[Int] in
        respond(cells, from_int[Fin 2](bin))

define weight(i : Int) : Real !{} =
    return real(i) * 0.25

define mass(bin : Int) : Real !{} =
    let cells <- traverse([1, 2], i -> weight(i))
    let run <- weighed(cells, bin)
    return exp(weight_value(run[1])) * sum(cells)
"""


def test_traversed_weights_are_normalized_only_at_the_forwarding_call() -> None:
    """The score uses the conditional mass, and the multiplier keeps the total."""
    migrated = hop.migrate(FORWARDED.encode())
    assert migrated.decode() == FORWARDED.replace(
        "weighed(cells, bin)", "weighed(normalize(cells), bin)"
    )
    assert hop.migrate(migrated) == migrated
    scored = loads(current.migrate(migrated).decode())
    for index, expected in enumerate((0.25, 0.5)):
        assert float(scored.run("mass", index).value) == pytest.approx(expected)


@pytest.mark.parametrize(
    "replacement",
    [
        "    let cells = [-1.0, -2.0]",
        "    let cells = [0.0, 0.0]",
        "    let cells = [0.25, 0.75]",
    ],
)
def test_a_forwarding_call_does_not_reinterpret_a_literal(
    tmp_path: Path, replacement: str
) -> None:
    text = FORWARDED.replace(
        "    let cells <- traverse([1, 2], i -> weight(i))", replacement
    )
    assert (
        _normalized(tmp_path / "forward.qvr", text, CheckedFile(observations=()))
        == text
    )


@pytest.mark.parametrize(
    "before, after",
    [
        (
            "    let position = int(bin)",
            "    let total = sum(cells)\n    let position = int(bin)",
        ),
        ("    handle score", "    let total = sum(cells)\n    handle score"),
        ("    let run <-", "    let cells = [0.25, 0.75]\n    let run <-"),
        ("Categorical(probs=cells)", "Categorical(logits=cells)"),
    ],
)
def test_forwarding_stops_at_a_second_use_shadowing_or_a_different_parameter(
    tmp_path: Path, before: str, after: str
) -> None:
    text = FORWARDED.replace(before, after)
    assert (
        _normalized(tmp_path / "forward.qvr", text, CheckedFile(observations=()))
        == text
    )
