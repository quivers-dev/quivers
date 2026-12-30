"""A compiled program reads data whose elements are records.

The compiled runtime holds a record as the product of its fields in label
order (a record of one field as that field) and a tensor of records as the
list of its items, so a fit can ``traverse`` a tensor of records with a
plain ``define`` and index it, as the checked program does.
"""

from __future__ import annotations

import json

import pytest
import torch
import torch.distributions as D

from quivers.cli import main
from quivers.continuous.programs import MonadicProgram
from quivers.modeling import Model
from quivers.qiec.execution import ExecutionFailure

SOURCE = """record Rec {x : Real, w : Real}

object Row : FinSet _
object Out : Real 1

define scored(r : Rec, mu : Real) : Real !{} =
    return r.w * (r.x - mu) * (r.x - mu)

program fit(recs : Rec[Fin Row]) : Row -> Out
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let ss <- traverse(recs, r -> scored(r, mu))
    let total = fold(ss, 0.0, acc -> s -> acc + s)
    score likelihood = -0.5 * total
    return mu
export fit
"""

RECS = [{"x": 1.0, "w": 1.0}, {"x": 2.0, "w": 0.5}, {"x": 0.5, "w": 2.0}]


def _joint(mu: torch.Tensor, recs: list[dict[str, float]]) -> torch.Tensor:
    # The value is computed in double precision and compared at that of `mu`.
    # Python numbers in host data carry no precision: the floating tensors
    # given to the run fix it, and here `mu` is the only one.
    location = mu.to(torch.float64)
    total = sum(r["w"] * (r["x"] - location) ** 2 for r in recs)
    prior = D.Normal(location.new_zeros(()), location.new_ones(())).log_prob(location)
    return (prior - 0.5 * total).to(mu.dtype)


def test_a_fit_traverses_a_tensor_of_records_with_a_define() -> None:
    bound = Model(SOURCE).bind({"recs": RECS})
    assert isinstance(bound.program, MonadicProgram)
    mu = torch.tensor([0.25], requires_grad=True)
    actual = bound.trace({"mu": mu}).log_joint
    # the program scores its records, so its trace has a joint
    assert actual is not None
    expected = _joint(mu, RECS)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), mu)[0],
        torch.autograd.grad(expected.sum(), mu)[0],
    )


def test_a_fit_indexes_a_two_dimensional_tensor_of_records() -> None:
    """A fit picks one replicate's row of records by index and traverses it."""
    source = SOURCE.replace(
        "program fit(recs : Rec[Fin Row]) : Row -> Out",
        "program fit(draws : Rec[Fin 3, Fin Row], replicate : Int) : Row -> Out",
    ).replace(
        "    let ss <- traverse(recs, r -> scored(r, mu))",
        "    let recs = draws[replicate]\n    let ss <- traverse(recs, r -> scored(r, mu))",
    )
    rows = [
        [{"x": r["x"] + shift, "w": r["w"]} for r in RECS] for shift in (0.0, 1.0, 2.0)
    ]
    bound = Model(source).bind({"draws": rows, "replicate": 1})
    assert isinstance(bound.program, MonadicProgram)
    mu = torch.tensor([0.25], requires_grad=True)
    actual = bound.trace({"mu": mu}).log_joint
    assert actual is not None
    expected = _joint(mu, rows[1])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), mu)[0],
        torch.autograd.grad(expected.sum(), mu)[0],
    )


def test_nested_and_one_field_records_read_in_label_order() -> None:
    # the fields are declared out of label order, and `at` is a record of
    # one field, held as that field
    source = SOURCE.replace(
        "record Rec {x : Real, w : Real}",
        "record Pos {x : Real}\nrecord Rec {w : Real, at : Pos}",
    ).replace("(r.x - mu) * (r.x - mu)", "(r.at.x - mu) * (r.at.x - mu)")
    nested = [{"w": r["w"], "at": {"x": r["x"]}} for r in RECS]
    bound = Model(source).bind({"recs": nested})
    assert isinstance(bound.program, MonadicProgram)
    mu = torch.tensor([-0.5])
    actual = bound.trace({"mu": mu}).log_joint
    assert actual is not None
    torch.testing.assert_close(actual, _joint(mu, RECS))


@pytest.mark.parametrize(
    ("record", "detail"),
    [({"x": 2.0}, "missing w"), ({"x": 2.0, "w": 0.5, "v": 1.0}, "unknown v")],
)
def test_a_record_datum_must_have_exactly_its_fields(record, detail) -> None:
    with pytest.raises(ExecutionFailure) as refusal:
        Model(SOURCE).bind({"recs": [RECS[0], record, RECS[2]]})
    assert refusal.value.diagnostic.code == "qiec-run-argument"
    message = refusal.value.diagnostic.message
    assert "parameter 'recs' of program 'fit'" in message
    assert "$recs[1] does not read as {w : Real, x : Real}" in message
    assert message.endswith(detail)


def test_an_experiment_fits_a_tensor_of_records(tmp_path, capsys) -> None:
    source = SOURCE + (
        "\nexperiment fitted\n"
        "    program fit\n"
        '    data recs <- "recs.json"\n'
        "    infer svi(steps = 20, draws = 20)\n"
        "    seed 1\n"
    )
    (tmp_path / ".qvr").mkdir()
    (tmp_path / "recs.json").write_text(json.dumps(RECS))
    module = tmp_path / "model.qvr"
    module.write_text(source, encoding="utf-8")
    assert main(["experiment", "run", f"{module}:fitted", "--json"]) == 0
    record = json.loads(capsys.readouterr().out)["points"][0]["record"]
    assert "mu" in json.dumps(record["outputs"])
