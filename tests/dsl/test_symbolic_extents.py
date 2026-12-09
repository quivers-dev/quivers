"""Collection forms over an extent that is an index term.

``traverse``, ``fold``, ``map``, ``logsumexp_over``, and ``length`` take a
tensor whose leading extent is a static binder (``[n : Nat]``) or comes
from an open finite object (``object Row : FinSet _``). The body is checked
once at a symbolic index and the reference machine runs a loop, so the
checked term does not grow with the data: the tests compare the answers
with the literal forms, count the calls in the checked term, bind 10 and
10,000 rows to one module, and check what is refused.
"""

from __future__ import annotations

import pytest
import torch

from quivers.cli import main
from quivers.dsl import loads
from quivers.qiec.content_hash import module_hashes
from quivers.qiec.entries import invoke_entry
from quivers.qiec.module import _children
from quivers.qiec.serialization import dumps
from quivers.qiec.terms import Call, IndexFold, Traverse
from quivers.transpile.qiec_ir import outcome_capability_diagnostics

GENERIC = """define double(x : Real) : Real !{} =
    return x + x

export define doubled[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    let ys <- traverse(xs, x -> double(x))
    return ys

export define total[n : Nat](xs : Real[Fin n]) : Real !{} =
    let ys <- traverse(xs, x -> double(x))
    return fold(ys, 0.0, acc -> y -> acc + y * acc + y)

export define count[n : Nat](xs : Real[Fin n]) : Int !{} =
    return length(xs)

export define soft[n : Nat](xs : Real[Fin n]) : Real !{} =
    return logsumexp_over(xs, x -> 2.0 * x)

export define squares[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    return map(xs, x -> x * x)

export define rows[n : Nat](xs : Real[Fin n, Fin 2]) : Real[Fin n, Fin 2] !{} =
    let ys <- traverse(xs, row -> pair(row))
    return ys

define pair(row : Real[Fin 2]) : Real[Fin 2] !{} =
    return [row[1], row[0]]

export define three() : Real * Int * Real !{} =
    let t <- total[3]([1.0, 2.0, 3.0])
    let c <- count[3]([1.0, 2.0, 3.0])
    let s <- soft[3]([1.0, 2.0, 3.0])
    return (t, c, s)

export define none(xs : Real[Fin 0]) : Real[Fin 0] !{} =
    let ys <- doubled[0](xs)
    return ys

export define literal() : Real * Int * Real !{} =
    let ys <- traverse([1.0, 2.0, 3.0], x -> double(x))
    let t = fold(ys, 0.0, acc -> y -> acc + y * acc + y)
    let s = logsumexp_over([1.0, 2.0, 3.0], x -> 2.0 * x)
    return (t, length([1.0, 2.0, 3.0]), s)
"""


def _nodes(term: object, kind: type) -> int:
    pending = [term]
    found = 0
    while pending:
        node = pending.pop()
        if isinstance(node, kind):
            found += 1
        pending.extend(_children(node))
    return found


def _computation(module, name: str):
    return next(item for item in module.computations if item.name == name)


@pytest.fixture(scope="module")
def generic():
    return loads(GENERIC).qiec


def test_the_symbolic_forms_answer_as_the_literal_forms(generic):
    symbolic = invoke_entry(generic, "three", ()).value
    literal = invoke_entry(generic, "literal", ()).value
    assert len(symbolic) == len(literal) == 3
    for found, expected in zip(symbolic, literal, strict=True):
        assert float(found) == pytest.approx(float(expected), rel=1e-12)
    assert int(symbolic[1]) == 3
    empty = torch.zeros(0, dtype=torch.float64)
    assert invoke_entry(generic, "none", (empty,)).value.shape == (0,)


@pytest.mark.parametrize("count", [1, 4, 25])
def test_a_traversal_runs_its_body_at_every_index_in_order(generic, count):
    values = torch.arange(count, dtype=torch.float64) - 3.5
    doubled = invoke_entry(
        generic, "doubled", (values,), static_arguments=(f"n={count}",)
    ).value
    assert torch.equal(doubled, 2.0 * values)
    squares = invoke_entry(
        generic, "squares", (values,), static_arguments=(f"n={count}",)
    ).value
    assert torch.equal(squares, values * values)
    matrix = torch.stack([values, -values], dim=1)
    swapped = invoke_entry(
        generic, "rows", (matrix,), static_arguments=(f"n={count}",)
    ).value
    assert torch.equal(swapped, torch.stack([-values, values], dim=1))
    total = invoke_entry(generic, "total", (values,), static_arguments=(f"n={count}",))
    expected = 0.0
    for value in (2.0 * values).tolist():
        expected = expected + value * expected + value
    assert float(total.value) == pytest.approx(expected, rel=1e-12)


def test_the_checked_body_is_one_call_whatever_the_extent(generic):
    doubled = _computation(generic, "doubled")
    assert _nodes(doubled.body, Traverse) == 1
    assert _nodes(doubled.body, Call) == 1
    total = _computation(generic, "total")
    assert _nodes(total.body, IndexFold) == 1
    # a literal extent keeps its unrolled form: one call per item, no loop
    literal = _computation(generic, "literal")
    assert _nodes(literal.body, Traverse) == 0
    assert _nodes(literal.body, IndexFold) == 0
    assert _nodes(literal.body, Call) == 3


_PROGRAM = """object Row : FinSet ROWS
object Out : Real 1

define double(x : Real) : Real !{} =
    return x + x

define doubled[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    let ys <- traverse(xs, x -> double(x))
    return ys

export program fit(x : Real[Fin Row], y : Real[Fin Row]) : Row -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let d <- doubled(x)
    let mu = b * d
    observe y : Row <- Normal(loc=mu, scale=1.0)
    return b
"""


def test_a_module_bound_to_10_or_10000_rows_has_one_checked_traversal():
    modules = {
        rows: loads(_PROGRAM.replace("ROWS", str(rows))).qiec for rows in (10, 10_000)
    }
    hashes = {
        rows: module_hashes(module).declaration("computation", "doubled").hash
        for rows, module in modules.items()
    }
    # the data-generic computation is the same term at both sizes
    assert hashes[10] == hashes[10_000]
    sizes = {rows: len(dumps(module)) for rows, module in modules.items()}
    # the bound modules differ only in the digits of the extent they record
    assert abs(sizes[10_000] - sizes[10]) < 200


def test_qvr_runs_a_data_generic_program_on_its_data(tmp_path, capsys):
    module = tmp_path / "rows.qvr"
    module.write_text(_PROGRAM.replace("ROWS", "_"), encoding="utf-8")
    assert main(["check", str(module)]) == 0
    data = ["--data", "x=[1.0, 2.0, 3.0]", "--data", "y=[2.0, 4.1, 6.0]"]
    assert main(["run", str(module), "fit", *data, "--seed", "1"]) == 0
    assert "fit = " in capsys.readouterr().out
    generic = tmp_path / "generic.qvr"
    generic.write_text(GENERIC, encoding="utf-8")
    capsys.readouterr()
    arguments = ["run", "--static", "n=3", str(generic), "doubled", "[1.0, 2.0, 3.0]"]
    assert main(arguments) == 0
    assert "doubled = [2.0, 4.0, 6.0]" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            "    let ys <- traverse(xs, x -> double(x))\n"
            "    return fold(ys, 0, acc -> y -> y)\n",
            "fold over a symbolic extent keeps one accumulator type; the initial "
            "value is Int and a step gives Real",
        ),
    ],
)
def test_a_symbolic_form_that_cannot_be_checked_once_is_refused(body, message):
    source = (
        "define double(x : Real) : Real !{} =\n    return x + x\n\n"
        "export define f[n : Nat](xs : Real[Fin n]) : Real !{} =\n" + body
    )
    with pytest.raises(Exception) as error:
        _ = loads(source).qiec
    assert message in str(error.value)
    assert "qiec-primitive" in str(error.value)


@pytest.mark.parametrize("target", ["stan", "pyro", "numpyro", "pymc", "turing"])
def test_targets_refuse_a_symbolic_traversal_by_capability(generic, target):
    refused = {
        item.computation
        for item in outcome_capability_diagnostics(generic, target)
        if item.feature == "symbolic-traverse"
    }
    assert {"doubled", "total", "rows", "three", "none"} <= refused
    assert "literal" not in refused


def test_qvr_transpile_names_the_capability(tmp_path, capsys):
    module = tmp_path / "generic.qvr"
    module.write_text(GENERIC, encoding="utf-8")
    assert main(["transpile", str(module), "--to", "stan"]) != 0
    captured = capsys.readouterr()
    assert "requires the `symbolic-traverse` QIEC capability" in (
        captured.out + captured.err
    )


_BODY_TRAVERSAL = """object Row : FinSet ROWS
object Out : Real 1

define double(x : Real) : Real !{} =
    return x + x

export program fit(x : Real[Fin Row], y : Real[Fin Row]) : Row -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let d <- traverse(x, v -> double(v))
    let mu = b * d
    observe y : Row <- Normal(loc=mu, scale=1.0)
    return b
"""


def _rows(count: int) -> dict[str, torch.Tensor]:
    x = torch.linspace(0.0, 1.0, count, dtype=torch.float64)
    return {"x": x, "y": 2.0 * x + 0.1}


def test_binding_data_specializes_the_checked_program_without_unrolling():
    # a traversal written in the program body over an open object stays
    # one loop when data fix the object's size: the checked module is
    # specialized by substitution, not elaborated again at the size
    source = _BODY_TRAVERSAL.replace("ROWS", "_")
    sizes = {}
    for count in (10, 300):
        module = loads(source, data=_rows(count)).qiec
        fit = _computation(module, "fit")
        assert _nodes(fit.body, Traverse) == 1
        assert fit.telescope == ()
        sizes[count] = len(dumps(module))
    assert abs(sizes[300] - sizes[10]) < 200
    # the literal size elaborates the traversal item by item
    literal = loads(_BODY_TRAVERSAL.replace("ROWS", "10")).qiec
    assert _nodes(_computation(literal, "fit").body, Traverse) == 0


def test_a_fit_of_an_open_program_answers_as_its_literal_form():
    from quivers.modeling import Model, VariationalMethod

    draws = []
    for rows in ("_", "10"):
        fitted = Model(_BODY_TRAVERSAL.replace("ROWS", rows)).fit(
            _rows(10), method=VariationalMethod(num_steps=10, seed=3)
        )
        torch.manual_seed(0)
        draws.append(dict(fitted.draws(num_samples=4))["b"])
    assert torch.equal(draws[0], draws[1])
