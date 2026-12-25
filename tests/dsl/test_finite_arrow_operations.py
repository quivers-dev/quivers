"""Structural operations on evaluated local arrows use checked finite factors."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from runpy import run_path

import pytest
import torch
import torch.distributions as distributions

from quivers.continuous.programs import MonadicProgram
from quivers.core._util import EPS
from quivers.core.algebras import PRODUCT_FUZZY, REAL
from quivers.dsl import loads, lower_qvr_to_qiec, parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.effects.checked_program import CheckedProgram
from quivers.qiec import invoke_entry
from quivers.qiec.program_runtime import program_entry
from quivers.transpile import transpile


_STRUCTURAL = """\
composition RULE [level=algebra]

object A : FinSet 2
object B : FinSet 3
object C : FinSet 4
object D : FinSet 2
object AB : A * B
object AC : A * C
object Three : Real 3
object Four : Real 4
object Six : Real 6
object Fans : Real 32

export program arrows(p : Mor[A, A], f : Mor[B, C], g : Mor[B, D], h : Mor[AC, B], packed : Mor[AB, AC]) : A -> Three * Three * Four * Four * Six * Fans
    let forward = p @ f >> h
    let reverse = h << p @ f
    let diagonal = (p @ f).trace(A)
    let named_diagonal = packed.trace(A)
    let transposed = (p @ f).dagger
    let joined = fan(f, g, f.dagger.dagger)
    return (forward, reverse, diagonal, named_diagonal, transposed, joined)
"""


_SAMPLED = """\
composition RULE [level=algebra]

object Row : FinSet 2
object Col : FinSet 3
object Pair : FinSet 4
object Out : Real 1

export program model : Pair -> Out
    let f : Row <- sample PRIOR [over=Col, iid_over=Row]
    let g : Row <- sample PRIOR [over=Col, iid_over=Row]
    let together = fan(f.dagger.dagger, g, f)
    let eta = together[row_idx, col_idx]
    observe y : Pair <- Bernoulli(PARAMETER=eta)
    return eta
"""


def _nested_tensor(value: torch.Tensor) -> tuple[tuple[float, ...], ...]:
    return tuple(map(tuple, value.detach().tolist()))


def _emitted_model(source: str, artifact: Path) -> Callable[..., object]:
    artifact.write_bytes(transpile(parse(source), target="pyro"))
    return run_path(str(artifact))["model"]


@pytest.mark.parametrize("rule", ("real", "product_fuzzy"))
def test_product_arrows_keep_nominal_factors_and_flat_arguments(
    rule: str, tmp_path: Path
) -> None:
    source = _STRUCTURAL.replace("RULE", rule)
    source = module_to_source(parse(source))
    rng = torch.Generator().manual_seed(41)
    parameters = {
        name: torch.rand(shape, generator=rng, dtype=torch.float64, requires_grad=True)
        for name, shape in {
            "p": (2, 2),
            "f": (3, 4),
            "g": (3, 2),
            "h": (8, 3),
            "packed": (6, 8),
        }.items()
    }
    p, f, g, h, packed = parameters.values()
    with torch.no_grad():
        packed[0, 0] = 0.0
        packed[1, 1] = 1.0
        packed[2, 2] = 1.0 - EPS
    algebra = REAL if rule == "real" else PRODUCT_FUZZY
    product = torch.kron(p, f)
    composition = algebra.compose(product, h, 1)
    diagonal = algebra.join(product.reshape(2, 3, 2, 4).diagonal(dim1=0, dim2=2), -1)
    packed_trace = algebra.join(packed.reshape(2, 3, 2, 4).diagonal(dim1=0, dim2=2), -1)
    fan = (f[:, :, None, None] * g[:, None, :, None] * f[:, None, None, :]).reshape(
        3, 32
    )
    expected = (composition, composition, diagonal, packed_trace, product.T, fan)

    result = loads(source).run(
        "arrows",
        data={name: _nested_tensor(value) for name, value in parameters.items()},
    )
    assert isinstance(result.value, tuple)
    torch.testing.assert_close(
        tuple(torch.as_tensor(item, dtype=torch.float64) for item in result.value),
        expected,
    )
    model = _emitted_model(source, tmp_path / "structural_arrows.py")
    actual = model(**parameters)
    assert isinstance(actual, tuple)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(
            torch.stack(tuple(item.sum() for item in actual)).sum(),
            tuple(parameters.values()),
        ),
        torch.autograd.grad(
            torch.stack(tuple(item.sum() for item in expected)).sum(),
            tuple(parameters.values()),
        ),
    )


@pytest.mark.parametrize("rule", ("real", "product_fuzzy"))
@pytest.mark.parametrize("runtime", ("quivers", "pyro"))
def test_sampled_arrow_operations_share_draws_and_gradients(
    rule: str, runtime: str, tmp_path: Path
) -> None:
    fuzzy = rule == "product_fuzzy"
    source = (
        _SAMPLED.replace("RULE", rule)
        .replace(
            "PRIOR",
            "Beta(concentration1=2.0, concentration0=2.0)"
            if fuzzy
            else "Normal(loc=0.0, scale=1.0)",
        )
        .replace("PARAMETER", "probs" if fuzzy else "logits")
    )
    f = torch.tensor(
        [[0.4, 0.3, 0.2], [0.1, 0.5, 0.6]], dtype=torch.float64, requires_grad=True
    )
    g = torch.tensor(
        [[0.5, 0.2, 0.7], [0.3, 0.4, 0.2]], dtype=torch.float64, requires_grad=True
    )
    i = torch.tensor([0, 1, 1, 0])
    j = torch.tensor([13, 5, 21, 25])
    y = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float64)
    eta = (f[:, :, None, None] * g[:, None, :, None] * f[:, None, None, :]).reshape(
        2, 27
    )[i, j]
    if fuzzy:
        prior = distributions.Beta(f.new_tensor(2.0), f.new_tensor(2.0))
        likelihood = distributions.Bernoulli(probs=eta)
    else:
        prior = distributions.Normal(f.new_tensor(0.0), f.new_tensor(1.0))
        likelihood = distributions.Bernoulli(logits=eta)
    expected = (
        prior.log_prob(f).sum() + prior.log_prob(g).sum() + likelihood.log_prob(y).sum()
    )
    if runtime == "quivers":
        program = loads(source)
        assert program.qiec is not None
        assert [site.name for site in program_entry(program.qiec, "model").sites] == [
            "f",
            "g",
            "y",
        ]
        out = program.run(
            "model",
            data={
                "row_idx": tuple(i.tolist()),
                "col_idx": tuple(j.tolist()),
                "y": tuple(y.bool().tolist()),
            },
            sites={"f": _nested_tensor(f), "g": _nested_tensor(g)},
        )
        torch.testing.assert_close(torch.as_tensor(out.value, dtype=torch.float64), eta)
        assert out.log_joint == pytest.approx(expected.detach().item(), abs=1e-8)
        morphism = program.morphism
        assert isinstance(morphism, CheckedProgram)
        actual = morphism.log_joint(
            torch.zeros(1, 1), {"row_idx": i, "col_idx": j, "y": y, "f": f, "g": g}
        ).sum()
    else:
        pyro = pytest.importorskip("pyro")
        from pyro.poutine.util import site_is_subsample

        model = _emitted_model(source, tmp_path / "sampled_arrows.py")
        conditioned = pyro.poutine.condition(model, data={"f": f, "g": g})
        trace = pyro.poutine.trace(conditioned).get_trace(row_idx=i, col_idx=j, y=y)
        assert [
            name
            for name, node in trace.nodes.items()
            if node["type"] == "sample" and not site_is_subsample(node)
        ] == ["f", "g", "y"]
        torch.testing.assert_close(trace.nodes["_RETURN"]["value"], eta)
        actual = trace.log_prob_sum()
    torch.testing.assert_close(
        actual.to(expected.dtype), expected, atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        torch.autograd.grad(actual, (f, g)), torch.autograd.grad(expected, (f, g))
    )


@pytest.mark.parametrize(
    ("before", "after", "diagnostic"),
    (
        ("object AC : A * C", "object AC : C * A", "one from 'AC'"),
        ("(p @ f).trace(A)", "(p @ f).trace(D)", "'D' as the first factor"),
        ("fan(f, g, f.dagger.dagger)", "fan(f, p)", "needs one domain"),
        ("(p @ f).trace(A)", "p.trace(A)", "first factor of both product endpoints"),
        ("(p @ f).trace(A)", "(p @ f).trace(A, B)", "takes one finite object name"),
    ),
)
def test_structural_arrows_reject_invalid_nominal_shapes(
    before: str, after: str, diagnostic: str
) -> None:
    source = _STRUCTURAL.replace("RULE", "real").replace(before, after)
    with pytest.raises(QiecDiagnosticError, match=diagnostic) as error:
        loads(source)
    assert error.value.code == "qiec-arrow"


def test_arrow_spellings_preserve_record_fields_and_bound_functions() -> None:
    source = """\
import helpers as H

export define values() : Real !{} =
    let r = {dagger = 2.0, trace = 3.0, fan = 4.0}
    let a <- H.fan(r.dagger)
    let b <- H.trace(r.trace)
    return a + b + r.fan

object A : FinSet 1
object Out : Real 1

export program uses_local : A -> Out
    let fan = x -> x + 1.0
    let answer = fan(1.5)
    return answer
"""
    helper = """\
export define fan(x : Real) : Real !{} =
    return x * 2.0

export define trace(x : Real) : Real !{} =
    return x * 3.0
"""
    program = loads(source, modules={"helpers": helper})
    assert program.qiec is not None
    assert invoke_entry(program.qiec, "values", ()).value == 17.0
    assert program.run("uses_local").value == 2.5


@pytest.mark.parametrize("operator", ("edge.dagger", "loop.trace(A)"))
def test_dagger_and_trace_require_an_algebra(operator: str) -> None:
    source = f"""\
composition material_impl [level=magmoid]
object A : FinSet 2
object B : FinSet 3
object AB : A * B
object Out : Real 1
export program view(edge : Mor[A, B], loop : Mor[AB, AB]) : A -> Out
    let answer = {operator}
    return answer
"""
    with pytest.raises(
        QiecDiagnosticError, match="requires an algebra-level composition rule"
    ) as error:
        loads(source)
    assert error.value.code == "qiec-arrow"
    assert error.value.line == 7


def test_flat_product_requires_fixed_factor_extents() -> None:
    source = """\
composition real [level=algebra]
object A : FinSet _
object B : FinSet _
object C : FinSet 2
object D : FinSet 3
object Input : FinSet 1
object Output : Real 1
export program view(f : Mor[A, C], g : Mor[B, D]) : Input -> Output
    let answer = f @ g
    return answer
"""
    data = {"f": ((0.1, 0.2),) * 3, "g": ((0.2, 0.3, 0.4),) * 4}
    with pytest.raises(
        QiecDiagnosticError, match="needs fixed factor extents"
    ) as error:
        lower_qvr_to_qiec(parse(source))
    assert error.value.code == "qiec-arrow"
    assert error.value.line == 9

    # A transpose introduces no product of extents, so inference can still
    # specialize both declarations from the two existing table parameters.
    dagger = source.replace("f @ g", "f.dagger")
    program = loads(dagger, data=data)
    result = program.run("view", data=data)
    torch.testing.assert_close(
        torch.as_tensor(result.value, dtype=torch.float64),
        torch.tensor(data["f"], dtype=torch.float64).T,
    )


def test_repeated_trace_factor_selects_the_first_occurrence() -> None:
    source = """\
composition real [level=algebra]
object A : FinSet 2
object AA : A * A
object Out : Real 1
export program view(table : Mor[AA, AA]) : A -> Out
    let traced = table.trace(A)
    return traced
"""
    table = torch.arange(16, dtype=torch.float64).reshape(4, 4)
    result = loads(source).run("view", data={"table": _nested_tensor(table)})
    expected = table[:2, :2] + table[2:, 2:]
    torch.testing.assert_close(
        torch.as_tensor(result.value, dtype=table.dtype), expected
    )


def test_tensor_trace_without_an_object_keeps_its_native_meaning() -> None:
    source = """\
composition real [level=algebra]
object A : FinSet 2
object Out : Real 1
export program scalar : A -> Out
    let f : A <- sample Normal(loc=0.0, scale=1.0) [over=A, iid_over=A]
    let total = f.trace()
    return total
"""
    program = loads(source)
    assert program.qiec is not None
    assert any(entry.name == "scalar" for entry in program.qiec.entries)
    morphism = program.morphism
    assert isinstance(morphism, MonadicProgram)
    value = morphism.rsample(
        torch.zeros(1, 1), observations={"f": torch.tensor([[1.0, 2.0], [3.0, 4.0]])}
    )
    torch.testing.assert_close(value, torch.tensor(5.0))


@pytest.mark.parametrize(("rows", "columns"), ((2, 3), (3, 2)))
def test_tensor_trace_keeps_rectangular_diagonals_on_checked_and_emitted_paths(
    rows: int, columns: int, tmp_path: Path
) -> None:
    source = f"""\
object Input : FinSet 1
object Out : Real 1
export program scalar(matrix : Real[Fin {rows}, Fin {columns}]) : Input -> Out
    let total = matrix.trace()
    return total
"""
    matrix = torch.arange(rows * columns, dtype=torch.float64).reshape(rows, columns)
    program = loads(source)
    result = program.run("scalar", data={"matrix": _nested_tensor(matrix)})
    torch.testing.assert_close(
        torch.as_tensor(result.value, dtype=matrix.dtype), matrix.trace()
    )

    model = _emitted_model(source, tmp_path / "matrix_trace.py")
    torch.testing.assert_close(model(matrix=matrix), matrix.trace())


@pytest.mark.parametrize(("rows", "columns"), ((2, 3), (3, 2)))
def test_tensor_trace_resolves_both_open_extents_from_data(
    rows: int, columns: int
) -> None:
    source = """\
object Input : FinSet 1
object Rows : FinSet _
object Columns : FinSet _
object Out : Real 1
export program scalar(matrix : Real[Fin Rows, Fin Columns]) : Input -> Out
    let total = matrix.trace()
    return total
"""
    module = lower_qvr_to_qiec(parse(source))
    matrix = torch.arange(rows * columns, dtype=torch.float64).reshape(rows, columns)
    result = invoke_entry(module, "scalar", data={"matrix": _nested_tensor(matrix)})
    torch.testing.assert_close(result.value, matrix.trace())


def test_tensor_trace_refuses_a_vector_at_its_call() -> None:
    source = """\
object Input : FinSet 1
object Out : Real 1
export program scalar(vector : Real[Fin 2]) : Input -> Out
    let total = vector.trace()
    return total
"""
    with pytest.raises(
        QiecDiagnosticError, match="trace.* requires a rank-two"
    ) as error:
        loads(source)
    assert error.value.code == "qiec-primitive"
    assert error.value.line == 4
