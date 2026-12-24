"""Local finite arrows use checked endpoints and the selected algebra."""

from __future__ import annotations

from pathlib import Path
from runpy import run_path

import pytest
import torch
import torch.distributions as distributions

from quivers.core.algebras import PRODUCT_FUZZY
from quivers.dsl import loads, parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.effects.checked_program import CheckedProgram
from quivers.qiec.program_runtime import program_entry
from quivers.transpile import transpile


_MODEL = """\
composition ALGEBRA [level=algebra]

object Inventory : FinSet 4
object Latent : FinSet 2
object Vowel : FinSet 3
object Cell : FinSet 4
object Val : Real 1

program model : Cell -> Val
    let u : Inventory <- sample PRIOR [over=Latent, iid_over=Inventory]
    let v : Latent <- sample PRIOR [over=Vowel, iid_over=Latent]
    let matrix = u >> v
    let reversed = v << u
    let eta = (matrix[inventory_idx, vowel_idx] + reversed[inventory_idx, vowel_idx]) / 2.0
    observe x : Cell <- Bernoulli(PARAMETER=eta)
    return eta

export model
"""

_DETERMINISTIC = """\
composition product_fuzzy [level=algebra]

object A : FinSet 2
object B : FinSet 2
object C : FinSet 2
object D : FinSet 2
object Input : FinSet 1
object Table : Real 2

define middle_table(values : Real[Fin 2, Fin 2]) : Real[Fin 2, Fin 2] !{} =
    return values

program matrices(a : Mor[A, B], c : Mor[C, D]) : Input -> Table * Table
    let b <- middle_table([[0.15, 0.35], [0.72, 0.6]])
    let b_arrow = (b : Mor[B, C])
    let b_alias = b_arrow
    let left = a >> b_alias >> c
    let right = a >> (b_alias >> c)
    return (left, right)

export matrices
"""


@pytest.mark.parametrize("algebra", ("real", "product_fuzzy"))
@pytest.mark.parametrize("runtime", ("quivers", "pyro"))
def test_sampled_composition_preserves_density_and_gradients(
    algebra: str, runtime: str, tmp_path: Path
) -> None:
    fuzzy = algebra == "product_fuzzy"
    source = (
        _MODEL.replace("ALGEBRA", algebra)
        .replace(
            "PRIOR",
            "Beta(concentration1=2.0, concentration0=2.0)"
            if fuzzy
            else "Normal(loc=0.0, scale=1.0)",
        )
        .replace("PARAMETER", "probs" if fuzzy else "logits")
    )
    u = torch.tensor(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]],
        dtype=torch.float64,
        requires_grad=True,
    )
    v = torch.tensor(
        [[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]], dtype=torch.float64, requires_grad=True
    )
    i = torch.tensor([0, 1, 2, 3])
    j = torch.tensor([2, 1, 0, 2])
    y = torch.tensor([0.0, 1.0, 1.0, 0.0], dtype=torch.float64)
    if fuzzy:
        value = 1.0 - (1.0 - u[:, :, None] * v[None, :, :]).prod(dim=1)
        prior = distributions.Beta(u.new_tensor(2.0), u.new_tensor(2.0))
        likelihood = distributions.Bernoulli(probs=value[i, j])
    else:
        value = u @ v
        prior = distributions.Normal(u.new_tensor(0.0), u.new_tensor(1.0))
        likelihood = distributions.Bernoulli(logits=value[i, j])
    expected = (
        prior.log_prob(u).sum() + prior.log_prob(v).sum() + likelihood.log_prob(y).sum()
    )
    if runtime == "pyro":
        pyro = pytest.importorskip("pyro")
        from pyro.poutine.util import site_is_subsample

        artifact = tmp_path / "sampled_arrows.py"
        artifact.write_bytes(transpile(parse(source), target="pyro"))
        model = run_path(str(artifact))["model"]
        conditioned = pyro.poutine.condition(model, data={"u": u, "v": v})
        trace = pyro.poutine.trace(conditioned).get_trace(
            inventory_idx=i, vowel_idx=j, x=y
        )
        assert [
            name
            for name, node in trace.nodes.items()
            if node["type"] == "sample" and not site_is_subsample(node)
        ] == ["u", "v", "x"]
        torch.testing.assert_close(trace.nodes["_RETURN"]["value"], value[i, j])
        actual = trace.log_prob_sum()
    else:
        program = loads(source)
        assert program.qiec is not None
        assert [site.name for site in program_entry(program.qiec, "model").sites] == [
            "u",
            "v",
            "x",
        ]
        result = program.run(
            "model",
            data={
                "inventory_idx": tuple(i.tolist()),
                "vowel_idx": tuple(j.tolist()),
                "x": tuple(y.bool().tolist()),
            },
            sites={
                "u": tuple(map(tuple, u.detach().tolist())),
                "v": tuple(map(tuple, v.detach().tolist())),
            },
        )
        assert result.log_joint == pytest.approx(expected.detach().item(), abs=1e-8)
        torch.testing.assert_close(
            torch.as_tensor(result.value, dtype=torch.float64), value[i, j]
        )
        morphism = program.morphism
        assert isinstance(morphism, CheckedProgram)
        actual = morphism.log_joint(
            torch.zeros(1, 1, dtype=torch.float64),
            {"u": u, "v": v, "inventory_idx": i, "vowel_idx": j, "x": y},
        ).sum()
    torch.testing.assert_close(
        actual.to(expected.dtype), expected, atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        torch.autograd.grad(actual, (u, v)), torch.autograd.grad(expected, (u, v))
    )


def test_computed_tables_keep_nominal_endpoints_and_brackets(tmp_path: Path) -> None:
    a = torch.tensor([[0.95, 0.1], [0.4, 0.6]], dtype=torch.float64)
    b = torch.tensor([[0.15, 0.35], [0.72, 0.6]], dtype=torch.float64)
    c = torch.tensor([[0.55, 0.85], [0.55, 0.25]], dtype=torch.float64)
    left = PRODUCT_FUZZY.compose(PRODUCT_FUZZY.compose(a, b, 1), c, 1)
    right = PRODUCT_FUZZY.compose(a, PRODUCT_FUZZY.compose(b, c, 1), 1)
    assert not torch.allclose(left, right)
    source = module_to_source(parse(_DETERMINISTIC))
    program = loads(source)
    result = program.run(
        "matrices",
        data={"a": tuple(map(tuple, a.tolist())), "c": tuple(map(tuple, c.tolist()))},
    )
    assert isinstance(result.value, tuple)
    torch.testing.assert_close(
        tuple(torch.as_tensor(item, dtype=torch.float64) for item in result.value),
        (left, right),
    )
    # Deterministic Pyro output needs only Torch. This runs the emitted
    # contraction and comparison against the same algebra.
    artifact = tmp_path / "finite_arrows.py"
    artifact.write_bytes(transpile(parse(source), target="pyro"))
    model = run_path(str(artifact))["model"]
    torch.testing.assert_close(tuple(model(a, c)), (left, right))


def test_sampled_endomorphism_keeps_both_positions_of_one_object() -> None:
    source = """\
composition real [level=algebra]

object A : FinSet 2
object B : FinSet 2
object Output : Real 1

program square(v : Mor[A, B]) : A -> Output
    let u : A <- sample Normal(loc=0.0, scale=1.0) [over=A, iid_over=A]
    let uv = u >> v
    return uv

export square
"""
    u = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
    v = torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.float64)
    result = loads(source).run(
        "square",
        data={"v": tuple(map(tuple, v.tolist()))},
        sites={"u": tuple(map(tuple, u.tolist()))},
    )
    torch.testing.assert_close(torch.as_tensor(result.value, dtype=u.dtype), u @ v)


@pytest.mark.parametrize(
    ("replacement", "message"),
    (
        ("(b : Mor[A, C])", "into 'B' with one from 'A'"),
        ("(b : Mor[A, D])", "into 'B' with one from 'A'"),
        ("b", "finite arrow composition needs oriented operands"),
    ),
)
def test_local_arrow_composition_rejects_unproved_shared_identity(
    replacement: str, message: str
) -> None:
    source = _DETERMINISTIC.replace("(b : Mor[B, C])", replacement)
    with pytest.raises(QiecDiagnosticError, match=message) as error:
        loads(source)
    assert error.value.code == "qiec-arrow"


def test_explicit_orientation_cannot_relabel_an_oriented_operand() -> None:
    source = _DETERMINISTIC.replace(
        "let b_alias = b_arrow", "let b_alias = (b_arrow : Mor[C, B])"
    )
    with pytest.raises(
        QiecDiagnosticError, match="cannot change a finite arrow's endpoints"
    ):
        loads(source)


def test_composition_uses_the_active_algebra_in_an_import_and_the_root() -> None:
    declaration = """\
object A : FinSet 2
object B : FinSet 2
object C : FinSet 2
object Output : Real 1

export program combine(u : Mor[A, B], v : Mor[B, C]) : A -> Output
    let result = u >> v
    return result
"""
    library = "composition real [level=algebra]\n" + declaration
    root = "import arrows.library as Lib\ncomposition product_fuzzy [level=algebra]\n"
    program = loads(root + declaration, modules={"arrows.library": library})
    u = torch.tensor([[0.3, 0.4], [0.9, 0.5]], dtype=torch.float64)
    v = torch.tensor([[0.7, 0.4], [0.8, 0.2]], dtype=torch.float64)
    data = {"u": tuple(map(tuple, u.tolist())), "v": tuple(map(tuple, v.tolist()))}
    imported = program.run("arrows.library:combine", data=data).value
    local = program.run("combine", data=data).value
    torch.testing.assert_close(torch.as_tensor(imported, dtype=u.dtype), u @ v)
    torch.testing.assert_close(
        torch.as_tensor(local, dtype=u.dtype), PRODUCT_FUZZY.compose(u, v, 1)
    )


def test_local_arrows_refuse_an_algebra_with_no_checked_lowering() -> None:
    source = _DETERMINISTIC.replace("composition product_fuzzy", "composition godel")
    with pytest.raises(
        QiecDiagnosticError, match="no checked lowering for composition rule 'godel'"
    ) as error:
        loads(source)
    assert error.value.code == "qiec-arrow"


def test_authored_mor_family_retains_its_meaning() -> None:
    source = """\
family Mor[A : Type, B : Type] : Type
    constructor witness : Mor[A, B]

object A : FinSet 1
object Output : Real 1

export program constant(irrelevant : Mor[Real, Bool]) : A -> Output
    let answer = 0.5
    return answer
"""
    program = loads(source)
    assert not isinstance(program.morphism, CheckedProgram)
    assert program.qiec is not None
    assert any(family.name == "Mor" for family in program.qiec.families)
