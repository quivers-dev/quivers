"""``reindex_axis[U](x)`` moves an axis to the type ``U`` of the same size.

A tensor kernel declares which of its options its static arguments fill,
and a call writes them in brackets as axes are written in a tensor type:
``reindex_axis[U](x, axis=k)`` fills ``to`` with the dimension of ``U``, so
the result axis is ``U`` itself, named for an enumerated type or a sum and
positional for ``Fin e``. It converts between a flat sum and a nested one,
keeping every entry, and between a join and the positional axis the size
sum counts, which is how a positional use of ``concat`` is written. The
sizes must have one normal form. The kernel is chosen by the catalogue
declaring it, so a constructor, computation or local of the same name is
a collision the call refuses. In a program's let, the call is lowered from
its checked form, as every kernel given options is, and the compiled
runtime runs it on the operand's entries unchanged.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from quivers.cli.check import check_file
from quivers.dsl import Compiler, load, loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.inference import trace
from quivers.qiec.content_hash import alpha_hash
from quivers.qiec.module import QiecModule
from quivers.qiec.terms import QiecModel, TensorKernel
from quivers.testing import run_module

_REINDEX = """\
object Sigma : {a, b}
object Tau : {c}

define three(x : Real[Sigma], y : Real[Tau], z : Real[Bool]) : Real[Sigma + Tau + Bool] !{} =
    return concat(x, y, z)

define nested(x : Real[Sigma], y : Real[Tau], z : Real[Bool]) : Real[(Sigma + Tau) + Bool] !{} =
    return concat(concat(x, y), z)

define flattened(v : Real[(Sigma + Tau) + Bool]) : Real[Sigma + Tau + Bool] !{} =
    return reindex_axis[Sigma + Tau + Bool](v)

define nesting(v : Real[Sigma + Tau + Bool]) : Real[(Sigma + Tau) + Bool] !{} =
    return reindex_axis[(Sigma + Tau) + Bool](v)

define named(v : Real[Fin 3]) : Real[Sigma + Tau] !{} =
    return reindex_axis[Sigma + Tau](v)

define released(a : Real[Fin 2], b : Real[Fin 3]) : Real[Fin 5] !{} =
    return reindex_axis[Fin 5](concat(a, b))

define released_at[A : Nat, B : Nat](a : Real[Fin A], b : Real[Fin B]) : Real[Fin nat_add(A, B)] !{} =
    return reindex_axis[Fin nat_add(A, B)](concat(a, b))

define released_rows(a : Real[Fin 2, Fin 1], b : Real[Fin 2, Fin 2]) : Real[Fin 2, Fin 3] !{} =
    return reindex_axis[Fin 3](concat(a, b, axis=1), axis=1)

define round_trip() : Real[Sigma + Tau + Bool] !{} =
    let v <- three([1.0, 2.0], [3.0], [4.0, 5.0])
    let n <- nesting(v)
    let f <- flattened(n)
    return f

define nested_three() : Real[(Sigma + Tau) + Bool] !{} =
    let v <- three([1.0, 2.0], [3.0], [4.0, 5.0])
    let n <- nesting(v)
    return n

define back_trip() : Real[(Sigma + Tau) + Bool] !{} =
    let v <- nested([1.0, 2.0], [3.0], [4.0, 5.0])
    let f <- flattened(v)
    let n <- nesting(f)
    return n

test "flat to nested and back keeps every entry in order" =
    expect round_trip() == [1.0, 2.0, 3.0, 4.0, 5.0] exactly

test "nested to flat and back keeps every entry in order" =
    expect back_trip() == [1.0, 2.0, 3.0, 4.0, 5.0] exactly

test "a flat sum nests position by position" =
    expect nested_three() == [1.0, 2.0, 3.0, 4.0, 5.0] exactly

test "a positional concat is the join moved to the size sum" =
    expect released([1.0, 2.0], [3.0, 4.0, 5.0]) == [1.0, 2.0, 3.0, 4.0, 5.0] exactly

test "a positional concat at static extents" =
    expect released_at[2, 1]([1.0, 2.0], [3.0]) == [1.0, 2.0, 3.0] exactly

test "a positional concat along an inner axis" =
    expect released_rows([[1.0], [4.0]], [[2.0, 3.0], [5.0, 6.0]]) == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] exactly
"""

_TESTS = 6
"""The number of ``test`` blocks in ``_REINDEX``."""


def _module(source: str) -> QiecModule:
    """The checked core of a module.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    QiecModule
        Its checked QIEC module.
    """
    compiler = Compiler(parse(source), module_name="reindex")
    compiler.compile()
    module = compiler.qiec_module
    assert isinstance(module, QiecModule)
    return module


def _kernels(node: object) -> Iterator[TensorKernel]:
    """Every tensor-kernel application below a core node.

    Parameters
    ----------
    node : object
        A core node, a tuple of nodes, or a leaf.

    Yields
    ------
    TensorKernel
        Each application, outermost first.
    """
    if isinstance(node, TensorKernel):
        yield node
    if isinstance(node, tuple):
        for item in node:
            yield from _kernels(item)
    elif isinstance(node, QiecModel):
        for name in type(node).__field_specs__:
            yield from _kernels(getattr(node, name))


def _refusal(source: str) -> str:
    """The diagnostic a module is refused with.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    str
        The message.
    """
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(source)
    return str(refused.value)


def test_every_entry_point_runs_the_conversions(tmp_path: Path) -> None:
    path = tmp_path / "reindex.qvr"
    path.write_text(_REINDEX, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"] * _TESTS, [
        result.message for result in report.results
    ]
    assert check_file(path) == []
    load(path)
    loads(_REINDEX)


@pytest.mark.parametrize(
    "name", ["flattened", "nesting", "named", "released", "released_at"]
)
def test_the_result_axis_is_the_written_type_by_content_hash(name: str) -> None:
    computation = next(
        item for item in _module(_REINDEX).computations if item.name == name
    )
    (kernel,) = (
        item for item in _kernels(computation) if item.kernel == "reindex_axis"
    )
    assert alpha_hash(kernel.result_type) == alpha_hash(computation.type.result)


def test_a_flat_and_a_nested_sum_are_different_types() -> None:
    computations = {item.name: item for item in _module(_REINDEX).computations}
    assert alpha_hash(computations["flattened"].type.result) != alpha_hash(
        computations["nesting"].type.result
    )


def test_a_size_mismatch_is_refused_at_the_call(tmp_path: Path) -> None:
    source = """\
define short(v : Real[Fin 5]) : Real[Fin 4] !{} =
    return reindex_axis[Fin 4](v)
"""
    message = _refusal(source)
    assert message.startswith("<source>:2:11: [kernel:reindex_axis:size]"), message
    assert "an order isomorphism needs equal sizes" in message
    path = tmp_path / "short.qvr"
    path.write_text(source, encoding="utf-8")
    (diagnostic,) = check_file(path)
    assert (diagnostic.severity, diagnostic.line) == ("error", 2), diagnostic
    assert diagnostic.message == (
        "reindex_axis moves Fin 5, of size 5, to Fin 4, of size 4; an order "
        "isomorphism needs equal sizes"
    ), diagnostic


def test_a_size_mismatch_at_static_extents_is_refused() -> None:
    message = _refusal(
        """\
define off[A : Nat, B : Nat](a : Real[Fin A], b : Real[Fin B]) : Real[Fin nat_add(A, A)] !{} =
    return reindex_axis[Fin nat_add(A, A)](concat(a, b))
"""
    )
    assert message.startswith("<source>:2:11: [kernel:reindex_axis:size]"), message


@pytest.mark.parametrize(
    ("call", "column", "fragment"),
    [
        (
            "reindex_axis[5](v)",
            24,
            "reindex_axis's static argument is an axis: write `Fin 5`",
        ),
        (
            "reindex_axis[Fin 5, Fin 5](v)",
            31,
            "reindex_axis takes 1 static argument in brackets, its 'to', not 2",
        ),
        (
            "reindex_axis[Fin 5](v, to=5)",
            24,
            "reindex_axis's option 'to' is given both in brackets and by name",
        ),
        (
            "flip[Fin 5](v, axis=0)",
            16,
            "flip takes no static arguments, not 1",
        ),
    ],
)
def test_a_static_argument_without_its_option_is_refused_where_written(
    call: str, column: int, fragment: str
) -> None:
    message = _refusal(
        f"""\
define moved(v : Real[Fin 5]) : Real[Fin 5] !{{}} =
    return {call}
"""
    )
    assert message.startswith(f"<source>:2:{column}: "), message
    assert fragment in message, message


@pytest.mark.parametrize(
    ("declaration", "declared"),
    [
        (
            "family Box : Type\n"
            "    constructor reindex_axis[m : Nat] : Real[Fin m] -> Box\n",
            "constructor",
        ),
        (
            "define reindex_axis[m : Nat](x : Real[Fin m]) : Real[Fin m] !{} =\n"
            "    return x\n",
            "computation",
        ),
    ],
)
def test_a_declaration_sharing_the_kernel_name_is_a_refused_collision(
    declaration: str, declared: str
) -> None:
    message = _refusal(
        declaration
        + """
define moved(v : Real[Fin 5]) : Real[Fin 5] !{} =
    return reindex_axis[Fin 5](v)
"""
    )
    assert (
        f"'reindex_axis' names both a declared {declared} and the tensor kernel "
        f"reindex_axis" in message
    ), message
    assert f"rename the {declared}" in message, message


def test_a_local_sharing_the_kernel_name_is_a_refused_collision() -> None:
    message = _refusal(
        """\
define moved(reindex_axis : Real[Fin 5], v : Real[Fin 5]) : Real[Fin 5] !{} =
    return reindex_axis[Fin 5](v)
"""
    )
    assert message.startswith("<source>:2:11: [qiec-index]"), message
    assert "names both a declared local and the tensor kernel" in message, message


_PROGRAM = """\
object Row : FinSet 1
object H : FinSet 3
object Packed : Real 7

program packed : Row -> Packed
    let h : H <- sample Normal(loc=0.0, scale=1.0)
    let c : H <- sample Normal(loc=0.0, scale=1.0)
    let s <- sample Normal(loc=0.0, scale=1.0)
    let joined = reindex_axis[Fin 7](concat(h, c, [s]))
    return joined

define first(v : Real[Fin 2], w : Real[Fin 1]) : Real !{} =
    let joined = reindex_axis[Fin 3](concat(v, w))
    return joined[2]

test "a reindexed concat keeps its entries" =
    expect first([1.0, 2.0], [3.0]) == 3.0 within 1e-12

export packed
"""


def test_a_program_let_reindexes_on_every_entry_point(tmp_path: Path) -> None:
    path = tmp_path / "packed.qvr"
    path.write_text(_PROGRAM, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"], [
        result.message for result in report.results
    ]
    assert [d for d in check_file(path) if d.severity == "error"] == []
    load(path)
    loads(_PROGRAM)


def test_a_program_let_runs_the_reindexed_concat_on_the_host() -> None:
    morphism = loads(_PROGRAM).morphism
    h = torch.tensor([[0.4, -1.2, 0.7]], dtype=torch.float64)
    c = torch.tensor([[-0.8, 0.2, 1.5]], dtype=torch.float64)
    s = torch.tensor([0.9], dtype=torch.float64)
    recorded = trace(
        morphism,
        torch.zeros(1, 1, dtype=torch.float64),
        observations={"h": h, "c": c, "s": s},
    )
    expected = torch.cat((h, c, s[:, None]), dim=-1)
    assert isinstance(recorded.output, torch.Tensor)
    torch.testing.assert_close(recorded.output.reshape(expected.shape), expected)
    joint = (torch.distributions.Normal(0.0, 1.0).log_prob(expected).sum()).to(
        torch.float64
    )
    assert recorded.log_joint is not None
    torch.testing.assert_close(recorded.log_joint.sum(), joint)
