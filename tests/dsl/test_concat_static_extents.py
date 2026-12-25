"""``concat`` at extents that are static binders or size terms.

The join of parts over ``Fin A`` and ``Fin B`` is over their sum,
``Fin A + Fin B``, whose size is the size sum of the parts' extents: a
number when every extent is a literal, and the index term ``nat_add`` of
them when one is a static ``Nat`` binder or a size term over binders. The
declared result type of a definition generic in its extents states the
sum. The join is checked once at the binders and runs at every instance:
under ``qvr test``, ``qvr check``, ``load`` and ``loads``, on the reference
machine (exactly and in ``float64``), and on the compiled runtime against
an independent ``torch`` oracle; a program returns the join at a
positional codomain through ``reindex_axis[Fin 5]``. A declared type that is not the sum is
refused, and a join at literal extents keeps its elaboration into
selections.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributions as D

from quivers.cli.check import check_file
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import Compiler, load, loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing import run_module

_GENERIC = """\
define stacked[A : Nat, B : Nat](left : Real[Fin A], right : Real[Fin B]) : Real[Fin A + Fin B] !{} =
    return concat(left, right)

define along_first[A : Nat, B : Nat](left : Real[Fin A], right : Real[Fin B]) : Real[Fin A + Fin B] !{} =
    return concat(left, right, axis=0)

define wide[R : Nat, A : Nat, B : Nat](left : Real[Fin R, Fin A], right : Real[Fin R, Fin B]) : Real[Fin R, Fin A + Fin B] !{} =
    return concat(left, right, axis=1)

define tall[A : Nat, B : Nat, C : Nat](left : Real[Fin A, Fin C], right : Real[Fin B, Fin C]) : Real[Fin A + Fin B, Fin C] !{} =
    return concat(left, right, axis=0)

define padded[A : Nat](left : Real[Fin A], right : Real[Fin 2]) : Real[Fin A + Fin 2] !{} =
    return concat(left, right)

define doubled[A : Nat](part : Real[Fin nat_mul(2, A)]) : Real[Fin nat_mul(2, A) + Fin nat_mul(2, A)] !{} =
    return concat(part, part)

define total() : Real !{} =
    let joined <- stacked[2, 1]([1.0, 2.0], [3.0])
    return sum(joined)

test "a join at static extents sums the parts" =
    expect total() == 6.0 exactly

test "a join along axis 0 of vectors" =
    expect along_first[2, 1]([1.0, 2.0], [3.0]) == [1.0, 2.0, 3.0] exactly

test "a join along axis 1 of matrices" =
    expect wide[2, 1, 2]([[1.0], [2.0]], [[3.0, 4.0], [5.0, 6.0]]) == [[1.0, 3.0, 4.0], [2.0, 5.0, 6.0]] exactly

test "a join along axis 0 of matrices" =
    expect tall[1, 1, 2]([[1.0, 2.0]], [[3.0, 4.0]]) == [[1.0, 2.0], [3.0, 4.0]] exactly

test "a binder extent beside a literal extent" =
    expect padded[1]([1.0], [2.0, 3.0]) == [1.0, 2.0, 3.0] exactly

test "a size term extent" =
    expect doubled[1]([1.0, 2.0]) == [1.0, 2.0, 1.0, 2.0] exactly

test "a join at static extents in float64" [numbers=float64] =
    expect wide[1, 1, 1]([[0.5]], [[0.25]]) == [[0.5, 0.25]] within 1e-12
"""

_PROGRAM = """\
object Row : FinSet 1
object Packed : Real 5

define stacked[A : Nat, B : Nat](left : Real[Fin A], right : Real[Fin B]) : Real[Fin A + Fin B] !{} =
    return concat(left, right)

program p : Row -> Packed
    let s <- sample Normal(loc=0.0, scale=1.0)
    let t <- sample Normal(loc=0.0, scale=1.0)
    let packed <- stacked[2, 3]([s, t], [s * t, s + t, 1.0])
    let weights = concat([1.0, 2.0], [3.0, 4.0, 5.0])
    let mean = sum(packed * weights)
    observe y <- Normal(loc=mean, scale=1.0)
    let flat = reindex_axis[Fin 5](packed)
    return flat
export p
"""

_S, _T, _Y = 0.4, -1.2, 0.5


def _packed(s: float, t: float) -> torch.Tensor:
    """The joined vector of one run, computed with ``torch`` alone.

    Parameters
    ----------
    s, t : float
        The two draws.

    Returns
    -------
    torch.Tensor
        ``[s, t]`` followed by ``[s * t, s + t, 1]``.
    """
    return torch.cat(
        [
            torch.tensor([s, t], dtype=torch.float64),
            torch.tensor([s * t, s + t, 1.0], dtype=torch.float64),
        ]
    )


def _joint(s: float, t: float, y: float) -> float:
    """One run's log joint, computed without the DSL.

    Parameters
    ----------
    s, t : float
        The two draws.
    y : float
        The observation.

    Returns
    -------
    float
        The log joint.
    """
    weights = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64)
    standard = D.Normal(0.0, 1.0)
    mean = (_packed(s, t) * weights).sum()
    return float(
        standard.log_prob(torch.tensor([s, t], dtype=torch.float64)).sum()
        + D.Normal(mean, 1.0).log_prob(torch.tensor(y, dtype=torch.float64))
    )


def test_every_entry_point_accepts_a_join_at_static_extents(tmp_path: Path) -> None:
    path = tmp_path / "joins.qvr"
    path.write_text(_GENERIC, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"] * 7, [
        result.message for result in report.results
    ]
    assert check_file(path) == []
    load(path)
    loads(_GENERIC)


@pytest.mark.parametrize(
    ("entry", "arguments", "statics", "expected"),
    [
        ("stacked", (((1.0, 2.0)), (3.0,)), ("A=2", "B=1"), [1.0, 2.0, 3.0]),
        (
            "wide",
            (((1.0,), (2.0,)), ((3.0, 4.0), (5.0, 6.0))),
            ("R=2", "A=1", "B=2"),
            [[1.0, 3.0, 4.0], [2.0, 5.0, 6.0]],
        ),
        (
            "tall",
            (((1.0, 2.0),), ((3.0, 4.0), (5.0, 6.0))),
            ("A=1", "B=2", "C=2"),
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        ),
    ],
)
def test_the_reference_machine_joins_at_each_instance(
    entry: str,
    arguments: tuple[tuple[float, ...] | tuple[tuple[float, ...], ...], ...],
    statics: tuple[str, ...],
    expected: list[float] | list[list[float]],
) -> None:
    value = loads(_GENERIC).run(entry, *arguments, static_arguments=statics).value
    assert isinstance(value, torch.Tensor)
    torch.testing.assert_close(
        value, torch.tensor(expected, dtype=value.dtype), atol=0.0, rtol=0.0
    )


def test_the_compiled_runtime_matches_the_oracle() -> None:
    model = loads(_PROGRAM).morphism
    assert isinstance(model, MonadicProgram)
    sites = {
        "s": torch.tensor([[_S]]),
        "t": torch.tensor([[_T]]),
        "y": torch.tensor([_Y]),
    }
    joint = model.log_joint(torch.zeros(1, 1), sites)
    assert float(joint[0]) == pytest.approx(_joint(_S, _T, _Y), rel=1e-6)


def test_the_reference_program_matches_the_oracle() -> None:
    run = loads(_PROGRAM).run("p", data={"y": _Y}, sites={"s": _S, "t": _T}, seed=0)
    assert isinstance(run.value, torch.Tensor)
    torch.testing.assert_close(
        run.value.double(), _packed(_S, _T), atol=1e-12, rtol=0.0
    )
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(_joint(_S, _T, _Y), rel=1e-12)


def test_a_declared_extent_other_than_the_sum_is_refused() -> None:
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(
            "define stacked[A : Nat, B : Nat](left : Real[Fin A], right : Real[Fin B]) "
            ": Real[Fin nat_add(A, A)] !{} =\n"
            "    return concat(left, right)\n"
        )
    message = str(refused.value)
    assert "nat_add(A, A)" in message or "2 * A" in message or "A + A" in message, (
        message
    )
    assert "B" in message, message


def test_disagreeing_leading_axes_are_refused_at_static_extents() -> None:
    with pytest.raises(QiecDiagnosticError, match="kernel:concat") as refused:
        loads(
            "define wide[R : Nat, S : Nat, A : Nat, B : Nat](left : Real[Fin R, Fin A], "
            "right : Real[Fin S, Fin B]) : Real[Fin R, Fin nat_add(A, B)] !{} =\n"
            "    return concat(left, right)\n"
        )
    assert "<source>:2:11:" in str(refused.value)


def _kernels(source: str) -> str:
    """The rendering of a module's checked core.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    str
        The checked module's representation.
    """
    compiler = Compiler(parse(source), module_name="joins")
    compiler.compile()
    return repr(compiler.qiec_module)


def test_a_join_at_literal_extents_keeps_its_selections() -> None:
    literal = _kernels(
        "define joined(left : Real[Fin 2], right : Real[Fin 1]) : Real[Fin 2 + Fin 1] !{} =\n"
        "    return concat(left, right)\n"
    )
    assert "concat_axis" not in literal
    generic = _kernels(
        "define joined[A : Nat](left : Real[Fin A], right : Real[Fin 1]) "
        ": Real[Fin A + Fin 1] !{} =\n"
        "    return concat(left, right)\n"
    )
    assert "concat_axis" in generic


_SIZES = """\
signature Sizes
    family Words : FinSet
    family Slots : FinSet

module Two : Sizes
    export family Words : Type = Fin 2
    export family Slots : Type = Fin 1
"""


def test_concat_over_abstract_finite_axes_is_indexed_by_their_coproduct() -> None:
    program = loads(
        _SIZES
        + """
module Join(S : Sizes)
    export define join(a : Real[S.Words], b : Real[S.Slots]) : Real[S.Words + S.Slots] !{} =
        return concat(a, b)

module Joined = Join(Two)

define total() : Real !{} =
    let v <- Joined.join([1.0, 2.0], [3.0])
    return sum(v)
"""
    )
    assert program.run("total").value == pytest.approx(6.0, abs=0.0)


def test_a_positional_declaration_of_a_join_over_abstract_axes_is_refused() -> None:
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(
            _SIZES
            + """
module Join(S : Sizes)
    export define join(a : Real[S.Words], b : Real[S.Slots]) : Real[Fin 3] !{} =
        return concat(a, b)
"""
        )
    message = str(refused.value)
    assert message.startswith("<source>:10:11: [qiec-type]"), message
    assert "Real[(S.Words + S.Slots)], expected Real[Fin 3]" in message


def test_concat_at_a_named_realization_is_over_the_sum_of_its_alphabets() -> None:
    program = loads(
        _SIZES
        + """
define join(a : Real[Two.Words], b : Real[Two.Slots]) : Real[Two.Words + Two.Slots] !{} =
    return concat(a, b)

define total() : Real !{} =
    let v <- join([1.0, 2.0], [3.0])
    return sum(v)
"""
    )
    assert program.run("total").value == pytest.approx(6.0, abs=0.0)
