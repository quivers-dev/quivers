"""A static ``Nat`` binder read as a value is the ``Int`` it counts.

A static size is a number at every instance of the declaration that binds
it, so a computation or a program may read it where a value belongs: a
family argument such as ``Binomial(total_count=n, probs=p)``, or integer
arithmetic. The value is the size the static argument gives, whether the
argument is a literal, a size the call's operands fix, or a sum or product
of sizes.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.check import check_file
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import load, loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.inference.trace import trace
from quivers.program import Program
from quivers.testing import run_module

_COMPUTATIONS = """\
define count[n : Nat](x : Real[Fin n]) : Int !{} =
    return n

define doubled_count[n : Nat](x : Real[Fin n]) : Int !{} =
    return 2 * n + 1

define given[n : Nat]() : Int !{} =
    return n

define given_three() : Int !{} =
    let k <- given[3]()
    return k

define counted() : Int !{} =
    let k <- count([1.0, 2.0, 3.0])
    return k

define doubled() : Int !{} =
    let k <- doubled_count([1.0, 2.0])
    return k

test "a size the operand fixes" =
    expect counted() == 3 exactly

test "a size in integer arithmetic" =
    expect doubled() == 5 exactly

test "a size the call writes" =
    expect given_three() == 3 exactly
"""

HEAD = "object Row : FinSet 3\nobject Count : FinSet 7\n"
TRIALS = """program trials[n : Nat](p : Real) : Row -> Count
    let k <- sample Binomial(total_count=n, probs=p)
    return k
"""


def _program(program: Program) -> MonadicProgram:
    morphism = program.morphism
    assert isinstance(morphism, MonadicProgram)
    return morphism


def _log_joint(program: MonadicProgram, k: float, p: float) -> torch.Tensor:
    recorded = trace(
        program,
        torch.zeros(1, 1),
        observations={"k": torch.tensor(k), "p": torch.tensor(p)},
    )
    assert recorded.log_joint is not None
    return recorded.log_joint.sum()


def _binomial(total: int, k: float, p: float) -> torch.Tensor:
    return torch.distributions.Binomial(
        total, torch.tensor(p, dtype=torch.float64)
    ).log_prob(torch.tensor(k, dtype=torch.float64))


def test_every_entry_point_reads_a_static_size_as_a_value(tmp_path: Path) -> None:
    path = tmp_path / "sizes.qvr"
    path.write_text(_COMPUTATIONS, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"] * 3, [
        result.message for result in report.results
    ]
    assert check_file(path) == []
    load(path)
    loads(_COMPUTATIONS)


@pytest.mark.parametrize(("written", "total"), [("5", 5), ("2 * 3", 6), ("2 + 3", 5)])
def test_a_program_passes_its_static_size_to_a_family(written: str, total: int) -> None:
    program = _program(
        loads(
            HEAD + TRIALS + f"define applied = trials[{written}](p)\nexport applied\n"
        )
    )
    torch.testing.assert_close(
        _log_joint(program, 2.0, 0.3), _binomial(total, 2.0, 0.3)
    )


def test_a_generic_program_reads_the_size_it_is_instantiated_at() -> None:
    factory = loads(HEAD + TRIALS + "export trials\n")
    program = _program(factory.templates["trials"](n=4, p=0.3))
    torch.testing.assert_close(_log_joint(program, 1.0, 0.3), _binomial(4, 1.0, 0.3))


def test_a_static_of_an_index_sort_is_an_element_of_the_sort_and_no_number() -> None:
    with pytest.raises(
        QiecDiagnosticError, match="computation body returns Colour, expected Real"
    ):
        loads(
            """\
index Colour = Red | Green

define pick[c : Colour](x : Real) : Real !{} =
    return c
"""
        )
