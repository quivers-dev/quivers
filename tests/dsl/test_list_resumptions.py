"""Runtime list traversal resumes the enclosing clause (#644)."""

import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import run_named

_SOURCE = """import std.data as D

effect Choose
    pick : Int -> Int

instance choose : Choose

define step(acc : Real, x : Real) : Real !{} =
    return 10.0 * acc + x

handler enumerate for Choose : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    pick(n : Int) resumes omega =>
        let indices <- D.range(0, n)
        let answers <- D.List.traverse[Int, Real](a -> resume(a), indices)
        D.fold_left[Real, Real](step, 0.0, answers)

define total(n : Int, delta : Real) : Real !{} =
    handle choose with enumerate in
        let i <- perform choose.pick(n)
        return delta + real(i)
"""


def test_each_list_item_resumes_the_same_continuation_in_order():
    # A decimal digit per answer makes the order visible. The direction
    # of each derivative independently tests which replies contributed.
    module = loads(
        _SOURCE
        + _SOURCE[_SOURCE.index("handler enumerate") :]
        .replace("enumerate", "direct")
        .replace("total(", "bare(")
        .replace("a -> resume(a)", "resume")
    ).qiec
    for entry in ("total", "bare"):
        for size, expected, slope in [(0, 0.0, 0.0), (1, 1.0, 1.0), (3, 123.0, 111.0)]:
            delta = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
            result = run_named(module, entry, (size, delta))
            assert result.value.item() == expected
            shots = [
                event.detail["shot"]
                for event in result.trace
                if event.event == "resumption.invoked"
            ]
            assert shots == list(range(size))
            if size:
                (gradient,) = torch.autograd.grad(result.value, delta)
                assert gradient.item() == slope


def test_a_list_traversal_with_a_linear_resumption_is_refused():
    with pytest.raises(QiecDiagnosticError, match=r":16:\d+: .*resumes omega"):
        loads(_SOURCE.replace("resumes omega", "resumes 1"))


def test_list_resume_is_unavailable_outside_a_clause():
    source = """import std.data as D
define unavailable(indices : D.List[Int]) : D.List[Real] !{} =
    D.List.traverse[Int, Real](a -> resume(a), indices)
"""
    with pytest.raises(
        QiecDiagnosticError, match=r":3:\d+: .*outside a handler clause"
    ):
        loads(source)


def test_where_on_a_handler_clause_explains_the_restriction():
    with pytest.raises(ParseError, match="Handler clauses take no local definitions"):
        parse(
            _SOURCE.replace(
                "\ndefine total(",
                "    where\n        define child(x : Int) : Real !{} =\n            resume(x)\n\ndefine total(",
            )
        )
