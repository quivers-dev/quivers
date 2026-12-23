"""A deduction bound types a computation's module parameter, not a functor's.

A functor takes modules, and a deduction is not one, so a functor parameter
bounded by ``Deduction extends S`` could never be satisfied. The declaration
is refused where the parameter is written, whether or not the functor is
applied. The same bound on a computation's module parameter is the route
that runs, beside the deduction it is given.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl.modules import ModuleError, interpret_source
from quivers.testing import run_module

PRELUDE = """import std.semiring

object Domain : FinSet 1

deduction signature S
    atoms a, b, c
    rule start : |- a
    rule next : a |- b

deduction A[W = std.semiring.Boolean] : Domain -> Domain
    extends S

"""

FUNCTOR = """module Proves(K : Deduction[W = std.semiring.Boolean] extends S)
    export define proves() : Bool !{} =
        let r <- K.Certificate.search(K.weighted_nil, K.b, 10, 100)
        case r
            K.WitnessResult.Proved(p) =>
                return true
            _ =>
                return false
"""

COMPUTATION = """define proves(module K : Deduction[W = std.semiring.Boolean] extends S) : Bool !{} =
    let r <- K.Certificate.search(K.weighted_nil, K.b, 10, 100)
    case r
        K.WitnessResult.Proved(p) =>
            return true
        _ =>
            return false

test "a computation over a deduction bound, run beside the bound" =
    expect proves(A)
"""


@pytest.mark.parametrize(
    "application", ["", "\nmodule PA = Proves(A)\n"], ids=["declared", "applied"]
)
def test_a_functor_parameter_bounded_by_a_deduction_signature_is_refused(
    application: str,
) -> None:
    """Mutation caught: without the refusal, the declared functor is
    accepted although nothing can be passed for ``K``, and its application
    is refused only at the argument, as ``'A' is a deduction, not a
    module``."""
    with pytest.raises(ModuleError) as raised:
        interpret_source(PRELUDE + FUNCTOR + application)
    error = raised.value
    assert error.code == "module-abstraction"
    assert (
        "functor Proves: parameter 'K' is bounded by a deduction signature, but "
        "a functor takes modules and a deduction is not one"
    ) in str(error)
    assert "`define f(module K : Deduction extends S)`" in str(error)
    location = error.diagnostic.location
    assert (location.line, location.column) == (13, 14)


def test_a_computation_over_a_deduction_bound_runs_beside_the_bound(
    tmp_path: Path,
) -> None:
    """The bound on a computation's module parameter admits the deduction
    declared in the same module, and the generic code proves ``b``."""
    path = tmp_path / "proves.qvr"
    path.write_text(PRELUDE + COMPUTATION)
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"], [
        result.message for result in report.results
    ]
