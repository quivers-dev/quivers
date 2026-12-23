"""The kernel recheck alone checks the code a deduction generates.

Elaboration wraps each generated body as a computation of its registered
signature without inferring it; the kernel recheck of the lowered module
infers every body once, from the term alone. These tests pin that an
ill-typed generated body is refused by that recheck.
"""

from __future__ import annotations

import pytest

from quivers.dsl import CompileError, loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import _Elaborator
from quivers.qiec.checking import ComputationSignature, KernelError
from quivers.qiec.identifiers import SourceOrigin
from quivers.qiec.terms import Computation, LiteralValue, Local, Return
from quivers.qiec.module import NamedComputation
from quivers.qiec.types import STRING

SOURCE = """import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, a, b
    rule left : need(a) |- need(b)
    rule finish : need(b) |- done(a)

define closure() : G.WeightedItems !{} =
    G.closure(G.weighted_cons(G.need(G.a), true, G.weighted_nil))
"""


def test_the_generated_code_checks() -> None:
    """Without tampering, the deduction's generated code checks."""
    loads(SOURCE)


def test_an_ill_typed_generated_body_is_refused_by_the_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation caught: one generated body is replaced by a string where its
    signature declares another result, and the kernel recheck refuses it."""
    declared = _Elaborator._declared_computation
    replaced: list[str] = []

    def tampered(
        self: _Elaborator,
        signature: ComputationSignature,
        parameters: tuple[Local, ...],
        body: Computation,
        origin: SourceOrigin,
    ) -> NamedComputation:
        if not replaced and signature.result != STRING:
            replaced.append(signature.name)
            body = Return(value=LiteralValue(value="ill", type=STRING))
        return declared(self, signature, parameters, body, origin)

    monkeypatch.setattr(_Elaborator, "_declared_computation", tampered)
    with pytest.raises((CompileError, QiecDiagnosticError, KernelError)) as raised:
        loads(SOURCE)
    assert replaced
    message = str(raised.value)
    assert f"computation {replaced[0]!r} has type String !{{}}, not declared" in message
