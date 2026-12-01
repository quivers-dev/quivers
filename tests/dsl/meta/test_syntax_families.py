"""The meta phase over signature sorts: deriving, quotation, and printing.

A signature's sorts are ordinary families, so a family may take a field of a
sort and derive its instances over it, calling the sort's generated
``Sig.S.show`` and ``Sig.S.hash``; meta code quotes terms of a sort; and a
failed static assertion prints terms through the module's open notations.
"""

from __future__ import annotations

import random

import pytest

from quivers.dsl import parse
from quivers.dsl.notation.elaborate import notation_program
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.execution import run_named
from quivers.qiec.module import QiecModule
from quivers.structural.families import signature_families
from quivers.structural.signature import Term
from tests.dsl.meta._support import as_int
from tests.dsl.notation._support import LAMBDA_SOURCE, T, V, random_term

SEED = 6113
SAMPLES = 40
DEPTH = 3

OPEN = "\nopen notation LambdaNotation\n"

HOLDER = """
family Holder : Type deriving (Show, Hash)
    constructor Hold : Lambda.Term -> Holder
    constructor Empty : Holder

define shown(term : Lambda.Term) : String !{} =
    let holder = (Hold(term) : Holder)
    let text <- Holder.show(holder)
    return text

define hashed(term : Lambda.Term) : Int !{} =
    let holder = (Hold(term) : Holder)
    let code <- Holder.hash(holder)
    return code
"""

ASSERTION = """
meta define twice : Lambda.Term !{} =
    return [| λx. x x |]

meta define once : Lambda.Term !{} =
    return [| λx. x |]

meta define same(a : Lambda.Term, b : Lambda.Term) : Bool !{} =
    let result <- Lambda.Term.equal(a, b)
    return result

static assert same(twice(), once())
"""


def _compile(source: str) -> QiecModule:
    return lower_qvr_to_qiec(parse(source), module_name="sorts", file_path="s.qvr")


def _term(source: str, term: Term) -> RuntimeConstructor:
    """A host term as a value of the module's ``Lambda.Term``."""
    program = notation_program(parse(source).statements, file="s.qvr")
    families = signature_families(program.syntaxes["Lambda"].signature, "sorts")
    value = families.value(term, "Term")
    assert isinstance(value, RuntimeConstructor)
    return value


TWICE = T("Lam", T("App", V(0), V(0)))


def test_a_family_takes_a_field_of_a_signature_sort() -> None:
    plain = HOLDER.replace(" deriving (Show, Hash)", "").split("define shown")[0]
    module = _compile(LAMBDA_SOURCE + plain)
    assert any(item.name == "Holder" for item in module.families)


@pytest.mark.parametrize(
    ("notation", "expected"),
    [(OPEN, "Hold(λx0. x0 x0)"), ("", "Hold(Lam(x0. App(x0, x0)))")],
)
def test_derived_show_prints_a_sort_field_with_the_sort_show(
    notation: str, expected: str
) -> None:
    source = LAMBDA_SOURCE + notation + HOLDER
    module = _compile(source)
    assert run_named(module, "shown", (_term(source, TWICE),)).value == expected


def test_derived_hash_combines_the_sort_hash() -> None:
    source = LAMBDA_SOURCE + HOLDER
    module = _compile(source)
    term = _term(source, TWICE)
    field = as_int(run_named(module, "Lambda.Term.hash", (term,)).value)
    # The first constructor's hash with one field: (0 * 31 + h) % (2^31 - 1).
    assert as_int(run_named(module, "hashed", (term,)).value) == field % 2147483647


def test_eq_and_ord_derived_for_a_sort_agree_with_its_generated_ones() -> None:
    source = LAMBDA_SOURCE + "\nderiving (Eq, Ord) for Lambda.Term\n"
    module = _compile(source)
    rng = random.Random(SEED)
    for _ in range(SAMPLES):
        left = _term(source, random_term(rng, DEPTH, 0))
        right = _term(source, random_term(rng, DEPTH, 0))
        for x, y in ((left, right), (left, left)):
            derived = bool(run_named(module, "Lambda.Term.eq", (x, y)).value)
            generated = bool(run_named(module, "Lambda.Term.equal", (x, y)).value)
            assert derived == generated
            order = as_int(run_named(module, "Lambda.Term.ord", (x, y)).value)
            assert (order == 0) == generated


def test_a_failed_static_assertion_prints_terms_in_the_open_notation() -> None:
    with pytest.raises(QiecDiagnosticError) as raised:
        _compile(LAMBDA_SOURCE + OPEN + ASSERTION)
    message = str(raised.value)
    assert "twice returned λx0. x0 x0" in message
    assert "once returned λx0. x0" in message
    assert "same returned false" in message
