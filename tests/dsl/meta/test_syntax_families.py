"""The meta phase over signature sorts: deriving, quotation, and printing.

A signature's sorts are ordinary families, so a family may take a field of a
sort and derive its instances over it, calling the sort's generated
instances ``Sig.S.eq``, ``Sig.S.ord``, ``Sig.S.hash`` and ``Sig.S.show``
rather than deriving second ones; meta code quotes terms of a sort; and a
failed static assertion prints terms through the module's open notations.
"""

from __future__ import annotations

import random

import pytest

from quivers.dsl import parse
from quivers.dsl.meta import expand_meta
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
    let result <- Lambda.Term.eq(a, b)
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


PAIRS = """
family Pair : Type deriving (Eq, Ord)
    constructor Two : Lambda.Term * Lambda.Term -> Pair

define pair_eq(a : Lambda.Term, b : Lambda.Term) : Bool !{} =
    let left = (Two(a, b) : Pair)
    let right = (Two(b, a) : Pair)
    let same <- Pair.eq(left, right)
    return same

define pair_ord(a : Lambda.Term, b : Lambda.Term) : Int !{} =
    let left = (Two(a, b) : Pair)
    let right = (Two(b, a) : Pair)
    let order <- Pair.ord(left, right)
    return order
"""


def test_derived_eq_and_ord_reuse_the_sort_instances() -> None:
    source = LAMBDA_SOURCE + PAIRS
    expansion = expand_meta(parse(source), module_name="sorts", file_path="s.qvr")
    generated = {item.name: item for item in expansion.generated}
    assert {"Pair.eq", "Pair.ord"} <= set(generated)
    assert not [name for name in generated if name.startswith("Lambda.")]
    module = _compile(source)
    bodies = {item.name: repr(item.body) for item in module.computations}
    assert "name='Lambda.Term.eq'" in bodies["Pair.eq"]
    assert "name='Lambda.Term.ord'" in bodies["Pair.ord"]
    rng = random.Random(SEED)
    for _ in range(SAMPLES):
        x = _term(source, random_term(rng, DEPTH, 0))
        y = _term(source, random_term(rng, DEPTH, 0))
        same = bool(run_named(module, "Lambda.Term.eq", (x, y)).value)
        assert bool(run_named(module, "pair_eq", (x, y)).value) == same
        order = as_int(run_named(module, "Lambda.Term.ord", (x, y)).value)
        assert as_int(run_named(module, "pair_ord", (x, y)).value) == order
        assert (order == 0) == same


def test_deriving_an_instance_a_sort_already_has_is_refused() -> None:
    source = LAMBDA_SOURCE + "\nderiving (Eq) for Lambda.Term\n"
    with pytest.raises(
        QiecDiagnosticError, match="already has the instance Lambda.Term.eq"
    ):
        _compile(source)


def test_a_failed_static_assertion_prints_terms_in_the_open_notation() -> None:
    with pytest.raises(QiecDiagnosticError) as raised:
        _compile(LAMBDA_SOURCE + OPEN + ASSERTION)
    message = str(raised.value)
    assert "twice returned λx0. x0 x0" in message
    assert "once returned λx0. x0" in message
    assert "same returned false" in message
