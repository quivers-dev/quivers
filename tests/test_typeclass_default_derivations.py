"""The default derivations the typeclass docstrings state, checked against instances.

`Applicative.lift_a2` derives ``liftA2 f x y = apply(fmap(curry f, x), y)``
and `Monad.bind` derives ``bind(m, k) = join(fmap(k)(m))``. Each instance
that overrides them must agree with the derivation on a pinned function
and continuation, entry by entry to within `TOLERANCE`. The effect signature theory and the
handler morphism of `quivers.monadic.algebraic` are what their docstrings
say, as panproto checks them.
"""

from __future__ import annotations

import pytest
import torch

from quivers.core.algebras import BOOLEAN, PRODUCT_FUZZY, Algebra
from quivers.core.morphisms import Morphism, observed
from quivers.core.objects import FinSet, ProductSet
from quivers.gat import check_view
from quivers.monadic import instances
from quivers.monadic.algebraic import EffectSignature, Handler, Operation
from quivers.monadic.typeclasses import Applicative, Monad

A = FinSet(name="A", cardinality=2)
B = FinSet(name="B", cardinality=2)
C = FinSet(name="C", cardinality=2)
ENV = FinSet(name="E", cardinality=2)

TOLERANCE = 1e-6
"""How far a derived entry may sit from the override's, in float32 composition."""

XOR_MONOID = (1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0)
"""The table of exclusive or on two elements, one-hot per pair."""

INSTANCES = [
    instances.Identity(),
    instances.Maybe(),
    instances.Alternative_(),
    instances.State(state=ENV),
    instances.Reader(env=ENV),
    instances.Writer(monoid=ENV, monoid_op_tensor=XOR_MONOID, unit_index=0),
]


def _algebra(instance: object) -> Algebra:
    return BOOLEAN if isinstance(instance, instances.Alternative_) else PRODUCT_FUZZY


def _xor(algebra: Algebra) -> Morphism:
    data = torch.full((2, 2, 2), float(algebra.zero))
    for a in range(2):
        for b in range(2):
            data[a, b, (a + b) % 2] = float(algebra.unit)
    return observed(ProductSet(components=(A, B)), C, data, algebra=algebra)


@pytest.mark.parametrize("instance", INSTANCES, ids=lambda i: type(i).__name__)
def test_lift_a2_agrees_with_its_default_derivation(instance: Applicative) -> None:
    f = _xor(_algebra(instance))
    derived = Applicative.lift_a2(instance, A, B, C, f).tensor
    overridden = instance.lift_a2(A, B, C, f).tensor
    assert torch.allclose(
        derived.reshape(overridden.shape), overridden, rtol=0.0, atol=TOLERANCE
    )


@pytest.mark.parametrize(
    "instance",
    [i for i in INSTANCES if isinstance(i, Monad)],
    ids=lambda i: type(i).__name__,
)
def test_bind_agrees_with_its_default_derivation(instance: Monad) -> None:
    algebra = _algebra(instance)
    swap = observed(A, B, torch.tensor([[0.0, 1.0], [1.0, 0.0]]), algebra=algebra)
    k = swap >> instance.pure(B)
    derived = Monad.bind(instance, A, B, k).tensor
    overridden = instance.bind(A, B, k).tensor
    assert torch.allclose(
        derived.reshape(overridden.shape), overridden, rtol=0.0, atol=TOLERANCE
    )


def test_lift_a2_refuses_a_relation_that_is_not_a_function() -> None:
    relation = observed(ProductSet(components=(A, B)), C, torch.full((2, 2, 2), 0.5))
    with pytest.raises(ValueError, match="not the indicator of one element"):
        Applicative.lift_a2(instances.Maybe(), A, B, C, relation)


def test_an_effect_signature_is_a_theory_without_equations() -> None:
    signature = EffectSignature(
        name="Choose",
        operations=(
            Operation(name="choose", parameter=A, result=B),
            Operation(name="fail", parameter=A, result=B),
        ),
    )
    theory = signature.to_theory()
    assert theory.name == "ThChoose"
    assert [s["name"] for s in theory.sorts] == ["Carrier"]
    assert sorted(o["name"] for o in theory.ops) == ["choose", "fail"]
    assert all(len(o["inputs"]) == 2 for o in theory.ops)
    assert theory.eqs == []


def test_a_handler_is_a_checked_theory_morphism_into_its_clauses() -> None:
    signature = EffectSignature(
        name="Choose", operations=(Operation(name="choose", parameter=A, result=B),)
    )
    handler = Handler(signature=signature, target=instances.Maybe())
    morphism = handler.as_theory_morphism()
    assert morphism.domain == "ThChoose"
    assert morphism.codomain == "ThChooseTarget"
    assert morphism.op_renames == {"choose": "choose"}
    clauses = handler.clause_theory()
    assert sorted(o["name"] for o in clauses.ops) == ["choose", "return_clause"]
    checked = check_view(morphism, signature.to_theory(), clauses)
    assert checked.obligations == ()
