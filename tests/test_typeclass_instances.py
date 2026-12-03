"""Typeclasses as signatures and instances as matches, resolved coherently.

A typeclass states operations and laws as a QVR signature states
computations and effect laws, and an instance matches it as a module
matches a signature. Resolution of an instance at a carrier is coherent
and tabled, exactly as QVR resolves implicit module parameters, and it
refuses with the same codes.
"""

from __future__ import annotations

from abc import ABC

import pytest
import torch

from quivers.core.morphisms import observed
from quivers.core.objects import FinSet
from quivers.monadic import instances
from quivers.monadic.laws import check_typeclass_laws
from quivers.monadic.typeclasses import (
    Applicative,
    Functor,
    InstanceError,
    InstanceScope,
    Monad,
    implements,
    match_instance,
    signature_of,
)

ENV = FinSet(name="E", cardinality=2)


def test_a_class_is_a_signature_of_its_operations_and_laws() -> None:
    signature = signature_of(Monad)
    assert signature.operations == ("fmap", "fmap_obj", "join", "pure")
    assert signature.extends == ("Applicative",)
    assert "left_unit" in signature.laws or any("unit" in law for law in signature.laws)


def test_every_shipped_instance_matches_its_classes() -> None:
    for instance in (
        instances.Identity(),
        instances.Maybe(),
        instances.State(state=ENV),
        instances.Reader(env=ENV),
    ):
        assert implements(instance, Monad)
        assert match_instance(instance, Applicative).name == "Applicative"


class _Probe(Functor, ABC):
    """A class the partial instance below is registered with, not Functor itself."""


class _Half:
    """Implements the type-level action of a functor and nothing else."""

    def fmap_obj(self, A: FinSet) -> FinSet:  # noqa: N803
        return A


_Probe.register(_Half)


def test_a_partial_instance_is_refused_naming_the_operation() -> None:
    half = _Half()
    assert isinstance(half, _Probe)
    assert not implements(half, _Probe)
    with pytest.raises(InstanceError) as caught:
        match_instance(half, _Probe)
    assert caught.value.code == "signature-mismatch"
    assert "implements no operation 'fmap'" in str(caught.value)


def test_resolution_finds_the_unique_instance_and_its_subclasses() -> None:
    scope = InstanceScope()
    maybe = instances.Maybe()
    scope.implicit("maybe", Monad, "Maybe", maybe)
    assert scope.resolve(Monad, "Maybe") is maybe
    assert scope.resolve(Functor, "Maybe") is maybe


def test_two_solutions_are_refused_with_both_named() -> None:
    scope = InstanceScope()
    scope.implicit("first", Monad, "Maybe", instances.Maybe())
    scope.implicit("second", Monad, "Maybe", instances.Maybe())
    with pytest.raises(InstanceError) as caught:
        scope.resolve(Monad, "Maybe")
    assert caught.value.code == "implicit-ambiguous"
    assert "first" in str(caught.value) and "second" in str(caught.value)


def test_a_missing_instance_names_the_requirement() -> None:
    with pytest.raises(InstanceError) as caught:
        InstanceScope().resolve(Monad, "Maybe")
    assert caught.value.code == "implicit-missing"
    assert "Monad at Maybe" in str(caught.value)


def test_a_rule_resolves_through_its_requirements_and_terminates() -> None:
    scope = InstanceScope()
    reader = instances.Reader(env=ENV)
    scope.implicit("reader", Monad, "Reader", reader)
    scope.implicit_rule(
        "again", Monad, "Reader", ((Monad, "Reader"),), lambda inner: inner
    )
    scope.implicit_rule(
        "lifted", Applicative, "Lifted", ((Monad, "Reader"),), lambda inner: inner
    )
    assert scope.resolve(Applicative, "Lifted") is reader
    assert scope.resolve(Monad, "Reader") is reader


def test_instances_are_scoped_by_import() -> None:
    library = InstanceScope()
    maybe = instances.Maybe()
    library.implicit("maybe", Monad, "Maybe", maybe)
    assert InstanceScope(imports=(library,)).resolve(Monad, "Maybe") is maybe
    with pytest.raises(InstanceError):
        InstanceScope().resolve(Monad, "Maybe")


def test_an_instance_is_checked_against_its_class_laws_by_name() -> None:
    checks = check_typeclass_laws(instances.Maybe(), Monad, ENV)
    status = {check.law: check.status for check in checks}
    for law in (
        "functor_identity",
        "functor_composition",
        "monad_left_unit",
        "monad_right_unit",
        "monad_associativity",
    ):
        assert status[law] == "checked"
    assert status["monad_kleisli"] == "assumed"
    assert all(
        check.checked_at == ("E",) for check in checks if check.status == "checked"
    )


class _BrokenMaybe(instances.Maybe):
    """A Maybe whose unit sends every value to nothing."""

    def pure(self, A: FinSet):  # noqa: N803
        lifted = self.fmap_obj(A)
        data = torch.zeros(A.size, lifted.size)
        data[:, lifted.size - 1] = 1.0
        return observed(A, lifted, data)


def test_a_failing_law_is_refused_by_name() -> None:
    with pytest.raises(InstanceError) as caught:
        check_typeclass_laws(_BrokenMaybe(), Monad, ENV)
    assert caught.value.code == "signature-mismatch"
    assert "law 'monad_left_unit'" in str(caught.value)
