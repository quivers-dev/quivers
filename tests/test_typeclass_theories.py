"""The typeclass and arrow theories, composed by colimit through panproto.

A class's theory is the colimit of its extension diagram. These tests
check that every class composes, that inherited laws are present by
provenance under the class that declared them (not merely by name), that
the shared universe is one sort because the inclusions relate it, and
that a class redeclaring an inherited symbol is refused.
"""

from __future__ import annotations

import pytest

from quivers.arrows.theories import (
    ThArrow,
    ThArrowApply,
    ThArrowChoice,
    ThArrowLoop,
    ThArrowPlus,
    ThArrowZero,
    ThCategory_,
    ThProducts,
    ThSums,
)
from quivers.gat import CompositionRefused, Discharged, NameClash, SymbolRef, check_view
from quivers.gat import inclusion_by_names
from quivers.monadic.theories import (
    ThAlternative,
    ThApplicative,
    ThCombinators,
    ThFoldable,
    ThFunctor,
    ThMonad,
    ThMonadPlus,
    ThMonadTrans,
    ThTraversable,
    TypeclassTheory,
    operation,
)

ALL = [
    ThCombinators,
    ThFunctor,
    ThApplicative,
    ThMonad,
    ThAlternative,
    ThMonadPlus,
    ThMonadTrans,
    ThFoldable,
    ThTraversable,
    ThCategory_,
    ThProducts,
    ThSums,
    ThArrow,
    ThArrowChoice,
    ThArrowApply,
    ThArrowLoop,
    ThArrowZero,
    ThArrowPlus,
]


@pytest.mark.parametrize("spec", ALL, ids=[spec.name for spec in ALL])
def test_every_class_composes_with_its_ancestors_laws_by_provenance(
    spec: TypeclassTheory,
) -> None:
    composed = spec.composition()
    assert composed.report.status == "passed"
    assert composed.report.name_clash_free
    assert composed.sort_names == ("U",)
    closure = spec.closure()
    extended = [c for c in closure if any(c in d.extends for d in closure)]
    assert [inclusion.label for inclusion in composed.inclusions] == [
        c.name for c in closure
    ] + [f"{c.name}Signature" for c in extended]
    expected_laws = sorted(law.name for c in closure for law in c.equations)
    assert list(composed.equation_names) == expected_laws
    for cls in closure:
        for law in cls.equations:
            image = composed.provenance.image("eq", cls.name, law.name)
            assert image is not None
            assert image == law.name
            assert composed.provenance.members("eq", image) == (
                SymbolRef(node=cls.name, name=law.name),
            )


def test_monadplus_glues_monad_and_alternative_along_applicative() -> None:
    composed = ThMonadPlus.composition()
    assert [c.name for c in ThMonadPlus.closure()] == [
        "ThCombinators",
        "ThFunctor",
        "ThApplicative",
        "ThMonad",
        "ThAlternative",
        "ThMonadPlus",
    ]
    assert len(composed.equation_names) == 3 + 2 + 5 + 6 + 3 + 1
    pure_members = {m.node for m in composed.provenance.members("op", "pure")}
    assert pure_members == {
        "ThApplicative",
        "ThMonad",
        "ThAlternative",
        "ThMonadPlus",
        "ThApplicativeSignature",
        "ThMonadSignature",
        "ThAlternativeSignature",
    }
    assert "bind" in composed.op_names and "alt" in composed.op_names


def test_traversable_glues_functor_and_foldable_along_the_combinators() -> None:
    composed = ThTraversable.composition()
    universe = {m.node for m in composed.provenance.members("sort", "U")}
    assert universe == {
        "ThCombinators",
        "ThFunctor",
        "ThFoldable",
        "ThTraversable",
        "ThCombinatorsSignature",
        "ThFunctorSignature",
        "ThFoldableSignature",
    }


def test_redeclaring_an_inherited_operation_is_refused_with_both_classes() -> None:
    bad = TypeclassTheory(
        name="Bad", operations=(operation("fmap", "f", "xs"),), extends=(ThFunctor,)
    )
    with pytest.raises(CompositionRefused) as caught:
        bad.composition()
    conflict = caught.value.conflict
    assert isinstance(conflict, NameClash)
    assert conflict.classes == (
        (SymbolRef(node="ThFunctor", name="fmap"),),
        (SymbolRef(node="Bad", name="fmap"),),
    )


def test_two_unrelated_declarations_of_one_name_are_not_merged() -> None:
    left = TypeclassTheory(
        name="Left", operations=(operation("foo", "x"),), extends=(ThCombinators,)
    )
    right = TypeclassTheory(
        name="Right", operations=(operation("foo", "x"),), extends=(ThCombinators,)
    )
    both = TypeclassTheory(name="Both", extends=(left, right))
    with pytest.raises(CompositionRefused) as caught:
        both.composition()
    conflict = caught.value.conflict
    assert isinstance(conflict, NameClash)
    assert {m.node for cls in conflict.classes for m in cls} == {"Left", "Right"}


def test_class_extension_is_a_view_that_discharges_every_inherited_law() -> None:
    functor = ThFunctor.theory()
    applicative = ThApplicative.theory()
    check = check_view(
        inclusion_by_names(functor, applicative.name, "functor_into_applicative"),
        functor,
        applicative,
    )
    assert check.status == "passed"
    assert len(check.obligations) == 5
    assert all(isinstance(o, Discharged) for o in check.obligations)
