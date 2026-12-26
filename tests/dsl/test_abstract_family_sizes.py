"""The sizes of abstract families in a functor's checking program.

A functor body is checked once, with each abstract family of its
parameters standing for every finite type a module may realize it by. A
type built from such a family has a size that is a polynomial in the
family's size atom. Two paths to one family give one atom exactly where
the checker holds the families equal: a sharing constraint, an alias, an
applicative functor applied twice to one argument. A generative functor's
applications have families, and so sizes, of their own.
"""

from __future__ import annotations

import torch

from quivers.dsl import check_module_language, loads
from quivers.dsl.modules import interpret_source
from quivers.qiec import QiecModule
from quivers.qiec._models import QiecModel
from quivers._values import HeldValue
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.types import (
    AbstractAxisExtent,
    IndexTerm,
    IndexVariable,
    TypeExpr,
    size_atoms,
)

VOCABULARY = """\
object Word : {w0, w1, w2}
object Slot : {s0, s1}

signature Vocabulary
    family Words : FinSet
    family Slots : FinSet

module Small : Vocabulary
    export family Words : Type = Word
    export family Slots : Type = Slot

"""


def _checking(source: str) -> QiecModule:
    module = check_module_language(interpret_source(source))
    assert module is not None
    return module


def _parameter_sizes(module: QiecModule, suffix: str) -> tuple[IndexTerm, ...]:
    """The sizes of the first axis of each parameter of one computation."""
    (computation,) = [
        item for item in module.computations if item.name.endswith(suffix)
    ]
    return tuple(_first_size(local.type) for local in computation.parameters)


def _first_size(type_: TypeExpr) -> IndexTerm:
    shape = tensor_shape(type_)
    assert shape is not None
    dimension = shape[1][0]
    assert isinstance(dimension, AbstractAxisExtent)
    return dimension.size


def _atoms(size: IndexTerm) -> tuple[IndexVariable, ...]:
    return size_atoms(size)


def test_a_sharing_constraint_gives_one_atom() -> None:
    module = _checking(
        VOCABULARY
        + "module Joint(S : Vocabulary, T : Vocabulary with family Words = S.Words)\n"
        + "    export define pair(a : Real[S.Words * Bool], b : Real[T.Words * Bool], "
        + "c : Real[T.Slots * Bool]) : Real[S.Words * Bool] !{} =\n"
        + "        return b\n"
    )
    shared, other, unshared = _parameter_sizes(module, ":pair")
    assert shared == other
    assert len(_atoms(shared)) == 1
    assert _atoms(unshared) != _atoms(shared)


def test_an_alias_of_a_family_has_its_atom() -> None:
    module = _checking(
        VOCABULARY
        + "module Aliased(S : Vocabulary)\n"
        + "    family Tokens : Type = S.Words\n"
        + "    export define same(a : Real[S.Words * Bool], b : Real[Tokens * Bool]) "
        + ": Real[Tokens * Bool] !{} =\n"
        + "        return a\n"
    )
    words, tokens = _parameter_sizes(module, ":same")
    assert words == tokens


WRAP = """\
signature Box
    family Item : FinSet

module Wrap(S : Vocabulary) :> Box
    export family Item : Type = S.Words

"""


def test_an_applicative_functor_applied_twice_gives_one_atom() -> None:
    module = _checking(
        VOCABULARY
        + WRAP
        + "module Twice(S : Vocabulary)\n"
        + "    module A = Wrap(S)\n"
        + "    module B = Wrap(S)\n"
        + "    export define same(a : Real[A.Item * Bool], b : Real[B.Item * Bool]) "
        + ": Real[B.Item * Bool] !{} =\n"
        + "        return a\n"
    )
    first, second = _parameter_sizes(module, ":same")
    assert first == second
    assert len(_atoms(first)) == 1


def test_distinct_families_have_distinct_atoms() -> None:
    module = _checking(
        VOCABULARY
        + "module Apart(S : Vocabulary)\n"
        + "    export define two(a : Real[S.Words * Bool], b : Real[S.Slots * Bool]) "
        + ": Real[S.Words * Bool] !{} =\n"
        + "        return a\n"
    )
    words, slots = _parameter_sizes(module, ":two")
    assert words != slots
    assert set(_atoms(words)).isdisjoint(_atoms(slots))


def test_a_functor_applying_another_at_an_abstract_argument_runs_at_an_instance() -> (
    None
):
    """No atom of the inner functor's checking survives into the outer one.

    The outer body applies ``Inner`` at its own abstract parameter, so the
    inner application's families are the outer parameter's; the outer
    body checks, and its instance at ``Small`` computes.
    """
    source = (
        VOCABULARY
        + "module Inner(S : Vocabulary)\n"
        + "    export define ones() : Real[S.Words * S.Slots] !{} =\n"
        + "        return for p : S.Words * S.Slots. 1.0\n\n"
        + "module Outer(S : Vocabulary)\n"
        + "    module I = Inner(S)\n"
        + "    export define total() : Real !{} =\n"
        + "        let t <- I.ones()\n"
        + "        return sum over p : S.Words * S.Slots. t[p]\n\n"
        + "module Run = Outer(Small)\n\n"
        + "define total() : Real !{} =\n"
        + "    Run.total()\n"
    )
    checking = _checking(source)
    atoms = {
        computation.name: sorted(atom.name for atom in _atoms_in(computation.type))
        for computation in checking.computations
    }
    assert atoms["main.Inner:ones"] == ["|main.Inner#S:Slots|", "|main.Inner#S:Words|"]
    assert atoms["main.Inner(main.Outer#S):ones"] == [
        "|main.Outer#S:Slots|",
        "|main.Outer#S:Words|",
    ]
    assert atoms["main.Inner(main.Small):ones"] == []
    assert atoms["main.Outer(main.Small):total"] == []
    assert _scalar(loads(source).run("total", seed=0).value) == 6.0


def _scalar(value: HeldValue) -> float:
    assert isinstance(value, torch.Tensor)
    return float(value)


def _atoms_in(root: QiecModel) -> tuple[IndexVariable, ...]:
    found: list[IndexVariable] = []
    stack: list[QiecModel] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, IndexVariable) and node.size_of is not None:
            found.append(node)
        for name in type(node).__field_specs__:
            pending = [getattr(node, name)]
            while pending:
                value = pending.pop()
                if isinstance(value, tuple):
                    pending.extend(value)
                elif isinstance(value, QiecModel):
                    stack.append(value)
    return tuple(found)


OWNERS = """\
signature Shape
    family Width : FinSet

module Small : Shape
    export family Width : Type = Fin 2

module Owners(S : Shape)
    effect Reader[A : Type]
        ask : A

    instance slot : Reader[Real]

    export define touch(xs : Real[S.Width]) : Real[S.Width] !{slot} =
        let value <- perform slot.ask()
        return xs * value

    export define use(x : Real) : Real !{} =
        return x
"""
"""A functor whose body declares an effectful computation over its parameter's family."""


def test_an_effectful_signature_over_a_parameter_family_checks_unapplied() -> None:
    """The size of ``S.Width`` in ``touch``'s signature is a constant, not a binder."""
    checking = _checking(OWNERS)
    (touch,) = [item for item in checking.computations if item.name.endswith(":touch")]
    atoms = _atoms_in(touch.type)
    assert atoms
    assert {atom.size_of for atom in atoms} == {atoms[0].size_of}


def test_an_effectful_signature_over_a_parameter_family_checks_applied() -> None:
    source = (
        OWNERS
        + "\nmodule Applied = Owners(Small)\n\n"
        + "define check() : Real !{} =\n"
        + "    Applied.use(2.5)\n"
    )
    assert _scalar(loads(source).run("check", seed=0).value) == 2.5
