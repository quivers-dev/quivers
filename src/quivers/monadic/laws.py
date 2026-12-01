"""Runtime checks of the functor and monad laws.

Each function takes a typeclass instance and a small set of
representative objects or morphisms, then asserts that the relevant
laws hold to within numerical tolerance by comparing the tensors of
the two sides of each equation.

The same laws are equations of the theories in
[`quivers.monadic.theories`][quivers.monadic.theories], stated there
first-order over a universe of combinators, so a law is stated once as
a Python predicate on tensors and once as a theory equation that
panproto composes, transports along views, and checks in finite models.

References
----------
- Hughes, J. (2000). *Generalising monads to arrows*. Science of
  Computer Programming, 37(1-3), 67-111.
  [doi:10.1016/S0167-6423(99)00023-4](https://doi.org/10.1016/S0167-6423(99)00023-4)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import didactic.api as dx
import torch

from quivers.core.morphisms import FiniteMorphism, Morphism, observed
from quivers.core.morphisms import identity as id_
from quivers.core.objects import SetObject
from quivers.monadic.typeclasses import (
    Functor,
    InstanceError,
    Monad,
    Typeclass,
    signature_of,
)


_TOL = 1e-5


def _close(t1: torch.Tensor, t2: torch.Tensor) -> bool:
    """Tensor approximate equality within `_TOL`."""
    if t1.shape != t2.shape:
        return False
    return bool(torch.allclose(t1, t2, atol=_TOL, rtol=_TOL))


def check_functor_laws(
    inst: Functor, A: SetObject, B: SetObject, C: SetObject, f: Morphism, g: Morphism
) -> None:
    """Assert the two functor laws hold for ``inst`` on the given data.

    Laws:

    - identity:    ``F(id_A) = id_{F(A)}``
    - composition: ``F(g ∘ f) = F(g) ∘ F(f)``

    Parameters
    ----------
    inst : Functor
        The functor under test.
    A, B, C : SetObject
        The objects ``f`` and ``g`` connect.
    f : Morphism
        A morphism ``A → B``.
    g : Morphism
        A morphism ``B → C``.

    Raises
    ------
    AssertionError
        If either law fails.
    """
    fA = inst.fmap_obj(A)
    fid_lhs = inst.fmap(A, A, id_(A)).tensor
    fid_rhs = id_(fA).tensor
    assert _close(fid_lhs, fid_rhs), "Functor identity law violated"

    F_composed = inst.fmap(A, C, f >> g).tensor
    F_then = (inst.fmap(A, B, f) >> inst.fmap(B, C, g)).tensor
    assert _close(F_composed, F_then), "Functor composition law violated"


def check_monad_laws(inst: Monad, A: SetObject) -> None:
    """Assert the three monad laws hold for ``inst`` at ``A``.

    Laws, in terms of ``pure`` and ``join``:

    - left unit:     ``join_A ∘ pure_{F(A)} = id_{F(A)}``
    - right unit:    ``join_A ∘ F(pure_A) = id_{F(A)}``
    - associativity: ``join_A ∘ F(join_A) = join_A ∘ join_{F(A)}``

    The check materializes ``F(F(F(A)))``, so ``A`` should be small for
    instances whose carrier grows quickly, such as function spaces.

    Parameters
    ----------
    inst : Monad
        The monad under test.
    A : SetObject
        The object at which the laws are checked.

    Raises
    ------
    AssertionError
        If any law fails.
    """
    fA = inst.fmap_obj(A)
    ffA = inst.fmap_obj(fA)
    join_A = inst.join(A)
    id_fA = id_(fA).tensor

    left = (inst.pure(fA) >> join_A).tensor
    assert _close(left, id_fA), "Monad left unit law violated"

    right = (inst.fmap(A, fA, inst.pure(A)) >> join_A).tensor
    assert _close(right, id_fA), "Monad right unit law violated"

    inner_first = (inst.fmap(ffA, fA, join_A) >> join_A).tensor
    outer_first = (inst.join(fA) >> join_A).tensor
    assert _close(inner_first, outer_first), "Monad associativity law violated"


class LawCheck(dx.Model):
    """How one law of a typeclass's theory fared on an instance.

    Attributes
    ----------
    law : str
        The law's name in the class's theory (`quivers.monadic.theories`).
    status : Literal["checked", "assumed"]
        ``checked`` when its tensor counterpart held, numerically, at the
        objects in ``checked_at`` (evidence at those objects, not a proof
        for every object); ``assumed`` when the law has no counterpart that
        the instance's operations evaluate (a law about the theory's
        combinators), so it is recorded rather than passed.
    checked_at : tuple[str, ...]
        The objects a checked law was evaluated at.
    """

    law: str
    status: Literal["checked", "assumed"]
    checked_at: tuple[str, ...] = ()


def _fixed_function(A: SetObject, B: SetObject, shift: int) -> Morphism:
    """A deterministic function ``A -> B``, ``i -> (i + shift) mod |B|``."""
    data = torch.zeros(A.size, B.size)
    for index in range(A.size):
        data[index, (index + shift) % B.size] = 1.0
    return observed(A, B, data)


def _table(morphism: Morphism) -> torch.Tensor:
    """The tensor of a finite morphism, which every law check compares."""
    if not isinstance(morphism, FiniteMorphism):
        raise TypeError(
            f"a law check compares finite morphisms, not {type(morphism).__name__}"
        )
    return morphism.tensor


def _evaluations(
    instance: Functor, typeclass: Typeclass, A: SetObject
) -> dict[str, Callable[[], bool]]:
    """The laws of a class whose tensor counterparts an instance evaluates."""
    found: dict[str, Callable[[], bool]] = {}
    f = _fixed_function(A, A, 1)
    g = _fixed_function(A, A, 2)
    found["functor_identity"] = lambda: _close(
        _table(instance.fmap(A, A, id_(A))), _table(id_(instance.fmap_obj(A)))
    )
    found["functor_composition"] = lambda: _close(
        _table(instance.fmap(A, A, f >> g)),
        _table(instance.fmap(A, A, f) >> instance.fmap(A, A, g)),
    )
    if issubclass(typeclass, Monad) and isinstance(instance, Monad):
        monad = instance
        fA = monad.fmap_obj(A)
        found["monad_left_unit"] = lambda: _close(
            _table(monad.pure(fA) >> monad.join(A)), _table(id_(fA))
        )
        found["monad_right_unit"] = lambda: _close(
            _table(monad.fmap(A, fA, monad.pure(A)) >> monad.join(A)), _table(id_(fA))
        )
        found["monad_associativity"] = lambda: _close(
            _table(monad.fmap(monad.fmap_obj(fA), fA, monad.join(A)) >> monad.join(A)),
            _table(monad.join(fA) >> monad.join(A)),
        )
    return found


def check_typeclass_laws(
    instance: Functor, typeclass: Typeclass, A: SetObject
) -> tuple[LawCheck, ...]:
    """Check an instance against every law of its class's theory, by name.

    The laws are those of the class's theory and every theory it extends
    (`signature_of(typeclass).laws`). A law whose counterpart on tensors
    the instance's operations evaluate is checked at ``A``: the functor
    identity and composition laws, and the monad unit and associativity
    laws in their ``join`` form. Every other law (the combinator and
    coherence equations of the theory) is recorded as assumed.

    Parameters
    ----------
    instance : Functor
        The instance.
    typeclass : Typeclass
        The class it is an instance of.
    A : SetObject
        A small object the laws are checked at.

    Returns
    -------
    tuple[LawCheck, ...]
        One record per law, in the theory's order.

    Raises
    ------
    InstanceError
        With code ``signature-mismatch`` naming the first law that fails.
    """
    evaluations = _evaluations(instance, typeclass, A)
    checks: list[LawCheck] = []
    for law in signature_of(typeclass).laws:
        evaluate = evaluations.get(law)
        if evaluate is None:
            checks.append(LawCheck(law=law, status="assumed"))
            continue
        if not evaluate():
            raise InstanceError(
                "signature-mismatch",
                f"{type(instance).__name__} does not satisfy law {law!r} of class "
                f"{typeclass.__name__} at {A.name}",
            )
        checks.append(LawCheck(law=law, status="checked", checked_at=(str(A.name),)))
    return tuple(checks)


__all__ = [
    "LawCheck",
    "check_functor_laws",
    "check_monad_laws",
    "check_typeclass_laws",
]
