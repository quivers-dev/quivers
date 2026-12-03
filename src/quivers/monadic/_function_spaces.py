"""Finite function spaces ``[A -> B]`` as flat finite sets.

Each element of ``[A -> B]`` is a total function, indexed by the flat
row-major enumeration of its outputs. The function-space monad instances,
the default derivations of `quivers.monadic.typeclasses`, and the free
monad of `quivers.monadic.algebraic` share this encoding.
"""

from __future__ import annotations

import torch

from quivers.core.algebras import PRODUCT_FUZZY, Algebra
from quivers.core.morphisms import Morphism, observed
from quivers.core.objects import FinSet, SetObject


def _function_space(domain: SetObject, codomain: SetObject) -> FinSet:
    """Encode ``[A → B]`` as a `FinSet` of cardinality ``|B|^|A|``.

    Each element is a *total function* ``A → B``, indexed by the
    flat enumeration of all such functions in row-major order over
    inputs. The bijection ``flat ↔ tuple-of-outputs`` is computed
    by `_decode_function`.
    """
    card = codomain.size**domain.size
    return FinSet(
        name=f"[{domain!s}→{codomain!s}]",
        cardinality=card,
    )


def _decode_function(
    flat_index: int, domain_size: int, codomain_size: int
) -> tuple[int, ...]:
    """Decode a flat function-space index to its output tuple."""
    outputs = [0] * domain_size
    rem = flat_index
    for i in range(domain_size - 1, -1, -1):
        outputs[i] = rem % codomain_size
        rem //= codomain_size
    return tuple(outputs)


def _function_table(
    f: Morphism, domain_size: int, codomain_size: int, partial: bool = False
) -> list[int]:
    """Read a morphism as a function between flat index sets.

    The function-space instances are monads on finite sets and
    functions, so their ``fmap`` and ``lift_a2`` accept a morphism only
    when it is a function: every row has exactly one entry equal to the
    algebra's unit and every other entry equal to its zero.

    Parameters
    ----------
    f : Morphism
        The morphism, with ``domain_size`` rows and ``codomain_size``
        columns once flattened.
    domain_size : int
        The size of the flattened domain.
    codomain_size : int
        The size of the flattened codomain.
    partial : bool
        Accept a partial function: a row that is all zero is undefined
        and reported as ``-1``.

    Returns
    -------
    list[int]
        ``table[i]`` is the flat index of the image of ``i``, or ``-1``
        where a partial function is undefined.

    Raises
    ------
    ValueError
        If some row of ``f`` is not the indicator of a single element
        (or, with ``partial``, all zero).
    """
    algebra = f.algebra
    unit = float(algebra.unit) if isinstance(algebra, Algebra) else 1.0
    zero = float(algebra.zero) if isinstance(algebra, Algebra) else 0.0
    rows = f.tensor.detach().reshape(domain_size, codomain_size)
    table: list[int] = []
    for i in range(domain_size):
        row = rows[i]
        hits = [j for j in range(codomain_size) if abs(float(row[j]) - unit) <= 1e-6]
        rest_zero = all(
            abs(float(row[j]) - zero) <= 1e-6 or j in hits for j in range(codomain_size)
        )
        if partial and not hits and rest_zero:
            table.append(-1)
            continue
        if len(hits) != 1 or not rest_zero:
            raise ValueError(
                "the function-space monad instances act on functions; row "
                f"{i} of the morphism is not the indicator of one element"
            )
        table.append(hits[0])
    return table


def _curry(f: Morphism, A: SetObject, B: SetObject, C: SetObject) -> Morphism:
    """Curry a function ``A x B -> C`` into ``A -> [B -> C]``.

    Parameters
    ----------
    f : Morphism
        A morphism from the product of ``A`` and ``B`` to ``C`` that is a
        function: every row the indicator of one element.
    A, B, C : SetObject
        Its factors and codomain.

    Returns
    -------
    Morphism
        The function sending ``a`` to the element of ``[B -> C]`` whose
        output at ``b`` is ``f(a, b)``, over ``f``'s algebra.

    Raises
    ------
    ValueError
        If ``f`` is not a function.
    """
    algebra = f.algebra if isinstance(f.algebra, Algebra) else PRODUCT_FUZZY
    table = _function_table(f, A.size * B.size, C.size)
    space = _function_space(B, C)
    data = torch.full((A.size, space.cardinality), float(algebra.zero))
    for a in range(A.size):
        flat = 0
        for b in range(B.size):
            flat = flat * C.size + table[a * B.size + b]
        data[a, flat] = float(algebra.unit)
    return observed(A, space, data.reshape(*A.shape, *space.shape), algebra=algebra)
