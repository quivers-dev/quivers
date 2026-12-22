"""A syntax generates ``Σ.S.clashes.V`` beside its constructors.

The grammar is unchanged. A syntax ``Σ`` whose terms of a sort ``S`` can
name a variable other than as a variable of a sort ``V``, as a variable of
another sort or at an argument of an index sort, generates the computation
``Σ.S.clashes.V(t, index)`` in the working compiler. At v0.96.0 no
operation of that name existed.

The new name collides with nothing a released file declares. A
constructor of ``S`` named ``clashes`` is the constructor ``Σ.S.clashes``,
a name one segment shorter than the operation's, and constructors and
computations are read in separate namespaces; a sort named ``clashes`` is
the family ``Σ.clashes``. A released file that declares such a constructor
builds it as ``Σ.S.clashes(t)`` or ``clashes(t)`` and matches it in a
``case``, and each of these reaches the constructor at the target, beside
the generated operations, as the feature's tests check by running such a
file. The probe pins a syntax with a constructor named ``clashes`` whose
terms hold variables of two sorts, so the operation is generated. A search
of the repository corpus, its fenced documentation blocks and test
sources, and the package workspaces found no constructor or sort named
``clashes``.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

CLASHING_SYNTAX = b"""syntax Lambda
    sorts
        Term : object
        Type : object
        Name : data [vocab=["a", "b"]]
    constructors
        Base : Name -> Type
        Forall : (a : Type).Type -> Type
        Const : Name -> Term
        Lam : (ty : Type), (x : Term : ty).Term -> Term
        App : Term, Term -> Term
        TApp : Term, Type -> Term
        clashes : Term -> Term

define make() : Lambda.Term !{} =
    return Lambda.Term.clashes(Const("a"))

define bare() : Lambda.Term !{} =
    return clashes(Const("a"))

define depth(t : Lambda.Term) : Int !{} =
    case t motive => Int
        clashes(inner) =>
            return 7
        _ =>
            return 0
"""
"""A released syntax with a constructor named as the new operation."""

FEATURE = Feature(
    name="term_operations",
    probes=(IdentityProbe(name="constructor-named-clashes", source=CLASHING_SYNTAX),),
)
