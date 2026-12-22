"""Scopes and instantiation in deduction patterns over a syntax with binders.

The grammar gains two alternatives and drops nothing. An argument of an
applied pattern may be a scope ``x y. body``, which fills an argument that
a constructor of a syntax binds, and the sort of a rule's binder may carry
a scope bound, ``T : Logic.Term[N]``. At v0.96.0 both were syntax errors,
so no released file writes either.

A bracketed pattern ``A[t]`` keeps its parse. At a position whose sort is
a term of a syntax it instantiates the body ``A`` holds at ``t``; at every
other position it is a featured category, as before. A position of a
syntax sort is a slot that holds data, which did not parse at v0.96.0, so
a released bracketed pattern is never at one and keeps its meaning. A
search of the repository corpus, its fenced documentation blocks and test
sources, and the package workspaces found no bracketed pattern at a
position whose sort is a syntax. The probes below pin a featured category
in a span and a rule telescope, the two released forms whose spelling the
new ones share.

In a premise, an instantiation at distinct variable terms abstracts the
matched term at those variables, whether the scopes around it bind them
or they are free in the item, ``M[Logic.Term.var(N)]``; it means that the
body has no free occurrence of them. The meaning is given to forms that
only parse at a syntax-sorted position, which no released file has, so no
released program changes meaning and the grammar is unchanged.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe

FEATURE = Feature(
    name="syntax_binders",
    probes=(
        IdentityProbe(
            name="featured-category",
            source=b"""object Word : FinSet 4

deduction Agree : Word -> Word [start=S]
    atoms NP[num : Num], VP[num : Num], S, sg, pl
    categories Num = sg, pl
    rule s : span(I, K, NP[n]), span(K, J, VP[n]) |- span(I, J, S)
""",
        ),
        IdentityProbe(
            name="rule-telescope",
            source=b"""object Word : FinSet 4

deduction G : Word -> Word [start=S]
    atoms S, Fwd, Dir, right
    categories Dir = right
    rule forward[n : Nat, e : Dir] : span(I, K, Fwd(X, Y)), span(K, J, Y |e Z ... n) |- span(I, J, X |e Z ... n)
""",
        ),
    ),
)

__all__: list[str] = []
