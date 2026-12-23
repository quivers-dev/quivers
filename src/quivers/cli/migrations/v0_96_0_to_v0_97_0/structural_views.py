"""Views into a deduction signature, read as structural laws.

The grammar is unchanged. Two forms that parse at both revisions gain a
meaning: a ``view`` whose codomain is a deduction signature, mapping a
theory's sorts to ``Item`` and its operations to item templates, and an
``extends`` clause of a deduction or deduction signature that names such a
view beside the signature it maps into. The deduction is then taken modulo
the equations of the view's theory.

At v0.96.0 the checker refused both forms. A view's codomain had to be a
theory declared before it, so ``view v : T -> Sig`` with a deduction
signature ``Sig`` was refused with "'Sig' is not a theory declared before
this point", and ``extends v`` was refused because ``v`` names no deduction
signature in scope. No released source that checked can therefore change
meaning. A search of the repository corpus (documentation, gallery, tests
and the standard library) and of the package workspaces found three views,
every one between two theories, and no ``extends`` naming a view, so the
hop rewrites nothing. The probes below parse to the same tree at both
revisions, and the views between theories keep their meaning.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe

FEATURE = Feature(
    name="structural_views",
    probes=(
        IdentityProbe(
            name="view-into-a-deduction-signature",
            source=b"""theory NL
    sorts Structure
    operations
        fork : Structure, Structure -> Structure

theory NLP
    include NL
    equations
        exchange : fork(x, y) = fork(y, x)

deduction signature Base
    atoms plain, fork, s, pair, goal, a, b

view plain_nlp : NLP -> Base
    Structure => Item
    fork(x, y) => fork(plain, x, y)
""",
        ),
        IdentityProbe(
            name="deduction-extending-a-view",
            source=b"""object Word : FinSet 1
deduction G : Word -> Word
    extends Base, plain_nlp
    rule split : s(fork(plain, X, Y)) |- pair(X, Y)
""",
        ),
        IdentityProbe(
            name="view-between-theories",
            source=b"""theory Monoid
    sorts M
    operations
        unit : -> M
        mul : M, M -> M
    equations
        left : mul(unit, x) = x

view identity : Monoid -> Monoid
    M => M
    unit => unit
    mul(x, y) => mul(x, y)
""",
        ),
    ),
)

__all__: list[str] = []
