"""A deduction bound that fixes the semiring of the deductions it admits.

The grammar gains one optional field and drops nothing. A signature
expression ``Deduction extends S`` may carry the deduction header's
semiring parameter, ``Deduction[W = I] extends S``, at a computation's
module parameter and at a functor's parameter. At v0.96.0 a bracket after
``Deduction`` was a syntax error, so no released file writes the form.

The unbracketed bound keeps its items: the item family and one
constructor per atom of ``S``. It also states the members every deduction
provides, the weight sort ``W`` with the semiring operations, the weighted
fact list and the queries over it, which no released source could name
through a parameter, and an atom of ``S`` named as one of them keeps its
name, the member being withheld. A search of the repository corpus, its
fenced documentation blocks and test sources, and the package workspaces
found no bracket after ``Deduction``. It found atoms named as a provided
member only as ``W``, in deductions and in deduction signatures no bound
names. The probes pin a parameter and a functor parameter bounded by
``Deduction extends S`` and an unbounded ``Deduction`` parameter, the
released forms the new one extends.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe

FEATURE = Feature(
    name="deduction_bounds",
    probes=(
        IdentityProbe(
            name="computation-parameter",
            source=b"""deduction signature Core
    atoms need, done, W
    rule finish : need(X) |- done(X)

define read(module D : Deduction extends Core, i : D.Item) : D.Item !{} =
    return D.done(D.W)
""",
        ),
        IdentityProbe(
            name="functor-parameter",
            source=b"""deduction signature Core
    atoms need, done
    rule finish : need(X) |- done(X)

module Uses(D : Deduction extends Core)
    export define finished(i : D.Item) : D.Item !{} =
        return D.done(i)
""",
        ),
        IdentityProbe(
            name="unbounded-parameter",
            source=b"""define plain(module D : Deduction, i : D.Item) : Int !{} =
    return 0
""",
        ),
    ),
)

__all__: list[str] = []
