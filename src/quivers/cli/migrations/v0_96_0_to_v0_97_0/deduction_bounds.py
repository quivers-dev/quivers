"""A deduction bound that fixes the semiring of the deductions it admits.

The grammar gains one optional field and drops nothing. A signature
expression ``Deduction extends S`` may carry the deduction header's
semiring parameter, ``Deduction[W = I] extends S``. At v0.96.0 a bracket
after ``Deduction`` was a syntax error, so no released file writes the form.

The unbracketed bound keeps its items: the item family and one
constructor per atom of ``S``. It also states the members every deduction
provides, the weight sort ``W`` with the semiring operations, the weighted
fact list and the queries over it, which no released source could name
through a parameter, and an atom of ``S`` named as one of them keeps its
name, the member being withheld.

A bound applies at a computation's module parameter, ``define f(module D :
Deduction extends S)``. A functor takes modules, and a deduction is not
one, so a functor parameter bounded by a deduction signature admits no
argument. At v0.96.0 such a parameter was accepted at the declaration and
every application of the functor was refused at its argument; the working
compiler refuses the declaration. No rewrite turns a functor into
computations, so the hop refuses the parameter at its name, naming the
computation parameter that takes a deduction.

A search of the repository corpus, its fenced documentation blocks and test
sources, and the package workspaces found no bracket after ``Deduction`` in
a released file and no released functor parameter bounded by a deduction
signature. It found atoms named as a provided member only as ``W``, in
deductions and in deduction signatures no bound names. The probes pin a
computation parameter bounded by ``Deduction extends S``, an unbounded
``Deduction`` parameter, and a functor parameter bounded by a signature.
"""

from __future__ import annotations

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import Cut, Edit, Feature, IdentityProbe, refusal

__all__: list[str] = []


def _refuse_functor_deduction_bound(view: SchemaView, vid: str) -> list[Edit]:
    """Refuse a functor parameter bounded by a deduction signature.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        A ``module_parameter``, which only a functor declares.

    Returns
    -------
    list[Edit]
        Nothing, when the parameter is bounded by a module signature.

    Raises
    ------
    MigrationError
        At the name of a parameter bounded by ``Deduction extends S``.
    """
    signature = view.field(vid, "signature")
    if signature is None:
        return []
    core = view.field(signature, "core")
    if core is None:
        return []
    name = view.field(vid, "name")
    if name is None:
        return []
    parameter = view.text(name)
    raise refusal(
        view,
        view.span(name)[0],
        f"the functor parameter {parameter!r} is bounded by a deduction "
        "signature, but a functor takes modules and a deduction is not one, so "
        "no application could satisfy it",
        f"a computation's module parameter, `define f(module {parameter} : "
        f"Deduction extends {view.text(core)})`, for each computation of the "
        "functor that reads the deduction",
    )


_CORE = b"""deduction signature Core
    atoms need, done
    rule finish : need(X) |- done(X)

"""

FEATURE = Feature(
    name="deduction_bounds",
    vertex_collectors={"module_parameter": _refuse_functor_deduction_bound},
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
            name="unbounded-parameter",
            source=b"""define plain(module D : Deduction, i : D.Item) : Int !{} =
    return 0
""",
        ),
        IdentityProbe(
            name="functor-parameter-bounded-by-a-signature",
            source=b"""signature Counter
    define count() : Int !{}

module Twice(C : Counter)
    export define doubled() : Int !{} =
        let n <- C.count()
        return n + n
""",
        ),
    ),
    cuts=(
        Cut(
            name="functor-parameter-bounded-by-a-deduction-signature",
            source=_CORE
            + b"""module Uses(D : Deduction extends Core)
    export define finished(i : D.Item) : D.Item !{} =
        return D.done(i)
""",
            line=5,
            column=13,
            replacement="`define f(module D : Deduction extends Core)`",
        ),
    ),
)
