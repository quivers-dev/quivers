"""Program, module, and morphism items, and inclusion, in signatures.

The release adds three grammar rules. ``program_spec`` states a program by
its header and the type of its value, ``program p(x : Real) : A -> B
[effects = [Sample]] returns T``; ``module_spec`` states a nested module by
the signature it matches, ``module M : S``; and ``signature_include``,
``include S``, which a signature body alone admits, makes the items of
``S`` the signature's own. Each is a new construct: at v0.89.0 a program in
a signature needed a body, and a bodiless ``module M : S`` and ``include``
did not parse, so no released source changes shape. A morphism without an
initializer, and every other declaration a signature may hold, were refused
as signature items at v0.89.0 and are items now, so no source that checked
changes meaning.

The words ``returns`` and ``include`` become keywords only where the new
rules read them: ``returns`` after a program header, ``include`` at the
start of a signature item. The keyword collision probe over the corpus and
the fenced documentation blocks finds ``include`` as a computation
parameter in the effects reference; both words stay identifiers everywhere
else, so each is a contextual keyword, and the probes below parse
identically at both revisions.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

FEATURE = Feature(
    name="signature_items",
    keywords=(
        Keyword(word="include", policy="contextual"),
        Keyword(word="returns", policy="contextual"),
    ),
    probes=(
        IdentityProbe(
            name="parameters-named-include-and-returns",
            source=b"""define weighted(include : Bool, returns : Int) : Int !{} =
    if include then
        return returns
    else
        return 0
""",
        ),
        IdentityProbe(
            name="locals-named-include-and-returns",
            source=b"""define use(x : Real) : Real !{} =
    let include = x * 2.0
    let returns = include + 1.0
    return returns
""",
        ),
        IdentityProbe(
            name="module-with-ascription-and-body",
            source=b"""signature Carrier
    family T : Type

module Ints : Carrier
    export family T : Type = Int
""",
        ),
        IdentityProbe(
            name="program-with-options",
            source=b"""object Row : FinSet 4
program draw(scale : Real) : Row -> Row [effects = [Sample]]
    let z <- sample Normal(loc=0.0, scale=scale)
    return z
export draw
""",
        ),
    ),
)

__all__: list[str] = []
