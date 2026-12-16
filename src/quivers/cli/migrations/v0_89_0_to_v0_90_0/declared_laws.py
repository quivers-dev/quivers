"""Distribution families and bijectors declared in QVR.

The release adds two declarations, ``distribution NAME[binders](params)
[options] : TYPE`` and ``bijector NAME[binders](params) [options] : A -> B``,
each followed by an indented block of ``define`` members. Neither form
parsed at v0.89.0, so the hop is the identity on every file that did.

Both words are contextual keywords: each is a keyword only where a
declaration can start. The keyword collision probe over the corpus and the
fenced documentation blocks finds no use of ``distribution`` as a name, and
finds ``bijector`` as the name of a draw argument
(``Pushforward(base=..., bijector=Exp)`` in a transpile fixture). The probes
below show that a draw argument, a parameter, and a computation spelled
like either word parse identically at both revisions.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

FEATURE = Feature(
    name="declared_laws",
    keywords=(
        Keyword(word="distribution", policy="contextual"),
        Keyword(word="bijector", policy="contextual"),
    ),
    probes=(
        IdentityProbe(
            name="draw-argument-named-bijector",
            source=b"""program p : Unit -> Unit
    observe y <- Pushforward(base=Normal(loc=0.0, scale=1.0), bijector=Exp)
    return y
""",
        ),
        IdentityProbe(
            name="parameters-named-distribution-and-bijector",
            source=b"""define scale(distribution : Real, bijector : Real) : Real !{} =
    return distribution * bijector
""",
        ),
        IdentityProbe(
            name="computation-named-distribution",
            source=b"""define distribution(x : Real) : Real !{} =
    return 2.0 * x

define use(x : Real) : Real !{} =
    let a <- distribution(x)
    return a
""",
        ),
    ),
)


__all__: list[str] = []
