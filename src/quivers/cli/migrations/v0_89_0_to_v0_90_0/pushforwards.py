"""Pushforwards through registered bijectors.

The release adds no grammar rule. ``Transformed(base=d, transforms=b)``
parses at both revisions as a family application whose ``transforms``
argument is a name, a call, or a list. At v0.89.0 the argument named one of
six bijectors that take no parameters (``Identity``, ``Exp``, ``Log``,
``Sigmoid``, ``Logit``, ``Softplus``), and a call such as
``Affine(loc=t0, scale=1.0)`` or a chain ``[Exp, Affine(loc=x, scale=2.0)]``
was refused when the module was checked. The release gives those forms a
meaning and keeps the meaning of every form that checked: a name in the
``transforms`` position still denotes the same bijection, and a law pushed
through it keeps its density.

The bijector names the release adds are ``Affine``, ``StickBreaking``,
``Linear``, ``LowerTriangular``, ``UpperTriangular``, ``CholeskyAffine``,
and the matrix-manifold maps ``Cayley``, ``SymmetricExp``,
``CholeskyProduct`` and ``Householder``.
They resolve only in the ``transforms`` position of a pushforward, so each
is a contextual keyword: a declaration, parameter, or binding of one of
these names elsewhere keeps its meaning. The keyword collision probe over
the corpus and the fenced documentation blocks finds one declaration of
these words, ``deduction Linear`` in an example, which the probe below
parses identically at both revisions.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_NEW_BIJECTORS = (
    "Affine",
    "Cayley",
    "CholeskyAffine",
    "CholeskyProduct",
    "Householder",
    "Linear",
    "LowerTriangular",
    "StickBreaking",
    "SymmetricExp",
    "UpperTriangular",
)

FEATURE = Feature(
    name="pushforwards",
    keywords=tuple(Keyword(word=word, policy="contextual") for word in _NEW_BIJECTORS),
    probes=(
        IdentityProbe(
            name="pushforward-through-a-named-bijector",
            source=b"""object Row : FinSet 3

program expo(y : Real[Fin Row]) : Row -> Row
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Transformed(base=Normal(loc=mu, scale=1.0), transforms=Exp)
    return mu
""",
        ),
        IdentityProbe(
            name="pushforward-through-a-parametric-chain",
            source=b"""object Row : FinSet 3

program chain(y : Real[Fin Row], x : Real[Fin Row]) : Row -> Row
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Transformed(base=Normal(loc=mu, scale=0.5), transforms=[Exp, Affine(loc=x, scale=2.0)])
    return mu
""",
        ),
        IdentityProbe(
            name="pushforward-spelling-with-bijector",
            source=b"""program p : Unit -> Unit
    observe y <- Pushforward(base=Normal(loc=0.0, scale=1.0), bijector=Exp)
    return y
""",
        ),
        IdentityProbe(
            name="computation-named-like-a-bijector",
            source=b"""define Linear(x : Real) : Real !{} =
    return 2.0 * x

define use(x : Real) : Real !{} =
    let a <- Linear(x)
    return a
""",
        ),
    ),
)


__all__: list[str] = []
