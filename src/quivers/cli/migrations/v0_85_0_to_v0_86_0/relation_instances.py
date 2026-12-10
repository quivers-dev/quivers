"""Preserve released names when relation weights can be instanced.

The contextual ``instantiate`` starts a relation recipe before ``(``.
A released operand is an identifier, so ``instantiate`` before a comma
or closing parenthesis still names a relation. In module names and
computations it is an ordinary identifier. The collision probe found
``Lambda.Term.instantiate.Term`` in the lambda calculus documentation,
where the qualified name remains one token. No released source is rewritten.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

FEATURE = Feature(
    name="relation_instances",
    keywords=(Keyword(word="instantiate", policy="contextual"),),
    probes=(
        IdentityProbe(
            name="relation-named-instantiate",
            source=b"""object Symbol : FinSet 1
relation instantiate [algebra=markov, states=1]
    input Symbol
    output Symbol
    initial 0 [weight=initial_weight]
    final 0 [weight=final_weight]
relation reused = compose(instantiate, instantiate)
""",
        ),
        IdentityProbe(
            name="instantiate-as-an-ordinary-computation-name",
            source=b"""define instantiate(x : Real) : Real !{} =
    return x

define apply(x : Real) : Real !{} =
    return instantiate(x)
""",
        ),
    ),
)

__all__: list[str] = []
