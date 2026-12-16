"""Products of sizes and product axes.

The release adds no grammar rule. ``nat_mul(n, m)`` parses at both
revisions as an index application, the rule ``nat_add(n, m)`` already
uses, and at v0.89.0 the checked lowering refused it as a named index
constructor outside a user index sort. ``flatten(x)`` and
``unflatten(x, inner=m)`` parse at both revisions as a `let_call` with
`let_named_argument` children, and at v0.89.0 no builtin had either name
and named arguments were refused outside distribution families. The
release thus gives a meaning only to source that did not check.

Builtin names resolve after every name the source binds: a computation
named ``flatten`` is still called by ``<-``, and a parameter, local
binding or lambda parameter of either name still shadows the builtin in
value position. ``nat_mul`` is read as the size product only where a Nat
index is expected, so a user index sort keeps any constructor of that
name. Each word stays an identifier everywhere, a contextual keyword, and
the probes below parse identically at both revisions.

The keyword collision probe over the corpus and the fenced documentation
blocks finds ``flatten`` only in prose and in Python, and ``unflatten``
and ``nat_mul`` nowhere; the probes cover a computation, parameters,
locals and a lambda parameter of these names, and an index constructor
named ``nat_mul``.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

FEATURE = Feature(
    name="size_arithmetic",
    keywords=tuple(
        Keyword(word=word, policy="contextual")
        for word in ("flatten", "nat_mul", "unflatten")
    ),
    probes=(
        IdentityProbe(
            name="computation-named-like-a-reshape",
            source=b"""define flatten(x : Real, y : Real) : Real !{} =
    return x * y

define use(x : Real) : Real !{} =
    let s <- flatten(x, 2.0)
    return s
""",
        ),
        IdentityProbe(
            name="parameters-and-locals-named-like-reshapes",
            source=b"""define use(flatten : Real, unflatten : Real[Fin 3]) : Real !{} =
    let total = sum(unflatten)
    let scale = nat_mul -> nat_mul * flatten
    return scale(total)
""",
        ),
        IdentityProbe(
            name="index-constructor-named-nat-mul",
            source=b"""index Size = One | nat_mul(Size, Size)

family Box(s : Size) : Type
    constructor Wrap[t : Size] : Real -> Box(t)

define unwrap[s : Size](b : Box(nat_mul(s, One))) : Real !{} =
    case b
        Wrap[t](x) =>
            return x
""",
        ),
        IdentityProbe(
            name="sizes-and-reshapes",
            source=b"""define use[n : Nat, m : Nat](x : Real[Fin n, Fin m]) : Real[Fin nat_mul(m, n)] !{} =
    let y = flatten(x)
    let z = unflatten(y, inner=m)
    return flatten(z)
""",
        ),
    ),
)


__all__: list[str] = []
