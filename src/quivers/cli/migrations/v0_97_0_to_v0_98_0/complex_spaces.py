"""Object spaces of complex coordinates and objects of declared types.

``object X : Complex n`` declares the space of ``n`` complex coordinates,
beside ``object X : Real n``, and ``object P : M.T`` declares an object whose
values are those of a declared type. ``Complex`` stays the builtin scalar
type it was, and a contextual keyword: a name the source binds keeps its
meaning. v0.97.0 refused ``object X : Complex`` (an undefined object or
space) and did not parse ``object X : Complex n``, so no released file
writes either, and every released use of ``Complex`` as a scalar type, alone
or as a tensor's element, keeps its meaning, as the probes show.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

__all__: list[str] = []

FEATURE = Feature(
    name="complex_spaces",
    keywords=(Keyword(word="Complex", policy="contextual"),),
    probes=(
        IdentityProbe(
            name="complex-scalar",
            source=b"""define f(z : Complex) : Complex !{} =
    return z
""",
        ),
        IdentityProbe(
            name="real-and-complex-tensors",
            source=b"""define pair(x : Real[Fin 3], z : Complex[Fin 3]) : Complex[Fin 3] !{} =
    return z
""",
        ),
    ),
)
