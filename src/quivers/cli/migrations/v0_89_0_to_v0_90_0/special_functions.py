"""Special-function builtins: incomplete gamma and beta, log-space helpers,
Bessel functions, orthogonal polynomials, spherical harmonics, spline and
polynomial bases, and Gauss rules.

The release adds no grammar rule. A call such as ``betainc(a, b, x)``,
``legendre_table(x, size=6)`` or ``gauss_hermite(size=9,
kind="probabilists")`` parses at both revisions as a `let_call`, with
`let_named_argument` children for a static option. At v0.89.0 the checked
lowering refused a call of these names in value position (no builtin had
the name, and a user computation is called by ``<-``) and refused named
arguments outside distribution families, so the release gives a meaning
only to source that did not check.

The new pointwise builtins are the names of
[`NUMERICAL_SPECIAL_FUNCTIONS`][quivers.qiec.primitives.NUMERICAL_SPECIAL_FUNCTIONS];
the new tensor kernels are those of
[`quivers.qiec.kernels.special`][quivers.qiec.kernels.special]. Builtin
names resolve after every name the source binds: a computation of one of
these names is still called by ``<-``, and a parameter, local binding or
lambda parameter of the name still shadows the builtin in value position.
The words stay identifiers everywhere, so each is a contextual keyword,
and the probes below parse identically at both revisions.

The keyword collision probe over the corpus and the fenced documentation
blocks finds ``finite`` in prose, in a string literal and as the name of a
computation of ``std.math``, and ``erfcx``, ``i0``, ``i1`` and
``bernstein`` only in prose and mathematics. A computation of a builtin's
name keeps its meaning, so the probes cover a computation, parameters,
locals and a lambda parameter of these names.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_NEW_BUILTINS = (
    "assoc_legendre",
    "assoc_legendre_normalized",
    "assoc_legendre_table",
    "bernstein",
    "bernstein_basis",
    "betainc",
    "betaincc",
    "bspline_basis",
    "chebyshev_t",
    "chebyshev_u",
    "cyclic_bspline_basis",
    "erfcx",
    "finite",
    "fourier_basis",
    "gammainc",
    "gammaincc",
    "gauss_hermite",
    "gauss_jacobi",
    "gauss_laguerre",
    "gauss_legendre",
    "gegenbauer",
    "hermite",
    "hermite_e",
    "i0",
    "i0e",
    "i1",
    "i1e",
    "ispline_basis",
    "jacobi",
    "laguerre",
    "legendre",
    "legendre_table",
    "log1pexp",
    "log_add",
    "log_betainc",
    "log_betaincc",
    "log_diff",
    "log_gammainc",
    "log_gammaincc",
    "mspline_basis",
    "natural_spline_basis",
    "ndtr",
    "ndtri",
    "polygamma",
    "sinc",
    "sph_harm_real",
    "sph_harm_real_table",
    "xlog1py",
    "xlogy",
)

FEATURE = Feature(
    name="special_functions",
    keywords=tuple(Keyword(word=word, policy="contextual") for word in _NEW_BUILTINS),
    probes=(
        IdentityProbe(
            name="computation-named-like-a-builtin",
            source=b"""define finite(x : Real) : Bool !{} =
    return x - x == 0.0

define use(x : Real) : Bool !{} =
    let f <- finite(x)
    return f
""",
        ),
        IdentityProbe(
            name="parameters-and-locals-named-like-builtins",
            source=b"""define use(legendre : Real, i0 : Real[Fin 3]) : Real !{} =
    let sinc = sum(i0)
    let hermite = x -> x * legendre
    let jacobi = hermite(sinc)
    return jacobi
""",
        ),
        IdentityProbe(
            name="special-function-calls",
            source=b"""define use(a : Real, b : Real, x : Real) : Real !{} =
    let p = betainc(a, b, x) + gammaincc(a, x)
    let s = log_add(log1pexp(x), xlogy(a, b))
    let q = legendre(3, x) + sph_harm_real(2, -1, a, b)
    return p + s + q + polygamma(1, a)
""",
        ),
        IdentityProbe(
            name="special-kernel-calls",
            source=b"""define use(x : Real[Fin 5], k : Real[Fin 11]) : Real !{} =
    let table = legendre_table(x, size=6)
    let basis = bspline_basis(x, k, degree=3)
    let rule = gauss_hermite(size=9, kind="probabilists")
    return sum(table) + sum(basis) + sum(rule.weights * rule.nodes)
""",
        ),
    ),
)


__all__: list[str] = []
