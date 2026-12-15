"""Dense linear-algebra builtins.

The release adds no grammar rule. A call such as ``solve(a, b)``,
``svd(a, full=true)`` or ``pinv(a, 1e-10)`` parses at both revisions as a
`let_call`, with `let_named_argument` children for a static option. At
v0.89.0 the checked lowering refused a call of these names in value
position (no builtin had the name, and a user computation is called by
``<-``) and refused named arguments outside distribution families, so the
release gives a meaning only to source that did not check.

The new builtin names are ``transpose``, ``adjoint``, ``diag``,
``diagonal``, ``trace``, ``outer``, ``kron``, ``solve``,
``triangular_solve``, ``cholesky_solve``, ``inverse``, ``det``,
``slogdet``, ``logdet_pd``, ``eigh``, ``eigvalsh``, ``svd``, ``svdvals``,
``qr``, ``pinv``, ``lstsq``, ``matrix_rank``, ``matrix_power``, ``expm``,
``logm_spd``, ``sqrtm_spd``, ``powm_spd``, ``vector_norm``,
``matrix_norm`` and ``cond``. Builtin names resolve after every name the
source binds: a computation of one of these names is still called by
``<-``, and a parameter, local binding or lambda parameter of the name
still shadows the builtin in value position. The words stay identifiers
everywhere, so each is a contextual keyword, and the probes below parse
identically at both revisions.

The keyword collision probe over the corpus and the fenced documentation
blocks finds ``trace``, ``diagonal``, ``inverse``, ``outer``, ``solve``,
``det`` and ``cond`` in prose and as local names, argument labels and
lexicon atoms. Atoms and argument labels are not expression names, and a
bound name shadows a builtin, so each keeps its meaning; the probes cover
a computation, parameters, locals, a lambda parameter and a family
argument label of these names.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_NEW_BUILTINS = (
    "adjoint",
    "cholesky_solve",
    "cond",
    "det",
    "diag",
    "diagonal",
    "eigh",
    "eigvalsh",
    "expm",
    "inverse",
    "kron",
    "logdet_pd",
    "logm_spd",
    "lstsq",
    "matrix_norm",
    "matrix_power",
    "matrix_rank",
    "outer",
    "pinv",
    "powm_spd",
    "qr",
    "slogdet",
    "solve",
    "sqrtm_spd",
    "svd",
    "svdvals",
    "trace",
    "transpose",
    "triangular_solve",
    "vector_norm",
)

FEATURE = Feature(
    name="linear_algebra",
    keywords=tuple(Keyword(word=word, policy="contextual") for word in _NEW_BUILTINS),
    probes=(
        IdentityProbe(
            name="computation-named-like-a-builtin",
            source=b"""define solve(x : Real, y : Real) : Real !{} =
    return x / y

define use(x : Real) : Real !{} =
    let s <- solve(x, 2.0)
    return s
""",
        ),
        IdentityProbe(
            name="parameters-and-locals-named-like-builtins",
            source=b"""define use(trace : Real, det : Real[Fin 3]) : Real !{} =
    let inverse = sum(det)
    let outer = x -> x * trace
    let diagonal = outer(inverse)
    return diagonal
""",
        ),
        IdentityProbe(
            name="argument-label-and-parameter-named-like-builtins",
            source=b"""object Out : Real 1
program model(cond : Real) : Out -> Out
    let scale <- sample HalfNormal(scale=cond)
    observe y <- Normal(loc=0.0, scale=scale)
    return y
export model
""",
        ),
        IdentityProbe(
            name="factor-and-matrix-product",
            source=b"""define use(a : Real[Fin 3, Fin 3], v : Real[Fin 3]) : Real !{} =
    let lower = cholesky(a)
    let w = matmul(lower, v)
    return sum(w)
""",
        ),
        IdentityProbe(
            name="linear-algebra-calls",
            source=b"""define use(a : Real[Fin 3, Fin 3], v : Real[Fin 3]) : Real !{} =
    let x = solve(a, v)
    let e = eigh(a)
    let f = svd(a, full=true)
    let p = pinv(a, 1e-10)
    return logdet_pd(a) + trace(p) + sum(x) + sum(e.values) + sum(f.s)
""",
        ),
    ),
)

__all__: list[str] = []
