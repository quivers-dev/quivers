"""Sparse-matrix, Gaussian Markov random field and stationary-series builtins.

The release adds no grammar rule. A call such as
``sparse_matvec(rows, cols, values, x)``, ``sparse_logdet(rows, cols, values,
order=4)`` or ``arma_log_density(r, observed, first, ar, ma, s)`` parses at
both revisions as a `let_call`, with `let_named_argument` children for a
static option. At v0.89.0 no builtin had these names and a user computation
is called by ``<-``, so the checked lowering refused such a call in value
position: the release gives a meaning only to source that did not check.

The new builtin names are ``sparse_matvec``, ``sparse_quadratic_form``,
``sparse_solve``, ``sparse_logdet``, ``gmrf_log_density``,
``arma_log_density``, ``series_covariance_log_density``,
``sar_log_density``, ``pacf_to_ar``, ``ar_to_pacf``, ``pacf_to_ma``,
``arma_autocovariance``, ``arma_log_spectral_density`` and
``whittle_log_likelihood``. Builtin names resolve after every name the source
binds, so a computation, parameter, local binding or lambda parameter of one
of these names keeps its meaning. The words stay identifiers everywhere, so
each is a contextual keyword, and the probes below parse identically at both
revisions. The keyword collision probe over the corpus and the fenced
documentation blocks finds none of these words outside this release's own
documentation.

The release also registers four distribution families, ``GaussianMarkov``,
``ArmaSeries``, ``CovarianceSeries`` and ``SarSeries``. None is a keyword: a
family name is an identifier the compiler resolves against the family
registry at a draw, so the grammar is unchanged. At v0.89.0 a draw from any
of them was refused as unknown, so no released source that compiled uses
them. The collision probe finds none of the four spellings used as a name,
and a user definition spelled like a family resolves as it does for every
existing family; the last two probes parse identically at both revisions.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_NEW_BUILTINS = (
    "ar_to_pacf",
    "arma_autocovariance",
    "arma_log_density",
    "arma_log_spectral_density",
    "gmrf_log_density",
    "pacf_to_ar",
    "pacf_to_ma",
    "sar_log_density",
    "series_covariance_log_density",
    "sparse_logdet",
    "sparse_matvec",
    "sparse_quadratic_form",
    "sparse_solve",
    "whittle_log_likelihood",
)

FEATURE = Feature(
    name="structured_kernels",
    keywords=tuple(Keyword(word=word, policy="contextual") for word in _NEW_BUILTINS),
    probes=(
        IdentityProbe(
            name="computation-named-like-a-series-builtin",
            source=b"""define pacf_to_ar(x : Real) : Real !{} =
    return x

define use(x : Real) : Real !{} =
    let a <- pacf_to_ar(x)
    return a
""",
        ),
        IdentityProbe(
            name="parameters-and-locals-named-like-sparse-builtins",
            source=b"""define use(sparse_logdet : Real, sparse_matvec : Real[Fin 3]) : Real !{} =
    let sparse_solve = sum(sparse_matvec)
    let pacf_to_ma = x -> x * sparse_logdet
    return pacf_to_ma(sparse_solve)
""",
        ),
        IdentityProbe(
            name="sparse-and-series-calls",
            source=b"""define use(rows : Int[Fin 4], cols : Int[Fin 4], vals : Real[Fin 4], x : Real[Fin 2], obs : Bool[Fin 2], fst : Bool[Fin 2], ar : Real[Fin 1], ma : Real[Fin 1]) : Real !{} =
    let y = sparse_matvec(rows, cols, vals, x)
    let d = sparse_logdet(rows, cols, vals, order=2)
    let g = arma_autocovariance(ar, ma, 1.0, lags=3)
    return d + sum(y) + sum(g) + arma_log_density(x, obs, fst, ar, ma, 1.0)
""",
        ),
        IdentityProbe(
            name="names-spelled-like-the-structured-families",
            source=b"""define GaussianMarkov(ArmaSeries : Real) : Real !{} =
    let SarSeries = ArmaSeries
    return SarSeries

define CovarianceSeries(x : Real) : Real !{} =
    let z <- GaussianMarkov(x)
    return z
""",
        ),
        IdentityProbe(
            name="draws-from-the-structured-families",
            source=b"""object Resp : FinSet 1
program model(x : Real[Fin 3], obs : Bool[Fin 3]) : Resp -> Resp
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let m = mu * x
    observe y <- ArmaSeries(loc=m, scale=0.7, ar=[0.4], observed=obs)
    let g <- sample GaussianMarkov(loc=m, rows=[0, 1, 2], cols=[0, 1, 2], values=[1.0, 1.0, 1.0])
    return y
export model
""",
        ),
    ),
)

__all__: list[str] = []
