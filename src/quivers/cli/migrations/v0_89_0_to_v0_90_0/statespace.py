"""State-space builtins and marginalized chains with Gaussian messages.

The release adds no grammar rule. A call such as
``kalman_update(m, p, y, h, d, r, w)`` parses at both revisions as a
`let_call`. At v0.89.0 no builtin had these names and a user computation is
called by ``<-``, so the checked lowering refused such a call in value
position: the release gives a meaning only to source that did not check.

The new builtin names are ``kalman_predict``, ``kalman_update``,
``kalman_predict_factor``, ``kalman_update_factor`` and ``rts_step``.
Builtin names resolve after every name the source binds, so a computation,
parameter, local binding or lambda parameter of one of these names keeps its
meaning. The words stay identifiers everywhere, so each is a contextual
keyword, and the probes below parse identically at both revisions. The
keyword collision probe over the corpus and the fenced documentation blocks
finds none of these words outside ``std.statespace``.

The release also gives a meaning to a marginalized chain whose transition
family declares Gaussian messages (a ``Normal`` or ``MultivariateNormal``
transition affine in the previous state, with Gaussian observations affine
in the next state). At v0.89.0 such a chain parsed as it does now and was
refused with ``scan:marginal:family``; the chain probe below parses
identically at both revisions.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_NEW_BUILTINS = (
    "kalman_predict",
    "kalman_predict_factor",
    "kalman_update",
    "kalman_update_factor",
    "rts_step",
)

FEATURE = Feature(
    name="statespace",
    keywords=tuple(Keyword(word=word, policy="contextual") for word in _NEW_BUILTINS),
    probes=(
        IdentityProbe(
            name="computation-named-like-a-statespace-builtin",
            source=b"""define rts_step(x : Real) : Real !{} =
    return 2.0 * x

define use(x : Real) : Real !{} =
    let a <- rts_step(x)
    return a
""",
        ),
        IdentityProbe(
            name="parameters-and-locals-named-like-statespace-builtins",
            source=b"""define use(kalman_update : Real, kalman_predict : Real[Fin 3]) : Real !{} =
    let kalman_update_factor = sum(kalman_predict)
    let kalman_predict_factor = x -> x * kalman_update
    return kalman_predict_factor(kalman_update_factor)
""",
        ),
        IdentityProbe(
            name="kalman-calls",
            source=b"""define use(m : Real[Fin 2], p : Real[Fin 2, Fin 2], f : Real[Fin 2, Fin 2], c : Real[Fin 2], q : Real[Fin 2, Fin 2], y : Real[Fin 1], h : Real[Fin 1, Fin 2], d : Real[Fin 1], r : Real[Fin 1, Fin 1]) : Real !{} =
    let predicted = kalman_predict(m, p, f, c, q)
    let updated = kalman_update(predicted.mean, predicted.covariance, y, h, d, r)
    return updated.log_evidence
""",
        ),
        IdentityProbe(
            name="gaussian-marginalized-chain",
            source=b"""object State : Real 2
object Obs : Real 2

program step(y_t, s_prev) : Obs * State -> State
    let mean = 0.5 * s_prev
    marginalize s : State <- Normal(loc=mean, scale=q)
        observe y_t <- Normal(loc=s, scale=1.0)
    return s

define chain = scan(step)

program ssm : Obs -> State
    let q <- sample HalfNormal(scale=1.0)
    let path <- apply chain [q]
    return q

export ssm
""",
        ),
    ),
)

__all__: list[str] = []
