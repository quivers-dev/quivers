"""Evidence and resampling null clauses of experiments.

The release adds two experiment clauses, ``evidence ESTIMATOR(...) [...]``
and ``null NAME(...) over ELEMENT in GROUP = VALUE`` (or ``<- CALL``), as
new alternatives of ``_experiment_clause``. No released source has either
clause, since v0.89.0 refused an experiment clause that begins with either
word, so the release changes the meaning of no source that parsed.

``evidence`` and ``null`` are keywords only at the start of an experiment
clause, as ``data`` and ``seed`` are. The keyword collision probe over the
corpus and the fenced documentation blocks finds ``evidence`` as a local
and parameter name (deduction, finite-axis, and generated-computation
guides) and no use of ``null``; ``over`` and ``in``, which the null clause
reads after its name, were keywords already. The probes below parse
identically at both revisions: computations, parameters, and locals named
``evidence``, ``null``, and ``over``, and an experiment whose sweep and
fixed values are named ``evidence``.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

FEATURE = Feature(
    name="experiment_evidence_and_nulls",
    keywords=(
        Keyword(word="evidence", policy="contextual"),
        Keyword(word="null", policy="contextual"),
    ),
    probes=(
        IdentityProbe(
            name="computation-and-locals-named-evidence-and-null",
            source=b"""define evidence(null : Int) : Int !{} =
    let over = null
    return over

define use(x : Int) : Int !{} =
    let evidence_total <- evidence(x)
    return evidence_total
""",
        ),
        IdentityProbe(
            name="experiment-values-named-evidence",
            source=b"""export define weigh(evidence : Real) : Real !{} =
    return evidence

experiment weighed
    program weigh
    infer sample
    seed 1
    sweep evidence in [0.5, 1.0]
""",
        ),
    ),
)

__all__: list[str] = []
