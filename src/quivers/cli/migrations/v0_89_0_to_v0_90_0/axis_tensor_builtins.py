"""Axis arguments, order statistics, indexing, and compaction builtins.

The release adds no grammar rule. A builtin call with named arguments,
``sum(x, axis=0)`` or ``filter(xs, p, capacity=8)``, parses at both
revisions as a `let_call` with `let_named_argument` children, and the
checked lowering of v0.89.0 refused it ("named arguments are only admitted
for distribution families"); the release gives it a meaning, so no source
that checked at v0.89.0 changes meaning. The same holds for ``slice`` at a
start that is not an integer literal, which v0.89.0 refused. The builtins
``var``, ``std``, ``amax``, ``amin``, ``argmax``, ``argmin``, ``cumprod``,
``cummax``, ``cummin``, ``flip``, ``softmin``, and ``glu`` act along the last
axis by default, as their v0.89.0 implementations did, and now also check.

The new builtin names are ``median``, ``quantile``, ``topk``, ``argsort``,
``gather``, ``scatter_add``, ``segment_sum``, ``segment_max``,
``segment_min``, ``interpolate``, ``compact``, ``runs``, and
``pairwise_slope_medians``. Builtin names
resolve after every name the source binds: a computation of one of these
names is still called by ``<-`` as before, and a local binding or lambda
parameter of the name still shadows the builtin in value position. A value
position call of a user computation was refused at v0.89.0, so a released
source that checked never reaches the new builtins by such a name. The
words stay identifiers everywhere, so each is a contextual keyword, and the
probes below parse identically at both revisions.

The keyword collision probe over the corpus and the fenced documentation
blocks finds ``runs`` as a lexicon atom and a local name, and ``quantile``
as a family argument label and a program parameter. Atoms and argument
labels are not expression names, and a bound parameter or local shadows a
builtin, so each keeps its meaning; the probes cover both shapes.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_NEW_BUILTINS = (
    "argsort",
    "compact",
    "gather",
    "interpolate",
    "median",
    "pairwise_slope_medians",
    "quantile",
    "runs",
    "scatter_add",
    "segment_max",
    "segment_min",
    "segment_sum",
    "topk",
)

FEATURE = Feature(
    name="axis_tensor_builtins",
    keywords=tuple(Keyword(word=word, policy="contextual") for word in _NEW_BUILTINS),
    probes=(
        IdentityProbe(
            name="computation-named-like-a-builtin",
            source=b"""define median(x : Real, y : Real) : Real !{} =
    return 0.5 * (x + y)

define use(x : Real) : Real !{} =
    let m <- median(x, 2.0)
    return m
""",
        ),
        IdentityProbe(
            name="locals-named-like-builtins",
            source=b"""define use(xs : Real[Fin 3]) : Real !{} =
    let runs = sum(xs)
    let gather = x -> x * 2.0
    let compact = gather(runs)
    return compact
""",
        ),
        IdentityProbe(
            name="parameter-and-label-named-quantile",
            source=b"""object Out : Real 1
program model(quantile : Real) : Out -> Out
    observe y <- AsymmetricLaplace(loc=0.0, scale=1.0, quantile=quantile)
    return y
export model
""",
        ),
        IdentityProbe(
            name="last-axis-builtins",
            source=b"""define use(v : Real[Fin 8]) : Real !{} =
    let head = slice(v, 0, 4)
    let tail = slice(v, 4, 4)
    let both = concat(tail, head)
    let total = sum(cumsum(sort(both)))
    return total
""",
        ),
        IdentityProbe(
            name="local-function-named-like-an-option-builtin",
            source=b"""define use(v : Real[Fin 3]) : Real[Fin 3] !{} =
    let sum = item -> item * 2.0
    let median = item -> item + 1.0
    return median(sum(v))
""",
        ),
        IdentityProbe(
            name="local-function-named-like-slope-medians",
            source=b"""define use(value : Real) : Real !{} =
    let pairwise_slope_medians = item -> item * 2.0
    return pairwise_slope_medians(value)
""",
        ),
        IdentityProbe(
            name="named-arguments-on-builtins",
            source=b"""define use(v : Real[Fin 2, Fin 3], xs : Real[Fin 3]) : Real !{} =
    let rows = sum(v, axis=0)
    let kept = filter(xs, x -> x > 0.0, capacity=3)
    return sum(rows)
""",
        ),
    ),
)

__all__: list[str] = []
