"""Inclusive scans, and folds and scans that run as loops at any extent.

The release adds no grammar rule. ``scan(xs, init, f)`` parses at both
revisions as a `let_call`, in value position and as the call of a
computation statement (``let ys <- scan(...)``); the checked lowering of
v0.89.0 refused the name, so no source that checked at v0.89.0 changes
meaning. ``fold`` keeps its released meaning: the release lowers it to one
loop term instead of one term per item, which changes the checked term and
not the value.

The new builtin name is ``scan``. Builtin names resolve after every name
the source binds: a computation named ``scan`` is still called by ``<-``,
and a local binding or lambda parameter named ``scan`` still shadows the
builtin in value position. A value position call of a user computation was
refused at v0.89.0, so a released source that checked never reaches the
new builtin by such a name. The word stays an identifier everywhere, and
the morphism-expression form ``scan(...)`` of a marginalized chain is a
separate grammar rule that the release leaves alone, so ``scan`` is a
contextual keyword, and the probes below parse identically at both
revisions.

A program-cell scan keeps its source and recurrence. Its checked loop
replays a sampled trajectory as one value, with an occurrence axis in
visit order. The host replay key is the bare site label.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

FEATURE = Feature(
    name="loops",
    keywords=(Keyword(word="scan", policy="contextual"),),
    probes=(
        IdentityProbe(
            name="program-cell-scan",
            source=b"""object Val : Real 1
program cell(x, state) : Val * Val -> Val
    let location = state + x
    let s <- sample Normal(loc=location, scale=1.0)
    return s

define memory = scan(cell)

program model : Val -> Val
    let last <- apply memory
    return last
export model
""",
        ),
        IdentityProbe(
            name="computation-named-scan",
            source=b"""define scan(x : Real, y : Real) : Real !{} =
    return x + y

define use(x : Real) : Real !{} =
    let s <- scan(x, 2.0)
    return s
""",
        ),
        IdentityProbe(
            name="local-named-scan",
            source=b"""define use(xs : Real[Fin 3]) : Real !{} =
    let scan = x -> x * 2.0
    let total = fold(xs, 0.0, acc -> x -> acc + scan(x))
    return total
""",
        ),
        IdentityProbe(
            name="value-and-computation-scans",
            source=b"""define step(acc : Real, x : Real) : Real !{} =
    return 0.5 * acc + x

define use[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    let sums = scan(xs, 0.0, acc -> x -> acc + x)
    let ys <- scan(sums, 0.0, acc -> x -> step(acc, x))
    return ys
""",
        ),
    ),
)

__all__: list[str] = []
