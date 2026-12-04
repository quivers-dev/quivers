# Primitives

The [pure primitive registry](../../reference/qvr/computations.md#built-in-values-and-distributions)
associates each operation on values with its name, its
[checked signature](../../semantics/typing.md#6-computations-and-rows), and its implementation
on each runtime that executes it. If `PrimitiveSignature.total` certifies the operation on all
well-typed arguments, a branch that uses it can be proved total. Eager selection requires both
branches to be total, so evaluation must stay lazy if either branch can be partial.

## Checked probability operations

Four scalar `Real -> Real` operations carry the `probability` capability.
`log_probability(p)` accepts finite `0 <= p <= 1`, giving `-inf` at
zero. `log1mexp(x)` accepts `x <= 0`, including `-inf`, and gives
`-inf` at zero. `log_ndtr(x)` gives a stable Normal log CDF and accepts
both infinities. `positive_parameter(x)` is the identity on finite
strictly positive reals. All reject Booleans and NaNs; the other endpoint
restrictions are checked at execution. Finite derivatives at singular
logarithmic endpoints are not promised.

Two checked observation operations retain their input roles.
`observation_status : Int -> Int` accepts the codes `-1`, `0`, `1`, and `2`.
`interval_upper : (Real, Real) -> Real` returns the second endpoint when it is
finite and strictly greater than the first, which may be infinite. Both reject
Boolean carriers. Lifted endpoints broadcast to their common array shape; a
scalar upper endpoint thus contributes once per queried row, with its gradient
summed over those rows.

The native and reference implementations preserve these domains. Dynamic
external runtimes provide checked helpers; ordinary Stan calls use checked
functions, while BUGS/JAGS refuse them. Retained canonical computations
require a target with the probability capability. A partial operation in
an inactive conditional branch must stay inactive; unsupported symbolic
control flow raises an explicit error. Registration does not establish
that every target can differentiate or fit such a retained computation.

::: quivers.qiec.primitives
