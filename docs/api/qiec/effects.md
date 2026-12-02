# Effects

An effect interface declares the operations a computation can request and the types of their
arguments and results [@plotkin2009handlers; @bauer2015programming]. An *effect instance* is one
named occurrence of an interface, so two state instances share an interface without sharing their
state ([instances](../../tutorials/qvr/10-effects-and-handlers.md#2-write-an-authored-handler)). An
[effect row](../../reference/qvr/effects-and-handlers.md#effect-rows) lists the instances a
computation may request [@leijen2014koka]. The module gives typed effect interfaces, rows, and
handler signatures.

Discharge allocates the addresses of inlined calls and local instances
at their original entry points. A residual request observes the live
addresses in their original order. Resumptions restore the same
allocations for each shot, which has its own resumption path. Effects in
an intervening clause use the scope outside the captured continuation.
The clause keeps the shot path of its triggering request while it runs.
When its answer leaves the handler, the continuation recovers the path
outside the capture. Surviving outer shots still contribute to later
addresses.

A retained call also inherits its enclosing discharged shots and
clause activations. Discharge keeps the reference handler when the call's
residual row is open or could invoke an outer multi-shot clause inside
that path.

A resumption can revisit a runtime constructor case. Discharge can copy
a case whose motive has no indices and whose patterns bind no static
arguments. Each new copy has fresh pattern scopes and retains the
original request sites. Execution still selects one branch per shot.
An enclosing join keeps each case together when several result
components are needed. The existing statement limit counts the copies.
A repeated case with static pattern arguments or an indexed motive
keeps reference execution with a `case` obstacle, as does a case whose
branches cannot meet an outer continuation.

An effectful return clause uses the address of its handler installation.
Different installations of the same declaration have different return
addresses. Multiple shots through one installation share its return
address, with their own shot paths. If an outer handler captures the
return, its operation-clause address includes the captured activation
alongside any captured local instance addresses.

## Exact scalar derivatives

`exact_jvp` runs a checked scalar computation and returns its value and
Jacobian-vector product as rational numbers. It follows the reference
machine through authored clauses, parameter updates, resumptions, and
recursive calls. Its arithmetic includes division by nonzero values and
powers with fixed integral exponents. A constructor from a closed
monomorphic family carries exact scalar fields into the selected case
arm when its application has no static arguments. Each field is
evaluated in declaration order.

Every comparison reached by the run must either have unequal operands
or be independent of the input. This gives a neighborhood where the
same branch is taken. At an input-dependent equality, the checker raises
`JvpBoundaryError`, even when the supplied tangent is zero. Unsupported
primitives, undefined arithmetic, and exhausted limits raise errors.

The handler below doubles the value supplied to its continuation, which
then squares it. The resulting function is $f(x)=4x^2$. At $x=3$, a
direction of $1/2$ gives $Df(3)[1/2]=12$.

```python
from fractions import Fraction

from quivers.dsl import Compiler, parse
from quivers.qiec import exact_jvp

source = """
effect Staging
    shift : Real -> Real

instance stage : Staging

handler double for Staging : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    shift(v : Real) resumes 1 =>
        resume(2.0 * v)

define squared(x : Real) : Real !{} =
    handle stage with double in
        let y <- perform stage.shift(x)
        return y * y
"""
module = Compiler(parse(source), module_name="exact-jvp-example").qiec_module
assert module is not None
result = exact_jvp(module, "squared", (3,), (Fraction(1, 2),))
assert (result.value, result.tangent) == (36, 12)
```

`exact_mixed_derivative` seeds two perturbations independently. Their
product gives the mixed directional derivative. For the same $f$,
$D^2 f(3)[1/2,2]=8$.

```python
from quivers.qiec import exact_mixed_derivative

result = exact_mixed_derivative(module, "squared", (3,), (Fraction(1, 2),), (2,))
assert (result.value, result.first, result.second, result.mixed) == (36, 12, 48, 8)
```

`exact_gradient` records the scalar operations executed by the reference
machine and then accumulates their cotangents in reverse order. Every use
of a value contributes, including uses of a captured value in different
resumptions. The result lists partial derivatives in parameter order.

```python
from quivers.qiec import exact_gradient

result = exact_gradient(module, "squared", (3,))
assert (result.value, result.gradient) == (36, (24,))
```

### Implicit roots

`exact_implicit_gradient` takes a scalar residual $F(z,\theta)$ and an
exact root $z$ at the supplied parameter values. It requires
$F(z,\theta)=0$, a regular scalar execution, and a nonzero state derivative
$F_z(z,\theta)$. These conditions give a local solution branch through
$z$, with gradient $-F_\theta/F_z$. The result records the implicit
derivative conditions and the exact state derivative.

```python
from fractions import Fraction

from quivers.dsl import Compiler, parse
from quivers.qiec import exact_implicit_gradient

source = """
define residual(z : Real, x : Real) : Real !{} =
    return z * z - x
"""
module = Compiler(parse(source), module_name="exact-root-example").qiec_module
assert module is not None
result = exact_implicit_gradient(module, "residual", 3, (9,))
assert (result.value, result.gradient) == (3, (Fraction(1, 6),))
assert result.semantics.kind == "implicit"
```

#### Authored implicit derivatives

An authored implicit derivative binds a primal computation $G(\theta)$
to a residual computation $F(z,\theta)$. The checked declaration requires
closed scalar real signatures, with the residual taking the root before
the primal parameters in their declared order.

```python
from fractions import Fraction

from quivers.dsl import Compiler, parse

source = """
define equilibrium(rate : Real, cost : Real) : Real !{} =
    return cost / (1.0 - rate)

define residual(z : Real, rate : Real, cost : Real) : Real !{} =
    return (1.0 - rate) * z - cost

effect_law equilibrium_gradient [primal=equilibrium, residual=residual]
"""
compiler = Compiler(parse(source))
proof = compiler.authored_implicit_gradient("equilibrium_gradient", (Fraction(1, 2), 1))
assert (proof.solution.value, proof.solution.gradient) == (2, (4, 2))
assert proof.solution.state_derivative == Fraction(1, 2)
```

The request first checks $F(G(\theta),\theta)=0$ symbolically. The domain
record includes every reached divisor of the composition, including unused
divisions. Thus the identity holds on an open domain of the primal parameters.
At the requested point, the evaluator computes the root from $G$ and verifies
that $F$ is regular in the root and parameter coordinates and has nonzero
$F_z$. Local uniqueness then identifies the derivative of $G$ with
$-F_\theta/F_z$. Agreement at one root, even with the same gradient at that
point, is insufficient to establish the composition identity.

The proof uses the guarded scalar rational fragment and its arithmetic work
budget. Each symbolic computation, exact primal evaluation, and residual
gradient evaluation has its own reference step limit. A false identity, a
reached pole, an unstable comparison in the residual, or a singular root
refuses the request. The certificate concerns the exact returned scalar and
its local derivative. Root selection stays in the authored primal, and ordinary
evaluation and target emission retain their existing behavior.

::: quivers.qiec.differentiation

### Least fixed points of polynomial maps

`exact_least_fixed_point_gradient` checks an exact positive state against a
tuple of ordinary scalar QVR components. The component polynomials must
remain nonnegative on the nonnegative orthant for parameters near the
requested point. A positive vector with $DF(x)v < v$ certifies contraction
on the order interval below the checked [fixed point](https://en.wikipedia.org/wiki/Fixed_point_(mathematics)). The resulting Jacobian
is the derivative of the least solution and solves
$(I - DF(x))D_\theta x = D_\theta F(x)$. At criticality this route refuses.
The candidate state and the vector are inputs to the check.

::: quivers.qiec.least_fixed_points

### Checkpointed scalar iterations

`exact_checkpointed_gradient` differentiates a finite sequence of
deterministic scalar transitions. Each transition reads the current
state and the same parameters. Replay recovers a segment's midpoint
state, reverses the later segment, and uses the saved initial state to
reverse the earlier segment.

For $n$ transitions, bisection saves at most $1+\lceil\log_2 n\rceil$
states when $n>0$. It builds and uses one local reverse graph at a time.
Each transition is reversed once and replayed at most once per level.
The result counts both kinds of evaluations and the peak number of saved
states. The reported derivative is for the specified finite iteration.

```python
from quivers.dsl import Compiler, parse
from quivers.qiec import exact_checkpointed_gradient

source = """
define advance(state : Real, rate : Real, offset : Real) : Real !{} =
    return state * rate + offset
"""
module = Compiler(parse(source), module_name="scalar-checkpoint-example").qiec_module
assert module is not None
result = exact_checkpointed_gradient(module, "advance", 3, (1, 2), 8)
assert (result.value, result.gradient) == (19, (1, 80, 8))
assert (result.replay_steps, result.reverse_steps, result.peak_saved_states) == (12, 8, 4)
```

#### Authored checkpoint requests

An authored checkpoint request names a scalar iteration and its transition.
The checker counts the calls in the compiled iteration. Every call must
use the named transition, pass the preceding result as its first argument,
and pass the original shared parameters in order. The result must be the
final state. An iteration that returns its initial state has zero steps.

```python
from quivers.dsl import Compiler, parse

source = """
define advance(state : Real, rate : Real, offset : Real) : Real !{} =
    return state * rate + offset

define iterate(state : Real, rate : Real, offset : Real) : Real !{} =
    let first <- advance(state, rate, offset)
    let second <- advance(first, rate, offset)
    advance(second, rate, offset)

effect_law iteration_gradient [primal=iterate, checkpoint=advance]
"""
compiler = Compiler(parse(source))
proof = compiler.authored_checkpointed_gradient("iteration_gradient", (3, 1, 2))
assert proof.steps == 3
assert (proof.sweep.value, proof.sweep.gradient) == (9, (1, 15, 3))
assert (proof.sweep.replay_steps, proof.sweep.reverse_steps) == (2, 3)
assert proof.sweep.peak_saved_states == 3
```

Each checked call has the form $s_{i+1}=T(s_i,\theta)$, so induction
identifies the iteration's returned scalar with $T$ applied $n$ times.
The request differentiates this finite composition using the same regularity
checks as `exact_checkpointed_gradient`. It counts evaluations and saved
scalar states in the sweep. Those counts exclude checking the source, the
size of exact numbers, and the local reverse graph within one transition.
The certificate concerns the exact returned scalar and its gradient.

::: quivers.qiec.checkpointing

## Superposition, repeated draws, and completion

In `superposed`, the measure at `x` is
$p\,\mathcal N(\mu_a,1)+(1-p)\,\mathcal N(\mu_b,1)$. Replay at
$x$ scores the logarithm of that sum and records one `Random` address.
In `two_shots`, the handler evaluates two resumption branches. Each reaches
the same source origin with a distinct resumption ordinal. Their replay
joint is the product of the two Normal densities. The handler returns the
weighted arithmetic mean of the two drawn values.

The last two programs give a product-space completion with different sites.
In `disjoint`, the selector $z$ determines the sole reached Bernoulli site.
Write its conditional mass as $f_z(x)$ and the selector mass as $q_z$.
`completed` also draws the inactive site from the normalized law
$f_{1-z}(y)$. For each selector and active result, summing its extended
mass $q_z f_z(x) f_{1-z}(y)$ over $y$ gives $q_z f_z(x)$. The returned
value and its marginal score under the selector are preserved. The
completed program has three realized addresses where the disjoint program
has two. An auxiliary factor with total mass other than one changes the
marginal by that factor.

<!-- compile: qiec -->
```qvr
object UnitInput : FinSet 1
object Output : Real 1

instance random : Random

effect Choice
    split : Real -> Bool

instance choice : Choice

handler both for Choice : Real -> Real [coverage=total, forwards=none, implementation=authored]
    split(probability : Real) resumes omega =>
        let first <- resume(true)
        let second <- resume(false)
        return probability * first + (1.0 - probability) * second

define choose_mean(first : Bool, left : Real, right : Real) : Real !{} =
    if first then
        return left
    else
        return right

define draw_twice(p : Real, left : Real, right : Real) : Real !{random} =
    handle choice with both in
        let first <- perform choice.split(p)
        let mean <- choose_mean(first, left, right)
        perform random.sample[Real](site("x"), Normal(loc=mean, scale=1.0))

define lift_truth(flag : Bool) : Real !{} =
    if flag then
        return 1.0
    else
        return 0.0

define selected_draw(first : Bool, p_left : Real, p_right : Real) : Real !{random} =
    if first then
        let value <- perform random.sample[Bool](site("left"), Bernoulli(probs=p_left))
        lift_truth(value)
    else
        let value <- perform random.sample[Bool](site("right"), Bernoulli(probs=p_right))
        lift_truth(value)

define selected_value(first : Bool, left : Bool, right : Bool) : Real !{} =
    if first then
        lift_truth(left)
    else
        lift_truth(right)

define draw_mixture(p : Real, mu_a : Real, mu_b : Real) : Real !{random} =
    let weights = [p, 1.0 - p]
    let locations = [mu_a, mu_b]
    perform random.sample[Real](site("x"), MixtureNormal(weights=weights, loc=locations, scale=[1.0, 1.0]))

program superposed(p : Real, mu_a : Real, mu_b : Real) : UnitInput -> Output
    let x <- draw_mixture(p, mu_a, mu_b)
    return x

program two_shots(p : Real, mu_a : Real, mu_b : Real) : UnitInput -> Output
    let x <- draw_twice(p, mu_a, mu_b)
    return x

program disjoint(p : Real, p_left : Real, p_right : Real) : UnitInput -> Output
    let first <- sample Bernoulli(probs=p)
    let x <- selected_draw(first, p_left, p_right)
    return x

program completed(p : Real, p_left : Real, p_right : Real) : UnitInput -> Output
    let first <- sample Bernoulli(probs=p)
    let left <- sample Bernoulli(probs=p_left)
    let right <- sample Bernoulli(probs=p_right)
    let x <- selected_value(first, left, right)
    return x

export superposed
export two_shots
export disjoint
export completed
```

::: quivers.qiec.effects


### Checked completion of one Bernoulli branch

`plan_bernoulli_completion` verifies one authored scalar entry that draws
a Boolean selector and then draws at a distinct Bernoulli site in each arm.
The inactive distribution for each arm coordinate is declared by its
original static site and a fixed interior probability. The checked
fragment requires probabilities that Real literals represent exactly.

The ordinary completed QIEC graph evaluates the active arm before
drawing the inactive coordinate. It keeps the original selector and
active request addresses and returns the active arm's saved result.
Each extended history has three coordinates in selector, active and
inactive order. For a source atom of mass $m$ and directional derivative
$\dot m$, the two extended atoms have masses $mg(y)$ and directional
derivatives $\dot m g(y)$. The fixed Bernoulli kernel has
$g(0)+g(1)=1$. Summing over the inactive coordinate recovers the original
mass and derivative. The extended trace itself has a different law.

The planner checks four original histories and their eight extensions
with the existing finite evaluator. It verifies each raw mass and
directional derivative and each returned scalar before checking the
projected law. Both per-replay fuel and exact-number limits apply. A
separately checked completed graph can be verified against the original
source and the declared auxiliaries.

```python
from fractions import Fraction

from quivers.dsl import Compiler, parse
from quivers.qiec import plan_bernoulli_completion

source = """
instance random : Random

define trial(p : Real, a : Real, b : Real) : Real !{random} =
    let z <- perform random.sample[Bool](site("selector"), Bernoulli(probs=p))
    if z then
        let x <- perform random.sample[Bool](site("left"), Bernoulli(probs=a))
        return real(x) + a
    else
        let y <- perform random.sample[Bool](site("right"), Bernoulli(probs=b))
        return real(y) - b
"""
module = Compiler(parse(source)).qiec_module
assert module is not None
entry, = module.computations
branch = entry.body.then
left = branch.then.first.request.origin.static_site
right = branch.otherwise.first.request.origin.static_site
completion = plan_bernoulli_completion(
    module,
    entry.id,
    (Fraction(3, 8), Fraction(5, 8), Fraction(3, 4)),
    (1, 0, 0),
    ((left, Fraction(1, 4)), (right, Fraction(3, 8))),
)
assert len(completion.source) == 4 and len(completion.extended) == 8
assert completion.projected == completion.source
```

::: quivers.qiec.bernoulli_completion

## Handler carrier shapes

`classify_handler_carrier` inspects the actual checked clauses of a
handler. A `tail-state` clause resumes exactly once in tail position.
A `tail-or-abort` clause can also return an answer directly. The
classifier reports `continuation` when a clause uses general control,
including a resumption followed by other work.

The classifier checks both arms of a conditional unless its condition
is a Boolean literal. Closed calls in a prefix are checked through their
reachable bodies.

The report retains the nominal operation, the declared resumption
grade, and the handler's return action. A compiler uses separate
conditions for each transformation, including exchanging handlers.

```python
from quivers.dsl import Compiler, parse
from quivers.qiec import classify_handler_carrier

source = """
effect Offset
    advance : Real -> Real

instance offset : Offset

handler carry for Offset : Real -> Real with (current : Real) [coverage=total, forwards=none, implementation=authored]
    return answer =>
        return answer
    advance(v : Real) resumes 1 =>
        resume(v + current) with (v)
"""
module = Compiler(parse(source), module_name="carrier-example").qiec_module
assert module is not None
shape = classify_handler_carrier(module, module.handlers[0].id)
assert shape.kind == "tail-state"
assert shape.return_action == "identity"
assert shape.clauses[0].completions == ("resume",)
```

::: quivers.qiec.handler_carriers


## Recursive state specialization

`specialize_recursive_state` rewrites a named installation of a single
nominal state handler into pure QIEC computations. The handler must be
total and authored. An operation clause can resume once in tail position
after ordinary closed prefixes, or it can declare grade zero and return
a final handler answer. The specialization requires monomorphic
declarations with no residual effects.

The specialized body passes the current state to each effectful callee.
A callee that completes returns its result and new state. A grade-zero
clause returns the final answer through each pending specialized callee.
This path discards the captured continuation, including any pending
stateful work or ordinary value computation. The original installation
applies the handler's return action once on normal completion. A
resuming clause evaluates its reply and all updated state coordinates in
the old state, in declaration order. Recursive calls reuse the same
companion definitions, so the size of the rewritten module is independent
of run depth.

A case in a stateful body can match a closed monomorphic family without
indices or static pattern arguments. The companion keeps the scrutinee
and field bindings. Its selected arm receives the incoming state and
returns the original result paired with the outgoing state.

Module-level discharge uses the specialization when it reaches a
recursive handled call within this fragment. The original and specialized
computations produce the same values under the checked contracts, and
surviving effects in the caller keep their QIEC addresses. The
specialization removes the handled requests and can take a different
number of runtime steps. The Pyro target uses checked discharge for the
recursive grade-zero fragment and renders other retained source handlers
through the usual runtime. Other targets check the capabilities required
by their selected graph. A direct call to the specialization reports
unsupported control or an exceeded construction limit.

```python
from quivers.dsl import Compiler, parse
from quivers.qiec import run_named, specialize_recursive_state

source = """
effect Counter
    read_value : Unit -> Real
    write_value : Real -> Unit

instance counter : Counter

handler threaded for Counter : Real -> (Real * Real) with (state : Real) [coverage=total, forwards=none, implementation=authored]
    return answer =>
        return (answer, state)
    read_value resumes 1 =>
        resume(state)
    write_value(value : Real) resumes 1 =>
        resume() with (value)

define walk(n : Real) : Real !{counter} =
    if n > 0.0 then
        let prior <- perform counter.read_value()
        perform counter.write_value(prior + 1.0)
        let answer <- walk(n - 1.0)
        return answer + prior
    else
        perform counter.read_value()

define execute(n : Real, initial : Real) : (Real * Real) !{} =
    handle counter with threaded(initial) in
        walk(n)
"""
module = Compiler(parse(source), module_name="recursive-counter").qiec_module
assert module is not None
entry = next(item for item in module.computations if item.name == "execute")
specialized = specialize_recursive_state(module, entry.id)
result = run_named(specialized, "execute", (2, 3))
assert tuple(map(float, result.value)) == (12.0, 5.0)
```

::: quivers.qiec.state_specialization

## Shared suffixes for a closed two-shot handler

`specialize_shared_fork` checks one closed scalar computation whose
total authored handler invokes two ordered unrestricted resumptions at
each request. The source is a straight sequence of requests on one
nominal instance. Scalar arguments can read the preceding response and
the original input values. The return and the handler clause use checked
scalar arithmetic. Branches, foreign attachments, and surviving requests
are outside this fragment.

The projected graph has one computation per lexical suffix. Both shots
call the next suffix independently, carrying its new response and the
immutable entry inputs. Later clauses combine the two returned values
with the original answer expression, which can be nonlinear. At depth
$n$ the graph retains $7n+1$ computation-node occurrences and executes
$2^{n+1}-2$ calls with $2^n$ terminal returns on a successful run. The
first count excludes the embedded scalar expressions. With $k$ carried
inputs and a clause of $a$ scalar syntax nodes, construction and serialized
size in syntax nodes include $O(n(k+a))$ occurrences in addition to the
original request and terminal expressions. The two budget checks concern
retained computation nodes and unfolded shots separately.

The plan records the original site at each depth. The source reference
execution can observe its original requests and shot paths. The pure
residual has fresh ordinary calls at each projected occurrence and
preserves the closed value and its regular derivative. It emits no
handled request events. The projection is opt-in and leaves the
ordinary discharge classifier unchanged.

::: quivers.qiec.shared_continuation

## Finite laws

The finite law checker compares two named QIEC computations with the same
positional input types and result type. It runs both sides for every assignment
of Booleans, unit values, and their finite products. Each side has an empty
residual effect row, and reachable handler clauses use the same exact finite
fragment.

`finite_continuation_type` gives a total continuation one result cell for every
tuple of arguments. Include handler state among those arguments when the
continuation can observe it. Both sides receive the same table. For a continuation
from a pair of Booleans to a Boolean, the four cells are indexed by
`(false, false)`, `(false, true)`, `(true, false)`, and `(true, true)`, in that
order.

The checker returns the first counterexample with its full assignment and both
results. A positive decision follows only after every assignment completes.
An unsupported term or an exhausted limit raises an error.

::: quivers.qiec.laws

### Nominal finite effect equations

`EffectEquation` names one effect interface, a concrete instance, the
operations in the equation, and two checked computations over that
instance. `check_finite_effect_law` installs the selected authored handler
around each computation. Each assignment includes the initial values of
the handler's parameters. An equation can use a finite product as a
continuation table, so the checker sees every possible response in the
declared carrier.

The decision binds the checked module, equation and handler identities,
and the finite checking domain. Passing an earlier decision checks that
binding and runs the finite check again.

```python
from quivers.dsl import Compiler, parse
from quivers.qiec import EffectEquation, check_finite_effect_law

source = """
effect ReadOnly
    read_value : Unit -> Bool

instance reader : ReadOnly

handler fixed for ReadOnly : Bool -> Bool with (current : Bool) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    read_value resumes 1 =>
        resume(current)

define repeated() : Bool !{reader} =
    let first <- perform reader.read_value()
    let second <- perform reader.read_value()
    if first then
        return second
    else
        if second then
            return false
        else
            return true

define agreed() : Bool !{} =
    return true
"""
module = Compiler(parse(source), module_name="read-effect-law").qiec_module
assert module is not None
instance = next(item.entry for item in module.instances if item.name == "reader")
effect = next(item for item in module.effects if item.ref.id == instance.effect.id)
roots = {item.name: item.id for item in module.computations}
equation = EffectEquation(
    effect.ref.id, "same-read", instance.instance, (effect.operations[0].id,),
    roots["repeated"], roots["agreed"],
)
decision = check_finite_effect_law(module, equation, module.handlers[0].id)
assert decision.certified
assert decision.result.checked == 2
```

### Nominal scalar effect equations

An `effect_law` can request `method=polynomial` or `method=rational`
when the two computations' inputs, handler state and returned values
are scalar reals. Both methods check formal returned values under the
named handler. The rational method also checks the two strict domains,
including divisions whose results are unused. If it cannot establish a
common domain, or the check exceeds its work limit, the obligation
remains unresolved. Finite checks are the default when `method` is
omitted.

The example checks additivity for an operation whose handler divides
its argument by the supplied scale. Both sides are defined when that
scale is nonzero. The left side requests `transform` once and the right
side requests it twice. Their formal equality allows different traces
and different rounding in finite-precision execution. Discharge and
target selection still use their own checked rules.

<!-- python: run -->
```python
from quivers.dsl import Compiler, parse

source = """
effect Scale
    transform : Real -> Real

instance scaling : Scale

handler divide for Scale : Real -> Real with (s : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    transform(v : Real) resumes 1 =>
        resume(v / s)

define combined(a : Real, b : Real) : Real !{scaling} =
    perform scaling.transform(a + b)

define separate(a : Real, b : Real) : Real !{scaling} =
    let first <- perform scaling.transform(a)
    let second <- perform scaling.transform(b)
    return first + second

define scaled_sum(a : Real, b : Real, s : Real) : Real !{} =
    handle scaling with divide(s) in
        combined(a, b)

effect_law additivity [instance=scaling, operations=[transform], left=combined, right=separate, handlers=[divide], method=rational]
"""
compiler = Compiler(parse(source), module_name="scale-effect-law")
plan = compiler.effect_plan("scaled_sum")
(report,) = plan.laws
decision = report.decision
assert report.status == "checked"
assert decision is not None and decision.certified
assert decision.result.domain_polynomial == (((0, 0, 1), 1),)
```

::: quivers.qiec.effect_laws

### Effect law obligations

An `EffectLawBundle` pairs a checked module with a set of
`EffectLawObligation` records. Each obligation names the equation,
handler and checking method and can carry named hypotheses. The bundle
checks these identifiers against the module and assigns one statement to
each effect's law name. Use the indicated exact checker on the module
and equation to obtain a decision.

The bundle round-trips with `dumps` and `loads`. A prior decision is
bound to the checked implementation, equation, handler and method.
The rational check of the scale law can be run again after decoding
its obligation.

<!-- python: run -->
```python
from quivers.qiec import EffectLawBundle, check_scalar_effect_law, dumps, loads

decoded = loads(dumps(plan.bundle))
assert isinstance(decoded, EffectLawBundle)
obligation = decoded.obligations[0]
assert obligation.method == "rational"
rechecked = check_scalar_effect_law(
    decoded.module, obligation.equation, obligation.handler, method=obligation.method
)
assert rechecked == decision
```

::: quivers.qiec.effect_law_schema

### Checked effect plans

`Compiler.effect_plan` reports the carrier shapes of handlers in a selected
entry's checked call graph, including calls made from authored clauses.
Its stages describe the source computations reached in the resulting
execution graph. Ordinary discharge and recursive state specialization
report the rewrites actually applied. A remaining handler carries
the reason it requires the reference machine. A direct caller can
appear beside a retained callee in the same report. An
`EffectLawBundle` can be inspected directly with `checked_effect_plan`.
`EffectLawEvidence.for_module` attaches a `Tested` or `Assumed` claim
to that exact module and obligation. Pass these records as `law_evidence`
to `Compiler.effect_plan`. Each comparison reports its exact check
status and the held declaration. A refuted equation retains its
counterexample even if the attached record declares an assumption.
The digest changes when the source or its checked operations change.

The report gives every requested law its own result. A checked law carries
the evidence for its actual named handler. A refuted law carries the
checker’s separating assignment. An unsupported comparison, exhausted
limit, or unproved named condition leaves that obligation unresolved.
Ordinary discharge applies its own checked rules independently of these
reports.

For a scalar real entry, `plan.check_jvp(arguments, direction)` runs
the exact reference derivative on both the source graph and its
staged graph. It records their values and tangents at the supplied
point. A comparison boundary or an exhausted evaluation reports its
actual obstacle. A checked equality certifies those two observations
at that point and direction.

Use `plan.check_output_jvp` to permit shared suffixes in a pointwise
scalar output comparison. If ordinary discharge retained the selected
entry because of growth, this check independently confirms the obstacle
and tries the closed two-shot specialization. The comparison records the
actual selected graph and its observed value and tangent. Scope or
budget refusal leaves the alternate comparison unresolved. The ordinary
plan and its source trace and target evidence remain available through
the existing interfaces.

<!-- python: run -->
```python
from quivers.dsl import Compiler, parse
from quivers.qiec import EffectEquation, EffectLawObligation

source = """
effect Reader
    read_value : Unit -> Bool

instance reader : Reader

handler fixed for Reader : Bool -> Bool with (value : Bool) [coverage=total, forwards=none, implementation=authored]
    read_value resumes 1 =>
        resume(value)

define read_once() : Bool !{reader} =
    perform reader.read_value()

define read_twice() : Bool !{reader} =
    let ignored <- perform reader.read_value()
    perform reader.read_value()

define example(value : Bool) : Bool !{} =
    handle reader with fixed(value) in
        read_once()
"""
compiler = Compiler(parse(source), module_name="planned-reader")
module = compiler.qiec_module
assert module is not None
effect = next(item for item in module.effects if item.ref.name == "Reader")
instance = next(item.entry for item in module.instances if item.name == "reader")
handler = next(item for item in module.handlers if item.name == "fixed")
roots = {item.name: item.id for item in module.computations}
equation = EffectEquation(
    effect.ref.id, "repeated-read", instance.instance,
    tuple(item.id for item in effect.operations), roots["read_once"], roots["read_twice"],
)
obligation = EffectLawObligation(equation=equation, handler=handler.id, method="finite")
plan = compiler.effect_plan("example", obligations=(obligation,))
assert plan.carriers[0].kind == "tail-state"
assert plan.laws[0].status == "checked"
stage = next(item for item in plan.stages if item.computation == roots["example"])
assert stage.stage == "evidence-passing"
assert stage.rewrite is not None and len(stage.rewrite.companions) == 1
```

#### Authored finite laws

An `effect_law` declaration names the instance, the operations used by
the equation, and its two named computations. The `handlers` entry
requests a separate check for each implementation. The default finite check
enumerates the common input values and each handler's initial state. A
Boolean product can represent a continuation table with one answer for
each Boolean input.

The equation compares the returned values under each named handler.
For instance, reading once and reading twice can return the same
value while producing different request traces. The effect plan
reports the law independently of ordinary discharge and target selection.

<!-- python: run -->
```python
authored_source = source + """
effect_law repeated_read [instance=reader, operations=[read_value], left=read_once, right=read_twice, handlers=[fixed]]
"""
authored = Compiler(parse(authored_source), module_name="planned-reader")
plan = authored.effect_plan("example")
report = plan.laws[0]
assert report.obligation.equation.name == "repeated_read"
assert report.obligation.method == "finite"
assert report.status == "checked"
assert report.decision is not None and report.decision.result.checked == 2
```

`plan.check_target(target)` reports the outcome of a QIEC export. It uses the
ordinary target projector, renderer and grammar emitter. A host target
can select the original handlers, which appear as `source-handler`. A
static target reads the discharged computation and its stages. An
unsupported export carries the target's refusal names and diagnostic.
For a probabilistic program, `Compiler.effect_plan` retains the parsed
source with its checked module. The report follows the public export
selection and uses the program planner for data, constraints and sites.
It labels the result `program-plan` and gives its QIEC helper projection
in `helper_projection`. A plan made from QIEC alone needs parsed source
to report that target stage.

With `arguments` and `direction`, the report compares exact native JVPs
for the source and the graph selected by the target. A supplied
`derivative_rule` is checked independently against its nominal source.
These checks concern QIEC. The `external_derivative` field records that
the backend derivative is unverified even when the source and projected
JVPs agree and the target emits code. A request to compare native JVPs
on a probabilistic program reports an obstacle because the emitted
statement plan has no corresponding scalar QIEC entry for that check.

`plan.target_evidence(target)` records the selected stages and the SHA-256
digest of the emitted artifact, or the target's named refusals. It binds
these observations to the exact checked QIEC module and entry. The wire
loader checks the record's structure. `verify_target_evidence` repeats
ordinary discharge and target emission against an independently supplied
plan before comparing the receipt. For a program, that plan needs the
compiler's parsed source. Native JVP and law checks retain their own
scopes. External derivatives remain unverified after successful emission.

When an emitted Python, WebPPL, Julia, or Scheme runtime executes an authored
grade-one clause, its usage check runs when the clause returns. Deferred calls
and forwarded requests preserve that check in the clause's continuation.
An enclosing abort can discard the check along with the pending clause.
An enclosing multi-shot resumption preserves the existing token, whose upper bound
still allows one use. A suspension before the token is used is refused
when its captured continuation owns an active mutable handler or a
lifecycle with observer hooks. The usage check of an explicitly supplied
foreign callback remains at the callback's return.

A QVR clause written with `resumes [1, 2]` lowers to
`ResumptionInterval(minimum=1, maximum=2)` for native execution. The isolated named installation handles one request
to the declared nominal operation with the identity return. Its clause and
resumed suffix use Booleans, unit and their products with local bindings and
conditionals. They also admit scalar `Real` values with the nominal addition,
subtraction, multiplication and greater-than primitives. Exact forward and
reverse derivatives use the branch selected at the point of evaluation.
An input-dependent comparison at equality raises a boundary error even when
the given tangent is zero. The checker adds usage bounds across sequential
terms and takes the minimum and maximum across branches. The interval bounds every
completed clause path when that lexical range lies inside it. No admitted
path can hand the token to a caller, intercept it in another handler, or
invoke a foreign clause.

The native runtime checks the upper bound before it records or copies
a shot. It checks the lower bound when the sole clause token returns.
Shots are numbered in execution order from zero. An interval requires
an upper bound of at least two. The existing grades cover upper bounds
of zero and one and keep their wire encoding. Target projection reports
`resumption-interval` at an entry that reaches such an installation.

Emitted Python, Julia, Scheme, and WebPPL release an authored grade-zero
clause's capture after the clause returns. A forwarded request carries the
pending cleanup in the original lifecycle order. If an enclosing
authored grade-zero clause abandons it, the runtime releases the hidden
capture once. A live pending cleanup requires exclusive ownership. An
enclosing affine or unrestricted resumption, a foreign abort, or a
foreign resume that would return a still-suspended cleanup raises a
named refusal. WebPPL preserves cleanup order when hooks return normally.
A hook that raises a WebPPL error terminates execution at that hook.

In emitted WebPPL, Julia, and Scheme, request addresses retain the original
static site. Taking an unrestricted resumption adds its shot ordinal to the path.
Affine and linear resumptions preserve the path they inherit.

An emitted Pyro trace records `site["infer"]["qiec_address"]` for each
draw and explicit score reached inside a QIEC helper. The address contains
the original static site, the ordered frames inside that helper's entry,
and the helper runtime's resumption path. An affine or linear resumption
adds no ordinal. Pyro uses its usual site names to condition or replay
draws. The reference program may have extra frames for the enclosing
program and its call of the helper. Pyro puts the density contribution on
the draw's trace node and records each explicit score as a separate factor.

For instance, suppose a clause resumes a Bernoulli continuation twice, with
probabilities $p$ and $1-p$, and returns the sum of the answers. A second
handler resumes once with each supplied probability. At fixed outcomes
$(b_0,b_1)$, let each continuation return its probability times $1+b_i$ and
add its squared probability as a log factor. Let the caller add a final
log factor of $3p$ after the handler exits. The two draws and the factors
inside their continuations have paths $(0)$ and $(1)$, and the final factor
has an empty resumption path. For $0 < p < 1$, the returned value has
derivative $b_0-b_1$. The derivative of the fixed trace's log joint adds
the two Bernoulli log-mass derivatives and $2p-2(1-p)+3$. It holds the
outcomes fixed throughout.

<!-- python: run -->
```python
from quivers.dsl import Compiler, parse
from quivers.qiec import EffectTargetEvidence, dumps, loads

source = """
effect Echo
    echo : Real -> Real

instance echo : Echo

handler identity for Echo : Real -> Real [coverage=total, forwards=none, implementation=authored]
    echo(value : Real) resumes 1 =>
        resume(value)

define square(x : Real) : Real !{} =
    handle echo with identity in
        let value <- perform echo.echo(x)
        return value * value
"""
plan = Compiler(parse(source), module_name="echo-square").effect_plan("square")
pyro = plan.check_target("pyro", arguments=(2,), direction=(1,))
stan = plan.check_target("stan", arguments=(2,), direction=(1,))
assert pyro.stages[0].stage == "source-handler"
assert stan.stages[0].stage == "evidence-passing"
assert stan.native_jvp.status == "checked" and stan.native_jvp.staged.tangent == 4
assert stan.external_derivative.missing == ("external derivative unverified",)
receipt = loads(dumps(plan.target_evidence("stan")))
assert isinstance(receipt, EffectTargetEvidence)
owner = Compiler(parse(source), module_name="echo-square").effect_plan("square")
assert owner.verify_target_evidence(receipt) == receipt
assert receipt.artifact_digest is not None
assert receipt.external_derivative.missing == ("external derivative unverified",)
```

<!-- python: run -->
```python
from quivers.dsl import Compiler, parse

source = """
object Row : FinSet 4

program draws : Row -> Row
    let x <- sample Normal(loc=0.0, scale=1.0)
    return x

export draws
"""
plan = Compiler(parse(source), module_name="simple-draw").effect_plan("draws")
report = plan.check_target("stan")
assert report.projection == "program-plan"
assert report.helper_projection == "discharged"
assert report.external_derivative.missing == ("external derivative unverified",)
```

`EffectPlan.classify_targets` runs the registered renderers for one checked
entry. Each row records the stage selected by the emitter, the independently
checked law and interchange claims, and the native derivative comparison
when requested. A refused row retains the backend's diagnostic. The law,
helper, and derivative receipts in the row use their existing verification
methods. External derivative status remains unverified after emission alone.

For entries with named returns, each row also reports their checked order,
optional labels, and any return coordinates identified by the emitter.
Pyro and WebPPL report coordinates for the eligible return layouts. A
missing coordinate carries a reason tied to the selected target.

The standalone computation below squares its input. At $x=2$ in direction
$dx=3$, the value and directional derivative are $4$ and $12$.

<!-- python: run -->
```python
from quivers.dsl import Compiler, parse
from quivers.qiec import EffectDerivativeRequest, Rational

source = """
define square(x : Real) : Real !{} =
    return x * x
"""
plan = Compiler(parse(source)).effect_plan("square")
request = EffectDerivativeRequest(
    target="pyro", arguments=(Rational.of(2),), direction=(Rational.of(3),),
)
targets = {
    row.emission.target: row for row in plan.classify_targets(derivatives=(request,))
}
pyro = targets["pyro"]
assert pyro.derivative is not None
assert pyro.derivative.native_source == (Rational.of(4), Rational.of(12))
assert pyro.derivative.native_staged == pyro.derivative.native_source
assert pyro.external_derivative.missing == ("external derivative unverified",)
```

::: quivers.qiec.effect_plan

Use `EffectPlan.target_claim_evidence(target)` for a portable receipt that includes the ordered law and interchange decisions. `verify_target_claim_evidence` rechecks emission and every selected claim against an independently prepared plan, using that plan’s own bounds. The target’s external derivative status stays explicit in the emission receipt.

`EffectPlan.target_helper_evidence(target)` adds the canonical helper definitions selected by the renderer. Each row identifies the stage and, for a generated recursive companion, its owner. `verify_target_helper_evidence` repeats emission and verifies the complete ordered list against the artifact.

`EffectPlan.target_derivative_evidence(request)` records the emitted artifact or named refusal, the exact native actions at the requested point and direction, and any checked rational rule for the source. The verifier calls `verify_target_derivative_evidence(receipt, request=expected)` with its own target, coordinates, rule, and bounds. The receipt records the rule’s nonzero domain when the check can establish it. External derivative status remains unverified.

::: quivers.qiec.effect_stage_schema

## Static scoped operations

Declare a static operation with its named instance, its authored
elaborator, and the closed effect row of its computation argument.
Use the name in a handler installation. Brackets at that use list the
lexical scalar values the body may read. The arguments in parentheses
set the elaborator's handler parameters. The selected elaborator
determines the scalar types, and the residual row contains every body
instance except the selected one.

```qvr
effect Reader
    read_value : Unit -> Real

instance reader : Reader
instance other : Reader

handler fixed for Reader : Real -> Real with (value : Real) [coverage=total, forwards=none, implementation=authored]
    read_value resumes 1 =>
        resume(value)

scoped_operation local [instance=reader, elaborator=fixed, body_effects=[reader, other]]

define region(inside : Real, outside : Real, captured : Real) : Real !{} =
    handle other with fixed(outside) in
        handle reader with local[captured](inside) in
            let first <- perform reader.read_value()
            let second <- perform other.read_value()
            return first + second + captured
```

At inputs `(5, 11, 7)`, the result is `23`. The installation takes
an inline computation argument. A named call in that position is
outside this checked fragment. The elaborated computation uses the
ordinary target capability checks.

`elaborate_static_scope` checks one computation argument and installs an
authored handler around it. The operation declares the computation
argument's type, the result type, and the types of the value arguments.
An elaborator chooses the original named instance and a handler. Changing
the elaborator changes how the requests inside the scope are answered.
An enclosing handler still answers requests before and after the scope.

The body can read the immutable scalar bindings listed as captures.
Its requests must use named instances in the declared closed body row.
The result row removes exactly the selected instance, so enclosing
handlers can still answer requests to the remaining instances. Each
clause of the selected handler must resume once in tail position, with
an identity return and an empty introduced row. The resulting QIEC
`Handle` contains the original body exactly once, preserving its source
request addresses. The operation and elaborator are used only during
elaboration.

```python
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    EMPTY_ROW, REAL, CheckContext, Handle, LiteralValue,
    ScopedHandlerElaboration, ScopedOperation, elaborate_static_scope, run_named,
)

source = """
effect Reader
    read_value : Unit -> Real

instance reader : Reader
instance outer : Reader

handler fixed for Reader : Real -> Real with (value : Real) [coverage=total, forwards=none, implementation=authored]
    read_value resumes 1 =>
        resume(value)

define region(captured : Real) : Real !{reader, outer} =
    let got <- perform reader.read_value()
    let kept <- perform outer.read_value()
    return got + kept + captured
"""
module = Compiler(parse(source), module_name="scoped-reader-example").qiec_module
assert module is not None
region, = module.computations
captured, = region.parameters
handler, = module.handlers
instances = {item.name: item.entry.instance for item in module.instances}
reader, outer = instances["reader"], instances["outer"]
result = region.type.with_(effects=region.type.effects.without(reader))
operation = ScopedOperation("local", region.type, result, (REAL,))
local = elaborate_static_scope(
    module,
    operation,
    ScopedHandlerElaboration(reader, handler.id),
    region.body,
    (LiteralValue(type=REAL, value=5.0),),
    captures=(captured,),
    context=CheckContext().extend(captured),
)
assert result.effects.contains(outer)
wrapped = Handle(
    instance=outer,
    handler=handler.id,
    arguments=(LiteralValue(type=REAL, value=11.0),),
    computation=local,
)
entry = region.with_(body=wrapped, type=result.with_(effects=EMPTY_ROW))
closed = module.with_(computations=(entry,))
assert run_named(closed, "region", (7.0,)).value == 23.0
```

::: quivers.qiec.scoped_elaboration

### Static catch

`elaborate_static_catch` takes a protected body and a recovery body.
The selected authored handler wraps a successful result or a thrown
value in a distinct ordinary data constructor. Its exception clause has
grade zero. A case after the handler returns the success value or runs
recovery once with the thrown value bound. A throw during recovery
reaches the next enclosing handler for that instance.

Operations on other instances still use their surrounding handlers.
Recovery sees state updates that the protected body made before throwing.
The elaboration keeps both bodies' source addresses and uses the usual
QIEC handler, bind, and case forms.

```python
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    CheckContext, ScopedHandlerElaboration, SourceOrigin,
    elaborate_static_catch, infer_computation, run_named, validate_module,
)

source = """
family Outcome : Type
    constructor Succeeded : Real -> Outcome
    constructor Failed : Real -> Outcome

effect Throw
    raise_error : Real -> Real

instance errors : Throw

handler tag for Throw : Real -> Outcome [coverage=total, forwards=none, implementation=authored]
    return value =>
        return (Succeeded(value) : Outcome)
    raise_error(problem : Real) resumes 0 =>
        return (Failed(problem) : Outcome)

define protected(problem : Real) : Real !{errors} =
    perform errors.raise_error(problem)

define recover(error : Real) : Real !{} =
    return error + 10.0
"""
module = Compiler(parse(source), module_name="static-catch-example").qiec_module
assert module is not None
entries = {entry.name: entry for entry in module.computations}
attempt, recovery = entries["protected"], entries["recover"]
handler, = module.handlers
instance, = attempt.type.effects.entries
problem, = attempt.parameters
error, = recovery.parameters
context = CheckContext().extend(problem)
body = elaborate_static_catch(
    module, ScopedHandlerElaboration(instance.instance, handler.id),
    attempt.body, recovery.body, error=error, captures=(problem,), context=context,
    origin=SourceOrigin(
        module="static-catch-example", structural_path=("protected", "catch"),
        role="catch", source_protocol="qvr",
    ),
)
type_ = infer_computation(body, validate_module(module), context)
closed = module.with_(computations=(attempt.with_(body=body, type=type_),))
assert run_named(closed, "protected", (4.0,)).value == 14.0
```

::: quivers.qiec.scoped_catch

## Nominal forward differentiation

`elaborate_forward_diff` fills the total linear handler signatures
for named forward differentiation instances in one closed Real entry.
Each instance declares its own number type, with two fields for its
coefficient type. The checked source uses named operations to seed
numbers, add or multiply them, and stop. The elaborated module
contains ordinary authored QIEC handlers with coefficient arithmetic
specialized to Real operations.

`stop_primal` and `stop_tangent` project into the coefficient type
of the selected instance. For an inner scope this is the enclosing
instance's number type, so the projection retains the outer
perturbation. Each stop is recorded at its original request address.
The source check seals the carrier in the selected entry and
requires each named handler installation to occur once. This fragment
accepts up to two simultaneously active instances and sixteen source
binds, handler installations and conditionals. Larger inputs raise
`qiec-forward-limit` before target rendering.

An instance can also declare `less : Number * Number -> Bool`. The
comparison reads each operand's ground primal, through any enclosing
coefficient carriers. Bind its answer and use it as the immediately
following `if` guard. The comparison is defined for distinct finite
primals, and evaluation follows only the chosen branch. A reached
comparison at equality or on a nonfinite primal fails with
`qiec-forward-comparison-boundary`. The checked native, discharged and
Pyro routes implement that behavior. The other targets report a missing
`strict-scalar-comparison` capability for the partial guard.

An instance can declare `div : Number * Number -> Number` and
`div resumes 1`. The generated clause solves the quotient in the
parent coefficient algebra. Each ground quotient uses the same
divisor primal. A reached zero or nonfinite divisor raises
`qiec-forward-division-domain`. A nonfinite coefficient computed at
working precision raises `qiec-forward-division-range`, even if the
program would discard that coefficient or project a different one.
For instance, an intermediate coefficient can overflow even when the
exact mixed derivative is zero. Finite coefficients still use rounded
arithmetic in the invocation's numeric representation. Pyro implements
the same checks. The other targets report `strict-scalar-division` for
this extension.

The ratio example returns the directional derivative of $x/y$.
At $(x,y)=(2,4)$ in direction $(3,2)$, it returns $3/4 - 2\cdot2/4^2=1/2$.

<!-- python: run -->
```python
from quivers.dsl import Compiler, parse
from quivers.qiec import ForwardDiffInstance, elaborate_forward_diff, run_named

declarations = """
family Number : Type
    constructor Jet : Real * Real -> Number

effect Diff
    seed : Real * Real -> Number
    add : Number * Number -> Number
    mul : Number * Number -> Number
    div : Number * Number -> Number
    less : Number * Number -> Bool
    stop_primal : Number -> Real
    stop_tangent : Number -> Real

instance d : Diff

handler forward for Diff : Real -> Real [coverage=total, forwards=none, implementation=foreign]
    seed resumes 1
    add resumes 1
    mul resumes 1
    div resumes 1
    less resumes 1
    stop_primal resumes 1
    stop_tangent resumes 1
"""

def lower_forward(name, definition):
    module = Compiler(parse(declarations + definition), module_name=name).qiec_module
    assert module is not None
    instance, = module.instances
    handler, = module.handlers
    constructor, = module.constructors
    scope = ForwardDiffInstance(instance.entry.instance, handler.id, constructor.id)
    return elaborate_forward_diff(module, (scope,))

square = lower_forward("forward-square", """
define positive_square(x : Real, direction : Real) : Real !{} =
    handle d with forward in
        let seeded <- perform d.seed(x, direction)
        let zero <- perform d.seed(0.0, 0.0)
        let positive <- perform d.less(zero, seeded)
        if positive then
            let product <- perform d.mul(seeded, seeded)
            perform d.stop_tangent(product)
        else
            return 0.0
""")
assert run_named(square, "positive_square", (3.0, 5.0)).value == 30.0
assert run_named(square, "positive_square", (-3.0, 5.0)).value == 0.0

ratio = lower_forward("forward-ratio", """
define ratio(x : Real, y : Real, dx : Real, dy : Real) : Real !{} =
    handle d with forward in
        let numerator <- perform d.seed(x, dx)
        let divisor <- perform d.seed(y, dy)
        let quotient <- perform d.div(numerator, divisor)
        perform d.stop_tangent(quotient)
""")
assert run_named(ratio, "ratio", (2.0, 4.0, 3.0, 2.0)).value == 0.5
```

::: quivers.qiec.forward_diff

## Nominal reverse differentiation

`elaborate_reverse_diff` checks a common straight-line graph on a
named reverse instance. The source seeds its Real inputs in parameter order,
seeds any constants after those inputs, and adds, multiplies or divides
earlier vertices. Each vertex has a consecutive integer slot starting at zero.
The terminal `stop` names the output vertex. An instance may also declare
`less : Number * Number -> Bool` and `less resumes 1`. After allocating
all vertices, the source can bind a comparison of two existing vertices
and immediately branch on its result. Each arm can perform another such
comparison or stop on an existing vertex.

The effect may also declare `div : Int * Number * Number -> Number`
with `div resumes 1`. For the primal $q=x/y$, differentiating $qy=x$
gives $dq=(dx-q\,dy)/y$. With incoming cotangent $g$, the two increments
are $g/y$ at the numerator and $-q(g/y)$ at the denominator. The handler
computes the checked primal before resuming. A reached zero or nonfinite
divisor fails with `qiec-forward-division-domain` even when the final
cotangent of the quotient is zero. A nonfinite quotient or quotient
contribution fails with `qiec-forward-division-range`. An ordinary lazy
branch that skips the whole call leaves these checks unevaluated.
Backends that lack `strict-scalar-division` refuse an entry that requires it.

Only reached comparisons are evaluated. Equality or a nonfinite primal
at a reached comparison raises `qiec-forward-comparison-boundary`.
In exact real arithmetic, each strict difference of vertex primals has
a constant sign in some neighborhood of the point. Intersect these
neighborhoods for the reached comparisons. Throughout that intersection,
execution selects the same output, whose derivative the reverse sweep
computes wherever the reached divisors remain nonzero. The checker admits up to 15 nested and
256 total comparisons and reports `qiec-reverse-sink-limit` for larger
selections. Backends without the partial comparison report
`strict-scalar-comparison` when the computation requires it.

The generated return clause puts a unit cotangent at that output's slot.
Each arithmetic clause resumes once, then adds both operand
contributions to the tuple it receives. Two uses of the same operand
both contribute. The result contains the primal followed by all vertex
cotangents, with the input cotangents first. The graph allows up to six
vertices and rejects larger inputs with `qiec-reverse-limit`.

<!-- python: run -->
```python
from quivers.dsl import Compiler, parse
from quivers.qiec import compile_reverse_diff, elaborate_reverse_diff, run_named
from quivers.qiec.numbers import host_value

source = """
family Number : Type
    constructor Vertex : Real * Int -> Number

effect Reverse
    seed : Int * Real -> Number
    add : Int * Number * Number -> Number
    mul : Int * Number * Number -> Number
    less : Number * Number -> Bool
    stop : Number -> Number

instance d : Reverse

handler reverse for Reverse : Number -> (Real * Real * Real) [coverage=total, forwards=none, implementation=foreign]
    seed resumes 1
    add resumes 1
    mul resumes 1
    less resumes 1
    stop resumes 1

define squared(x : Real) : (Real * Real * Real) !{} =
    handle d with reverse in
        let input <- perform d.seed(0, x)
        let product <- perform d.mul(1, input, input)
        let larger <- perform d.less(input, product)
        if larger then
            perform d.stop(product)
        else
            perform d.stop(input)
"""
module = Compiler(parse(source), module_name="reverse-square").qiec_module
assert module is not None
instance, = module.instances
handler, = module.handlers
constructor, = module.constructors
lowered = elaborate_reverse_diff(module, instance.entry.instance, handler.id, constructor.id)
compiled = compile_reverse_diff(module, instance.entry.instance, handler.id, constructor.id)
for graph in (lowered, compiled):
    assert host_value(run_named(graph, "squared", (3.0,)).value) == (9.0, 6.0, 1.0)
    assert host_value(run_named(graph, "squared", (0.5,)).value) == (0.5, 1.0, 0.0)
```

`compile_reverse_diff` produces a standalone pure QIEC module for the
same checked graph and supports up to 256 vertices. It retains the entry's
identity and result type. The source vertex at slot $i$ supplies primal
binding $i$ and cotangent $i+1$ in the returned tuple. The first tuple
element is the primal at the selected stop. Forward arithmetic and
comparisons retain the origin of their source requests. Multiplication
and division edge contributions use the origin of the consumer, and an
adjoint sum uses the origin of its vertex. The pure module emits no named-operation events.
The bounded elaboration
retains those operations and their addresses.

The compiler binds primals in allocation order and completes cotangents
in reverse order. Each operand occurrence contributes once to its
predecessor. For $B$ binary vertices with $M$ multiplications and $D$
divisions, the sweep uses $B$ primal operations, $2M$ reverse
multiplications, $4D$ operations for quotient contributions including
range checks, and at most $2B$ adjoint additions. This gives a bound
of $5B+2D$ scalar operations. A lazy selection adds $H$ reached comparisons and two
scalar operations per vertex to seed the reverse pass at the selected
slot. The compiler uses one sequence of primal bindings and one reverse
sweep for all choices. The cost counts evaluation of the checked graph.
Source parsing, module validation and target rendering have their own costs.
In particular, the QVR text parser can reach its nesting limit for a
long written result product before the compiler's graph limit. The
derivative recurrence is exact over the reals. Machine arithmetic uses
the invocation's numeric representation and may round or overflow.

### Binary multi-shot reverse projection

`compile_multishot_reverse_diff` checks a named reverse graph with one
authored handler that forks in tail position. The fork has an identity
return, resumes twice with Real literals, combines the first and second
results in that order with one named addition, multiplication or
division, and stops on the result. Each shot runs the same straight-line
suffix of seeds and checked arithmetic. The compiler numbers the common prefix once and gives
each copied suffix its own slots, even when both shots use the same
literal. It checks the shot ordinals and each substituted operand
against the discharged requests before assigning the slots.

For a prefix of size $P$ and a suffix of size $S$, the source result type
declares one Real for the primal and $P+2S+1$ Reals for the cotangents.
The cotangents are ordered by the prefix, first shot, second shot, and
join. Each shot receives the derivative of the join with respect to its
own result. For a product of results $a$ and $b$, these coefficients are
$b$ and $a$. For $q=a/b$ they are $1/b$ and $-q/b$. Both shot suffixes
run in order before the join. A reached quotient in the prefix, in
either shot or at the join retains the strict scalar division checks,
even if a cancellation could remove it from a simplified expression.
The two contributions to a shared producer are added before its
adjoint is propagated. At most 256 expanded vertices may be
allocated. The generated graph stores one primal and adjoint per
vertex and processes each operand occurrence once. The pure result
has the same source origins as the corresponding arithmetic and
emits no operation events.

<!-- python: run -->
```python
from quivers.dsl import Compiler, parse
from quivers.qiec import compile_multishot_reverse_diff, run_named
from quivers.qiec.numbers import host_value

source = """
family Number : Type
    constructor Vertex : Real * Int -> Number

effect Reverse
    seed : Int * Real -> Number
    add : Int * Number * Number -> Number
    mul : Int * Number * Number -> Number
    div : Int * Number * Number -> Number
    stop : Number -> Number

effect Choice
    fork : Unit -> Real

instance d : Reverse
instance choice : Choice

handler reverse for Reverse : Number -> (Real * Real * Real * Real * Real * Real * Real * Real) [coverage=total, forwards=none, implementation=foreign]
    seed resumes 1
    add resumes 1
    mul resumes 1
    div resumes 1
    stop resumes 1

handler fork_product for Choice : Number -> Number [coverage=total, forwards=none, introduces=!{d}, implementation=authored]
    return value =>
        return value
    fork resumes omega =>
        let left <- resume(2.0)
        let right <- resume(3.0)
        let joined <- perform d.mul(4, left, right)
        perform d.stop(joined)

define objective(x : Real) : (Real * Real * Real * Real * Real * Real * Real * Real) !{} =
    handle d with reverse in
        let argument <- perform d.seed(0, x)
        let square <- perform d.mul(1, argument, argument)
        handle choice with fork_product in
            let scale <- perform choice.fork()
            let weight <- perform d.seed(2, scale)
            let term <- perform d.mul(3, square, weight)
            return term
"""
def reverse_at_two(text):
    module = Compiler(parse(text), module_name="binary-reverse").qiec_module
    assert module is not None
    instance = next(item.entry.instance for item in module.instances if item.name == "d")
    handler = next(item for item in module.handlers if item.name == "reverse")
    (constructor,) = module.constructors
    compiled = compile_multishot_reverse_diff(module, instance, handler.id, constructor.id)
    return host_value(run_named(compiled, "objective", (2.0,)).value)

assert reverse_at_two(source) == (96.0, 192.0, 48.0, 48.0, 12.0, 32.0, 8.0, 1.0)
quotient_join = source.replace("resume(3.0)", "resume(4.0)").replace(
    "d.mul(4, left, right)", "d.div(4, left, right)"
)
# The quotient of 2*x*x and 4*x*x is locally constant at x=2.
assert reverse_at_two(quotient_join) == (0.5, 0.0, 0.0, 0.25, 0.0625, -0.125, -0.03125, 1.0)
```

::: quivers.qiec.reverse_diff

## Finite elimination

`eliminate_finite` contracts explicit finite tables. Each factor gives its
axes in table order, with the last axis varying fastest. The order of the
factors is the written product order.

The checker evaluates the actual named QIEC operations on every pair of
carrier values. It checks the additive and multiplicative identities,
associativity, additive commutativity, both distributive laws and the
annihilating zero. Carrier values are Booleans, unit values and their
finite products. A failing law returns unequal answers and their exact
arguments in a `FiniteAlgebraLawError`.

With a noncommutative product, eliminating a variable joins the interval
from its first to last participating factor, including intervening
factors. Each resulting factor occupies the original interval's position.
With a commutative product, the planner may join a smaller bucket by
leaving those intervening factors in place. The report records each
step's factor positions and the largest table cardinality. For a bag
with $s$ assignments and $f$ selected factors, contraction executes $s$
sum-table lookups and $sf$ product-table lookups. The total counters
include the final product on the output axes. Reading each factor cell
also takes work proportional to its arity to form its index. This
contract on explicit factors assumes that their cells are already given.

<!-- python: run -->
```python
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    FiniteAlgebra, FiniteFactor, FiniteSourceFactor, eliminate_finite, eliminate_finite_source,
)

source = """
define add(a : Bool, b : Bool) : Bool !{} =
    if a then
        return true
    else
        return b

define multiply(a : Bool, b : Bool) : Bool !{} =
    if a then
        return b
    else
        return false

define indicator(a : Bool) : Bool !{} =
    return a

define negate(a : Bool) : Bool !{} =
    if a then
        return false
    else
        return true

define unit() : Bool !{} =
    return true
"""
module = Compiler(parse(source), module_name="boolean-elimination").qiec_module
assert module is not None
ids = {item.name: item.id for item in module.computations}
algebra = FiniteAlgebra(ids["add"], ids["multiply"], zero=False, one=True)
factors = (
    FiniteFactor(("x",), (True, False)),
    FiniteFactor(("y",), (False, True)),
    FiniteFactor(("x",), (True, True)),
)
answer = eliminate_finite(module, algebra, factors, ("y",), {"x": 2, "y": 2})
assert answer.factor.cells == (False, True)
assert answer.steps[0].positions == (0, 2)
assert answer.work.additions == 4
assert answer.work.multiplications == 8
```

`eliminate_finite_source` derives factor cells from named checked QIEC
computations. Each axis takes the exact type of its parameter and has
the same type in every factor that names it. Booleans order false before
true, unit has one value, and products order lexicographically. The last
parameter varies fastest. By default, source bodies and their transitive
callees must be pure finite computations. A local handler can close the
type's effect row while leaving a draw in its body, so the checker
examines the reachable bodies before it builds any table.

The planner checks source cell counts, factor areas and intermediate
bag areas before evaluating the factors. `source_evaluations` counts
one reference evaluation per source cell. `result.work` counts the
operator table lookups used to contract those cells. Continuing the
example, two unary factors and one constant require five evaluations.

<!-- python: run -->
```python
source_factors = (
    FiniteSourceFactor(("x",), ids["negate"]),
    FiniteSourceFactor(("y",), ids["indicator"]),
    FiniteSourceFactor((), ids["unit"]),
)
compiled = eliminate_finite_source(module, algebra, source_factors, ("y",))
assert compiled.result.factor.cells == (False, True)
assert compiled.source_evaluations == 5
```

### Factors with local linear handlers

Pass `discharge_linear_handlers=True` to tabulate a closed factor after
checking and discharging its local handlers. This projection requires
monomorphic custom effects and authored grade-one tail resumptions with
ordinary prefixes and identity returns. Linearity here means that each
operation resumes its continuation exactly once. The checker inspects
transitive callees and requires a pure finite residual factor. It refuses
stochastic requests, foreign providers and other resumption shapes before
factor evaluation.

The contraction combines the completed factor values using the checked
algebra. This includes formal tangent coefficients when the declared
carrier supplies them. Every handled operation still has its ordinary
address in an original source run. The table observes only the
returned carrier value after the handler has been discharged. The
result's `discharged_computations` lists the original nominal identities
whose bodies the planner rewrote.

<!-- python: run -->
```python
handled_source = source + """
effect ReadFlag
    read_flag : Unit -> Bool

instance flag : ReadFlag

handler local_flag for ReadFlag : Bool -> Bool with (saved : Bool) [coverage=total, implementation=authored]
    return answer =>
        return answer
    read_flag resumes 1 =>
        resume(saved)

define read_local(value : Bool) : Bool !{} =
    handle flag with local_flag(value) in
        perform flag.read_flag()
"""
handled = Compiler(parse(handled_source), module_name="local-factor").qiec_module
assert handled is not None
ids = {item.name: item.id for item in handled.computations}
local_algebra = FiniteAlgebra(ids["add"], ids["multiply"], zero=False, one=True)
local = FiniteSourceFactor(("x",), ids["read_local"])
projected = eliminate_finite_source(
    handled, local_algebra, (local,), ("x",), discharge_linear_handlers=True
)
assert projected.result.factor.cells == (False, True)
assert projected.discharged_computations == (ids["read_local"],)
```

### Factors with a local weighted handler

Pass `discharge_weighted_handlers=True` when a factor begins by installing
a stateless authored handler around one Boolean request. The request
takes two weights in the factor's finite carrier. Its clause resumes with
`false` and then with `true`, obtaining answers $v_0$ and $v_1$. It returns
$w_0v_0+w_1v_1$ using the exact named product and sum supplied in
`FiniteAlgebra`. The checker establishes the finite algebra laws from
the original declarations and requires an identity return and an
acyclic pure continuation. Both resumptions run even when a weight is zero.

The resulting table observes the completed factor value, including any
formal tangent coefficients in its carrier. An original source run
also records the handled request and the two resumptions. The scope
check refuses other effects in the continuation, including effects
hidden by a callee's local handler. An enclosing observer $F$ can
distinguish $F(w_0v_0+w_1v_1)$ from $w_0F(v_0)+w_1F(v_1)$.

<!-- python: run -->
```python
weighted_source = source + """
effect Weighted
    pick : Bool * Bool -> Bool

instance choice : Weighted

handler weighted_sum for Weighted : Bool -> Bool [coverage=total, forwards=none, implementation=authored]
    return answer =>
        return answer
    pick(w0 : Bool, w1 : Bool) resumes omega =>
        let v0 <- resume(false)
        let v1 <- resume(true)
        let left <- multiply(w0, v0)
        let right <- multiply(w1, v1)
        add(left, right)

define pick_flag(x : Bool, y : Bool) : Bool !{} =
    handle choice with weighted_sum in
        let picked <- perform choice.pick(x, y)
        if picked then
            return true
        else
            return x
"""
weighted_module = Compiler(parse(weighted_source), module_name="weighted-factor").qiec_module
assert weighted_module is not None
ids = {item.name: item.id for item in weighted_module.computations}
algebra = FiniteAlgebra(ids["add"], ids["multiply"], zero=False, one=True)
factor = FiniteSourceFactor(("x", "y"), ids["pick_flag"])
weighted_table = eliminate_finite_source(
    weighted_module, algebra, (factor,), ("x", "y"), discharge_weighted_handlers=True
)
assert weighted_table.result.factor.cells == (False, True, True, True)
assert weighted_table.source_evaluations == 4
```

### Weighted chains with a finite state

The same weighted opt-in accepts a fixed sequence of requests when the
source carries a state of type `Bool`, `Unit`, or a finite product of
these types. A named pure initializer takes the factor inputs. Each
transition returns that same checked state type. The binary clause resumes
with `false` and then `true`. A multiway chain can use an authored clause
with three or more explicit literal responses of one finite type. Each
response occurrence has a corresponding weight and left product. The
clause adds the products from left to right with the declared algebra.

At each layer, one named pure call per occurrence takes the fixed inputs,
current state, and the corresponding response literal to form its weight.
The request uses those weights in order on the installed instance. A
named pure transition uses the fixed inputs, state, and actual response.
The terminal call sees the factor inputs and final state. Each helper has
an acyclic pure finite call graph.

Write $s_j=T_i(a,s,c_j)$ for the transition at layer $i$ on response $c_j$,
with fixed factor input $a$. The table shares the suffix value for
histories with the same layer and state. The ordered sum
$V_i(s)=\sum_j w_{i,j}(a,s)V_{i+1}(s_j)$ retains every term, including terms
with equal responses or successors. This keeps the order of multiplication and
works for noncommutative products. Request addresses and individual shot
visits remain observable in a source run. The projected table records
the completed carrier value, including any formal tangent coefficients.

For a state type with $D$ inhabitants and $U$ distinct response literals,
layer $i$ reaches at most $\min(D,U^i)$ states, including the terminal layer
at the chain's depth.
The planner sums these bounds over all layers and factor cells against
`max_weighted_state_cells` before evaluating helpers. The bound counts
logical state cells. For $m$ written occurrences, each reached nonterminal
cell retains $m$ edges. It makes $m$ weight calls and $m$ transition calls,
then uses $m$ multiplications and $m-1$ additions.
Storing and comparing a product key also takes work in its tuple payload.
The result reports actual state, helper call, and suffix arithmetic counts.
The contraction reports its arithmetic separately.

For one closed ranked factor without arguments,
`EffectPlan.check_ranked_weighted_elimination` checks its original
static requests and ordered shots and runs the finite tabulation with
the actual named operators. Its result records the typed algebra proof,
the output cell, the proof and state caps, and the measured helper and
arithmetic work. The native address projection describes a source run.
The suffix table retains finite state values and their arithmetic.
This report uses the same carrier for weights and answers. Distinct
answer carriers use the separate `tabulate_ranked_weighted_answers`
interface.

An optional `formal_base` asks for a separate proof that the executed
carrier is the nominal pair of that base type and that its units,
addition and ordered multiplication are those of a square-zero
extension. The check verifies every operator entry. Its additional
proof work has a separate cap. A successful report exposes the constant
and linear coefficients of the weighted expression in its checked
weights and terminal values. These finite coefficients do not assign
a Real JVP to the state transitions or their inputs.

::: quivers.qiec.ranked_elimination

A factor can also initialize its state and tail-call one recursive callee
under this handler with a nonnegative `Int` literal rank. The callee tests
`n <= 0` and calls the terminal helper at zero. Its positive branch has
one weighted layer and tail-calls the same declaration at `n - 1` with
the same outer inputs and the new state of the same type. All branches
of the request reduce the rank, so the suffix table applies the same
ordered recurrence at each smaller rank. The planner checks the entire
cell bound before it iterates the repeated layer. The rank check admits
this guarded form. The ordinary helpers remain finite, acyclic and pure,
including through any calls they make.

<!-- python: run -->
```python
chain_source = weighted_source + """
define initial(x : Bool) : Bool !{} =
    return false

define chain_weight(x : Bool, s : Bool, b : Bool) : Bool !{} =
    if b then
        return x
    else
        return true

define advance(x : Bool, s : Bool, b : Bool) : Bool !{} =
    add(s, b)

define terminal(x : Bool, s : Bool) : Bool !{} =
    return s

define chain(x : Bool) : Bool !{} =
    handle choice with weighted_sum in
        let s0 <- initial(x)
        let w00 <- chain_weight(x, s0, false)
        let w01 <- chain_weight(x, s0, true)
        let b0 <- perform choice.pick(w00, w01)
        let s1 <- advance(x, s0, b0)
        let w10 <- chain_weight(x, s1, false)
        let w11 <- chain_weight(x, s1, true)
        let b1 <- perform choice.pick(w10, w11)
        let s2 <- advance(x, s1, b1)
        terminal(x, s2)
"""
chain_module = Compiler(parse(chain_source), module_name="weighted-chain").qiec_module
assert chain_module is not None
ids = {item.name: item.id for item in chain_module.computations}
chain_algebra = FiniteAlgebra(ids["add"], ids["multiply"], zero=False, one=True)
factor = FiniteSourceFactor(("x",), ids["chain"])
chain_table = eliminate_finite_source(
    chain_module, chain_algebra, (factor,), ("x",),
    discharge_weighted_handlers=True, max_weighted_state_cells=10,
)
assert chain_table.result.factor.cells == (False, True)
assert chain_table.weighted_chain_state_cells == 10
assert chain_table.weighted_chain_computations == (ids["chain"],)
```

#### Ranked multiway example

With two requests and three written responses per request, there are nine
response words. Eight contain at least one `true`, so their sum under XOR
is `false`. Dropping one of the two `true` occurrences leaves three
accepted words, which sum to `true`. The table reaches five cells, of
which three are nonterminal. Each nonterminal cell retains all three
weighted edges.

<!-- python: run -->
```python
from quivers.qiec import FiniteEliminationWork, run_named

ranked_source = source + """
define parity(a : Bool, b : Bool) : Bool !{} =
    if a then
        negate(b)
    else
        return b

effect WeightedThree
    pick : Bool * Bool * Bool -> Bool

instance branches : WeightedThree

handler sum_three for WeightedThree : Bool -> Bool [coverage=total, forwards=none, implementation=authored]
    pick(w0 : Bool, w1 : Bool, w2 : Bool) resumes omega =>
        let v0 <- resume(false)
        let v1 <- resume(true)
        let v2 <- resume(true)
        let p0 <- multiply(w0, v0)
        let p1 <- multiply(w1, v1)
        let p2 <- multiply(w2, v2)
        let subtotal <- parity(p0, p1)
        parity(subtotal, p2)

define initial() : Bool !{} =
    return false

define weight(seen : Bool, response : Bool) : Bool !{} =
    return true

define loop(n : Int, seen : Bool) : Bool !{branches} =
    if n <= 0 then
        indicator(seen)
    else
        let w0 <- weight(seen, false)
        let w1 <- weight(seen, true)
        let w2 <- weight(seen, true)
        let response <- perform branches.pick(w0, w1, w2)
        let next_seen <- add(seen, response)
        loop(n - 1, next_seen)

define ranked() : Bool !{} =
    handle branches with sum_three in
        let seen <- initial()
        loop(2, seen)
"""
ranked_module = Compiler(parse(ranked_source), module_name="ranked-multiway").qiec_module
assert ranked_module is not None
ids = {item.name: item.id for item in ranked_module.computations}
ranked_algebra = FiniteAlgebra(ids["parity"], ids["multiply"], zero=False, one=True)
ranked_factor = FiniteSourceFactor((), ids["ranked"])
ranked_table = eliminate_finite_source(
    ranked_module, ranked_algebra, (ranked_factor,), (),
    discharge_weighted_handlers=True, max_weighted_state_cells=5,
)
expected = bool((3**2 - 1) % 2)
assert ranked_table.result.factor.cells == (expected,)
assert bool(run_named(ranked_module, "ranked").value) == expected
assert ranked_table.weighted_chain_state_cells == 5
assert ranked_table.weighted_chain_work == FiniteEliminationWork(6, 9)
```

For a closed ranked factor without arguments,
`EffectPlan.check_ranked_weighted_addresses` checks a source digest,
the nominal installation and request site, and the written `resume`
sites in shot order. After projecting a native run to its static site and
shot path, request words have length less than the rank. Each request
visits its shots in the written depth-first order. Both `true` responses
above have separate ordinals. Full dynamic frames, including call
activations, remain observable in the native run. Address and derivative
checks have separate scope.

<!-- python: run -->
```python
ranked_plan = Compiler(parse(ranked_source), module_name="ranked-multiway").effect_plan("ranked")
addresses = ranked_plan.check_ranked_weighted_addresses(ranked_algebra)
assert addresses.rank == 2
assert len(set(addresses.resume_sites)) == 3
assert ranked_plan.verify_ranked_weighted_address_evidence(addresses, ranked_algebra) == addresses
```

### Ranked handlers with a finite answer module

`tabulate_ranked_weighted_answers` specializes one checked ranked handler
whose scalar type $K$ may differ from its answer type $A$. It verifies the
actual named scalar operations, a commutative additive [monoid](https://en.wikipedia.org/wiki/Monoid) on $A$, and
a left action $K \times A \to A$. The action respects both sums, the scalar
product and unit, and both zeros. Every check ranges over the complete
finite carriers of the named operations. An answer multiplication is
unnecessary.

For fixed outer inputs, let $V_i(s)$ be the value from state $s$ at layer
$i$. The terminal helper defines $V_n$. Each nonterminal cell applies
the checked left action to its ordered resumption occurrences and adds
their answers.

$$
V_i(s) = \bigoplus_j w_{ij}(s) \cdot V_{i+1}(t_{ij}(s)).
$$

The table equals the native clause value by induction from the terminal
helper. Distribution over answer addition and composition of the action
give the equivalent sum over response words, with scalar multiplication
in written order. Distinct resume occurrences contribute separately
when their successors coincide. Native execution retains each request
and its shots. The table retains their combined answer value.

With rank $n$, state domain size $D$, and $U$ distinct literal responses,
the preflight bounds the number of layer-state cells by
$\sum_{i=0}^{n}\min(D,U^i)$ per outer input. If the table reaches $N$
nonterminal cells and the clause writes $m$ resumes, it performs $mN$
action lookups and $(m-1)N$ answer additions. Its reached transition rows
contain $mN$ edges and answer reduction uses the current and next
frontiers. These counts exclude tuple representation and hashing costs,
operator preparation, and the cost of the checked helper calls. The
separate proof budget counts both operator tables and equality checks.
For $k=|K|$ and $a=|A|$, the scalar proof has $4k^3+4k^2+6k$ checks.
Answer addition contributes $a^2$ table entries and $a^3+a^2+2a$
comparisons. The action contributes $ka$ entries and
$2k^2a+ka^2+2a+k$ comparisons. The operator tables store
$2k^2+a^2+ka$ entries during the proof.

The [matrix-action example](../../examples/qiec/ranked-weighted-answer-module.qvr)
uses $2\times2$ matrices over $\mathbb{F}_2$ acting on Boolean columns.
Two of its three tags have the same successor. At rank six, native
execution visits 364 requests and 1,092 shots per input. The table
uses 26 state cells across both inputs. With the third branch's weight
zero, seven response words contribute the first basis vector and the
rest contribute zero. With the third weight present, 64 words contribute
the first basis vector and 63 contribute the second. Addition in
$\mathbb{F}_2$ gives the first and second basis vectors, respectively.

<!-- python: run -->
```python
from pathlib import Path

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    FiniteAlgebra, FiniteAnswerModule, FiniteSourceFactor,
    run_named, tabulate_ranked_weighted_answers,
)

matrix_source = Path("docs/examples/qiec/ranked-weighted-answer-module.qvr").read_text(encoding="utf-8")
matrix_module = Compiler(parse(matrix_source), module_name="matrix-action").qiec_module
assert matrix_module is not None
ids = {item.name: item.id for item in matrix_module.computations}
scalars = FiniteAlgebra(
    ids["add"], ids["multiply"], (False,) * 4, (True, False, False, True),
)
answers = FiniteAnswerModule(scalars, ids["plus"], (False, False), ids["act"])
ranked_factor = FiniteSourceFactor(("include",), ids["chain"])
matrix_table = tabulate_ranked_weighted_answers(
    matrix_module, answers, ranked_factor, max_checks=20_000,
    max_weighted_state_cells=26,
)
assert matrix_table.table.cells == ((True, False), (False, True))
assert matrix_table.state_cells == 26
assert matrix_table.actions == 66
assert matrix_table.additions == 44
assert run_named(matrix_module, "chain", (True,), fuel=2_000_000).value == (False, True)
```

### Variables shared by scalar and answer factors

`eliminate_finite_answer_module` takes scalar tables $f_i$ and one
distinguished answer table $g$. For fixed retained coordinates $x$, its
value is the following sum over the eliminated coordinates $z$.

$$
F(x)=\bigoplus_z\left(\prod_i f_i(x,z)\right)\cdot g(x,z).
$$

The default `permute=True` requires proved commutative scalar
multiplication. Its buckets collect the factors that contain the
eliminated axis and can move them together. With `permute=False` the
planner uses contiguous intervals, including any intervening factors
that lack the eliminated axis. Every active table then represents a
consecutive interval of the original factor list and the sums already
taken within it. The single answer table starts at the right end. A
mixed interval is thus a suffix, and its replacement remains rightmost.

For a scalar interval, both distributive laws move the sum into that
interval under the fixed factors on either side. For a mixed suffix,
each scalar product acts on the answer on its right. Composition of
left actions preserves the scalar order, and the outside prefix action
distributes over the suffix's answer sum. Every occurrence of the
eliminated axis is in the selected interval. The two zero-action laws
give the same interpretation for empty summation domains.

The planner checks the largest logical input, bag, kept table and
output area for the selected strategy before evaluating the operators.
The ordered strategy chooses a smallest current interval bag, with ties
broken by first axis occurrence. Finding a globally optimal interval
order is a separate problem. With $c$ assignments in a bucket and $d$
scalar factors, the contraction uses $cd$ scalar products and $c$
sums. A scalar bucket adds in $K$. A mixed bucket applies $c$ actions
and adds in $A$. The final retained-coordinate pass is another mixed
contraction. The cell bound concerns the largest logical area. The
shape of each factor determines the separate cost of looking up its
entries.

The [Boolean-column example](../../examples/qiec/finite-answer-elimination.qvr)
uses XOR and AND on Boolean scalars and coordinatewise XOR on answers.
Eliminating `x` in the first scalar bucket leaves a nonzero coefficient
only when `p` is false. The second bucket eliminates `z` and returns a
column. Its coefficient forces `z` to be true at `p=false`, so `q`
selects between the two coordinate vectors.

<!-- python: run -->
```python
from itertools import product
from pathlib import Path

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    FiniteAlgebra, FiniteAnswerModule, FiniteEliminationWork, FiniteFactor,
    eliminate_finite_answer_module, host_value, run_named,
)

bucket_path = Path("docs/examples/qiec/finite-answer-elimination.qvr")
bucket_module = Compiler(parse(bucket_path.read_text(encoding="utf-8"))).qiec_module
assert bucket_module is not None
ids = {entry.name: entry.id for entry in bucket_module.computations}
bit_algebra = FiniteAlgebra(ids["add"], ids["multiply"], False, True)
columns = FiniteAnswerModule(bit_algebra, ids["plus"], (False, False), ids["scale"])
bit_factors = (
    FiniteFactor(("p", "x"), (False, True, True, False)),
    FiniteFactor(("x",), (False, True)),
    FiniteFactor(("z", "p"), (False, True, True, False)),
)
column_factor = FiniteFactor(("z", "q"), tuple(
    host_value(run_named(bucket_module, "answer", (z, q)).value)
    for z, q in product((False, True), repeat=2)
))
eliminated = eliminate_finite_answer_module(
    bucket_module, columns, bit_factors, column_factor, ("q", "p"),
    dict.fromkeys(("p", "q", "x", "z"), 2), max_cells=8,
)
assert eliminated.factor.cells == ((True, False), (False, False), (False, True), (False, False))
assert eliminated.largest == 8
assert eliminated.scalar_work == FiniteEliminationWork(4, 20)
assert (eliminated.answer_additions, eliminated.actions) == (12, 12)
```

### Bounded weighted totals in QVR

A stateless `resumes omega` operation clause can write a weighted
sum with a list of 2 to 32 responses. The
[checked example](../../examples/qiec/bounded-weighted-total.qvr) weights
pairs of Boolean answers by Boolean scalars, with coordinatewise exclusive
or as `plus` and, as `act`, a weight that keeps a pair when it is true and
zeroes it when it is false:

```qvr
define xor_bit(a : Bool, b : Bool) : Bool !{} =
    if a then
        if b then
            return false
        else
            return true
    else
        return b

define plus(u : (Bool * Bool), v : (Bool * Bool)) : (Bool * Bool) !{} =
    let a <- xor_bit(u[0], v[0])
    let b <- xor_bit(u[1], v[1])
    return (a, b)

define act(weight : Bool, v : (Bool * Bool)) : (Bool * Bool) !{} =
    if weight then
        return v
    else
        return (false, false)

effect WeightedBranches
    pick : Bool * Bool * Bool -> Bool

instance choices : WeightedBranches

handler fold for WeightedBranches : (Bool * Bool) -> (Bool * Bool) [coverage=total]
    pick(w0 : Bool, w1 : Bool, w2 : Bool) resumes omega =>
        resume [false, true, true] using (plus, act)

define weighted(include : Bool) : (Bool * Bool) !{} =
    handle choices with fold in
        let x <- perform choices.pick(true, true, include)
        let y <- perform choices.pick(x, false, include)
        return (x, y)
```

The clause pairs the operation's weights in declaration order with
the responses in list order. Each response is a closed literal of
the operation's result type.
The named left action `act` takes a weight and a resumed answer, and
`plus` adds two answers. Both computations must be closed, pure and
acyclic over the checked finite types. The clause type-checks the
selected operations. A planner that relies on their laws checks those
laws separately.

The clause resumes once per written occurrence, in order, then applies
the weights in order and adds the answers from the left. Repeated
responses retain separate sites and shots. A zero weight still runs
its resumption. At width $n$ the checked body has $n$ resumes, $n$
action calls and $n-1$ addition calls, with the same ordinary kernel
terms as an explicitly expanded handler.

In `weighted`, each request resumes with `false` once and `true` twice,
and the final weight is zero when `include` is false. Both native runs
still issue four requests and make twelve shots.

<!-- python: run -->
```python
from pathlib import Path

from quivers.dsl import Compiler, parse
from quivers.qiec import host_value, run_named

weighted_path = Path("docs/examples/qiec/bounded-weighted-total.qvr")
weighted_module = Compiler(parse(weighted_path.read_text(encoding="utf-8"))).qiec_module
assert weighted_module is not None
for include, expected in ((False, (True, False)), (True, (False, True))):
    result = run_named(weighted_module, "weighted", (include,))
    assert host_value(result.value) == expected
    assert sum(event.event == "resumption.invoked" for event in result.trace) == 12
```

For the isolated weighted value observation,
`EffectPlan.select_weighted_value` can share the continuation before its
ordered combination. `weighted_value_evidence` records digests of the
source, request, and selected QIEC graph, together with the checked sites
and structural counts.
`verify_weighted_value_evidence` reconstructs the selection from the
independently expected `WeightedValueRequest`, which names the entry,
operations, observation and work bounds.

### Change of base

`FiniteBaseChange` names a closed QIEC map from the input carrier to a
second finite algebra. The checker evaluates the map once per input
carrier value. It checks preservation of zero and one and preservation
of the sum and product on every ordered pair. A failed equation reports
the source arguments and both target values.

Let $h$ be the checked map. Repeated use of the binary product equation
gives $h(\prod_i w_i)=\prod_i h(w_i)$ in the written order. Repeated use
of the sum equation then moves $h$ through the finite sum over
assignments. Preservation of the units covers empty products and sums.
Thus the elimination planner can map each factor table first and use
the target's product laws when it chooses a contraction order.

For input and target carriers of sizes $n$ and $m$, the map adds $n$
checked calls and $2n^2+2$ comparisons to the two algebra proofs. The
proof budget counts all three. Mapping factor cells uses a lookup per
cell in the checked table. The existing bound on factor, bag, and output
cardinalities applies to the target contraction.

`FiniteAnswerBaseChange` specifies separate maps on the scalar and answer
carriers. When it is passed as `base_change`, `eliminate_finite_answer_module`
checks the four scalar laws above and preservation of answer zero, addition,
and the left action $h_A(k\cdot a)=h_K(k)\cdot h_A(a)$ on the actual finite
domains. The elimination uses the checked target action and orders products
according to the target algebra. A map to a commutative target permits exchanging target
factors even when scalar multiplication in the source depends on order.

::: quivers.qiec.finite_elimination

::: quivers.qiec.finite_answer_module

## Finite Bernoulli estimators

`plan_bernoulli_gradient` checks a named scalar computation that performs
direct, unplated Boolean Bernoulli draws on one nominal `Random` instance.
Each reached static site needs an explicit `enumerate`, `score`, or
`measure` policy. Repeated calls to the same site share its policy and keep their
distinct request addresses. At an adaptive site, the report gives the
conditional probability and its derivative for each preceding history.

The scalar check admits runtime cases over closed monomorphic data
with Real, Bool, or Unit fields. Total monomorphic authored handlers
may handle a separate effect instance with scalar parameters and an
empty introduced row. The reference machine runs their actual clauses.
An admitted discharged graph can restore call addresses and shot
ordinals. Each reached shot contributes its own Bernoulli factor.
An inactive branch or a discarded continuation contributes no draw.
Each point needs policies for exactly the sites reached across its
complete histories.

For a complete history, the probability is the ordered product of
conditional Bernoulli factors evaluated at its successive prefixes.
The plan differentiates that product and the final return in exact
rational arithmetic. For $B$ complete histories it runs $2B-1$
complete or suspended replays, at most `fuel` steps each.

The plan enumerates the finite source traces at the supplied point. Its
exact result is the expected return and its directional derivative.
Calling `sample` runs the chosen estimator over that tree. Enumeration
evaluates both branches. The score estimator draws one branch and adds the
return times the directional derivative of that branch's log probability.
The weak derivative, selected by `measure`, draws one primal branch and
evaluates both branches. It adds $p'(V_1 - V_0)$ to the selected
branch's tangent. Both estimators are unbiased in the checked local domain.
Here $p$ is the probability of true and $V_1$ and $V_0$ are the branch values.
The result records visited requests, score draws, weak selectors, and
the ordered launch of each weak branch.

Conditional probabilities must lie strictly between zero and one. The
exact scalar checker also requires comparisons to be stable at the
supplied point. Construction checks a complete-path bound and a step
bound for each replay. With $n$ complete paths it needs $2n - 1$
reference replays and reports their total steps. The sampled estimator
does not truncate rare large score weights.

```python
from fractions import Fraction
from quivers.dsl import Compiler, parse
from quivers.qiec import Bind, Perform, SiteEstimator, plan_bernoulli_gradient

source = """
instance random : Random

define reward(p : Real) : Real !{random} =
    let chosen <- perform random.sample[Bool](site("chosen"), Bernoulli(probs=p))
    if chosen then
        return 1.0
    else
        return 0.0
"""
module = Compiler(parse(source), module_name="bernoulli-gradient").qiec_module
assert module is not None
owner = next(item for item in module.computations if item.name == "reward")
assert isinstance(owner.body, Bind) and isinstance(owner.body.first, Perform)
site = owner.body.first.request.origin.static_site
policy = SiteEstimator(site=site, estimator="score")
plan = plan_bernoulli_gradient(module, owner.id, (Fraction(1, 3),), (2,), (policy,))
assert (plan.exact.value, plan.exact.tangent) == (Fraction(1, 3), 2)
assert len(plan.sample(seed=42).draws) == 1

weak_policy = SiteEstimator(site=site, estimator="measure")
weak = plan_bernoulli_gradient(module, owner.id, (Fraction(1, 3),), (2,), (weak_policy,))
estimate = weak.sample(seed=42)
assert estimate.tangent == 2
assert len(estimate.selectors) == 1
assert estimate.virtual_branches == ((False,), (True,))
```

::: quivers.qiec.bernoulli_estimators

## Finite handler interchange

A `FiniteHandlerInterchange` names two checked computations whose only
structural difference is the order of two distinct handler installations.
They supply the same initial state to each installation and invoke the
same body. `check_finite_handler_interchange` tests the returned value
on every assignment to the finite inputs.

In the example below, `cells_lr` and `cells_rl` agree on all eight
Boolean input triples. Each cell updates its own component of the
product state, and the body still sequences every read and write.
With a multi-shot choice, `state_first(false)` returns `true` because
the first resumption updates the outer cell before the second reads it.
`choice_first(false)` returns `false` because each resumption of the
inner cell starts from the captured initial state. The certificate
concerns the returned value for this body. Trace observations and
other computations require their own evidence. Add
`effect_law independent_cells [interchange=[cells_lr, cells_rl]]` and
`effect_law state_choice [interchange=[state_first, choice_first]]` to
declare these checks in source. Each declaration names two distinct
computation wrappers in the same module. `Compiler.effect_plan` reports
the claim name and a checked, refuted, or unresolved outcome.
`interchanges=...` can still request additional finite comparisons from
Python. Ordinary discharge uses its own rules.

<!-- compile: qiec -->
```qvr
effect Cell
    get : Unit -> Bool
    put : Bool -> Unit

instance left_cell : Cell
instance right_cell : Cell

effect Choice
    pick : Unit -> Bool

instance choice : Choice

handler state for Cell : Bool -> Bool with (current : Bool) [coverage=total, forwards=none, implementation=authored]
    return v =>
        return v
    get resumes 1 =>
        resume(current)
    put(v : Bool) resumes 1 =>
        resume(unit) with (v)

handler some for Choice : Bool -> Bool [coverage=total, forwards=none, implementation=authored]
    return v =>
        return v
    pick resumes omega =>
        let a <- resume(true)
        let b <- resume(false)
        if a then
            return true
        else
            return b

define two_cells(new : Bool) : Bool !{left_cell, right_cell} =
    let old <- perform right_cell.get()
    perform left_cell.put(new)
    let current <- perform left_cell.get()
    perform right_cell.put(current)
    let check <- perform right_cell.get()
    if old then
        return check
    else
        if check then
            return false
        else
            return true

define cells_lr(a : Bool, b : Bool, new : Bool) : Bool !{} =
    handle left_cell with state(a) in
        handle right_cell with state(b) in
            two_cells(new)

define cells_rl(a : Bool, b : Bool, new : Bool) : Bool !{} =
    handle right_cell with state(b) in
        handle left_cell with state(a) in
            two_cells(new)

define cell_choice() : Bool !{left_cell, choice} =
    let positive <- perform choice.pick()
    if positive then
        perform left_cell.put(true)
        return false
    else
        perform left_cell.get()

define state_first(initial : Bool) : Bool !{} =
    handle left_cell with state(initial) in
        handle choice with some in
            cell_choice()

define choice_first(initial : Bool) : Bool !{} =
    handle choice with some in
        handle left_cell with state(initial) in
            cell_choice()
```

::: quivers.qiec.handler_interchange

## Scalar Normal pathwise derivatives

`plan_normal_pathwise` checks a named scalar computation with direct,
unplated `Normal` draws on one nominal `Random` instance. Each reached
static site needs an explicit `reparam` policy. The plan assigns a fresh
standard Normal coordinate to each addressed occurrence, including
repeated calls to the same site.

A location can depend polynomially on earlier draws. The checker
requires a strictly positive, noise-independent scale, noise-independent
comparisons and divisors, and fixed integral exponents. It also checks
that parameter-dependent decisions stay on the same branch near the
supplied point. In this fragment the return and its directional
derivative are polynomials in the base noise with locally bounded
coefficients. Their growth has an integrable Gaussian bound, which
permits differentiation under the expectation.

`plan.exact` gives the expected return and its directional derivative
from exact Normal moments. `plan.at_noise` evaluates the return and
its directional derivative at the supplied base-noise coordinates.
Coordinates follow the order in `plan.visits` and use integers or
fractions. Construction checks limits on source steps, noise
coordinates, and polynomial and moment work.

For a draw $x = \mu + \sigma z$, holding the base noise $z$ fixed
makes the directional derivative of its trace log density
$-\dot{\sigma}/\sigma$, even when its location $\mu$ depends on
earlier draws. Conditioning on the sampled value holds $x$ fixed and can give a
different derivative at the same value and log density. The native
trace attributes each density contribution to its originating draw.
The emitted Pyro model carries that density on the addressed sample
node and emits authored score requests as separate factors.

```python
from quivers.dsl import Compiler, parse
from quivers.qiec import Bind, Perform, SiteEstimator, plan_normal_pathwise

source = """
instance random : Random

define squared(m : Real, s : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("x"), Normal(loc=m, scale=s))
    return x * x
"""
module = Compiler(parse(source), module_name="normal-pathwise").qiec_module
assert module is not None
owner = next(item for item in module.computations if item.name == "squared")
assert isinstance(owner.body, Bind) and isinstance(owner.body.first, Perform)
site = owner.body.first.request.origin.static_site
policy = SiteEstimator(site=site, estimator="reparam")
plan = plan_normal_pathwise(module, owner.id, (2, 3), (1, 2), (policy,))
assert (plan.exact.value, plan.exact.tangent) == (13, 16)
action = plan.at_noise((1,))
assert (action.value, action.tangent) == (25, 30)
```

::: quivers.qiec.normal_pathwise

### Continuous affine payoffs

`plan_normal_piecewise_pathwise` checks a computation with location and
scale parameters, one direct Normal draw, and a final greater-than
comparison of that draw to a fixed real threshold. The two pure return
expressions must be affine in the draw. The planner normalizes the
actual arms with the exact polynomial checker and requires the same
value at the threshold. A step with differing boundary values is
refused. The plan retains the original site's explicit `reparam`
policy and request address.

For $X=\mu+\sigma Z$ with $\sigma>0$ and standard Normal $Z$, let $c$
be the threshold, $b$ the common boundary value, and $s_-,s_+$ the two
slopes. The continuous payoff is globally Lipschitz with constant
$L=\max(|s_-|,|s_+|)$. Its difference quotients in direction $(u,v)$
are bounded by the integrable function $L(|u|+|v|\,|Z|)$. The threshold
has probability zero, so the expected derivative integrates the
ordinary derivative of the selected arm.

Write $a=(\mu-c)/\sigma$ and $\Delta=s_+-s_-$. For the standard Normal
CDF $\Phi$ and density $\varphi$, the mean and directional derivative are
$b+s_-(\mu-c)+\Delta[(\mu-c)\Phi(a)+\sigma\varphi(a)]$
and $(s_-+\Delta\Phi(a))u+\Delta\varphi(a)v$. The plan retains their
exact rational coefficients and $\Phi(a),\varphi(a)$ as analytic terms.
`evaluate()` evaluates these expressions in binary64. At a given
exact noise coordinate, `at_noise` returns a rational JVP and refuses
a coordinate on the boundary.

From a compiler-owned plan, `check_normal_piecewise_pathwise` checks
the selected original computation with the same explicit policy,
point, direction, and work budget. Its result concerns the source
expectation. `check_jvp` continues to compare deterministic scalar
JVPs. A successful target receipt describes emission and records
external derivatives as unverified.

The Pyro conformance test fixes the base Normal coordinate before the
sampler applies location and scale. At the tested strict-side points,
the emitted branch, return, and directional derivative agree with
the checked source. The native trace includes the program call frames.
The emitted trace identifies the draw relative to its helper. Pyro's
ordinary replay holds the sampled value fixed and matches sites by
name, so it can carry the address of a different same-named draw.
At equality the emitted program takes its else branch. The checked
fixed-noise action reports the boundary.

<!-- python: run -->
```python
from fractions import Fraction

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ExactJvp,
    NormalTailMoment,
    SiteEstimator,
)

source = """
instance random : Random

define payoff(location : Real, scale : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("value"), Normal(loc=location, scale=scale))
    if x > 0.0 then
        return x
    else
        return 0.0
"""
compiler = Compiler(parse(source), module_name="continuous-payoff")
effect_plan = compiler.effect_plan("payoff")
(owner,) = effect_plan.bundle.module.computations
site = owner.body.first.request.origin.static_site
plan = effect_plan.check_normal_piecewise_pathwise(
    (1, 2), (1, 0), (SiteEstimator(site=site, estimator="reparam"),)
)
assert plan.expected_value == NormalTailMoment(Fraction(1, 2), 0, 1, 2)
assert plan.expected_tangent == NormalTailMoment(Fraction(1, 2), 0, 1, 0)
assert plan.at_noise((0,)) == ExactJvp(Fraction(1), Fraction(1))
```

::: quivers.qiec.normal_piecewise_pathwise

## Scalar Normal score derivatives

`plan_normal_score` checks one reached scalar Normal draw and a continuation
that is polynomial in the draw on a neighborhood of the parameter point.
The scale stays positive on that neighborhood. The plan holds the physical
draw fixed in the direct derivative and adds the return times the directional
derivative of the draw's log density. At fixed standard-normal noise `at_noise`
returns the value and one score estimate. The exact result integrates both
over the Normal law.

The plan records local domination by a polynomial times Gaussian tails.
The native claim applies to the checked fragment and does not establish
support in any particular target.

::: quivers.qiec.normal_score

## Mixed Bernoulli and Normal estimators

`plan_mixed_site_gradient` checks both kinds of request in the same
scalar source computation. A Bernoulli site's probability may depend on
earlier Boolean draws and on the inputs. It must stay strictly between
zero and one and be independent of Normal noise. A Normal site uses
`reparam` or `score`. A scored location and every scale must be independent
of earlier continuous draws on each complete finite history.

The source may handle local non-Random scalar control. The handler
must be total, authored and monomorphic. Its clauses have grade zero,
affine or one and introduce no effects of their own. The reference
machine executes the clauses. A clause that returns without resuming
retains its own value and derivative. Its abandoned continuation
adds no draw, score term or noise coordinate. Earlier draws retain
their probability and score, and reached Random requests keep their
original addresses. Noise-dependent comparisons and reached parameter-dependent
equalities still fail the derivative check.

The finite estimator combines the conditional returns and derivatives
linearly, including negative returns. A Bernoulli action accounts for
its own changing probability exactly once. A reparameterized Normal
action differentiates at fixed base noise. A scored Normal action holds
the draw fixed and adds its log-density derivative weighted by the return. The plan uses finite enumeration to check all
local hypotheses and compute the exact expectation and derivative.
Calling `sample` estimates these quantities by the selected finite
estimator with the Normal moments integrated at the leaves.

`at_noise` instead fixes all Normal coordinates before applying the
finite estimators. Coordinates follow `normal_visits`. Each occurrence
is keyed by its canonical address and the finite choices made before
it. Branches share the coordinates from their common history and use
separate coordinates after they diverge.

An `effect_law for` block names the computation that owns its estimator
assignments. Each `estimator` row binds a policy name to a literal sample
label and a method. The label must identify one direct Random request in
the named computation's body. The compiler binds the assignment
to the request's original static site ID. Use `enumerate`, `score`, or
`measure` for a checked Bernoulli request and `reparam` or `score` for
a checked Normal request. All occurrences of that
site use the same policy when the caller passes it to a planner, with
each occurrence keeping its own address. The planner checks its
reached sites, support, and arithmetic at the requested point.

```python
from fractions import Fraction
from quivers.dsl import Compiler, parse
from quivers.qiec import plan_mixed_site_gradient

source = """
instance random : Random

define signed_reward(p : Real, s : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("x"), Normal(loc=0.0, scale=s))
    let positive <- perform random.sample[Bool](site("positive"), Bernoulli(probs=p))
    if positive then
        return x * x
    else
        return -x * x

effect_law for signed_reward
    estimator normal_pathwise at "x" = reparam
    estimator finite_score at "positive" = score
"""
compiler = Compiler(parse(source), module_name="mixed-estimator")
module = compiler.qiec_module
assert module is not None
owner = next(item for item in module.computations if item.name == "signed_reward")
plan = plan_mixed_site_gradient(
    module, owner.id, (Fraction(3, 4), 2), (1, 1),
    compiler.authored_site_estimators("signed_reward"),
)
assert (plan.exact.value, plan.exact.tangent) == (2, 10)
assert len(plan.normal_visits) == 1
assert plan.at_noise((2,)).exact.tangent == 40
assert len(plan.sample(seed=42).draws) == 1
```

In this example, the affine clause resumes only when the earlier draw
is true. Declining the resumption returns $2-c$ directly. The mean is
$(1-p)(2-c) + p((2+c)^2+1)$.

<!-- python: run -->
```python
from fractions import Fraction
from quivers.dsl import Compiler, parse
from quivers.qiec import plan_mixed_site_gradient

source = '''
effect Adjust
    shift : Bool -> Real

instance adjust : Adjust
instance random : Random

handler add_bias for Adjust : Real -> Real with (bias : Real) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    shift(keep : Bool) resumes aff =>
        if keep then
            resume(2.0 + bias)
        else
            return 2.0 - bias

define reward(p : Real, c : Real) : Real !{random} =
    let choose <- perform random.sample[Bool](site("choose"), Bernoulli(probs=p))
    handle adjust with add_bias(c) in
        let loc <- perform adjust.shift(choose)
        let x <- perform random.sample[Real](site("noise"), Normal(loc=loc, scale=1.0))
        return x * x

effect_law for reward
    estimator coin at "choose" = score
    estimator normal at "noise" = reparam
'''
compiler = Compiler(parse(source), module_name="branch-local-reward")
module = compiler.qiec_module
assert module is not None
(owner,) = module.computations
plan = plan_mixed_site_gradient(
    module, owner.id, (Fraction(1, 4), 0), (1, 1),
    compiler.authored_site_estimators("reward"),
)
assert (plan.exact.value, plan.exact.tangent) == (Fraction(11, 4), Fraction(13, 4))
assert [path.coordinates for path in plan.normal_paths] == [(), (0,)]
assert plan.at_noise((1,)).exact.tangent == Fraction(31, 4)
```

::: quivers.qiec.mixed_site_gradients

### A Bernoulli choice with a continuous Normal payoff

`plan_mixed_piecewise_pathwise` checks one direct Bernoulli guard. One
arm returns a scalar and the other makes a terminal call to a one-draw
piecewise-affine Normal payoff. The called payoff must be continuous at
its literal threshold. These conditions allow the location and scale
derivatives at fixed noise to be integrated over the Normal draw.

For active-branch probability $a$, inactive return $b$ and conditional
Normal mean $M$, the integrated mean is $(1-a)b+aM$. Its directional
derivative includes $D a(M-b)$ as well as the two conditional
derivatives. The integrated fields retain exact coefficients of the
standard Normal CDF and density. They can be evaluated in binary64
with `NormalTailMoment.evaluate`. The original Normal address includes
the actual call scope.

`at_noise` gives the ordinary exact finite estimator for one base-noise
coordinate. A tape exactly at the threshold fails the pointwise
derivative check. Gaussian polynomial variance analysis has its own
entry point and continues to require polynomial returns.

<!-- python: run -->
```python
from fractions import Fraction
from quivers.dsl import Compiler, parse
from quivers.qiec import NormalTailMoment, plan_mixed_piecewise_pathwise

source = """
instance random : Random

define positive(location : Real, scale : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("x"), Normal(loc=location, scale=scale))
    if x > 0.0 then
        return x
    else
        return 0.0

define response(p : Real, m : Real, s : Real) : Real !{random} =
    let choose <- perform random.sample[Bool](site("choose"), Bernoulli(probs=p))
    if choose then
        positive(m, s)
    else
        return 1.0

effect_law for response
    estimator coin at "choose" = score
effect_law for positive
    estimator noise at "x" = reparam
"""
compiler = Compiler(parse(source))
module = compiler.qiec_module
assert module is not None
owner = next(item for item in module.computations if item.name == "response")
policies = (
    *compiler.authored_site_estimators("response"),
    *compiler.authored_site_estimators("positive"),
)
plan = plan_mixed_piecewise_pathwise(module, owner.id, (Fraction(1, 4), 0, 2), (1, 1, 0), policies)
assert plan.expected_value == NormalTailMoment(0, Fraction(3, 4), 0, Fraction(1, 2))
assert plan.expected_tangent == NormalTailMoment(0, -1, Fraction(1, 4), 2)
assert plan.at_noise((1,)).exact.tangent == Fraction(5, 4)
```

::: quivers.qiec.mixed_piecewise_pathwise

### Gaussian moments of the mixed estimator

`audit_mixed_site_gradient_moments` computes the population variances and
signed covariance of the estimator run with `at_noise`, when its
canonical coordinates are independent standard Normals. A draw before
a branch shares its coordinate across continuations. Draws after
divergence use separate coordinates in each virtual branch. The audit
collects the actual finite scripts, replays their arithmetic on the
coefficients of each Gaussian monomial, and integrates the centered
products. Its finite atom estimates are conditional means over the
Normal coordinates. The plan's integrated `sample` method therefore
has the variability of those conditional means alone.

The product degree receives its own bound, at twice the largest leaf
degree. The moment work meter covers finite and coefficient replay, tree
construction and Gaussian products. The checked source keeps its
separate path and arithmetic limits.

<!-- python: run -->
```python
from fractions import Fraction

from quivers.dsl import Compiler, parse
from quivers.qiec import Bind, Perform, SiteEstimator, audit_mixed_site_gradient_moments

module = Compiler(parse("""
instance random : Random

define reward(p : Real, s : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("x"), Normal(loc=0.0, scale=s))
    let b <- perform random.sample[Bool](site("b"), Bernoulli(probs=p))
    if b then
        return x
    else
        return -x
"""), module_name="mixed-gradient-moments").qiec_module
assert module is not None
entry = next(item for item in module.computations if item.name == "reward")
assert isinstance(entry.body, Bind) and isinstance(entry.body.then, Bind)
normal, finite = entry.body.first, entry.body.then.first
assert isinstance(normal, Perform) and isinstance(finite, Perform)
policies = (
    SiteEstimator(site=normal.request.origin.static_site, estimator="reparam"),
    SiteEstimator(site=finite.request.origin.static_site, estimator="score"),
)
audit = audit_mixed_site_gradient_moments(
    module, entry.id, (Fraction(1, 2), 2), (1, 1), policies,
)
assert (audit.mean.value, audit.mean.tangent) == (0, 0)
assert (audit.value_variance, audit.tangent_variance, audit.covariance) == (4, 17, 2)
assert all(outcome.estimate.tangent == 0 for outcome in audit.outcomes)
```

::: quivers.qiec.mixed_estimator_moments

## Exact finite marginalization

`marginalize_bernoulli_unit` takes a scalar source computation whose
return is an observation factor. It enumerates the latent Bernoulli
histories and differentiates each prior probability and observation
factor. Each site needs an explicit `enumerate` policy. The factor
on every complete history must be strictly positive. This ensures the
complete-data log scores exist on the checked local support.

For history $h$, write $w_h$ for the joint weight and $Z = \sum_h w_h$
for the marginal observation weight. The result records $Z$ and its
directional derivative, the posterior weights $w_h / Z$ and their
derivatives, and the complete-data log scores $w_h' / w_h$. The
posterior mean of these scores equals $Z' / Z$ by the finite Fisher
identity. The reference computation checks this equality in rational
arithmetic.

```python
from fractions import Fraction
from quivers.dsl import Compiler, parse
from quivers.qiec import Bind, Perform, SiteEstimator, marginalize_bernoulli_unit

source = """
instance random : Random

define observed_unit(p : Real) : Real !{random} =
    let group <- perform random.sample[Bool](site("group"), Bernoulli(probs=p))
    if group then
        return 3.0
    else
        return 1.0
"""
module = Compiler(parse(source), module_name="finite-marginalization").qiec_module
assert module is not None
entry = next(item for item in module.computations if item.name == "observed_unit")
assert isinstance(entry.body, Bind) and isinstance(entry.body.first, Perform)
policy = SiteEstimator(site=entry.body.first.request.origin.static_site, estimator="enumerate")
fit = marginalize_bernoulli_unit(module, entry.id, (Fraction(1, 4),), (1,), (policy,))
assert (fit.normalizer.value, fit.normalizer.tangent) == (Fraction(3, 2), 2)
assert fit.marginal_score == Fraction(4, 3)
assert [outcome.posterior.value for outcome in fit.outcomes] == [Fraction(1, 2)] * 2
```

::: quivers.qiec.finite_marginalization

## Finite importance sampling

`plan_bernoulli_importance` checks a target and a proposal at two
separately supplied points for the same scalar source. The target
supplies the prior probability times the positive observation factor.
The proposal uses only its prior probabilities. These probabilities
are held fixed in the target direction. Both evaluations use explicit
`enumerate` policies to check every complete history.

The coverage check compares the ordered addresses and Boolean outcomes
in each history. Distinct addresses can give distinct histories even
when the Boolean outcomes are identical. A missing history raises
`ImportanceCoverageError` with that original history and its positive
target weight.

If $w_h$ is the joint target weight and $q_h$ is the proposal
probability, a proposal draw returns $w_h / q_h$ and $w_h' / q_h$.
Their means are the raw evidence and its directional derivative.
Use the separate finite marginalization result for normalized
posterior weights and the marginal log score.

```python
from fractions import Fraction
from quivers.dsl import Compiler, parse
from quivers.qiec import Bind, Perform, SiteEstimator, plan_bernoulli_importance

source = """
instance random : Random

define observed_unit(p : Real) : Real !{random} =
    let group <- perform random.sample[Bool](site("group"), Bernoulli(probs=p))
    if group then
        return 3.0
    else
        return 1.0
"""
module = Compiler(parse(source), module_name="finite-importance").qiec_module
assert module is not None
entry = next(item for item in module.computations if item.name == "observed_unit")
assert isinstance(entry.body, Bind) and isinstance(entry.body.first, Perform)
policy = SiteEstimator(site=entry.body.first.request.origin.static_site, estimator="enumerate")
plan = plan_bernoulli_importance(
    module, entry.id, (Fraction(1, 4),), (1,), (policy,),
    proposal_arguments=(Fraction(1, 2),), proposal_policies=(policy,),
)
assert (plan.exact.value, plan.exact.tangent) == (Fraction(3, 2), 2)
assert [outcome.estimate.tangent for outcome in plan.outcomes] == [-2, 6]
assert plan.sample(seed=12).estimate.value == Fraction(3, 2)
```

::: quivers.qiec.finite_importance

## Finite observation and intervention

`compare_bernoulli_do_and_condition` compares the effect of observing
one addressed Boolean draw and fixing that draw to the same value.
Both queries use a checked finite source model in which each draw
is a separate probabilistic mechanism. The treatment and response
addresses must occur on every complete history. The source returns
a positive observation factor on each history.

Conditioning on the treatment retains its probability in the source
weights. The intervention replaces that kernel by a point mass at the
chosen value. The returned interventional weights omit the original
probability of the treated draw and its derivative. The other kernels
use their source probabilities at each history. Both queries include
the source's observation factor and normalize with their own evidence.

```python
from fractions import Fraction
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    AddressedBernoulliEvent,
    Bind,
    Perform,
    SiteEstimator,
    compare_bernoulli_do_and_condition,
)

source = """
instance random : Random

define propensity(c : Bool, p : Real) : Real !{} =
    if c then
        return 0.75
    else
        return p

define model(p : Real) : Real !{random} =
    let c <- perform random.sample[Bool](site("confounder"), Bernoulli(probs=0.5))
    let q <- propensity(c, p)
    let t <- perform random.sample[Bool](site("treatment"), Bernoulli(probs=q))
    return 1.0
"""
module = Compiler(parse(source), module_name="finite-intervention").qiec_module
assert module is not None
entry = next(item for item in module.computations if item.name == "model")
policies = []
term = entry.body
while isinstance(term, Bind):
    if isinstance(term.first, Perform):
        site = term.first.request.origin.static_site
        policies.append(SiteEstimator(site=site, estimator="enumerate"))
    term = term.then
confounder, treatment = policies
comparison = compare_bernoulli_do_and_condition(
    module, entry.id, (Fraction(1, 4),), (1,), tuple(policies),
    treatment=AddressedBernoulliEvent((str(treatment.site), (), ()), True),
    outcome=AddressedBernoulliEvent((str(confounder.site), (), ()), True),
)
assert (comparison.conditioned.value, comparison.conditioned.tangent) == (
    Fraction(3, 4), Fraction(-3, 4),
)
assert (comparison.intervened.value, comparison.intervened.tangent) == (
    Fraction(1, 2), 0,
)
```

::: quivers.qiec.finite_intervention

## Finite multinomial resampling

`plan_multinomial_resampling` checks one stage with an ordered input
table of particle values and positive weights. Each value and weight
has a directional derivative. Each offspring slot independently
chooses an original position according to its normalized weight.
Equal particle values remain distinct positions.

The native scalar objective receives the selected values in slot
order, followed by its direct arguments. The default score estimate
adds the objective times the sum of the selected log probability
derivatives to the objective's derivative at fixed ancestry. Repeated
positions contribute a score for each selecting slot. The plan
enumerates all ordered assignments up to its bound and reports
the exact expectation and derivative for this finite-step objective.

`plan.audit_estimator(policy="detached")` selects the fixed-ancestry
derivative. It keeps derivatives through the selected particle values
and the direct arguments. The audit averages these derivatives under
the original ordered ancestry law. Its signed bias is the mean estimate
minus the exact derivative at the checked inputs and direction.
`audit.sample` uses the same sampler and retains each ancestry's positions,
probability, and score. The detached audit visits each stored outcome once.
This is a host policy for the finite plan.

The expectation depends on the declared objective. For instance,
an unnormalized estimate of 1 or 3 with equal probability has mean 2.
Its expected logarithm is $\log\sqrt{3}$, which is below $\log 2$.

```python
from fractions import Fraction
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    Bind,
    Perform,
    ResamplingParticle,
    SiteEstimator,
    marginalize_bernoulli_unit,
    plan_multinomial_resampling,
)

source = """
instance random : Random

define observed(p : Real) : Real !{random} =
    let chosen <- perform random.sample[Bool](site("chosen"), Bernoulli(probs=p))
    if chosen then
        return 3.0
    else
        return 1.0

define objective(first : Real, second : Real) : Real !{} =
    return first + 2.0 * second
"""
module = Compiler(parse(source), module_name="multinomial-resampling").qiec_module
assert module is not None
entry = next(item for item in module.computations if item.name == "observed")
assert isinstance(entry.body, Bind) and isinstance(entry.body.first, Perform)
policy = SiteEstimator(site=entry.body.first.request.origin.static_site, estimator="enumerate")
fit = marginalize_bernoulli_unit(module, entry.id, (Fraction(1, 4),), (1,), (policy,))
particles = tuple(ResamplingParticle(x.observation, x.joint) for x in fit.outcomes)
plan = plan_multinomial_resampling(module, "objective", particles)
assert len(plan.outcomes) == 4
assert (plan.exact.value, plan.exact.tangent) == (6, 8)
detached = plan.audit_estimator(policy="detached")
assert (detached.mean.value, detached.mean.tangent) == (6, 0)
assert detached.signed_bias == -8
assert detached.sample(seed=13).positions == plan.sample(seed=13).positions
```

::: quivers.qiec.finite_resampling

## Finite unit subsampling

`plan_unit_subsampling` checks a fixed design for an additive
finite population total. The design lists complete subsets of
whole unit positions and their exact probabilities. Every unit
needs positive inclusion probability. The estimator divides
each selected unit's value and directional derivative by that
unit's inclusion probability, then sums the selected contributions.
Its expectation gives the full total and its derivative.

Use `UnitSubset.from_plate_rows` for the existing plate index format
when each row is a whole unit. Uniform samples of a fixed size
recover the existing size-over-sample-size coefficient. A design
with unequal inclusion probabilities uses a separate coefficient
for each unit.

The log likelihood of positive observation factors $L_i$ has an
additive directional score $\sum_i L_i' / L_i$. Applying the
inclusion weights to those scores estimates that separate sum.
The log of a sampled raw total instead depends on the distribution
of that whole estimate.

```python
from fractions import Fraction
import torch
from quivers.dsl import Compiler, parse
from quivers.qiec import UnitSubset, exact_jvp, plan_unit_subsampling

source = """
define unit(x : Real, theta : Real) : Real !{} =
    return x * theta
"""
module = Compiler(parse(source), module_name="unit-subsampling").qiec_module
assert module is not None
units = tuple(exact_jvp(module, "unit", (x, 2), (0, 1)) for x in (1, 3))
design = tuple(
    UnitSubset.from_plate_rows("Units", torch.tensor([i]), Fraction(1, 2))
    for i in range(2)
)
plan = plan_unit_subsampling(units, design)
assert plan.inclusion_probabilities == (Fraction(1, 2), Fraction(1, 2))
assert (plan.exact.value, plan.exact.tangent) == (8, 4)
assert [action.estimate.value for action in plan.outcomes] == [4, 12]
```

::: quivers.qiec.finite_subsampling

## Finite-step Metropolis derivatives

`finite_metropolis_jvp` takes an initial law, positive target weights,
and a proposal kernel on the same finite state space. Its inputs are
values and tangents of differentiable curves. The initial law and each
proposal row are normalized, with zero total tangent. The Metropolis
transition from $i$ to $j\ne i$ has mass
$P_{ij}=\min(q_{ij},\,w_jq_{ji}/w_i)$. The diagonal collects the remaining
mass, including rejected proposals. [Hastings (1970, §2.2)](https://doi.org/10.1093/biomet/57.1.97)

At a strict minimum the active expression gives the tangent. At an
equality, the two expressions must have the same directional slope for
this comparison to be admitted. If the initial row is $u_0$, the
recurrence propagates

$$
u_{k+1}=u_kP,
\qquad
\dot u_{k+1}=\dot u_k P+u_k\dot P.
$$

The result is the law after the requested number of steps, with
separate contributions from the initial law and the transition law. For $n$ states
and $k$ positive steps, the recurrence uses $O((1+k)n^2)$ rational
arithmetic operations. Rational coefficient bit lengths contribute
separately to runtime.

`audit_finite_metropolis_acceptance` compares two directional actions on
this same finite law. For an off-diagonal move with positive proposal
probability, the detached action keeps
$(P_{ij}/q_{ij})Dq_{ij}$. The probability of proposing a move and the
initial law keep their derivatives. The derivative of the accept or
reject probability is omitted in the detached action. An admitted zero
proposal contributes zero. Each diagonal tangent is the negative sum
of its row's off-diagonal tangents. The audit reports the detached
tangent minus the exact tangent in the original state order. Both
actions require the same acceptance tie checks.

For positive $k$, the audit adds $(1+k)n^2$ work positions to the
ordinary preflight, one per state pair for the tangent difference table
and one per state pair at each step. At zero steps, the audit returns
the initial law with zero bias.

<!-- python: run -->
```python
from fractions import Fraction

from quivers.dsl import loads
from quivers.qiec import (
    ExactJvp,
    audit_finite_metropolis_acceptance,
    exact_jvp,
    finite_metropolis_jvp,
)

module = loads("""
define target_weight(t : Real) : Real !{} =
    return t
""").qiec
assert module is not None

def constant(value):
    return ExactJvp(Fraction(value), Fraction(0))

second_weight = exact_jvp(module, "target_weight", (Fraction(1, 4),), (1,))
proposal = (
    (constant(Fraction(3, 4)), constant(Fraction(1, 4))),
    (constant(Fraction(1, 2)), constant(Fraction(1, 2))),
)
law = finite_metropolis_jvp(
    (constant(1), constant(0)), (constant(1), second_weight), proposal, steps=2
)
assert law[1] == ExactJvp(Fraction(11, 64), Fraction(5, 8))
audit = audit_finite_metropolis_acceptance(
    (constant(1), constant(0)), (constant(1), second_weight), proposal, steps=2
)
assert audit.exact == law
assert audit.detached[1] == constant(Fraction(11, 64))
assert audit.signed_bias[1] == -Fraction(5, 8)
```

::: quivers.qiec.finite_metropolis

## Moments of a finite gradient estimator

`audit_bernoulli_gradient_moments` checks an authored scalar entry and
enumerates the actual randomness of its `enumerate`, `score` and `measure`
policies. Each atom records the source addresses and history prefixes of
the requested draws and selectors, their choices in execution order, and
the product of their conditional probabilities. A weak derivative visits
both virtual branches. Each branch receives its own random inputs even
when the same lexical site occurs in both branches.

The audit verifies that the atom probabilities sum to one and that their
mean agrees with the exhaustive source expectation and its directional
derivative. It computes both population variances and the signed
covariance at the supplied point and direction. The estimator replay
count includes runs suspended at a new choice. The source replay count
belongs to construction of the separate source tree.

<!-- python: run -->
```python
from fractions import Fraction

from quivers.dsl import Compiler, parse
from quivers.qiec import Bind, Perform, SiteEstimator, audit_bernoulli_gradient_moments

module = Compiler(parse("""
instance random : Random

define reward(p : Real) : Real !{random} =
    let chosen <- perform random.sample[Bool](site("chosen"), Bernoulli(probs=p))
    if chosen then
        return 1.0
    else
        return 0.0
"""), module_name="gradient-moments").qiec_module
assert module is not None
entry = next(item for item in module.computations if item.name == "reward")
assert isinstance(entry.body, Bind) and isinstance(entry.body.first, Perform)
policy = SiteEstimator(site=entry.body.first.request.origin.static_site, estimator="score")
audit = audit_bernoulli_gradient_moments(
    module, entry.id, (Fraction(1, 4),), (1,), (policy,),
)
assert audit.mean.tangent == 1
assert audit.value_variance == Fraction(3, 16)
assert audit.tangent_variance == 3
assert audit.covariance == Fraction(3, 4)
```

Pass `omit_independent_cost=True` to the plan or the moment audit to
exclude a checked additive cost from one Bernoulli score product. The
entry binds a pure Real cost before its original score draw and returns
the nominal Real sum of that binding and a pure Real continuation result.
The audit keeps the full primal and all direct derivatives. It reads the
cost from the source scope before the request and uses only its primal
in the score product. The visit records this cost and its direct tangent.

For a draw with probability $p$ and directional derivative $\dot p$,
the conditional score has mean
$(1-p)(-\dot p/(1-p)) + p(\dot p/p)=0$. A cost known before the draw
thus contributes zero in expectation to that score product. Its
direct derivative still contributes to the derivative of the return.
The comparison of tangent variances depends on the cost and the chosen
point. Omitting a cost can increase the variance.

### Conditional moments of an addressed estimator

`audit_conditioned_bernoulli_gradient` keeps any distinct set of stochastic
estimator choices from the complete audited law. A `BernoulliChoiceKey`
identifies the request address and its original source prefix. Two virtual
arms may visit the same address under different prefixes. An absent
occurrence has its own observed value distinct from either Boolean.

For an observation with positive probability, the estimator averages
the original values and directional estimates over its compatible scripts
using their exact conditional probabilities. The sampler draws from the
exact marginal law of the retained observations. The two means agree with
the original audit. The difference of the original and projected covariance
matrices is the mean within-observation covariance. Thus every linear
contrast has variance at most its original variance. Differentiating the
conditional primal would also require the derivative of its conditional
law. The conditional estimator here concerns the original objective at
the checked point and direction.

The bounded projection runs after constructing the complete script
audit, which it keeps in its report. Empty retention returns the
deterministic mean. Reached sites with deterministic enumeration are
outside the stochastic projection.

::: quivers.qiec.finite_estimator_moments

## Bias of finite gradient clipping

`audit_clipped_bernoulli_gradient` checks a finite Bernoulli source
with explicit estimator policies, then caps each realized final
directional estimate at the supplied magnitude. It enumerates the
estimator's own score choices and weak selectors, including choices
made in both branches of a weak estimator. Each outcome retains its
source addresses, selector choices, and exact probability.

The signed bias is the mean clipped tangent minus the exact source
tangent. The report belongs to the checked source, parameter point,
direction, policies, and clipping limit. A different point or direction
requires its own calculation.

```python
from fractions import Fraction
from quivers.dsl import Compiler, parse
from quivers.qiec import Bind, Perform, SiteEstimator, audit_clipped_bernoulli_gradient

source = """
instance random : Random

define reward(p : Real) : Real !{random} =
    let chosen <- perform random.sample[Bool](site("chosen"), Bernoulli(probs=p))
    if chosen then
        return 1.0
    else
        return 0.0
"""
module = Compiler(parse(source), module_name="clipped-gradient").qiec_module
assert module is not None
entry = next(item for item in module.computations if item.name == "reward")
assert isinstance(entry.body, Bind) and isinstance(entry.body.first, Perform)
policy = SiteEstimator(site=entry.body.first.request.origin.static_site, estimator="score")
audit = audit_clipped_bernoulli_gradient(
    module, entry.id, (Fraction(1, 4),), (1,), (policy,), clip_limit=2,
)
assert audit.source.exact.tangent == 1
assert audit.mean.tangent == Fraction(1, 2)
assert audit.signed_bias == Fraction(-1, 2)
```

::: quivers.qiec.finite_clipping

## Straight-through Bernoulli derivatives

`audit_straight_through_bernoulli_gradient` checks a source with one
Bernoulli draw and one explicit `straight-through` site policy. It also
checks a closed scalar real extension with the hard outcome as its
first argument and the source arguments after it. At each of zero and one,
the extension must reproduce the source branch's value and directional
derivative at fixed choice. The estimator samples the original hard draw
and passes the probability tangent to the first input of that extension.

The audit enumerates the two choices made by this sampler. Its reported
signed bias is the mean straight-through tangent minus the exact source
tangent. Its derivative semantics carry the original site and the absolute
bias at that point and direction. The extension is checked on both hard
outcomes, with two exact scalar evaluations per outcome.

```python
from fractions import Fraction
from quivers.dsl import Compiler, parse
from quivers.qiec import Bind, Perform, SiteEstimator, audit_straight_through_bernoulli_gradient

source = """
instance random : Random

define payoff(x : Real, p : Real, t : Real) : Real !{} =
    return x * x * x + t * x

define reward(p : Real, t : Real) : Real !{random} =
    let bit <- perform random.sample[Bool](site("reward"), Bernoulli(probs=p))
    payoff(real(bit), p, t)
"""
module = Compiler(parse(source), module_name="straight-through-example").qiec_module
assert module is not None
owner = next(item for item in module.computations if item.name == "reward")
assert isinstance(owner.body, Bind) and isinstance(owner.body.first, Perform)
policy = SiteEstimator(site=owner.body.first.request.origin.static_site, estimator="straight-through")
audit = audit_straight_through_bernoulli_gradient(
    module, owner.id, (Fraction(1, 4), Fraction(1, 2)), (1, 2), policy, extension="payoff",
)
assert audit.mean.value == Fraction(3, 8)
assert audit.source.exact.tangent == 2
assert audit.mean.tangent == Fraction(7, 4)
assert audit.signed_bias == Fraction(-1, 4)
```

::: quivers.qiec.finite_straight_through

## Binary Concrete relaxation bias

`audit_binary_concrete_bias` compares two checked source computations that
use the same closed unary polynomial loss with no named callees. One passes a scalar
`RelaxedBernoulli` draw to the loss. The other calls the loss with one or
zero according to a scalar `Bernoulli` draw. Each uses its original nominal
Random site and takes the probability directly from its sole argument.
The audit accepts literal temperature one, probability one half, and an
explicit `relaxation` policy at the relaxed site.

For the cubic loss and unit probability direction, the relaxed objective has
expected value $1/4$ and derivative $3/5$. The hard objective has expected
value $1/2$ and derivative $1$. The signed derivative bias is thus $-2/5$.
The report records the exact probability and direction alongside both
objectives. Its bias bound concerns the ideal laws at this point and
direction. A finite-precision sampler can be compared to the pointwise
pathwise formula using fixed interior uniform noise.

::: quivers.qiec.binary_concrete_bias

## Finite continuation selection

`finite_selection_jvp` binds two operations on an authored entry's
nominal effect instance. A choice request takes a Boolean direction.
True maximizes the continuation loss and false minimizes it. A writer
request adds an exact real loss independently of the returned value.
When a continuation contains a later choice, the interpreter applies
that choice before exposing the candidate loss to the earlier request.
This is the bounded Boolean, whole-entry case of choice continuations.
[Plotkin and Xie (2025, §§2.3 and 4.3)](https://doi.org/10.1145/3729321)

Each explored path uses its own writer. The result records the selected
return, the selected loss, and the original request addresses for the
decisions that selected the path. Strictly ordered losses give an exact
tangent where the source's other comparisons are also stable. The
default refuses ties. Setting `choose_first_at_ties=True` gives the
false alternative at a tie and reports the tangent of the chosen path.

<!-- python: run -->
```python
from quivers.dsl import loads
from quivers.qiec import finite_selection_jvp

module = loads("""
effect Selection
    choose : Bool -> Bool
    loss : Real -> Unit

instance selection : Selection

define tradeoff(x : Real) : Real !{selection} =
    let take_first <- perform selection.choose(false)
    if take_first then
        let recorded <- perform selection.loss(x * x)
        return 3.0 * x
    else
        let recorded <- perform selection.loss(5.0 * x)
        return 7.0 * x
""").qiec
assert module is not None
operations = {operation.name: operation.id for operation in module.effects[0].operations}
result = finite_selection_jvp(
    module, module.computations[0].id, (2,), (1,),
    choose=operations["choose"], loss=operations["loss"],
)
assert (result.value.value, result.value.tangent) == (6, 3)
assert (result.loss.value, result.loss.tangent) == (4, 4)
assert result.decisions[0].losses == (10, 4)
```

::: quivers.qiec.finite_selection

## Finite independent Bernoulli batches

`plan_bernoulli_batch` checks an ordered batch of a scalar source
with direct Bernoulli draws. Each row gets the shared deterministic
input prefix and its own local inputs. The source must have an
acyclic call graph, and every complete history must have the
same ordered sequence of draw addresses in every row.

Rows may select different constructors in an admitted scalar case. If
both branches call the same sampler under the same checked address, the
branches can use different probabilities and return different values.
Any change to the ordered address sequence, including an extra draw or
a different call activation, prevents a fixed-shape batch. This check
uses scalar replay. The tensor planner below admits a narrower case shape.

The joint history law is the product of the row laws at the supplied
shared values. Each observed address contains the axis label, row
ordinal, and original source address. The row laws can agree while
the joint coupling changes.
For instance, two independent fair Booleans disagree with probability
one half. Reusing one draw makes them agree on every run. The sampler
draws each row's history from its checked finite support in row order.

`expected` gives the exact row expectations and their derivatives.
`replay` gives the results and derivatives with the named choices held
fixed, together with the probability of those choices in the
independent source law. In each case the Jacobian acts on shared and
row-local tangents. Its transpose sums adjoints to the shared prefix
and returns local adjoints in row order. The plan checks this fragment
by scalar reference runs in basis directions.

For a selected entry, `Compiler.effect_plan(name).check_bernoulli_batch`
requests the `finite-bernoulli-batch` stage on the checked discharged
module. The report identifies both executable graphs and retains the
batch and the exact row expectation JVPs for the explicitly requested
shared and local directions. The expectation derivative includes changes
in history mass. The existing batch limits apply to scalar replay work.
Ordinary discharge and digest construction have separate costs. The
method selects this native stage only for the explicit request. Physical
tensor replay and portable target reporting retain their own entry points.

```python
from fractions import Fraction
from quivers.dsl import Compiler, parse
from quivers.qiec import Bind, Perform, SiteEstimator, plan_bernoulli_batch

source = """
instance random : Random

define unit(s : Real, p : Real, x : Real) : Real !{random} =
    let yes <- perform random.sample[Bool](site("yes"), Bernoulli(probs=p))
    if yes then
        return s * x
    else
        return x
"""
module = Compiler(parse(source), module_name="finite-batch").qiec_module
assert module is not None
entry = next(item for item in module.computations if item.name == "unit")
assert isinstance(entry.body, Bind) and isinstance(entry.body.first, Perform)
policy = SiteEstimator(site=entry.body.first.request.origin.static_site, estimator="enumerate")
batch = plan_bernoulli_batch(
    module, entry.id, "Items", (2,), ((Fraction(1, 2), 3), (Fraction(1, 4), 4)), (policy,),
)
assert batch.expected.values == (Fraction(9, 2), 5)
assert batch.expected.jvp((1,), ((0, 0), (0, 0))) == (Fraction(3, 2), 1)
assert batch.expected.vjp((2, -1)).shared == (2,)
replay = batch.replay((batch.paths[0][0].tape, batch.paths[1][1].tape))
assert replay.probability == Fraction(1, 8)
assert replay.linearization.values == (3, 8)
assert replay.linearization.jvp((1,), ((0, 0), (0, 0))) == (0, 4)
```

::: quivers.qiec.finite_bernoulli_batch

### Tensor replay and sampling

`EffectPlan.check_bernoulli_tensor_replay` applies a JVP to one actual
physical replay on the independently checked discharge with the default
common-address tensor axis. Provide one
complete addressed tape per row and directions in the same floating
domain as the shared and local inputs. The report records the original
and discharged identities, detached copies of that point and direction,
the actual tapes, and the physical evaluator passes, steps and lane
steps. Those counts describe source execution. It returns the values and per-request log scores with their
working-precision fixed-tape JVPs. A nonfinite observation refuses.
The numerical observation concerns this native execution at the
recorded point and direction. The scalar batch check reports expectation
JVPs.

`BernoulliTensorAxis` runs the literal-branch fragment through one QIEC
evaluator pass using Torch tensors. Shared inputs stay scalar until an operation
needs the row axis. Each Bernoulli request produces a separate choice and
log probability for each row, even when every row has the same
probability. The tensor pass retains the original request address and adds
the row ordinal on each tape. The output reports passes, aggregate source
steps, and lane steps, which weight each pass by its active row count.

For a straight-line discharged handler, the checked tensor pass can also
restore fixed call and resumption scopes. Each draw retains its original local
address, including the shot ordinal, inside the row's tape. A replay must
provide all of these entries in source order. This fragment requires the same
sequence of local addresses on every admitted row and every replay choice.

The active source uses addition, subtraction, multiplication, negation,
and conversion of a Boolean to a Real. The evaluator runs only the selected
arm and checks that every reached probability is strictly between zero and
one in the run's floating dtype.

The tensor planner also accepts a closed two-constructor case when a pure
initial call chooses its constructor with a single strict comparison of a Real
input to a literal. Each arm must call the same direct Bernoulli helper once.
Sampling and default replay require one complete source draw address across
reached arms. Replay runs each nonempty group of rows that shares a constructor
and a replayed bit. Sampling uses up to two additional passes to collect the
active probabilities at the common address before drawing one vector in
original row order. Replay needs
at most four passes and sampling needs at most six, regardless of row count.
Fuel bounds their combined source steps. Only selected rows reach partial
operations such as division. Crossing the selector threshold changes the
branch being differentiated, and the axis refuses equality at the threshold.
The native Bernoulli law scores probabilities directly, including values
closer to zero or one than machine epsilon. The case planner checks that the
reciprocal of the scored mass fits in the working dtype. Replay checks the
recorded outcome. Sampling checks both possible masses before drawing.

Pass `allow_disjoint_replay=True` to construct a replay-only axis whose
selected constructors can reach different source addresses. The checked case
may use one direct draw per arm or the common sampling helper. Each row tape
must give exactly one Boolean choice at its selected full address. The executor
checks the address against the reached request and gathers values and scores
back into row order. The one score column represents the selected occurrence
in each row, and each row's tape identifies its site. The replay index uses one
address index and bit per row and at most two distinct addresses. It retains the
four-pass bound. A replay-only axis refuses sampling before using a generator.
Supply one `BernoulliRowReplay` per row, using that row's checked scalar address
and its fixed bit. The exact batch planner retains its common-history contract.

`replay` accepts the same addressed tapes as the exact scalar plan when
the source satisfies both fragments. The output has one value per row
and a log score per row and request. A PyTorch JVP or VJP through
`replay` differentiates the value and log score with those choices
fixed. A derivative of an expectation must also account for the
dependence of the choice probabilities on the parameters. See the
[finite Bernoulli estimator rules](#finite-bernoulli-estimators) for that
calculation.

```python
import torch
from quivers.dsl import Compiler, parse
from quivers.qiec import BernoulliTensorAxis

source = """
instance random : Random

define unit(s : Real, p : Real, x : Real) : Real !{random} =
    let yes <- perform random.sample[Bool](site("yes"), Bernoulli(probs=p))
    return x + s * real(yes)
"""
module = Compiler(parse(source), module_name="tensor-batch").qiec_module
assert module is not None
entry = next(item for item in module.computations if item.name == "unit")
axis = BernoulliTensorAxis(module, entry.id, "Items", shared_arity=1)
shared = torch.tensor([2.0], dtype=torch.float64)
rows = torch.tensor([[0.25, 3.0], [0.75, 4.0]], dtype=torch.float64)
sample = axis.sample(shared, rows, generator=torch.Generator().manual_seed(7))
assert sample.source_passes == 1
assert sample.log_scores.shape == (2, 1)
assert [tape.ordinal for tape in sample.tapes] == [0, 1]

def fixed(s):
    return axis.replay(s, rows, sample.tapes).values

values, tangents = torch.func.jvp(fixed, (shared,), (torch.ones_like(shared),))
torch.testing.assert_close(values, sample.values)
assert tangents.tolist() == [float(tape.choices[0][1]) for tape in sample.tapes]
```

<!-- python: run -->
```python
import torch
from quivers.dsl import Compiler, parse
from quivers.qiec import BernoulliTensorAxis

source = """
instance random : Random

family Route : Type
    constructor Upper : Real -> Route
    constructor Lower : Real -> Route

define route(x : Real) : Route !{} =
    if x > 0.0 then
        return (Upper(x) : Route)
    else
        return (Lower(x) : Route)

define toss(p : Real) : Bool !{random} =
    perform random.sample[Bool](site("toss"), Bernoulli(probs=p))

define unit(x : Real, p : Real, q : Real) : Real !{random} =
    let selected <- route(x)
    case selected motive => Real
        Upper(offset) =>
            let bit <- toss(p)
            return offset + real(bit)
        Lower(offset) =>
            let bit <- toss(q)
            return offset + 2.0 * real(bit)
"""
module = Compiler(parse(source), module_name="tensor-case").qiec_module
entry = next(item for item in module.computations if item.name == "unit")
axis = BernoulliTensorAxis(module, entry.id, "Items", shared_arity=0)
rows = torch.tensor([[0.5, 0.25, 0.75], [-0.5, 0.25, 0.75]], dtype=torch.float64)
shared = rows.new_empty((0,))
sample = axis.sample(shared, rows, generator=torch.Generator().manual_seed(7))
bits = rows.new_tensor([int(tape.choices[0][1]) for tape in sample.tapes])
torch.testing.assert_close(sample.values, rows[:, 0] + bits * rows.new_tensor([1.0, 2.0]))
assert [tape.choices[0][0][1] for tape in sample.tapes] == [(('call', 'toss#2'),)] * 2
assert sample.source_passes == 4
assert axis.replay(shared, rows, sample.tapes).source_passes == 2
```

::: quivers.qiec.bernoulli_tensor_axis

### Scored Bernoulli replay

`check_scored_bernoulli_tensor_replay` checks a straight-line discharge with one
original Random instance and one original Score instance against independent
fixed-tape scalar executions. Each row provides all of its original Bernoulli
addresses and outcomes. The checked observation retains the ordered sequence of
outward draws and scores, the separate log-probability and additive-factor
columns, and their directional derivatives. The joint unnormalized mass of
a replayed outcome is the exponential of the sum of both columns for that row.

`scored_bernoulli_tensor_evidence` records digests of the source, request,
selected graph, and measured observation, including its work counts.
`verify_scored_bernoulli_tensor_evidence` repeats the comparison using the
verifier’s own binary64 inputs, directions, and tapes. The physical comparison
uses eight times binary64 epsilon as relative tolerance and zero absolute
tolerance. Receipt verification requires equality of the observation digest.

In this example, the two Bernoulli outcomes have probabilities $1/4$ and $3/4$ at $p=1/4$.
In the direction $dp=1$, their log-probability derivatives are $4$ and
$-4/3$. The extra log factor is $p$ in both rows, with derivative $1$.

<!-- python: run -->
```python
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    BernoulliRowReplay,
    Bind,
    Perform,
    ScoredBernoulliTensorEvidenceRequest,
    check_scored_bernoulli_tensor_replay,
    scored_bernoulli_tensor_evidence,
    verify_scored_bernoulli_tensor_evidence,
)

source = """
instance random : Random
instance score : Score

define subject(p : Real) : Real !{random, score} =
    let b <- perform random.sample[Bool](site("choice"), Bernoulli(probs=p))
    perform score.add(weight(p))
    return real(b)
"""
plan = Compiler(parse(source), module_name="docs.scored_replay").effect_plan("subject")
module = plan.bundle.module
entry = next(c for c in module.computations if c.id == plan.computation)
assert isinstance(entry.body, Bind) and isinstance(entry.body.first, Perform)
site = str(entry.body.first.request.origin.static_site)
tapes = tuple(
    BernoulliRowReplay("Rows", row, (((site, (), ()), answer),))
    for row, answer in enumerate((True, False))
)
shared = torch.empty(0, dtype=torch.float64)
points = torch.full((2, 1), 0.25, dtype=torch.float64)
directions = torch.ones_like(points)
observed = check_scored_bernoulli_tensor_replay(
    module, plan.computation, "Rows", shared, points, tapes,
    shared_direction=shared, row_directions=directions,
)
assert observed.replay.values.tolist() == [1.0, 0.0]
assert observed.factor_scores.tolist() == [[0.25], [0.25]]
assert observed.factor_score_jvp.tolist() == [[1.0], [1.0]]
torch.testing.assert_close(
    observed.log_score_jvp,
    torch.tensor([[4.0], [-4.0 / 3.0]], dtype=torch.float64),
)
request = ScoredBernoulliTensorEvidenceRequest(
    plan.computation, "Rows", shared, points, tapes, shared, directions,
)
evidence = scored_bernoulli_tensor_evidence(module, request)
assert verify_scored_bernoulli_tensor_evidence(module, evidence, request=request) == evidence
```

::: quivers.qiec.scored_bernoulli_tensor_evidence.scored_bernoulli_tensor_evidence

### Declared row-parallel operations

A `RowParallelOperation` names an outward instance, its operation, and a
closed QIEC computation with the same scalar Real signature. The replay
checks that the computation uses elementwise primitives and allocates no
addresses. For each reached operation, it compares the answer and its
directional derivative against independent scalar execution of the original
source. The schedule records the nominal instance and operation together
with the full original address. Each row adds its own axis label and ordinal.

The operation table may include several declarations for one interface or
distinct instances. Their deterministic interpretations compose with
addressed Bernoulli draws and additive scores. An empty Bernoulli tape
specifies a deterministic row with no draws. The replay refuses an
undeclared reached operation or an installation that would intercept a
declared outward request. The portable receipt names the ordered
operation table and axis, binds the original and discharged graphs,
and verifies all channels against independently supplied replay inputs.

Here the operation computes $x^2$ and the entry returns $x^2+x$. In the two
rows, the inputs are $2$ and $3$ with directions $1$ and $-1$.

<!-- python: run -->
```python
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    BernoulliRowReplay,
    RowParallelOperation,
    RowParallelTensorEvidenceRequest,
    check_row_parallel_tensor_replay,
    loads,
    dumps,
    row_parallel_tensor_evidence,
    verify_row_parallel_tensor_evidence,
)

source = """
effect Step
    adjust : Real -> Real

instance lane : Step

define square(x : Real) : Real !{} =
    return x * x

define subject(x : Real) : Real !{lane} =
    let y <- perform lane.adjust(x)
    return y + x
"""
plan = Compiler(parse(source)).effect_plan("subject")
module = plan.bundle.module
instance = next(item.entry for item in module.instances if item.name == "lane")
effect = next(item for item in module.effects if item.ref == instance.effect)
operation = next(item.id for item in effect.operations if item.name == "adjust")
square = next(item.id for item in module.computations if item.name == "square")
bindings = (RowParallelOperation(instance.instance, operation, square),)
tapes = tuple(BernoulliRowReplay("Rows", row, ()) for row in range(2))
shared = torch.empty(0, dtype=torch.float64)
points = torch.tensor([[2.0], [3.0]], dtype=torch.float64)
directions = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
result = check_row_parallel_tensor_replay(
    module, plan.computation, bindings, "Rows", shared, points, tapes,
    shared_direction=shared, row_directions=directions,
)
assert result.replay.values.tolist() == [6.0, 12.0]
assert result.value_jvp.tolist() == [5.0, -7.0]
assert result.operation_jvp.tolist() == [[4.0], [-6.0]]
request = RowParallelTensorEvidenceRequest(
    plan.computation, bindings, "Rows", shared, points, tapes, shared, directions,
)
receipt = loads(dumps(row_parallel_tensor_evidence(module, request)))
assert verify_row_parallel_tensor_evidence(module, receipt, request=request) == receipt
```

::: quivers.qiec.row_parallel_tensor_evidence.row_parallel_tensor_evidence

## Polynomial laws

The polynomial checker compares scalar real computations after discharging
their authored handlers. It interprets the admitted arithmetic over rational
coefficients. A real literal contributes the exact rational value it represents,
and a quotient of two constants can supply an exact coefficient such as
`1.0 / 3.0`.

The checker supports addition, subtraction, multiplication, division by a
closed nonzero constant, and nonnegative integral constant powers. It checks
divisors in the source before using the discharged result, including divisors
in bindings whose results are unused. A runtime branch condition leaves the
polynomial fragment.

Each normal form lists monomial exponents in parameter order and their
coefficients. Equal forms certify equality on the scalar polynomial domain.
When the forms differ, the checker gives integer arguments and the two exact
rational results.

::: quivers.qiec.polynomial_laws

## Rational laws

The rational checker runs the original, checked computation with exact
symbolic scalar arithmetic. A divisor contributes a nonzero condition
whenever it is evaluated, including in an unused binding. Both sides of an
equation must have the same nonzero domain polynomial after multiplying
their distinct monic guards. When the checker cannot establish this domain
agreement, it reports an unsupported law.

On a shared domain the checker compares exact numerators over a common
denominator. If they differ, it returns integer arguments where both
computations are defined and gives their exact rational values. The
checker supports authored handlers whose branch choices can be resolved
during the symbolic run, including branches selected by resumed Booleans.

::: quivers.qiec.rational_laws

## Rational derivative rules

An authored scalar derivative rule is a checked computation. A forward
rule takes the primal arguments followed by their tangents. Each reverse
component takes the primal arguments and one output cotangent. Reverse
components follow the order of the primal parameters.

The checker differentiates the primal's symbolic rational form, then
compares each supplied rule with the resulting derivative action for all
seeds. This establishes linearity in the seeds and, when both rules are
supplied, transposition. A false identity has an exact separating input.

Every evaluated divisor also supplies a nonzero guard. The checker must
establish that all candidate rules are defined everywhere the primal is
defined, including at zero seeds. A rule may divide by the square of a
divisor already checked by the primal. When the checker cannot establish
domain coverage, it raises `RationalLawUnsupported`.

An `effect_law` declaration with a `primal` names derivative actions in
QVR. Give a `jvp`, a positional `vjp` list, or both. Each name refers
to an authored computation. For a closed wrapper around a handled
operation, the rule concerns that wrapper's denotation with its chosen
handler. Reverse actions may repeat when coordinates have identical
derivatives. A nullary primal takes an empty reverse list.

```python
from quivers.dsl import Compiler, parse
from quivers.qiec import EffectDerivativeRequest, Rational, check_rational_derivative_rule

source = """
define ratio(x : Real, y : Real) : Real !{} =
    return x / y

define push(x : Real, y : Real, dx : Real, dy : Real) : Real !{} =
    return (dx * y - x * dy) / (y * y)

define pull_x(x : Real, y : Real, seed : Real) : Real !{} =
    return seed / y

define pull_y(x : Real, y : Real, seed : Real) : Real !{} =
    return (0.0 - seed * x) / (y * y)

effect_law ratio_rule [primal=ratio, jvp=push, vjp=[pull_x, pull_y]]
"""
compiler = Compiler(parse(source), module_name="checked-ratio-rule")
module = compiler.qiec_module
assert module is not None
rule = compiler.authored_derivative_rule("ratio_rule")
decision = check_rational_derivative_rule(module, rule)
assert decision.certified
assert decision.domain_polynomial == (((0, 1), 1),)
receipt = compiler.effect_plan("ratio").target_derivative_evidence(
    EffectDerivativeRequest(target="stan", rule=rule)
)
assert receipt.rule_status == "checked"
assert receipt.rule_domain == (((0, 1), Rational.of(1)),)
assert not receipt.emission.refusals
```

A `RationalDerivativeDeclaration` identifies its primal, forward action,
and reverse components by computation ID. It can be serialized
independently of the executable module. Passing it to `exact_jvp` or
`exact_gradient` checks the identities against the supplied module before
executing the named action. The checker returns the primal guard and
any separating input. Each application keeps the primal evaluation's
ordinary domain and resource limits.

<!-- python: run -->
```python
from fractions import Fraction

from quivers.dsl import loads
from quivers.qiec import (
    RationalDerivativeDeclaration,
    check_rational_derivative_rule,
    dumps,
    exact_jvp,
)
from quivers.qiec import loads as read_qiec

module = loads("""
define mean_term(x : Real) : Real !{} =
    return 1.0 / x

define mean_direction(x : Real, step : Real) : Real !{} =
    return -step / (x * x)
""").qiec
assert module is not None
ids = {computation.name: computation.id for computation in module.computations}
rule = RationalDerivativeDeclaration(primal=ids["mean_term"], jvp=ids["mean_direction"])
decoded = read_qiec(dumps(rule))
assert isinstance(decoded, RationalDerivativeDeclaration)
assert check_rational_derivative_rule(module, decoded).certified
result = exact_jvp(module, "mean_term", (2,), (3,), rule=decoded)
assert (result.value, result.tangent) == (Fraction(1, 2), Fraction(-3, 4))
```

::: quivers.qiec.derivative_rule_schema.RationalDerivativeDeclaration

::: quivers.qiec.derivative_rules

## Tunneling

A request that reaches generic code only through an open row tunnels past the handlers that code
installs for its instance ([reference](../../reference/qvr/effects-and-handlers.md#generic-code-and-open-rows)).
Elaboration inserts the [`Mask`][quivers.qiec.terms.Mask] terms, and the kernel rejects a body in
which a handler could intercept such a request.

::: quivers.qiec.tunneling

## Control-flow linearity

::: quivers.qiec.linearity

## Hefty elaboration

::: quivers.qiec.hefty

## Local effect theories

::: quivers.qiec.effect_theories
