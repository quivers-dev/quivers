# Finite collection expressions

Both [`map`](#pure-map) and [`traverse`](#effect-aware-traverse) preserve a tensor's fixed
shape in the result type. `map` applies a pure function to each element. `traverse` runs a
[computation](computations.md#declaration-form) once per element and completes each run before
starting the next.

## Operation reference

| Form | Position | Result | Main restriction |
| --- | --- | --- | --- |
| `map(xs, x -> body)` | pure expression | tensor with the leading extent of `xs` | `body` is pure |
| `traverse(xs, x -> computation(...))` | right side of `<-` | tensor of computation results | leading extent is a literal or an index term |
| `fold(xs, init, acc -> x -> body)` | pure expression, or right side of `<-` | type of `init` | leading extent is a literal or an index term |
| `scan(xs, init, acc -> x -> body)` | pure expression, or right side of `<-` | `init`'s type stacked over the leading extent | the accumulator keeps the type of `init` |
| `length(xs)` | pure expression | `Int` | leading extent is a literal or an index term |
| `logsumexp_over(xs, x -> score)` | pure expression | `Real` | `score` returns one `Real` per item |

All six operations run along the leading axis. In the function position of `map`, `fold`, `scan`,
`logsumexp_over`, and `traverse`, a lambda may be replaced by any
[function value](records-variants-and-functions.qvr.md#function-types-and-values): a parameter or local
of function type, or the name of a computation with no static arguments
([Function values](#function-values)). If `xs` has type `A[Fin n, Fin d]` and the lambda
returns `B[Fin k]`, then `map` and `traverse` return `B[Fin n, Fin k]`.

## Pure map

`map` takes an inline lambda or a lambda bound by a local pure binding:

<!-- compile: qiec-cumulative -->
```qvr
define standardized(xs : Real[Fin 3], center : Real, scale : Real) : Real[Fin 3] !{} =
    let z_score = x -> (x - center) / scale
    return map(xs, z_score)
```

```qvr example
expect standardized([1.0, 2.0, 3.0], 2.0, 0.5) == [-2, 0, 2] exactly
```

The lambda may capture pure values in scope, such as `center` and `scale`, and its parameter
shadows an outer name with the same spelling. Elaboration to the [Quivers Indexed Effect Core](index.md) (QIEC) lowers the form to a typed array comprehension,
so the [reference machine](../../developer/qiec.md#reference-evaluator), the library's interpreter for
QIEC, runs it and a target that supports comprehensions renders it.

## Traverse with effects {#effect-aware-traverse}

`traverse` passes each item to a named computation and sequences the requests those calls make. It
is computation syntax and uses `<-`, even when the callee performs no effect:

<!-- compile: qiec-cumulative -->
```qvr
define center(x : Real, mean : Real) : Real !{} =
    return x - mean

define center_all(xs : Real[Fin 3], mean : Real) : Real[Fin 3] !{} =
    let centered <- traverse(xs, x -> center(x, mean))
    return centered
```

```qvr example
expect center_all([1.0, 2.0, 3.0], 2.0) == [-1, 0, 1] exactly
```

The lambda body is a call of a named computation, `center(x, mean)` or, with static arguments,
`center_at[n](x, mean)`, and the callee's
[effect row](effects-and-handlers.md#effect-rows) joins the row of the enclosing computation. A
body that is any other expression is the value the item maps to; the pure calls it makes are bound
before it, once per item. QIEC
expands a collection of literal extent into calls and bindings in source order, which gives each
call its own stable structural path.

### Data-sized collections

A computation can be generic over the number of items: its leading extent is a static binder
(`[n : Nat]`), or the extent of an object declared `FinSet _` whose size the data decides, in a
program's body or in a computation it calls. `traverse` then checks its call once, at a symbolic
index `i : Int`, and the checked term is one loop (`Traverse` in the core), whatever the data: a
module bound to ten rows and the same module bound to ten thousand have the same checked
computation, since binding data specializes the checked module by substituting the object's size
([programs](../../semantics/programs.md)) rather than elaborating it again. `fold`, `map`,
`logsumexp_over`, and `length` take such an extent too.

<!-- compile: qiec-cumulative -->
```qvr
define clipped(x : Real) : Real !{} =
    return min(x, 1.0)

define clip_all[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    let ys <- traverse(xs, x -> clipped(x))
    return ys

define clipped_mean[n : Nat](xs : Real[Fin n]) : Real !{} =
    let ys <- clip_all[n](xs)
    return fold(ys, 0.0, total -> y -> total + y) / length(ys)

define four() : Real !{} =
    let mean <- clipped_mean[4]([0.5, 2.0, 1.0, 0.5])
    return mean
```

```qvr example
expect four() == 3/4 within 1e-12
```

#### Traversals of relation queries

A data-sized `traverse` whose call is one [relation query](relation-declarations.qvr.md)
(`R.weight`, `R.log_prob`, `R.entropy`, `R.expected_counts`, `R.expected_arc_counts`), with weights
and limits that do not depend on the item, is evaluated as one batched request to the relation
engine: one engine call and one node of the gradient graph for all the items, instead of one per
item. Its answers are the loop's; a traversal whose items carry their own weights, or of another
query, runs as a loop.

#### Order of effects

The reference machine runs a traversal's call at index `0`, then `1`, and so on, completing each
run, its requests and their answers, before starting the next: the requests of item `i` are made
before those of item `i + 1`, at a literal extent and at a symbolic one alike. A handler that
records what it is asked sees the items in order:

<!-- compile: qiec-cumulative -->
```qvr
effect Writer
    tell : Int -> Unit

instance writer : Writer

handler digits[A : Type] for Writer : A -> A * Int with (written : Int) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return (x, written)
    tell(v : Int) resumes 1 =>
        resume() with (written * 10 + v)

define noted(v : Int) : Int !{writer} =
    perform writer.tell(v)
    return v

define in_order[n : Nat](xs : Int[Fin n]) : Int[Fin n] * Int !{} =
    handle writer with digits[Int[Fin n]](0) in
        let ys <- traverse(xs, x -> noted(x))
        return ys

define told() : Int !{} =
    let result <- in_order[3]([1, 2, 3])
    return result[1]
```

```qvr example
expect told() == 123 exactly
```

A handler clause that captures the continuation of a request made inside a traversal captures
the rest of the traversal with it: resuming runs the remaining items, and a clause that resumes
more than once (`resumes omega`) runs them once per resumption, each run starting from the results
of the items before the request.

A `fold` over a symbolic extent keeps one accumulator type (its initial value's), and refuses
another with `qiec-primitive`. A `traverse` over one may `resume` a handler clause's
continuation once per item, as `traverse(options, o -> resume(o))` does; since the number of
resumptions is then fixed only by the data, the clause has to be declared `resumes omega`, and a
clause of any other grade is refused with `qiec-resumption`, which reports the clause and its grade. A
data-sized traversal runs on the reference machine; a transpile target refuses it with the
capability `symbolic-traverse`. A fold or scan, at any extent, is a loop that the host-language
targets and Stan run as a loop ([Loops](#loops)).

The lambda's callee receives no static arguments. When the callee has a static
[telescope](types-and-indexed-families.md#kinds-and-binders), wrap the specialized call in a helper
with none.

## Tensors of records, tuples, and variants

The items of a collection may be records, tuples, or variants: a tensor `R[Fin n]` of a record
type `R` is indexed (`rs[i].field`), mapped, folded, counted, and traversed like a tensor of
numbers, at a literal extent or a symbolic one, and a JSON argument reads into it as an array of
objects ([JSON arguments](execution-and-tooling.md#json-arguments)).

<!-- compile: qiec-cumulative -->
```qvr
record Reading {who : String, text : String}
record Tagged {name : String, size : Int}

define tagged(r : Reading) : Tagged !{} =
    return {name = r.who, size = 1}

define tag_all[n : Nat](rs : Reading[Fin n]) : Tagged[Fin n] !{} =
    let ts <- traverse(rs, r -> tagged(r))
    return ts

define names[n : Nat](rs : Reading[Fin n]) : String !{} =
    return fold(rs, "", acc -> r -> acc + r.who)

define described(v : <count : Int, label : String>) : String !{} =
    case v
        count(k) =>
            return string(k)
        label(s) =>
            return s

define describe_all[n : Nat](vs : (<count : Int, label : String>)[Fin n]) : String[Fin n] !{} =
    let ss <- traverse(vs, v -> described(v))
    return ss

define readings() : String * Int * String !{} =
    let rs = [{who = "a", text = "x"}, {who = "b", text = "y"}]
    let ts <- tag_all[2](rs)
    let joined <- names[2](rs)
    let pairs = [(1, "p"), (2, "q")]
    let seconds = map(pairs, p -> p[1])
    return (joined, ts[1].size + length(rs), seconds[0])
```

```qvr example
expect readings() == ("ab", 3, "p") exactly
```

## Function values

A function parameter, a function local, or a named computation stands where a lambda would:

<!-- compile: qiec-cumulative -->
```qvr
define add(total : Real, x : Real) : Real !{} =
    return total + x

define summarize(xs : Real[Fin 3], f : Real -> Real !{}) : Real !{} =
    let mapped = map(xs, f)
    let total = fold(xs, 0.0, add)
    let soft = logsumexp_over(xs, f)
    let walked <- traverse(xs, f)
    return mapped[2] + total + soft + walked[1]
```

A named computation given to `fold` or `scan` takes the accumulator and the item as its two
parameters. A `fold` or `scan` applying a function value is one loop at any extent, the function
applied once per step ([Loops](#loops)). A `map` or `logsumexp_over` applying one is the traversal
`traverse(xs, f)`, bound before the expression that reads it, so it is checked once and means the
same at a literal extent, a static binder, or an open `FinSet _` object
([data-sized collections](#data-sized-collections)); `logsumexp_over` takes the `logsumexp` of
the traversal's results. A function value's body may call a named computation, with or without
static arguments: `map(xs, x -> f(x, c))`, `map(xs, x -> g[n](x) + 1.0)` and
`traverse(xs, x -> g[n](x))` each call it once per item. A call that is the whole body of a
`traverse`, `fold` or `scan` function may perform effects, which the traversal or loop performs
item by item; a call inside a larger expression, and every application `map` or `logsumexp_over`
makes, is pure, and a computation whose row is not empty is refused there, pointing to `traverse`.

## Fold and derived reductions

`fold` is a [left fold](https://en.wikipedia.org/wiki/Fold_(higher-order_function)). Its lambda is
curried, taking the accumulator first and the current item second:

<!-- compile: qiec-cumulative -->
```qvr
define weighted_total(values : Real[Fin 3], weights : Real[Fin 3]) : Real !{} =
    let products = map([0, 1, 2], i -> values[i] * weights[i])
    return fold(products, 0.0, total -> value -> total + value)
```

```qvr example
expect weighted_total([1.0, 2.0, 3.0], [0.5, 0.25, 0.25]) == 7/4 exactly
```

The body of a fold may read the whole state at every step, as the message update of the
[forward algorithm](https://en.wikipedia.org/wiki/Forward_algorithm) [@rabiner1989hmm] does, in
which each new component reads every old one:

<!-- compile: qiec-cumulative -->
```qvr
define forward(start : Real[Fin 2], transition : Real[Fin 2, Fin 2], emissions : Real[Fin 5, Fin 2]) : Real !{} =
    let alpha = fold(emissions, start, message -> emission -> map([0, 1], j -> logsumexp_over([0, 1], i -> message[i] + transition[i, j]) + emission[j]))
    return logsumexp_over(alpha, score -> score)
```

A `map` or `fold` source that is not a variable, and the argument of a lambda bound by a local
binding whose body reads its argument more than once, is evaluated once and bound.

`logsumexp_over(xs, f)` computes $\log \sum_x \exp f(x)$ over the items of `xs`, the
[log-sum-exp](https://en.wikipedia.org/wiki/LogSumExp) of `map(xs, f)` computed stably. It
normalizes a finite posterior given its log joint, as in
[normalization](../../guides/stochastic.md#normalization):

<!-- compile: qiec-cumulative -->
```qvr
define normalize(log_joint : Real[Fin 3]) : Real[Fin 3] !{} =
    let log_evidence = logsumexp_over(log_joint, score -> score)
    return map(log_joint, score -> exp(score - log_evidence))
```

```qvr example
expect normalize([0.0, 0.0, 0.0]) == [1/3, 1/3, 1/3] within 1e-12
```

`length(xs)` returns the leading extent as an `Int`, for a literal extent and for an index term
alike.

## Loops

`fold` and `scan` are loops: QIEC checks the step once, at a symbolic index, and the checked term is
one loop whatever the extent, literal or symbolic. A pure step is an `IndexFold` (or `IndexScan`)
value; a step that applies a function value, or the statement form `let y <- fold(...)` whose step
is one call of a named computation, is a `Loop` computation, whose step may perform effects that
run in index order, as a traversal's do. For a step $s_{k+1} = f(s_k, x_k)$ and initial value $s_0$,

$$
\mathtt{fold}(x, s_0, f) = s_n, \qquad \mathtt{scan}(x, s_0, f) = (s_1, s_2, \ldots, s_n),
$$

so `scan` is the inclusive [prefix scan](https://en.wikipedia.org/wiki/Prefix_sum) of the step: row
`k` of its result is the fold of the first `k + 1` items. The checked term does not grow with $n$,
and the step is not elaborated again at run time.

<!-- compile: qiec-cumulative -->
```qvr
define decay(level : Real, input : Real) : Real !{} =
    return 0.5 * level + input

define levels[n : Nat](inputs : Real[Fin n]) : Real[Fin n] !{} =
    let ys <- scan(inputs, 0.0, level -> input -> decay(level, input))
    return ys

define running(xs : Real[Fin 4]) : Real[Fin 4] !{} =
    return scan(xs, 0.0, total -> x -> total + x)
```

```qvr example
expect running([1.0, 2.0, 3.0, 4.0]) == [1, 3, 6, 10] exactly
expect levels(n=3, inputs=[1.0, 1.0, 1.0]) == [1, 3/2, 7/4] exactly
```

The accumulator keeps one type. At a literal extent, a `fold` whose initial value is an `Int` and
whose step returns a `Real` takes its first step outside the loop, so `fold(xs, 0, acc -> x -> acc +
x)` sums reals; a `scan`, and any loop over a symbolic extent, refuses the change with
`qiec-primitive`.

Each runtime runs the loop as a loop. The reference machine evaluates it in index order; the
compiled PyTorch runtime runs the step as one compiled closure per index; the host-language
targets run it in a loop of the host language, with an extent that is a static binder read from the
static arguments; Stan renders a scalar state as a local updated in a `for` loop. BUGS and JAGS lack
the capability `loop`, and a program's own statements, which have no loop form, state a loop one
step at a time. The differential equation integrators of [`std.ode`](../stdlib/ode.qvr.md) and
[`std.sde`](../stdlib/sde.qvr.md) are not scans but the builtin kernels `odeint` and `sdeint`
([Differential equations](differential-equations.md)), whose steps run inside one kernel
call.

## Filtering at a capacity

The length of a filtered tensor depends on run-time values, and every QIEC tensor has a fixed
shape, so `filter` states the most elements it keeps: `filter(xs, x -> p, capacity=c)` is
[`compact(map(xs, x -> p), xs, capacity=c)`](axes-and-order-statistics.md#compaction). Its result
is the record `{count, valid, values}`: `values` holds the kept elements in their order followed by
zeros, `count` the number kept, and `valid` whether each of the `c` slots holds one. A run that
keeps more than `c` elements aborts with the code `tensor-compact:capacity`. The gradient of
`values` passes to the kept elements.

```qvr
define positives(xs : Real[Fin 5]) : Real[Fin 3] !{} =
    let kept = filter(xs, x -> x > 0.0, capacity=3)
    return kept.values

define positive_count(xs : Real[Fin 5]) : Int !{} =
    let kept = filter(xs, x -> x > 0.0, capacity=3)
    return kept.count
```

```qvr example
expect positives([1.0, -2.0, 3.0, -4.0, 5.0]) == [1, 3, 5] within 1e-12
expect positives([-1.0, 2.0, -3.0, -4.0, -5.0]) == [2, 0, 0] within 1e-12
expect positive_count([-1.0, 2.0, -3.0, -4.0, -5.0]) == 1 within 0
```

A `filter` without a capacity is refused with the stable diagnostic
`qiec-collection:filter:dynamic-shape`, whose message suggests the capacity. A Boolean mask with a
reduction keeps the original shape and is the other way to express a computation over the kept
elements.

<!-- compile: refused "qiec-collection:filter:dynamic-shape" -->
```qvr
define unbounded(xs : Real[Fin 3]) : Real[Fin 3] !{} =
    return filter(xs, x -> x > 0.0)
```

## Diagnostics and target support

Collection errors are ordinary checked diagnostics. A wrong arity, a source that is not a tensor, a
function argument that is not a function of the item, an effectful function in a pure operation,
or a result of the wrong type fails during `qvr check`. A program that cannot elaborate is reported as
`qiec-program-gap` and is never omitted from the checked module without a diagnostic.

The reference machine runs every checked collection form. What each transpile target accepts is
listed under [Transpilation](execution-and-tooling.md#transpilation), and
`qvr check --target TARGET` reports the features a target lacks before transpiling.

The [finite-grid Bayes tutorial](../../tutorials/qvr/14-collection-programs.md) computes a complete
posterior with these forms.
