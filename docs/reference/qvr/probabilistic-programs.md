# Probabilistic programs

Each draw in a `program` becomes a `Random.sample` request at a named *sample site*.
Observations and score terms become `Score.add` requests that add log density to the run's
weight [@wingate2011lightweight]. QVR elaborates the steps to one computation in the
[Quivers Indexed Effect Core](index.md) (QIEC) using the built-in
[effect instances](effects-and-handlers.md#prelude-interfaces) `random : Random` and
`score : Score`. Its value parameters include [data inputs](#host-data), index maps,
observations, and scalar parameters.

## Program declaration

<!-- compile: qiec -->
```qvr
object Row : FinSet 100

object Values : Real 1

program regression(x : Real[Fin Row], y : Real[Fin Row]) : Row -> Values [effects=[Sample, Score]]
    let sigma <- sample HalfNormal(scale=1.0)
    let intercept <- sample Normal(loc=0.0, scale=5.0)
    let slope <- sample Normal(loc=0.0, scale=2.0)
    let mean = intercept + slope * x
    observe y : Row <- Normal(loc=mean, scale=sigma)
    return y

export regression
```

The declared domain and codomain (`Row -> Values`) type the program as a morphism, and the elaborated
computation also records each runtime input and its role. The option `[effects=[...]]` is a
summary checked against the body, in a vocabulary of its own: `Sample` for draws, `Score` for
observations, `Marginal` for `marginalize` blocks, and `Pure` for none of these. The body's effects
must be among those declared, and the summary does not replace the QIEC row. Running the program
draws the latent sites from their priors and scores the observations under the drawn values. A
posterior is computed by an [inference driver](../../guides/inference-foundations.md#conditioning-on-observations)
[@gelman2013bayesian].

### The returned value and the codomain

A program `p : A -> D` returns a table of values of `D` over its plates, the plates leading. Each
factor of a product codomain `D1 * ... * Dk` receives one returned name, so a program returning
three names declares three factors; a single returned name whose value is a product of `k`
components gives each factor its component instead. A factor is compared with the value it
receives by the factor's value type:

| Codomain factor | Its values | A returned name fits when |
| --- | --- | --- |
| `Real N`, `Complex N` | vectors of `N` real or complex numbers, `Real[Fin N]` or `Complex[Fin N]` | its numbers are of that type and, for `N > 1`, its trailing axis has `N` entries |
| a finite set: `FinSet K`, an object of it, a static size `n`, an alphabet, or `M.T` where `T` is finite | the elements of the set: `Fin K`, `Fin n`, or the letters | its entries are elements of that set |
| a value type `T`, or an object of it, `object P : T`, where `T` is declared (`Meaning.Proofs`), a record, or builtin (`Bool`, `Int`, `LogWeight`, `String`, `Unit`) | the values of `T` | its entries are of type `T` |

At width one the trailing axis may be written or left out: `Real` and `Real[Fin 1]` are each one
value of `Real 1`, and a returned vector of any length is a table of them. For `N > 1` a returned
vector or square matrix that only the data would size takes the width, so a covariance draw returned at
`Real 3` is three vectors of three entries. `Real 1` gives no length, so an input that sizes the vector
is declared: `program p(mu : Real[Fin 2], L : Real[Fin 2, Fin 2]) : Row -> Real 1` returns the draw of
`MultivariateNormal(loc=mu, scale_tril=L)`. A returned value that does not fit is refused at the
program, with `qiec-program`.

An object means the same values on both sides of the arrow, so what `p : A -> X` returns can be
passed to `q : X -> B`. A finite codomain holds the elements of a finite set: `object X : FinSet K`
holds those of `Fin K`, and an alphabet holds its own letters and no others. A type named where an
object stands is the object of its values: `program p : Row -> Bool` returns a boolean, as it does at
an `object Flags : Bool`. A name `family T : Type = U` is read as `U` is, so a program returns at a
`Real[Fin 2]` under that name what it returns at `Real 2`. In a functor body,
`program step : O.State -> O.State` over an abstract `family State : Type` is checked once, against
the values of `O.State`, and each application reads the type its argument supplies.

The codomain says what one value is. The plates of the draws lead the returned table and are not
written in it: a program that observes one real for each `Row` returns values of `Real 1`, and a
program that draws one class for each `Row` returns values of `Class`.

```qvr
object Class : FinSet 3
object Row : FinSet 4

program measured : Row -> Real 1
    observe y : Row <- Normal(loc=0.0, scale=1.0)
    return y

program sorted : Row -> Class
    let z : Row <- sample Categorical(probs=[0.2, 0.3, 0.5])
    return z

export sorted
```

Three results are not the elements of a set, though a set has some part in them:

- A `Dirichlet` draw over `K` classes is a vector of `K` real numbers, which `Real K` holds. A program
  that draws `theta` and then returns a class drawn from it says at the draw how long `theta` is, as
  `let theta <- sample Dirichlet(concentration=1.0) [over=Class]`, since the class does not.
- A class whose number of alternatives only the data fix, as in `Categorical(logits=scores)` with
  `scores` an input, belongs to no set the program names. Return its position, `int(z)`, at `Int`.
- A count is an integer, even when its largest value is known. Return it at `Int`.

A returned value that is not an element of its codomain is refused:

<!-- compile: refused "program 'p' returns 'z' of type" -->
```qvr
object Class : FinSet 3
object Row : FinSet 4
object Val : Real 1

program p : Row -> Val
    let z : Row <- sample Categorical(probs=[0.2, 0.3, 0.5])
    return z

export p
```

The classes `z` are elements of `Fin 3`, not values of `Real 1`. An object of a value type takes values
no coordinate space holds, such as flags (`object Flags : Bool`) or the proof rows of a
deduction:

```text
object Proofs : Meaning.Proofs

export program proof_rows : Token -> Proofs
    let proofs = parse_proofs(Meaning, sentence, 64)
    return proofs
```

The type `Meaning.Proofs` may be written in place of `Proofs` there;
[Types and spaces §2.1](../../semantics/types-and-spaces.md#21-object-declarations) says what the
object and the type may each be used for.

A type with parameters is written at its arguments, in square brackets: a size, a type, or a static
parameter of the program. The program below returns a table with one row per element of `Fin R` and
three columns, and each program that draws from it reads `R` as the size it draws at:

<!-- compile: qiec -->
```qvr
object Line : Real 1
record Weights[r : Nat, n : Nat] {w : Real[Fin r, Fin n]}

program constant[R : Nat](x : Real) : Line -> Weights[R, 3]
    let table = for i : Fin R. for j : Fin 3. x
    let out : Weights[R, 3] = {w = table}
    return out

program two_rows(x : Real) : Line -> Weights[2, 3]
    let weights <- program constant[2](x)
    return weights

export two_rows
```

A codomain that names a static parameter is compared with the returned value where the program is
declared, for every value of the parameter. A codomain that names none, such as `Real 1` in a
program that returns its input `x : A`, is compared at each instance, where `A` is a type. A program
over a type may draw another at its own parameter, as `same[B](x)`, and the instances of the
outer program then decide the inner one as well.

The program's options follow the codomain in a bracket
of their own, `Weights[R, 3] [effects=[Pure]]`: a bracket that holds `key=value` entries holds
options, and any other holds arguments. A morphism's header takes bare options, so the bracket
after its codomain holds options in either case, and its codomain is an object without arguments.

## Step reference

| Step | Checked meaning |
| --- | --- |
| `let x <- sample FAMILY(...)` | `Random.sample` at site `x` |
| `let x : Plate <- sample FAMILY(...)` | one draw per element of the object `Plate`, as a [plate](https://en.wikipedia.org/wiki/Plate_notation) of conditionally independent draws [@koller2009probabilistic] |
| `observe y <- FAMILY(...)` | `Score.add(log_prob(FAMILY(...), y))` |
| `score name = expression` | add the `LogWeight` `expression` |
| `let x = expression` | pure binding |
| `let x : T = expression` | the binding `let x = (expression : T)`, its value checked against `T` |
| `report x = expression` | pure binding whose value a fit reports at each draw |
| `let x <- program template[static](args)` | run a program once and bind its return |
| `let xs : A <- program template[static](args)` | run a program independently at each position of `A` |
| `let x <- apply recipe` | apply a static morphism recipe or a morphism parameter |
| `let x <- computation(args)` | bind the result of an addressed call |
| `let xs <- traverse(values, x -> computation(x))` | call a computation once per value, in order |
| `marginalize z : K <- FAMILY(...)` | sum the finite latent `z` out of the weight of the block it scopes |
| `case value` | the final computation, with a branch for each case |
| `let Constructor(x) = value` | the start of the final computation, if the pattern covers every possible value |
| `return expression` | the program's value |

A program may end with a `case` or a constructor or record binding. The branches
and the steps after a pattern binding are computations, as in a `define`. They
can read earlier draws. The coverage check applies here, too. For instance,
`let D.Ok(x) = result` misses `D.Err(_)` at a `D.Result` type. To refuse the
run on that branch, declare an instance of `Abort` at the error type.

```qvr
import std.data as D

object Row : FinSet 1
object Out : Real 1
instance stop : Abort[String]

define positive(x : Real) : D.Result[String, Real] !{} =
    if x > 0.0 then
        return D.Ok(x)
    else
        return D.Err("expected a positive value")

program checked(x : Real) : Row -> Out
    let result <- positive(x)
    case result
        D.Ok(v) =>
            return v
        D.Err(problem) =>
            perform stop.abort[Real](problem)
```

A call to a definition may perform the same request. If no inner handler
answers it, the program discards the rest of the run. The aborted trace has
density zero, so `log_joint` gives it log density $-\infty$ regardless of any
scores already accumulated. A caller asking for a value receives a
`ProgramAborted` exception with diagnostic code `qiec-program-abort`.
Its `payload` holds the error value. In QVR a test can install a handler
on `stop` around the call and compare the payload with the expected error.

A `let` expression may apply a family's constructor: written bare, opened from an import, or
qualified by an import's alias, as in `let xs = D.Cons(1, D.Nil)`, or a constructor a deduction
declares for its items, as in `let item = Mix.span(0, 2, Mix.S, Mix.same)`. A step the checked
lowering does not elaborate is refused once with `qiec-program-gap`, located at the step and naming
the program that holds it.

A `let` states the type of what it binds after its name, as in
`let s : Real + Int = inj[1](3)`, which means `let s = (inj[1](3) : Real + Int)`. An integer literal
stated `Real` is a real number, and an injection or a constructor is read at the stated sum or
family. The `:` of a draw, as in `let x : Item <- sample Normal(0, 1)`, names the plate the draw
is indexed by.

A program body is sequential, and a name is available to the steps after its binding. A name that
an expression reads but no step binds is a data input of the program. A path `x.l.m` whose head `x`
a step or a parameter binds reads the fields of the record `x`, as in a `define`, wherever a name
may stand: in a `let`, `score` or `report` expression, an argument of a call or of a draw, or a
field of a record literal. The same holds inside a function: in `traverse(ws, w -> f(w.copy,
p.stop))`, `w.copy` reads a field of each item of `ws` and `p.stop` a field of the program's record
`p`, and `traverse(bag.items, ...)` runs over a field of a record. Such a program still runs on
the compiled runtime, which holds a record as the product of its fields in label order and reads
each item's fields by the type of the traversed name. A traversal whose source is any other
expression and whose function reads fields of its items runs on the reference machine; binding
the source with `let` first lets it compile.

A `sample` operation checks the distribution in the current model and binds the
result at the site's address. The name can denote a distribution family or a
morphism that constructs a law. A `program` operation instantiates a template,
substitutes its arguments, and renames its bindings at the call site. An
`apply` operation runs the ordered steps of a static recipe, which can contain
both pure and probabilistic steps. A direct application of a lexical
`Mor[A, B]` parameter uses its checked argument, even when a global recipe
has the same name. An addressed call retains a separate call frame.

An `observe` step associates an observation with a checked law and scores that
value. Its binding identifies the observation in the model’s entry interface.
A `score` step adds the weight of its expression without introducing an
observation input.

A `report` step binds its name exactly as `let` does, and is written only at the top level of a
program body. It declares a derived quantity: a fit of the program in an
[experiment](experiments.md#reports) evaluates it at each retained draw and summarizes it beside
the sites. A report that names a site or a parameter of the program, or a name reported twice, is
refused.

### Batched parameters

A parameter takes a value of the rank its family declares: a scalar for `Normal`'s `loc`, a vector
for `Dirichlet`'s `concentration`. An argument with more axes than that rank carries its leading
axes as a batch, as the torch runtime broadcasts them, and a draw without a plate of its own draws
one variate per entry of the batch:

```qvr
object A : FinSet 2
object Val : Real 1

program batched : A -> Val
    let mu = [0.0, 1.0, 2.0]
    let x <- sample Normal(loc=mu, scale=1.0)
    let c = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    let w <- sample Dirichlet(concentration=c)
    let total = x[0] + w[1, 2]
    return total
export batched
```

Here `x` is a `Real[3]` of independent normals, and `w` is a `2 x 3` array that holds one point of
the 3-simplex per row of `c`, scored as the sum of the rows' densities. Arguments whose batches
differ are refused at the draw unless an `over` clause names the draw's axes.

### Which axis a parameter reads

A parameter of a draw that names its axes is read along the axes that range over the same objects as
its own. With `u : Real[Fin B, Fin A]` and `s : Real[Fin A]`, each entry of
`Normal(loc=u, scale=s) [over=[A, B]]` reads `u` at its positions along `B` and `A`, and `s` at its
position along `A`:

```qvr
object A : FinSet 3
object B : FinSet 3
object Val : Real 1

program crossed(u : Real[Fin B, Fin A], s : Real[Fin A]) : A -> Val
    let x <- sample Normal(loc=u, scale=exp(s)) [over=[A, B]]
    let total = sum(x)
    return total
export crossed
```

The sizes of the objects play no part: `A` and `B` have three elements each here, and the program
means the same as it would with any other sizes. An axis takes its object from the type of the input
it belongs to, from the axes its draw names, or from the binder that forms it (`for i : Fin A. ...`),
and a `let` keeps the objects of the values it combines. A second name of an object, `object C : A`,
is that object.

A declared object tells apart axes that a size alone does not, which gives three refusals, all with
the code `qiec-axis`:

- an axis over an object the draw does not name has no place in it;
- an axis no declared object gives, such as that of `u : Real[Fin 3]`, is the draw's one axis
  of its size, and is refused when several have that size;
- an elementwise operation, such as `u + v` with `u : Real[Fin A]` and `v : Real[Fin B]`, relates the
  two operands entry by entry, which two different objects do not.

[`reindex_axis[Fin A](v)`](finite-axes.md#sum-axes) reads `v` over the axis of `A`, position by
position, where that is what the program means.

A program drawn over a plate, `let r : A <- program one(m)`, reads each parameter along the axes
`one` itself gives its draws. The plate is the caller's and is none of them, so `one` means the same
over a plate of any object, including one it uses. A draw in `one` whose parameter has axes and that
names none of its own, as in `let v <- sample Normal(loc=u, scale=1.0)` with `u : Real[Fin B]`, needs
an `over` clause to be drawn over a plate. A program that ends in `case` or in a pattern `let` cannot be
drawn over a plate, since a pattern reads the value of one run; it is drawn without one, or called by
a definition, as any other program is.

### A draw's shape

A sampled value holds its batch axes, then its event axes. The event axes are the variate's own:
the `over` axes up to the family's event rank, else the axes the arguments, the morphism or the
annotation fix. The batch axes read in a fixed order:

1. the annotation, when it is the plate the draws repeat over rather than the variate's own axis;
2. each `iid_over` axis the annotation does not already name;
3. the `over` axes beyond the family's event rank, in the order written;
4. the axes an argument carries beyond its parameter's rank, as [batched
   parameters](#batched-parameters) describes, read only when nothing before them gives the draw
   a batch.

The first three take precedence over the fourth. When the annotation, `iid_over` or `over` gives
the draw a batch, an argument whose leading axes are that batch's rows is read one entry per plate
row: `observe time : n <- BernsteinHazard(..., log_rate=log_rate) [iid_over=n]` with `log_rate :
Real[Fin n]` scores each row at its own rate.

An annotation names a vector or matrix family's event axis when the step writes no `over` and
neither an argument written as a tensor nor the family's declaration fixes the event, and it is the
plate otherwise, whatever the size of the event: a declared family whose value type is
`Real[Fin 2]` observed as `observe rows : Participant <- Evidence(model=code)` scores one row per
participant, reading `code` one entry per participant. Likewise
`let s : Dim <- sample Wishart(df=4.0, covariance_matrix=m)` with `m : Real[Fin 2, Fin 2]` draws one `2 x 2` matrix per element of `Dim`, even when `Dim` has
two elements. A single number spread over the annotated axis, such as `concentration=1.0`, and a
data input the draw itself types fix no event. A draw that means one variate over the annotated
axis states it, `[over=[Dim, Dim]]` for a matrix family or `[over=K]` for a vector family, and an
annotation that names an `over` or `iid_over` axis restates that axis, which the value holds
once. The checked program
and the compiled runtime read every draw in this order:

```qvr
object A : FinSet 2
object I : FinSet 3
object B : FinSet 4
object K : FinSet 5
object Val : Real 1

program shaped : A -> Val
    let x : A <- sample Normal(loc=0.0, scale=1.0) [over=[B, K], iid_over=I]
    let p : K <- sample Dirichlet(concentration=1.0) [iid_over=I]
    let total = x[1, 2, 3, 4] + p[2, 4]
    return total
export shaped
```

Here `x` is a `2 x 3 x 4 x 5` array of independent normals, its batch the annotation `A`, the
`iid_over` axis `I` and the `over` axes `B` and `K`, since a scalar family has no event axis. The
annotation `K` of `p` names the event of a `Dirichlet` whose arguments fix no event, so `p`
holds one point of the 5-simplex per element of `I`, a `3 x 5` array.

## Local finite-arrow composition

A real-valued draw with one finite `iid_over=A` axis and one finite `over=B`
axis binds a table with domain `A` and codomain `B`. Compose it with a table from `B` to `C` using `>>`. The same
composite can be written in reverse order with `<<`. Here `u >> v` gives one
logit for each inventory and vowel pair.

<!-- compile: qiec -->
```qvr
composition real [level=algebra]

object Inventory : FinSet 4
object Factor : FinSet 2
object Vowel : FinSet 3
object Cell : FinSet 12

object Flags : Bool

export program vowel_factorization(
    inventory_idx : Int[Fin Cell],
    vowel_idx : Int[Fin Cell],
) : Cell -> Flags
    let u : Inventory <- sample Normal(loc=0.0, scale=1.0) [iid_over=Inventory, over=Factor]
    let v : Factor <- sample Normal(loc=0.0, scale=1.0) [iid_over=Factor, over=Vowel]
    let logits = u >> v
    let eta = logits[inventory_idx, vowel_idx]
    observe y : Cell <- Bernoulli(logits=eta)
    return y
```

Both operands must name the same middle object. A different size-2 object
does not match `Factor`. Composition reuses the two sampled tables, and
gradients of the log likelihood flow through `logits` to both tables.

An ordinary rank-two tensor can acquire a direction with an annotation
`(table : Mor[A, B])`. Its row and column extents must match `A` and `B`,
respectively. This program annotates a computed table and composes it with
an annotated input.

<!-- compile: qiec -->
```qvr
composition real [level=algebra]

object Source : FinSet 2
object Bridge : FinSet 3
object Target : FinSet 2
object Out : Real 1

export program adjusted(
    table : Real[Fin 2, Fin 3],
    readout : Real[Fin 3, Fin 2],
) : Source -> Out
    let first = ((table + 0.25) : Mor[Source, Bridge])
    let second = (readout : Mor[Bridge, Target])
    let combined = first >> second
    let entry = combined[0, 0]
    return entry
```

Assigning or reusing an oriented value preserves its endpoints. Local
finite arrows use the `real` or `product_fuzzy` rule. See
[finite weighted morphisms](../../semantics/morphisms.md#local-finite-arrows)
and the [product-fuzzy example](../../tutorials/qvr/07-categorical.md#composing-drawn-tables).

### Product endpoints and feedback

For `f : A -> B` and `g : C -> D`, `f @ g` has domain `A * C` and
codomain `B * D`. Use `fan(f, g, ...)` with arrows that share a domain.
The result keeps that domain and takes its codomain factors in argument
order. Factors retain their object identities. The table uses flat row and column indices
in that order. An endpoint with multiple factors needs a known size for
each factor when the program is checked.

The postfix `.dagger` transposes the table and exchanges its endpoints.
For `k : A * X -> A * Y`, `k.trace(A)` pairs the leading `A` axes
and reduces their diagonal with the active rule's join. Dagger and trace
require an algebra-level composition rule. The default is `product_fuzzy`.

<!-- compile: qiec -->
```qvr
composition real [level=algebra]

object State : FinSet 2
object Left : FinSet 3
object Right : FinSet 4
object Out : Real 1

export program paired_readout() : State -> Out
    let left : State <- sample Normal(loc=0.0, scale=1.0) [iid_over=State, over=Left]
    let right : State <- sample Normal(loc=0.0, scale=1.0) [iid_over=State, over=Right]
    let pair = left @ right
    let feedback = (pair >> pair.dagger).trace(State)
    let channels = fan(left, right)
    let readout = feedback >> channels
    let first = readout[0, 0]
    return first
```

The trace leaves an arrow from `State` to `State`. Its composite with
`channels` has domain `State` and codomain `Left * Right`. Both
`feedback` and `channels` reuse the tables bound by `left` and `right`.

On a rank-two `Real` or `Int` tensor, `table.trace()` sums the main
diagonal up to the shorter axis and returns a scalar of the element type.
The checked program gathers the entries at equal row and column positions
and reduces them by ordinary addition.

<!-- compile: qiec -->
```qvr
object Row : FinSet 2
object Total : Real 1

export program total_of_diagonal(table : Real[Fin 2, Fin 3]) : Row -> Total
    let total = table.trace()
    return total
```

## Data inputs {#host-data}

Optional typed parameters in the program header use QIEC types, such as
`x : Real[Fin Row]` or `index : Int[Fin Row]`. Each parameter is
in scope throughout the body, and every use must agree with its declared type.
Declaring a parameter performs no random draw or score. In particular, the
parameter `y` above becomes an observation because the body uses `observe y`;
its type annotation alone does not determine that role.
An observation can also score a value bound earlier in the body:

```qvr
object Row : FinSet 3
object Values : Real 1

program centered(raw : Real[Fin Row]) : Row -> Values
    let y = raw - 2.0
    observe y : Row <- Normal(loc=0.0, scale=1.0)
    return y
export centered
```

Here `raw` is the external input, and `y` is computed before it is scored.
Guides and MCMC kernels allocate no latent coordinate for `y`. The observation
uses the same row axes, weights, and density rules as a response given from outside the
program. It introduces no automatic change-of-variables correction; modeling
a transformed measurement may require an explicit Jacobian score.

A parameter may also be indexed by finite types, as `y : Real[Subject, Item]`, and a finite type
names a plate wherever an object does: `let ability : Subject <- sample Normal(loc=0.0, scale=1.0)`
draws a `Real[Subject]` in a plate named `Subject`, and `[over=T]` and `[iid_over=T]` accept a
finite type `T`. Such a parameter takes labeled data, checked against its axes
([Programs and data](finite-axes.md#programs-and-data)).

`object Row : FinSet _` requests specialization from given checked shapes or
direct index evidence. See [data binding and fitting](../../guides/model-data-and-fitting.md)
for the inference rules and [interactive inspection](../../guides/repl-and-lsp.md#checked-parameters-in-interactive-tools)
for symbolic checking, completion, and notebook use.

### Static and runtime parameters

A program has the same two parameter lists as a `define` computation:

```text
program NAME[STATIC_PARAMETERS](VALUE_PARAMETERS) : DOMAIN -> CODOMAIN
    STEPS
    return VALUE
```

The static telescope in `[...]` binds QIEC types, indices, or effects, and program
objects or morphisms used when specializing the program. The runtime telescope in `(...)` accepts values used
by the body. Later parameter types may refer to earlier static parameters, so a
signature can express that two inputs have the same shape. A typed value
parameter is not by itself a request to specialize a template.

A static `Nat` is an index extent, and read where a value belongs it is the
`Int` it counts: `Binomial(total_count=n, probs=p)` in a program `[n : Nat]` draws
`n` trials, and `2 * n + 1` is integer arithmetic on it. The value is the size the
static argument gives at the call, so `trials[2 * 3](p)` reads `n` as `6`. A static
binder of a user index sort has no value, since no type has an index sort's terms
as its elements.

For instance, `program model[Row : FinSet](x : Real[Fin Row]) : Row -> Out`
abstracts over a finite row object and receives a tensor over that object.
`model[Rows](values)` gives the object separately from its values. A scalar
hyperparameter, such as `scale : Real`, belongs in the runtime list even when a
caller happens to give a literal. The [parameter reference](index.md#parameter-telescopes)
explains this convention across declarations and its distinction from family indices.

Source program calls accept names or signed numeric literals as
static actuals, as in `model[Rows](values)` or `prior[3]()`. The signature's
kinds then check those actuals. Arbitrary structured types, applied effects,
or index-constructor expressions are not accepted in that program-call
position, even when the shared checked telescope can represent their sorts.
Typed `define` calls retain their own QIEC static-argument syntax.

A runtime `(count : Nat)` accepts a nonnegative integer. The checked program
retains that restriction alongside its integer arithmetic type, and both native
and reference execution validate it when inputs are given. A static
`[n : Nat]` instead selects an index used by the specialized types.
A program call can give a nonnegative integer literal or a runtime input
already constrained as `Nat`. An arbitrary computed or sampled `Int` is
rejected: the checker does not prove that an integer expression is nonnegative.

Bare parameters, as in `program f(a, b) : A * B -> C`, remain shorthand for
the components of the declared domain. Typed external values are additional
inputs; declaring them does not change the program's domain or add an execution axis.
One runtime header uses either bare domain names or typed value parameters;
the two forms are not mixed in one list. An explicit `()` declares no runtime
parameters.

A static natural number can itself index a finite plate:

<!-- compile: qiec -->
```qvr
object Out : Real 1

program regression[n : Nat](
    x : Real[Fin n],
    y : Real[Fin n],
) : n -> Out
    let slope <- sample Normal(loc=0.0, scale=1.0)
    let mean = slope * x
    observe y : n <- Normal(loc=mean, scale=1.0)
    return slope

export regression
```

In a finite-object position, `n` denotes the canonical zero-based ordinal
$\{0,\ldots,n-1\}$. In a tensor shape it denotes the same extent. The shared
binder thus relates the input shapes, plate, and domain without introducing a
module-level object for each size. Symbolic checking verifies this dependency
before a concrete size is given; executor support for specialization is
checked separately.

The Python factory can specialize only the static telescope and leave runtime
inputs to be given with data:

```python
from quivers.dsl import loads

static_family = loads("""
object Out : Real 1
program sub[n : Nat](scale : Real) : n -> Out
    let z : n <- sample Normal(loc=0.0, scale=scale)
    return z
export sub
""")
specialized = static_family.sub(n=3)
contract = specialized.morphism.input_contract
assert contract.telescope == ()
assert tuple(parameter.name for parameter in contract.parameters) == ("scale",)
```

Here `n=3` fixes the plate's extent, while `scale` remains a checked runtime
input. Named scalar partial application, such as `.sub(n=3, scale=0.7)`, may
also fix a runtime value; it preserves that value's runtime parameter stage.
Give tensor values through `Model.bind` or the execution data interface.
Standalone specialization keeps the source's site names, so an observation
authored as `y` is given under `"y"`. Calls inside the specialized body
still introduce their own namespaces; two calls can thus observe distinct
`a$y` and `b$y` sites. Substitution freshens a local when needed to avoid
capturing an actual argument.

A *data input* is an external value the body reads, declared as a typed header
parameter or inferred from an otherwise unbound name, given at run time with the
observations, as a variable of Stan's `data` block is [@carpenter2017stan]. Each data input has one
checked type, which `qvr check` and `entry_points()` list and every transpile target declares. The
type is inferred from the name's uses:

| Use of the data input `x` | Checked type of `x` |
| --- | --- |
| fills a family parameter of a draw over a plate directly, as in `Normal(loc=theta, scale=x)` or `OrderedLogistic(predictor=eta, cutpoints=x)` | one value per row: the plate's first batch axis, then one open extent per axis of the parameter, as `Real[Fin 6, Fin x_extent]` for cutpoints |
| subscripted, as in `x[i]` or `x[i, j]`, and read no other way | a table with one open extent per index, plus one per axis of a row when the gathered rows fill a vector parameter (several index vectors in one subscript select one entry per position, `x[i[n], j[n]]`); an axis read by a class-valued index has that index's object's extent (below) |
| combined entry by entry with a value of known shape, as in `x * resid` | that value's shape |
| read by a `let` that a plated `sample`, `observe`, or `marginalize` step consumes, when the surrounding types determine one batch axis | a vector over that axis |
| used as an index, or gathered from in an index position as in `E[tokens[q], k]` | a tensor of `Int` |
| observed under `Categorical`, as in `observe x : Row <- Categorical(probs=w)` | one class per row, an element of the type that names the classes ([below](#classes-are-elements)) |
| none of the above | a scalar `Real`, or `Int` for an index |

An *open extent* is an axis length left unspecified by the object declaration.
The run infers it from the data ([open input extents](#open-input-extents)).

The *batch axes* of a draw index its independent copies, and its *event axes* belong to one joint
value [@pyroTensorShapes].

The rule applies to `let` and `score` expressions alike. A data input that a reduction or a rowwise
operation consumes, but whose shape no use fixes, as in `score s = sum(weight)`, is refused at the
step that reads it, since nothing gives its number of entries. Declare a typed
header parameter, such as `weight : Real[Fin Item]`, to state the intended
extent. The extent can also be fixed by combining it
entry by entry with a value over the intended object, or by reading it entrywise in a factor, as in
`sum(factor i : Item in weight[i] * resid[i])`. A name whose uses fix two different shapes is
refused the same way.

Grouped blocks distinguish the group axis from each observation's row axis.
A typed group covariate preserves its group axis through a `let`, and the
observation's `via` map pulls it back to rows. An undeclared input whose axis
cannot be determined from its uses requires a header annotation; the compiler
does not choose an axis because two extents happen to agree. For instance,
declare `x : Real[Fin Group]` when `let center = mu[c] + x` uses one
covariate per group ([grouped marginalization](#exact-marginalization)).

A data input that fills a family parameter of a draw over a plate directly may also be given without the
plate axis: a scalar `sigma` for `scale=sigma`, or one cutpoint vector of shape `(cuts_extent,)` for
`cutpoints=cuts`, is one value that every row shares. The [compiled runtime](../../guides/dsl-overview.md#compilation-pipeline), the PyTorch implementation of a module, reads such a value as it
is, and the [reference machine](../../developer/qiec.md#reference-evaluator), the library's interpreter for QIEC, broadcasts it across the plate before validating
([`broadcast_shared_data`](../../api/qiec/program_runtime.md#quivers.qiec.program_runtime.broadcast_shared_data)).
Transpile targets declare the shape with one value per row, so the data given to them are broadcast
the same way. A target whose library cannot read one parameter vector per row refuses the program
with `data:per-row-vector-parameter`, and NumPyro, Pyro, and Edward2 render it.

Each data input is given at its checked type. The reference machine validates every argument. The
compiled runtime, which computes gradients and runs stochastic variational inference (SVI) and MCMC
(`log_joint`, `trace`, `rsample`, and the inference built on them), refuses a datum whose shape or
element type contradicts its checked type, and names the datum and every admissible shape. Examples
are a vector for a scalar input, an index of shape `(rows, units)` for a vector over `Row`, a
cutpoint table of neither the shape with one row per draw nor the shared shape, and a floating-point tensor for an `Int`
index. An open extent takes the length of the first datum it shapes. Both runtimes thus score the
model that the checked module and every transpiled program describe.

An *index map* is a function from observation rows to groups, given as an integer array, whose
fiber over a group is the set of rows in that group. The `via=` option of a grouped step names one
([exact marginalization](#exact-marginalization)), and the API gives it the parameter role
`index_map`.

Pure collection expressions such as `map` stay on the right of `=`. An effectful `traverse` is
computation syntax, stays on the right of `<-`, and joins the called computation's effects to the
program's row ([finite collection expressions](collection-expressions.qvr.md)).

### Classes are elements

A finite domain parameter, as `k` in `program p(k, ...) : Position * ...`, a latent marginalized over
`Categorical`, as `z` in `marginalize z : Class <- Categorical(probs=w)`, and a draw from `Categorical` each hold an element of a finite type. The type is found as follows:

| The name | Its type |
| --- | --- |
| a domain parameter at the finite object `X` | the elements of `X`: `Fin K` for `FinSet K`, and `X` itself for an enumerated object such as `{low, high}` |
| a latent `marginalize z : X <- Categorical(...)`, or a draw from a kernel with codomain `X` | the elements of `X` |
| any other such draw whose parameter has a named class axis, as `w : Real[S]` in `Categorical(probs=w)` | `S` |
| any other such draw | `Fin K`, where `K` is the number of entries on the parameter's class axis |

In `let z : Row <- sample Categorical(probs=w)` the annotation `Row` is the plate, so `z` holds one
such element per row. A step whose object and parameter disagree on the number of classes is refused:
`marginalize z : Class <- Categorical(probs=[0.2, 0.3, 0.5])` with `object Class : FinSet 2` gives
"'Categorical' draws one of 3 classes here, and 'Class', which names them, has 2 elements".

An element indexes a tensor by its type ([finite axes](finite-axes.md)), so the axis it reads has the
type's extent. In `let level = levels[z]` with `z : Class` and `object Class : FinSet 2`, the data
input `levels` is `Real[Fin 2]`, and a datum of another length is refused when it is given. A
parameter `levels : Real[Fin 5]` read as `levels[z]` is refused at the read: "an index of type Fin 2
selects none of this tensor's axes [Fin 5]". A static binder of a scan cell takes its extent
from the tensors the scanning program passes, as [marginalized chains](#marginalized-chains) describe.

An element is not a number. Its position, counted from zero, is `int(z)`, so a level that grows with
the class is `real(int(z))`, and `real(z)` is refused. `from_int[Fin 3](k)` is the element at the
position `k`. The two convert whole tensors as well, entry by entry. Observed data declared in the
header are declared at the element type, as `x : (Fin 3)[Fin Row]`, and the host gives them as
integers from zero. A program whose codomain is an object of `Int` returns `int(z)`.

An outcome of `OrderedLogistic` or `OrderedProbit` is an `Int`, the level counted from zero, and
`from_int[Fin 5](x)` reads it as an element.

## Fixed and conditional families

A morphism whose family arguments are all literals does not depend on its input:

<!-- compile: qiec -->
```qvr
object A : FinSet 2
object R : Real 1

morphism prior : A -> R ~ Normal(loc=0.0, scale=1.0)
```

It has no learned lookup table. A bare `~ Normal`, in contrast, requests a
[parameter source](../../api/continuous/param_source.md), the rule that turns the morphism's input
into the family's parameters. A declaration's family arguments are literals (numbers, vectors, or
matrices) that fill one complete parameterization, or they are absent. An argument that reads a
name, as in `~ Normal(scale=q)`, is refused at that argument on every path, since a declaration
binds no value for it to read.

A distribution application in a `sample` or `observe` step may mix literal and variable arguments,
and every argument is named. A call matches one complete parameterization, so
`Normal(loc=mean, scale=sigma)` and `Normal(scale=sigma, loc=mean)` mean the same. Calls of
computations and morphisms stay positional.

A family with several parameterizations is called with the names of one. `Categorical` takes
either `Categorical(probs=weights)` or `Categorical(logits=scores)`, never both:

<!-- compile: qiec -->
```qvr
object Item : FinSet 4
object Trial : FinSet 3

program choose(choice_logits : Real[Fin 3]) : Item -> Trial
    observe choice : Trial <- Categorical(logits=choice_logits)
    return choice
```

A positional family argument in a program step is refused, even where only one parameterization
could match. A transpile target with native support for logits keeps the named parameter, and a
target that takes only probabilities requires `Categorical(probs=softmax(scores))`.

The `logits` of `Categorical`, `OneHotCategorical` and `Multinomial` satisfy the
`category_logits` constraint. Each row must have a finite maximum. A log weight
of $-\infty$ assigns probability zero to one category, so at least one category
in each row must have finite log weight.

A parameter whose [registry](../../api/qiec/families.md) constraint is `simplex`, the `probs` of
`Categorical`, `Multinomial` and `OneHotCategorical`, takes a point of
the [probability simplex](https://en.wikipedia.org/wiki/Simplex#Probability): finite nonnegative
entries whose sum is one. A vector off the simplex is refused when the distribution is built, on
the reference machine and on the compiled runtime, with a message that names its sum; it is never
divided by its sum. Weights that are not normalized are given as `logits=log(w)`, or divided by
their sum in the program. In exact numbers the sum must equal one. In floating numbers with unit
roundoff $u$ ($2^{-53}$ for `float64`, $2^{-24}$ for `float32`) the sum of $n$ entries, taken in
`float64`, must lie within $\gamma_{2n-1}(u) + \gamma_{n-1}(2^{-53})(1 + \gamma_{2n-1}(u))$ of one,
where $\gamma_k(u) = ku/(1-ku)$. That is the largest error of a vector normalized in precision $u$,
a softmax row included, plus the error of the check's own sum [@higham2002accuracy]: for three
entries in `float64` it is about $7.8 \times 10^{-16}$, and for a `float32` softmax row of 280
entries about $3.3 \times 10^{-5}$.

A relaxed law has no density where a category has probability zero, since its mass then lies on the
boundary of its support. The `probs` of `RelaxedOneHotCategorical` therefore has the constraint
`simplex_open`: every entry is positive, and the sum is held to the same bound. The `probs` of
`RelaxedBernoulli` and `ContinuousBernoulli` lies strictly between zero and one for the same
reason. A probability computed as a softmax can round to zero, and is then refused; the `logits`
of the same law are finite there.

<!-- compile: qiec -->
```qvr
define truncated() : Real !{} =
    let weights = [0.25, 0.125, 0.125]
    return exp(weight_value(log_prob(Categorical(probs=weights), 0)))

define normalized() : Real !{} =
    let weights = [0.25, 0.125, 0.125]
    return exp(weight_value(log_prob(Categorical(probs=weights / sum(weights)), 0)))
```

Running `truncated` is refused: `Categorical probs must be a point of the probability simplex: its
entries sum to 0.5`. `normalized` divides the weights by their sum and returns `0.5`.

A vector written as literals in the argument itself is judged when the module is checked, and
exactly: each decimal is the rational it writes, as in an exact run, so `[0.1, 0.2, 0.7]` is a
point of the simplex though its `float64` entries do not add to one. A literal vector with a
negative entry or a row whose sum is not one is refused at the argument, with `qiec-simplex`:

<!-- compile: refused "Categorical probs must be a point of the probability simplex: its entries sum to 0.5 (exactly 1/2)" -->
```qvr
define truncated() : Real !{} =
    return exp(weight_value(log_prob(Categorical(probs=[0.25, 0.125, 0.125]), 0)))
```

The `weights` of `Mixture` and `MixtureNormal` are finite nonnegative numbers, not all zero, and
need not sum to one. A mixture is the measure $\sum_k w_k \mu_k$ of its components $\mu_k$: its
density is the weighted sum of the components' densities, and `log_mass` gives the log of its mass
$\sum_k w_k |\mu_k|$, which is $\log \sum_k w_k$ for `MixtureNormal`. A family whose
[registry](../../api/qiec/families.md) record marks it a measure (`Mixture`, `MixtureNormal`,
`Restrict`, `Transformed`, `Independent`) is divided by its mass at the boundary of a `sample` or
`observe` step: a draw picks component $k$ with probability proportional to $w_k |\mu_k|$, and an
observation scores the normalized density.

A law restricted to an interval of mass zero has no normalized density. When the bounds or the base
law's parameters leave no mass, for instance under
`Restrict(base=Uniform(low=0.0, high=1.0), low=a, high=b)` at `a = 2` and `b = 3`, `sample` and
`observe` steps refuse the law with
`Normalize requires a finite positive measure mass`, and a sampler that proposes such a position
rejects it. The mass is held as a logarithm, so an interval far in a tail keeps its density: the
standard normal law restricted to values above `50` has log mass near $-1255$, and is scored
exactly. Two limits remain. First, a log mass below the least float counts as mass zero, as for a
standard normal law above `1e200`. Second, the reference machine integrates the density of a base
law that has no tail formula, `StudentT` for instance, and may find no mass in an interval far in
its tail that the compiled runtime scores. It refuses the law there too. A draw from `Restrict` or
`Truncated` that has to propose from the base law is refused when no proposal lands in the interval.

A family whose value is a vector takes it in one named parameter.
`Dirichlet(concentration=[1.0, 2.0, 3.0])` gives an explicit vector, and a single literal,
`Dirichlet(concentration=1.0)`, is a symmetric concentration over a fixed output extent.

## Observation weights {#observation-weights}

An observation can raise each response likelihood to a finite nonnegative
power. The option `[weights=w]` reads the weights from a named value;
`[weights=0.5]` applies one constant power to every observation.

<!-- compile: qiec -->
```qvr
object Row : FinSet _
object Out : Real 1

program weighted_regression(
    x : Real[Fin Row],
    y : Real[Fin Row],
    w : Real[Fin Row],
) : Row -> Out
    let slope <- sample Normal(loc=0.0, scale=1.0)
    let mean = slope * x
    observe y : Row <- Normal(loc=mean, scale=1.0) [weights=w]
    return slope

export weighted_regression
```

Each row contributes `w[row] * log_prob(y[row])` before the observation rows
are summed. A zero weight contributes zero even when the raw log density is
negative infinity; its likelihood contribution has zero parameter gradient.
The prior on `slope` retains its original score. Weights remain at the given
scale, and the number of response rows is unchanged.

An undeclared `w` is inferred as a `Real` tensor over the observation's batch
axes, or a scalar `Real` when there are no batch axes. An explicitly declared
`w : Real` broadcasts one scalar over the batch axes. A tensor weight must
match the batch shape exactly: components of one multivariate event share one
weight. The axes that an `over` clause gives a scalar family hold separate
entries, so `observe y : Row <- Normal(loc=mean, scale=1.0) [over=Item, weights=w]`
also reads one weight for each entry, from `w : Real[Fin Row, Fin Item]`. There
a weight over the rows alone raises the likelihood of the whole row to its power.
The axes of `w` are matched by their objects, in the order the observation holds
them. Value validation rejects
Boolean, negative, and nonfinite weights. The option accepts a name or a
numeric literal; bind a computed expression with `let` and name that binding.

Inside `marginalize`, each component's observed log density is weighted before
row or group reduction and latent aggregation. With subsampling, the selected
rows select their corresponding weights, then the sampling correction is
applied once. Declaring a weight parameter alone performs no scoring; the
observation option selects this likelihood treatment.

At fixed model parameters, sampling and prediction use the original response
distribution. Fitting the weighted target may change the posterior and thus its
posterior predictive results. Raw pointwise
[`ModelFit.log_likelihood`](../../guides/model-data-and-fitting.md#extract-pointwise-log-likelihoods)
remains unweighted. The [semantics](../../semantics/programs.md#observation-weights)
defines the zero-weight convention and order of reductions.

The native executor and QIEC reference machine support weighted observations.
All eleven external transpilation targets refuse this source form
with `qiec:weighted-observe:<program>`, where the final component names the
entry. Authored calls of the checked weight primitives have their own
[capability boundary](computations.md#built-in-values-and-distributions);
the [measured support matrix](../../transpile-support.md) records both cases.

## Recorded events {#recorded-events}

An observation can record an event about each response rather than its exact value: a
[censored](https://en.wikipedia.org/wiki/Censoring_(statistics)) row says only that the response
fell in an interval, and a [truncated](https://en.wikipedia.org/wiki/Truncated_distribution)
response law is the law conditioned on an interval. Four observe options record them.

| Option | Carrier | Meaning |
| --- | --- | --- |
| `cens` | `Int` | Each row's status: $-1$ left, $0$ exact, $1$ right, $2$ interval. |
| `cens_upper` | `Real` | Each row's second endpoint, read on interval rows only. |
| `trunc_lower` | `Real` | The inclusive lower bound of the response law. |
| `trunc_upper` | `Real` | The inclusive upper bound of the response law. |

<!-- compile: qiec -->
```qvr
object Row : FinSet 4

object Values : Real 1

program censored(y : Real[Fin Row], c : Int[Fin Row], u : Real[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=2.0)
    observe y : Row <- Normal(loc=mu, scale=1.0) [cens=c, cens_upper=u, trunc_lower=-1.0, trunc_upper=2.0]
    return mu

export censored
```

For a response law with distribution $F$, row $i$ with observed value $y_i$ and status $c_i$
contributes

$$
\ell_i =
\begin{cases}
\log p(y_i) & c_i = 0, \\
\log P(Y \le y_i) & c_i = -1, \\
\log P(Y > y_i) & c_i = 1, \\
\log P(y_i < Y \le u_i) & c_i = 2,
\end{cases}
$$

where $u_i$ is the row's `cens_upper`. With `trunc_lower` $= l$ or `trunc_upper` $= h$, every
probability and density is the truncated law's: each $\ell_i$ subtracts
$\log P(l \le Y \le h)$, and the intervals are intersected with $[l, h]$. An omitted bound is
infinite, and `cens_upper` without `cens` is refused.

Each option takes a runtime value name or a numeric literal. A literal status must be one of the
four codes, a literal endpoint may be infinite but not NaN, and a name the program does not declare
becomes a data input: `Int` for `cens` and `Real` for the endpoints, over the observation's batch
axes. A status outside the four codes in the data fails the run. The options apply to scalar
response events, and an observation of a vector-valued law with any of them is refused.

The probabilities are interval masses of the response law. A
[pushforward](pushforwards.md#recorded-events-and-restrictions) takes recorded events too: its
interval mass is the base law's mass on the interval's preimage. The reference machine and the
compiled runtime both score recorded events. All eleven external transpilation targets refuse
them with `recorded-event-observe`.

## Open input extents

When no declared object fixes the length of a tensor input, elaboration adds a static `Nat` binder,
and an invocation reads the extent from the data:

<!-- compile: qiec -->
```qvr
object Draw : FinSet 1

object Values : Real 1

program simplex : Draw -> Values
    let probs <- sample Dirichlet(concentration=alpha)
    return sum(probs * probs)

export simplex
```

Here `alpha` is a tensor input, and its leading extent becomes a static parameter of the entry. A
program call passes an extent it can infer from the argument. A direct computation call may state
one with an integer static argument, as in `simplex[3](alpha)`, when the elaborated entry exposes
that binder.

## Calling computations and programs

A program binds the result of a `define` computation with `<-`:

<!-- compile: qiec -->
```qvr
define standardize(x : Real[Fin 8], location : Real, scale : Real) : Real[Fin 8] !{} =
    let z_score = v -> (v - location) / scale
    return map(x, z_score)

object Row : FinSet 8

object Values : Real 1

program standardized : Row -> Values
    let location <- sample Normal(loc=0.0, scale=1.0)
    let scale <- sample HalfNormal(scale=1.0)
    let z <- standardize(x, location, scale)
    observe y : Row <- Normal(loc=z, scale=1.0)
    return y

export standardized
```

The data input `x` takes the type of the parameter it is passed to, a column of eight covariates,
one per `Row`, and `map` standardizes each. The callee's residual effects join the program's row.

A computation keeps the parameter types it declares, and a call does not map a computation with a
scalar parameter over the entries of a tensor. A plated value passed to a scalar parameter is a type
error located at the call. A datum with more axes than the parameter it fills is refused on both
runtimes, located at the call that fixes its type. Declare the parameter as a tensor and `map` over
it inside the computation, as `standardize` does.

A program may draw from another program once with `let x <- program sub(...)`, or destructure a
pair with `let (a, b) <- program sub(...)`. The caller's binding prefixes the names of the callee's
sites. For instance, a site `z` in the program bound to `x` is `x$z` on the reference machine and
`x__z` in rendered targets.

With `let xs : A <- program sub(...)`, each position of `A` gets an independent run of `sub`
given the same arguments. Suppose `sub` draws two waiting times at a site `t` and returns the
smaller of the two. If `A` has three elements, `t` now holds three pairs of waiting times, and
`xs` holds three minima. The run axis precedes the axes of each site. An observation in `sub`
contributes once per run, so the log joint is the sum of the three runs' log joints.

A call with an empty effect row (`!{}`) can compute each minimum from its own pair. A call that
reads only shared values runs once. A call that reads a draw runs at each position of a single
run axis. QVR names the offending step if it cannot plate the program, for instance if a call
itself draws a sample. To call a program separately at each index, one can also write
`let xs <- traverse(for i : Fin 100. i, i -> sub(...))`. This traverses the indices without
collecting the draws at a single plated site.

A call or draw binds the callee's input labels explicitly after its arguments.
The labels include free host inputs such as `group_idx` or a scale, and the labels
from programs the callee calls or draws from and scans it applies. In
`let y <- sub(a)`, declared parameters beyond the positional arguments also
become input labels. In the bracket block, bind each label to a name in the
caller's scope or a number, as in an apply step for a scan.

<!-- compile: qiec -->
```qvr
object Row : FinSet 4
object Group : FinSet 2
object Val : Real 1

program part(tau : Real) : Row -> Val
    let effect : Group <- sample Normal(loc=0.0, scale=tau)
    let row_effect = effect[group_idx] * scale
    return row_effect

program caller : Row -> Val
    let gain <- sample Normal(loc=1.0, scale=0.1)
    let a <- program part(0.7) [group_idx = g, scale = gain]
    observe y : Row <- Normal(loc=a, scale=1.0)
    return y
```

A bare label is a pun, so `[group_idx]` is `[group_idx = group_idx]`, and the right side of a
binding resolves as any name of the caller does: its binding before the step, else a data input of
the caller under that name (here `g`). An input label the step leaves unbound is refused at check
time with the label and the step's line, even when the caller binds a name of the same spelling, and
so is a binding of a name the program does not read, takes as a parameter, or binds itself. Since
the binding names a binding of the caller where that binding is in scope, renaming it consistently
keeps every content hash, and binding a label to another name changes them. A call inside a
computation body passes every parameter as an argument and takes no bracket block.

### Which calls are fit

The compiled runtime fits a program (`trace`, `log_joint` and its gradients, SVI, MCMC) by running
a fixed chain of steps, so it fits a call exactly when the callee's body can be stated as such a
chain at the call. These calls are lowered, and the program then compiles to a
[`MonadicProgram`][quivers.continuous.MonadicProgram] whose values agree with the reference
machine's:

| Call | Lowered to |
| --- | --- |
| a pure callee: no effect, no static arguments, pure bindings ending in a return | `let` steps, the callee's bindings under fresh names |
| a pure callee that calls other pure computations | the same, with each nested call inlined in turn |
| a pure callee whose body branches with `if c then e1 else e2` between pure branches | `select(c, e1, e2)`, which evaluates both branches, so a branch undefined where it is not selected (a `log` of a negative number) gives a NaN gradient |
| a callee that takes apart with `case` a constructor or an element of a positional sum whose tag is known at the call: one a `let` of the program binds, an earlier call returns, the call's argument builds, or the callee builds | the branch at that tag, its fields read as the value's |
| a callee that installs authored handlers, with or without [parameters](effects-and-handlers.md#handler-parameters), that can be [discharged](effects-and-handlers.md#discharged-handlers) | the callee's steps with each request replaced by its clause's answer |
| the same with a grade `0` clause reached under an `if` between pure branches | `select` between the clause's answer and the rest of the computation |
| the same with a grade `omega` clause that resumes once per entry of a tensor of statically known extent | the tensor of the answers, whose `logsumexp` is the marginal over the entries |
| a callee whose only requests are the program's `Random.sample` and `Score.add` | the callee's steps in place, as a draw from a program runs: the site `label` it draws becomes `y$label` under the binder `y`, and each score becomes a score step |
| `let ys <- traverse(xs, x -> f(x, ...))` with a pure `f` | a comprehension over the items of `xs` |
| the same with an `f` that draws | one draw over a plate per site of `f`, named `ys$label`, over the object that `xs` runs along |

Each run of a traversed callee reads only its own item and names bound before the `traverse`, so
the runs are independent and the draw over the plate is exact. A recurrence, in which a step reads the
previous one, is written with [`scan`](#scans).

A callee that returns a product, `let p <- f(x)`, is read by component, as `p[0]` and `p[1]`.

The transpile planner shares this analysis of pure calls, so every target inlines nested pure calls,
reads the discharged callee, and states a conditional between pure branches in its own form of
`select`. A callee that draws is
still called through each dynamic target's runtime, where its site keeps its label as on the
reference machine: a site `noise` reached once is `noise`, and reached repeatedly, by a `traverse`
or by two calls, is `noise@0`, `noise@1`, and so on in run order.

When a well-typed call cannot be expressed as a chain of steps, the program becomes a
[`CheckedProgram`][quivers.effects.checked_program.CheckedProgram] and runs on tensors on the
reference machine. This includes recursive calls, a `case` on a tag chosen at run time, as of a
parameter of the program, and handlers that remain in the computation. A draw `let y <- program sub(...)` inlines `sub`'s body with its calls lowered
as they are when `sub` is compiled. When one of them has no chain of steps, the drawing program
becomes a `CheckedProgram` too, keeping the reason located at the call in `sub`. Such a program loads, runs, and passes `qvr check`, which prints a `note[checked-program]` at the call it could not lower with the reason; the reason is also the program's [`refusal`][quivers.effects.checked_program.CheckedProgram.refusal]. A program that scans a program cell which runs as a `CheckedProgram` becomes one too, with the cell's reason, since the scan has no chain of steps to run at each position. MCMC and SVI read site types and addresses from a trace and use the
program's differentiable log joint. A call scores or draws its runs in one pass when the runs
follow the same control flow and the active handlers permit it. The program reports the number
of passes and the reason for separate runs. A sampling run that reaches a different set of sites
from its trace raises an error.

When the program declares a generative law for an observation, predictive sampling draws from
that law and prior sampling omits the observation. Tempered inference reads the prior and
observation contributions separately. A score without a generative law is refused by prior and
predictive sampling. Draw from a program with `let y <- program sub(...)`.

Dynamic transpile targets emit every reachable call. The static targets state an inlined call as
deterministic statements, Stan also accepts a callee that is a closed, monomorphic scalar
computation with no effects as a user-defined function, and BUGS and JAGS refuse a call they cannot
inline ([transpilation](execution-and-tooling.md#transpilation)). No target has an expression for a
value of a declared family that a `let` of the program binds, so each refuses such a program at the
`let`; build the value in the computation that takes it apart.

## Exact marginalization

`marginalize` sums a finite latent variable out of the weight of the steps it scopes, by evaluating
each of its values [@pyroEnumeration; @stanFiniteMixtures]:

<!-- compile: qiec -->
```qvr
object Item : FinSet 3
object Row : FinSet 6
object Component : FinSet 2

object Values : Real 1

program mixture(x : Real[Fin Item]) : Row -> Values
    let probs <- sample Dirichlet(concentration=2.0) [over=Component]
    let mean : Component <- sample Normal(loc=0.0, scale=3.0)
    marginalize z : Component <- Categorical(probs=probs) [over=Item, reduction=logsumexp]
        let center = mean[z] + x
        observe y : Row <- Normal(loc=center, scale=1.0) [via=item_idx]
    return mean

export mixture
```

`over=Item` requests one latent assignment per item, and `via=item_idx` is the index map from the
observation rows to items. For an item $g$ with rows $\iota^{-1}(g)$, the block adds

$$
\log \sum_{k} \pi_k \prod_{n \in \iota^{-1}(g)} \mathcal{N}(y_n; \mu_k + x_g, 1)
$$

to the log joint, where $\iota$ is the index map, $\pi$ is `probs`, $\mu$ is `mean`, and
$\mathcal{N}(y; m, s)$ is the Normal density at $y$ with mean $m$ and standard deviation $s$. The
rows of one item thus share one assignment, and their likelihoods are multiplied before the sum over
components ([grouped marginalization](../../guides/programs-hierarchical.md)). For product groups,
write `[over=[School, Subject]]` and `[via=[school_idx, subject_idx]]`. The product is flattened in
row-major order, the last factor varying fastest.

The latent's values are component codes, but the latent itself is indexed by
the grouping object. Here `z` has three entries, one per `Item`, each
selecting one of two `Component` values. The `let` combines `mean[z]` with
the item-indexed covariate `x`, so `center` is also indexed by `Item`.
An observation with `[via=item_idx]` gathers `center` at each row's item
before scoring that row. For instance, the map
`item_idx = [2, 0, 2, 1, 0, 1]` uses centers
`[center[2], center[0], center[2], center[1], center[0], center[1]]`.
Each observation uses its own map. An observation plated over the grouping
object itself, `observe y : Item <- ...`, needs no `via`: each row is its
own item, so the map is the identity. For `[over=[School, Subject]]` the
plate is written `School * Subject`, or is an object declared as that
product, and its rows are read in the same row-major order.

`Row`, `Item`, and `Component` remain distinct even if two have the same
number of elements. An observation plated over `Row` without `via` is
refused even when `Row` has as many elements as `Item`, and so is one
plated over `Subject * School` in a block over `[School, Subject]`. A `let`
that combines unrelated row-indexed and item-indexed values requires an
explicit index map. The `via` option applies
at its observation; it does not implicitly reindex other expressions in the
block ([grouped semantics](../../semantics/programs.md#27-grouped-marginalize-with-multi-observe-fibration)).

The values of the latent are the elements of its declared index object, here the two elements of
`Component`, numbered from zero. Every target enumerates exactly those values, whatever form the
probability argument takes (a sampled simplex, a literal, or a `let`). A latent declared without an
index object takes its number of values from the width of its probability argument, and a target
refuses the block with `marginalize:unknown-cardinality:<family>` when neither fixes the number.
Inside the block the latent is [an element](#classes-are-elements) of the object, and `int(z)` is its
position in that range, so `real(int(z) + 1)` is 1 at the first value on every target.

A family with a fixed set of atoms has no values for the index object to name. In
`marginalize z : Row <- Bernoulli(probs=p)` the object indexes the latent, so there is one `z` per
element of `Row`, whether `p` is one number or one number per element. An observation over `Row`
reads its own element, and an observation over other rows names its index map with `via`.
Without the index object there is one `z` for the block.

When each observation or score contributes a weight for one element of `z`, QVR sums over the
possible values of each element separately. But suppose that two coins independently come up
heads with probability 0.25 and we observe a noisy count of heads. A single weight for that
count depends on both coins. QVR thus sums over their **joint** values. The two ways of getting
one head have total prior probability 0.375, and the weight for a count of one enters the sum
with that probability.

For `n` positions with `k` possibilities each, the joint sum visits $k^n$ configurations.
For instance, `marginalize z : Class <- Categorical(probs=w) [over=Place]` has one position per
`Place` and one possibility per `Class`. A joint block uses `logsumexp`, cannot sit inside
a grouped marginalization, and is refused at the block if the count exceeds 65,536.

The reductions are:

| Reduction | Aggregate over the latent's values |
| --- | --- |
| `logsumexp` | the log marginal likelihood, the default |
| `sum` | the arithmetic sum of the block's weights |
| `mean` | the arithmetic mean of the block's weights |

Under `logsumexp` a value of zero prior probability adds nothing to the marginal, and the block's
body is not run at it, so a body may be undefined off the support, as when it divides by a quantity
that is zero exactly where the prior is. `sum` and `mean` weight every value alike and run the body
at each.

A response of the block has a log likelihood per row when each row's latent belongs to that row
alone, and the joint log likelihood of the rows of one latent exists in every case
([units and row scores](../../semantics/programs.md#271-units-and-row-scores)). A run that is given no
value for the response draws the latent and then the response
([response laws](../../semantics/programs.md#272-laws-of-marginalized-responses)).

A nested grouped block retains a separate class axis for each enclosing
latent. An inner likelihood may depend on both an outer and an inner class,
including through chained `let` bindings; the inner reduction removes only
its own class axis. Two or three class sets may have different cardinalities.
Each observation's `via` map still gathers group-indexed values to that
observation's rows before their scores are aggregated.

The inner block returns one aggregate per group to the enclosing block,
which may hold several inner blocks and observations of its own.
Equal checked group extents align positionwise, even with distinct object
names. An inner product grouping can refine the enclosing grouping by
projection, but its likelihood parameters must satisfy the inner checked
shape. An outer-group vector does not implicitly become a tensor over the
inner product group; an incompatible use is refused
([nested grouped semantics](../../semantics/programs.md#27-grouped-marginalize-with-multi-observe-fibration)).
A `sample` inside a block that reads nothing the block binds is hoisted and
drawn once. A draw that depends on the summed latent is refused, because it
would change the finite sum the block states.

## Scans

`scan(cell)` in a morphism chain threads a state along a sequence and records one state per
position. It expands to a step program for one position and a recursive helper over the sequence's
open extent:

<!-- compile: qiec -->
```qvr
object Token : FinSet 10
object State : Real 4

morphism token_embedding : Token -> State ~ Normal
morphism cell : State * State -> State ~ Normal

define recurrent = token_embedding >> scan(cell)

program encode : Token -> State
    let hidden <- apply recurrent
    return hidden
```

The step program takes one position's entry and the previous state, draws the elements of the chain
before the scan at that entry, and applies the cell. The binding, here `hidden`, is the final
state, a value the run computes, not a site. Every scan runs its step as steps of the scanning
program, once per position, and the compiled runtime and the reference machine apply the same
rules to it.

A scan takes its options in any order, each at most once, as in
`scan(cell, init=h0, outputs=all, reverse=true)`:

| Option | Meaning |
| --- | --- |
| `init` | the initial state: zero by default, a learned input with `init=learned`, or with `init=h0` the input label `h0`, which the apply step running the scan binds |
| `outputs` | `last`, the default, binds the final state, and `all` binds the sequence of every state, one per position |
| `reverse` | `true` visits the positions from the last to the first |

With `init=h0`, the value the apply step binds to `h0` is the initial state. A binding of the
state's type is read as it is, and a scalar binding is the one entry of a state of width one; a
binding of another type is refused where the scan is written. Gradients reach the binding through
the first position.

With `outputs=all`, the checked elaboration types the binding `H[Fin <input>_extent]` for a
state of type `H`, so a state `Real[Fin d]` gives `Real[Fin <input>_extent, Fin d]`. Like the
final state, the sequence is a value, not a site.

With `reverse=true`, the state after position $t$ is computed from the entry at $t$ and the state
after position $t + 1$, the initial state stands before the last position, and the final state is
the one after position 0. The sequence of states is still laid out in input order, entry $t$ being
the state after reading position $t$, so a forward and a reversed sequence over one input pair up
position by position.

A sequence of states is what a later scan in the same chain runs over, so
`scan(lower, outputs=all) >> scan(upper)` stacks two recurrences. An element between them, as in
`scan(lower, outputs=all) >> proj >> scan(upper)`, runs at every position inside the second scan's
step. `fan` and `@` of branches that each end in a scan with `outputs=all` pair the sequences
position by position: the entry at a position joins the branches' entries end to end, as `fan` joins
two vectors, and both sequences must run over the same positions. Three chains are refused where the
draw is written: a scan over another scan's final state (`scan(a) >> scan(b)`), a morphism applied to
a whole sequence of states outside a scan (`scan(a, outputs=all) >> head`), and a `fan` that pairs a
sequence with one value.

### Input labels

A scan reads nothing of the program that applies it by spelling. Its input labels are the free data
names of its cells (the names a program cell reads without binding them, such as a transition matrix
`W` or a noise scale `q`) and the label its `init=` names. The apply step that runs the definition
binds every input label in a bracket block, each to a name of the applying program's scope or to a
number:

<!-- compile: qiec -->
```qvr
object In : Real 1
object Val : Real 1

program noisy_step(u_t, h_prev) : In * Val -> Val
    let m = W * h_prev + u_t
    let h <- sample Normal(loc=m, scale=q)
    return h

define run_all = scan(noisy_step, init=h0)

program run(weights : Real, start : Real) : In -> Val
    let h <- apply run_all [W = weights, q = 0.4, h0 = start]
    return h
```

A bare label is a pun, so `[W, h0]` is `[W = W, h0 = h0]`. The right side of a binding resolves as
any name of the applying program does: its binding before the step, else a data input of the program
under that name. A number is bound as a `let` before the step. Any other value is computed with a
`let` first. An input label the step leaves unbound is refused at check time with the label and the
step's line, and so is a binding no scan of the step reads, a label bound twice, and a bracket block
on a definition that runs no scan. Since the binding names a binding of the applying program where
that binding is in scope, renaming it consistently (the binding and the right side of the bracket
block) keeps every content hash, and binding a label to another name changes them.

`init=` stays on `scan(...)`, where it names an input label rather than a binding. A `define` is
written where no binding of an applying program is in scope, so a name there cannot refer to one,
while a label can: each application binds it lexically. Keeping the label on the scan also tells
apart the initial states of several scans of one definition, as in a `fan` of two recurrences, each
with an `init=` label of its own.

### Cells

A cell that is a stochastic morphism, `morphism cell : A * H -> H ~ Normal`, draws the next state at
every position, at one site named by the scan's binding, `hidden`, stacked over the positions. The
log joint is the log density of the whole trajectory,
$\sum_t \log p(h_t \mid x_t, h_{t-1})$. A cell that is a deterministic morphism contributes no site.
A cell may also be a program, whose steps run once per position under three rules.

1. **Scope.** A name that a program cell reads without binding it is an input label, and reads
   what the apply step binds it to: a sampled site, a `let`, or a program input of the applying
   program, read at that binding's type (a scalar, a plated vector, or a draw with a matrix value),
   or, for a name the program does not bind before the step, a data input of the program under
   that name, typed by the cell's uses (a table read as `M[i, j]` keeps its open extents). The
   applying program cannot bind such a data input afterwards. A name the cell binds itself is local
   to the cell and is not visible after the scan. Gradients flow through the bindings the cell
   reads.
2. **Sites.** Every site the step reaches is reached once per position, and is one stacked site
   under its label. Its value has the shape `(batch, T, ...)`: the occurrence axis follows the batch
   axis and lays the occurrences out in the order the scan visits the positions, so entry `[:, n]`
   is position $n$ from the left, and position $T - 1 - n$ for a reversed scan over $T$ positions. A
   trace records `s` at that shape, and a replay, a clamp, or a joint density addresses the site by
   its bare label; a value keyed `"s@n"` for a scanned site is refused. A `let` or `score` in a
   program cell appears in a trace as one stacked entry `name` of the same layout, and each
   position's `score` joins the log joint. The labels the
   expansion makes derive from the binding the source writes. A morphism cell's draw is the binding
   itself, the chain's elements before the scan draw at `"<binding>$x_in"` (and
   `"<binding>$x_in_chain_<k>"` for a longer prefix), and a scan inside a longer chain or a branch
   of `fan` or `@` is named `"<binding>$<intermediate>"`. These labels can be read in a trace and
   given as keys, but no source binding can be spelled with `$`, so they never collide with a source
   label. A program cell's own labels are the source's. Two sites of one program that would share a
   label, such as a program cell's site and the scanning program's or another scan's, are refused on
   both runtimes with one diagnostic at the scan.
3. **Observations.** An `observe y` in the cell observes one value per position. The scanning
   program takes the whole sequence as its observation input `y`, with the position axis first: the
   checked elaboration types it `A[Fin <input>_extent, Fin ...]` when one position's value is
   `A[...]`. The compiled runtime takes a batch of sequences with the position axis after the batch
   axis, `(batch, seq_len, ...)`. Entry `[:, t]` is the observation at position $t$, in a reversed
   scan as well, which reaches position $t$ after $T - 1 - t$ other visits. Giving a single
   occurrence as `y@n`, a sequence of the wrong length, or a value for the scan's final state is
   refused, and the scanning program cannot also bind `y`.

A value for a site reached once per position is the full sequence under `s`, of shape
`(batch, seq_len, ...)`, as declared by an `additional_latents` entry of
[`bayesian_lift_parameters`][quivers.inference.lifts.bayesian_lift_parameters].
Passing only the final state under `s` raises a shape error.

[`Program.run`][quivers.program.Program.run] replays the checked module one sequence at a time.
The `sites` entry for `s` has one leading occurrence axis and no batch axis. Entry $n$ is the
value at visit $n$, including when the scan visits the input sequence from right to left.

The log joint is the sum over positions of every site's log density, every observation's log
likelihood, and every score. For a state space model whose cell draws $s$ and observes $o$, it is
$\sum_t \bigl[\log p(s_t \mid u_t, s_{t-1}) + \log p(o_t \mid s_t)\bigr]$:

<!-- compile: qiec -->
```qvr
object Driver : Real 2
object State : Real 3
object Obs : Real 2

morphism transition : Driver * State -> State ~ Normal
morphism emission : State -> Obs ~ Normal

program step(u_t, s_prev) : Driver * State -> State
    let s <- sample transition(u_t, s_prev)
    observe o <- emission(s)
    return s

define run_all = scan(step)

program ssm : Driver -> State
    let h <- apply run_all
    return h

export ssm
```

`ssm.log_joint(u, {"s": s, "o": o})` scores a driver sequence `u` of shape `(batch, T, 2)` with
the $T$ latent states `s` of shape `(batch, T, 3)` and the observations `o` of shape
`(batch, T, 2)`.

A program composes with another through `let y <- program p(x)`, or runs at every position as the cell
of `scan(p)`. A program used in `>>`, `repeat`, `stack`, `fan`, or `@` is refused on both runtimes,
since the chain would treat it as a deterministic function of its input.

A stationary [autoregressive model](https://en.wikipedia.org/wiki/Autoregressive_model) of order
one, AR(1), for log volatility starts its trajectory from the chain's stationary distribution,
$\mathcal{N}\bigl(\mu, \sigma_h / \sqrt{1 - \phi^2}\bigr)$ for $|\phi| < 1$, rather than from zero:

<!-- compile: qiec -->
```qvr
object Val : Real 1

program sv_step(u_t, h_prev) : Val * Val -> Val
    let m = mu + phi * (h_prev - mu)
    let h <- sample Normal(loc=m, scale=sigma_h)
    let vol = exp(0.5 * h)
    observe r <- Normal(loc=0.0, scale=vol)
    return h

define run_all = scan(sv_step, init=h0)

program volatility : Val -> Val
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let phi <- sample Uniform(low=-1.0, high=1.0)
    let sigma_h <- sample HalfNormal(scale=0.5)
    let s0 = sigma_h / sqrt(1.0 - phi * phi)
    let h0 <- sample Normal(loc=mu, scale=s0)
    let last <- apply run_all [mu, phi, sigma_h, h0]
    return last

export volatility
```

A bidirectional tagger reads, at every position, the state of a forward scan and the state of a
reversed scan over the same input, then scores one tag per position with a third scan:

<!-- compile: qiec -->
```qvr
object In : Real 1
object State : Real 1
object Pair : Real 2

program forward_cell(x_t, h_prev) : In * State -> State
    let m_f = 0.8 * h_prev + x_t
    let f <- sample Normal(loc=m_f, scale=0.5)
    return f

program backward_cell(x_t, h_prev) : In * State -> State
    let m_g = 0.6 * h_prev - x_t
    let g <- sample Normal(loc=m_g, scale=0.7)
    return g

program tag_cell(p_t, s_prev) : Pair * State -> State
    let m_s = p_t[0] - p_t[1] + 0.3 * s_prev
    let s <- sample Normal(loc=m_s, scale=0.6)
    observe y <- Normal(loc=s, scale=0.3)
    return s

define both = fan(scan(forward_cell, outputs=all), scan(backward_cell, outputs=all, reverse=true))
define tagger = both >> scan(tag_cell, outputs=all)

program bidirectional : In -> State
    let tags <- apply tagger
    return tags

export bidirectional
```

With $\mathcal{N}(y; m, s)$ the Normal density at $y$ with mean $m$ and standard deviation $s$, and
with the initial states $f_{-1} = g_T = s_{-1} = 0$, its log joint over $T$ positions is

$$
\sum_{t=0}^{T-1} \Bigl[
\log \mathcal{N}(f_t; 0.8 f_{t-1} + x_t, 0.5)
+ \log \mathcal{N}(g_t; 0.6 g_{t+1} - x_t, 0.7)
+ \log \mathcal{N}(s_t; f_t - g_t + 0.3 s_{t-1}, 0.6)
+ \log \mathcal{N}(y_t; s_t, 0.3)
\Bigr],
$$

where $f_t$ is the forward state at entry `[:, t]` of the stacked site `f`, $g_t$ the backward state
at entry `[:, T-1-t]` of `g`, and $s_t$ the tag state at entry `[:, t]` of `s`. The program returns the tag states in input order.

Every transpile target refuses a scan with `scan:no-lowering:<cell>`, because the open extent of the
sequence is not a declared object. A scan with `outputs=all` or `reverse=true` is refused under the
same code.

### Marginalized chains

A scan's state may be a latent that the cell marginalizes and returns. Returning the latent of a
`marginalize` block carries it to the next position, so its integral extends over the rest of the
chain: the scan integrates out every path of states. How it does so is declared by the transition
family, not by the program. A [`DistributionFamily`][quivers.qiec.families.DistributionFamily]
declares a `chain_messages` algebra, the form of the message the chain passes from one position to
the next, and the chain runs that algebra's recursion:

| Algebra | Families | Message | Recursion | Model |
| --- | --- | --- | --- | --- |
| [`FiniteMessages`][quivers.qiec.chain_messages.FiniteMessages] | `Categorical` | log weights over a `FinSet` | forward algorithm | [hidden Markov model](https://en.wikipedia.org/wiki/Hidden_Markov_model) [@rabiner1989hmm] |
| [`GaussianMessages`][quivers.qiec.chain_messages.GaussianMessages] | `Normal`, `MultivariateNormal` | a mean and covariance over a `Real` object | Kalman filter | [linear-Gaussian state-space model](../../examples/linear-gaussian-ssm.md) [@kalman1960filtering] |

A family whose algebra is not declared is refused with `scan:marginal:family:<cell>`, whatever its
name, and a family that declares one is admitted on the same terms as these.

#### Finite messages

<!-- compile: qiec -->
```qvr
object State : FinSet 2
object Symbol : FinSet 4
object StartProbs : Real 2

program hmm_step(symbol, z_prev) : Symbol * State -> State
    marginalize z : State <- Categorical(probs=transition[z_prev])
        observe symbol <- Categorical(probs=emission[z])
    return z

define chain = scan(hmm_step, init=start)

program hmm : Symbol -> StartProbs
    let start <- sample Dirichlet(concentration=1.0) [over=State]
    let transition : State <- sample Dirichlet(concentration=1.0) [over=State, iid_over=State]
    let emission : State <- sample Dirichlet(concentration=1.0) [over=Symbol, iid_over=State]
    let path <- apply chain [transition, emission, start]
    return start

export hmm
```

Write $z_0$ for the state before the first position, $z_t$ for the state at position $t$ of
$t = 1, \dots, T$, and $o_t$ for the observations of the block at position $t$. The chain is
$z_0 \sim \mathrm{Categorical}(\pi)$ with $\pi$ the `init` vector (`start`), and
$z_t \mid z_{t-1} \sim \mathrm{Categorical}(A_{z_{t-1}})$ with $A$ the `transition` table. Its log
marginal likelihood is computed by the
[forward algorithm](https://en.wikipedia.org/wiki/Forward_algorithm) in log space, in
$O(T K^2)$ time for $K$ states:

$$
\begin{aligned}
\tilde\alpha_0(i) &= \log \pi_i, \\
\ell_t(j) &= \log \sum_i \exp\bigl(\tilde\alpha_{t-1}(i) + \log A_{ij}\bigr) + \log p(o_t \mid z_t = j), \\
e_t &= \log \sum_j \exp \ell_t(j), \\
\tilde\alpha_t(j) &= \ell_t(j) - e_t,
\end{aligned}
$$

and the chain adds $\sum_{t=1}^{T} e_t = \log p(o_1, \dots, o_T)$ to the joint, under the name its
`sample` step binds (`path` above). Both runtimes compute it: the compiled runtime as one score per
run, and the reference machine by running the cell's elaborated program with its block enumerated
under a handler that keeps one weight per state. Gradients reach every parameter the cell reads.

1. **The cell.** `program cell(x_t, z_prev) : X * S -> S` consists of `let` steps (which may read
   the entry, the previous state, and the cell's input labels), then one
   `marginalize z : S <- Categorical(...)` with `probs=` or `logits=` and the default
   `reduction=logsumexp`, then `return z`. `S` is a declared `FinSet` or a static binder of the
   cell, as in `program cell[S : Nat](x_t, z_prev) : X * S -> S`; over a binder, the number of
   states is the length of the first state's distribution, which the scanning program gives at
   any extent, its own static binder included. A finite entry object `X`, a declared `FinSet` or
   a static binder of the cell, makes the entry an [element](#classes-are-elements) of `X`: a table the cell reads by it,
   as `logits[k, z_prev]` in `program cell[X : Nat, S : Nat](k, z_prev) : X * S -> S`, is read over
   `X` at that axis, and the previous state reads its axis over `S`. The tables the scanning
   program passes then fix a binder `X`, as the first state's distribution fixes `S`, and a table
   passed at an extent that differs from the one the cell reads it at is refused at the apply step,
   naming the table, the entry, and its object. The scanning program's own domain names the entries it
   passes, so it is declared at the same object: `program run[X : Nat](...) : X -> Out` for the cell
   above. A binder `X` that no table
   the cell reads by the entry fixes is refused, as any static binder the scanning program does
   not fix is. The block holds `let` steps, observations of one
   value per position, and `score` steps. An observation named after the entry, as
   `observe symbol` above, scores the entry itself. Any other name `y` is one observation per position, which the scanning program takes as
   the sequence `y`, laid out as for any scan. An observation draws from any family whose
   arguments are given at one state, a [declared family](declared-distributions.md) included: with
   `distribution Evidence(state : Int) : Real[Fin 2]`, the block may hold
   `observe row <- Evidence(state=z)`, and $\log p(o_t \mid z_t = j)$ is its `log_density` at
   `state = j`. A score's value at $z_t = j$ is added to $\log p(o_t \mid z_t = j)$ in
   $\ell_t(j)$, as an observation's log density is, so `let picked = row[z]` and
   `score e = log(picked)` weigh state $j$ by the entry's $j$-th likelihood.
2. **The first state.** `init=p` names an input label, which the apply step binds to a probability
   vector over `S` that the program binds before the step; its length is the number of states. It is the distribution of $z_0$, which
   emits nothing, and a vector with zeros starts the chain among the other states. A chain without
   `init=` is refused with `scan:marginal:init:<cell>`.
3. **Order.** `reverse=true` visits the positions from the last to the first, so the chain runs
   right to left, and the observations are still read in input order.
4. **The binding.** The states are summed out, so the name the `sample` step binds holds no state,
   and reading it later or returning it is refused with `scan:marginal:read:<name>`. A trace records
   it as the chain's log marginal likelihood, one value per run, and records no site per position.

#### Gaussian messages

A transition family declaring [`GaussianMessages`][quivers.qiec.chain_messages.GaussianMessages]
names its location parameter and the spreads it accepts, each with its form: `Normal` takes `loc`
and `scale`; `MultivariateNormal` takes `loc` and one of `covariance_matrix`, `precision_matrix`,
and `scale_tril`. The state is a declared `Real` object of dimension $d$. The entry reads tables as a
finite chain's does: over a static binder of the cell, as in
`program cell[Step : Nat](k, s_prev) : Step * State -> State` reading `drift[k]`, the tables the
scanning program passes fix the binder.

<!-- compile: qiec -->
```qvr
object Tick : Real 1
object State : Real 2
object Obs : Real 2

program lgssm_step(o, s_prev) : Obs * State -> State
    let center = matmul(transition, s_prev) + shift
    marginalize s : State <- MultivariateNormal(loc=center, scale_tril=noise)
        let reading = matmul(loading, s) + level
        observe o <- MultivariateNormal(loc=reading, scale_tril=readout)
    return s

define chain = scan(lgssm_step, init=s0)

program lgssm(transition : Real[Fin 2, Fin 2], shift : Real[Fin 2], noise : Real[Fin 2, Fin 2], loading : Real[Fin 2, Fin 2], level : Real[Fin 2], readout : Real[Fin 2, Fin 2], s0 : Real[Fin 2]) : Obs -> Tick
    let path <- apply chain [transition, shift, noise, loading, level, readout, s0]
    let w <- sample Normal(loc=0.0, scale=1.0)
    return w

export lgssm
```

The chain is
$z_t \mid z_{t-1} \sim \mathcal{N}(F_t z_{t-1} + c_t, Q_t)$ and, for each observation $k$ of the
block, $o_{t,k} \mid z_t \sim \mathcal{N}(H_{t,k} z_t + d_{t,k}, R_{t,k})$. The compiler does not ask
for $F_t$, $c_t$, $H_{t,k}$, or $d_{t,k}$: it reads them from the cell, whose locations it checks are
affine in the state, by evaluating each location at the state $0$ and at the $d$ unit vectors. The
first message is the point $z_0$ given by `init=` (the zero vector without it), so
$m_0 = z_0$ and $P_0 = 0$; a stationary or diffuse start is written as a first transition whose
spread differs, read from the entry. The [Kalman filter](https://doi.org/10.1115/1.3662552)
[@kalman1960filtering] then computes, for $t = 1, \dots, T$,

$$
\begin{aligned}
m_{t}^{-} &= F_t m_{t-1} + c_t, & P_{t}^{-} &= F_t P_{t-1} F_t^\top + Q_t, \\
S_t &= H_t P_t^{-} H_t^\top + R_t, & r_t &= o_t - H_t m_t^{-} - d_t, \\
K_t &= P_t^{-} H_t^\top S_t^{-1}, & e_t &= \log \mathcal{N}(r_t; 0, S_t), \\
m_t &= m_t^{-} + K_t r_t, & P_t &= (I - K_t H_t) P_t^{-} (I - K_t H_t)^\top + K_t R_t K_t^\top,
\end{aligned}
$$

one update per observation of the block, in order, and adds $\sum_t e_t = \log p(o_1, \dots, o_T)$
to the joint. $S_t$ is factored by Cholesky, $e_t$ is computed from the whitened residual, and the
covariance update is the Joseph form, which stays symmetric positive semidefinite under rounding.
Each step takes $O(d^3 + d^2 k + k^3)$ time.

1. **Linearity.** The transition's location is affine in the previous state; each observation's
   location is affine in the next state and reads no previous state; spreads and weights read no
   state. The affine forms are sums, differences, scalings, `matmul`s, and calls of learned
   functions that are affine maps. Anything else is refused with `scan:marginal:affine:<cell>`,
   which names the subexpression that is not affine.
2. **Parameters.** Each draw gives the location and exactly one declared spread, each a name, an
   indexed name, or a number; a nested family or list is bound with a `let` first, and anything else
   is refused with `scan:marginal:parameters:<cell>`. Every observation's family declares Gaussian
   messages, so conditioning keeps the message Gaussian.
3. **Time variation.** A coefficient that reads the entry or an observed sequence is re-read at each
   position, so time-varying $F_t$, $Q_t$, $H_t$, and $R_t$ are written as values indexed by the
   entry.
4. **Missing and tempered observations.** An observation with `[weights=w]` contributes
   $p(o_t \mid z_t)^{w_t}$. A weight of $0$ is a missing observation: its update is skipped, its
   $R_t$ is never factored, and it adds nothing. A weight of $1$ is an ordinary observation, so an
   exact observation ($R_t$ singular) is admitted. Any other weight scales the noise to $R_t / w_t$
   and adds
   $\kappa(w_t) = \tfrac12 \log\lvert 2\pi R_t / w_t\rvert - \tfrac{w_t}{2} \log\lvert 2\pi R_t\rvert$
   to $e_t$, so that the tempered density is exact; it needs $R_t$ positive definite.

A covariance that is not positive definite raises
[`SingularSystem`][quivers.qiec.tensor_kernels.SingularSystem]. The tensor kernels the filter is made
of, `kalman_predict`, `kalman_update`, their square-root forms `kalman_predict_factor` and
`kalman_update_factor`, and `rts_step`, are also builtins of QVR, from which
[`std.statespace`](../stdlib/statespace.qvr.md) writes the filter, the smoother, and the
square-root and time-varying log likelihoods as QVR functions.

#### Simulation

An observed sequence other than the entry is a site of the run. Given as data, it is scored by the
chain. Not given, as in an ancestral run, a predictive draw, or
[`trace`][quivers.inference.trace] without it, it is drawn from the chain, given the entry and every
other observed sequence the run binds. The states are drawn jointly from their posterior given those
responses by forward filtering and backward sampling
[@carter1994gibbs; @fruhwirth1994data], and the sequence is then drawn at each position from its
observation given the drawn state. With finite messages the backward pass draws

$$
z_T \sim \tilde\alpha_T, \qquad
\Pr(z_t = i \mid z_{t+1} = j) \propto \exp\bigl(\tilde\alpha_t(i) + \log A_{ij} + \log p(o_{t+1} \mid z_{t+1} = j, z_t = i)\bigr),
$$

and with Gaussian messages it draws $s_T \sim \mathcal{N}(m_T, P_T)$ and

$$
s_t \mid s_{t+1} \sim \mathcal{N}\bigl(m_t + J_t (s_{t+1} - m_{t+1}^{-}),\ P_t - J_t P_{t+1}^{-} J_t^\top\bigr),
\qquad J_t = P_t F_{t+1}^\top \bigl(P_{t+1}^{-}\bigr)^{+},
$$

where the filtered messages condition on the bound responses alone. A drawn sequence is scored by
the chain like data, so the joint of a simulated run is the density of what it drew. The positions of
a sequence share the chain's states, so the sequence has no law per position: asking for one, as a
per-row predictive mean does, raises
[`ChainLawRefused`][quivers.continuous.chain_draws.ChainLawRefused] with
`scan:marginal:law:<cell>`. A cell reads an observed name only by observing it: no value of the cell
can name the sequence, since the scanning program cannot bind it, so every sequence the chain draws
is a draw given the states. Drawing a sequence alone, apart from its chain, is refused with
`scan:marginal:draw:<cell>`.

#### Refusals

Forms outside a declared algebra are refused where they are written, on both runtimes, with
`scan:marginal:<reason>:<cell>`, as one diagnostic located at the refused step:

| `<reason>` | Refused form |
| --- | --- |
| `state` | a cell of another type |
| `step` | a step other than a `let` before the block, other than a `let`, an observation, or a `score` inside it, or any step after it |
| `score` | a `score` in a chain with Gaussian messages: one that reads a state multiplies the message by a factor outside the Gaussian family, so the filter has no closed form, and one that reads no state weighs its position alone, which the scanning program scores outside the chain |
| `family` | a transition family that declares no message algebra, or a Gaussian chain's observation from a family that declares no Gaussian messages |
| `affine` | a Gaussian location not affine in the state it reads, or a Gaussian spread or weight that reads a state |
| `parameters` | a Gaussian draw that does not give its location and exactly one spread, or gives one in a nested form |
| `init` | a chain with finite messages and no `init=` |
| `grouped` | a grouped block |
| `reduction` | a reduction other than `logsumexp` |
| `observation` | an observation in a plate, grouped by an index map, or destructured |
| `chain` | a chain composed with other elements |
| `observe` | a chain observed rather than sampled |
| `scope` | a chain inside a `marginalize` block |
| `outputs` | a chain asked for every state with `outputs=all` |
| `entry` | a draw or call of the cell other than as a scan's cell |

The compiled runtime scores a chain as one
[unit](../../semantics/programs.md#271-units-and-row-scores), so its positions have no log likelihoods
of their own.

Every transpile target refuses a marginalized chain with `scan:marginal:no-lowering:<cell>`.

## Network kernels

A morphism with `[param_source=mlp(...)]` elaborates the weights and biases of its affine layers as
typed program inputs, applies them under `tanh`, and then builds the distribution family. An
embedding morphism with `[role=embed]` uses a table of centers and log scales. Plates apply these
kernels row by row, and a composite morphism expands to one checked site per stochastic factor.

The reference machine runs these kernels with the compiled PyTorch attachments. Every transpile
target refuses an MLP parameter source inside a model, because its weights are neither model sites
nor data, and the [support matrix](../../transpile-support.md) reports it as `param-source:mlp`.

## Learned functions

A morphism declared `[role=function]` is a learned deterministic map between continuous spaces. A
program calls it in a `let` or `score` expression with one argument per factor of its domain, each
a `Real` for a factor of width one or a `Real[Fin width]`. A data input passed straight to it
has the factor's type. The call elaborates to the function's network: for each hidden layer $k$, an
affine map with weight `f_param_layer<k>_weight` and bias `f_param_layer<k>_bias` under the declared
activation, then the output layer `f_param_weight` and `f_param_bias` under the declared output
nonlinearity. The weights and biases are typed program inputs with the roles `weight` and `bias`,
as a network kernel's are, so the reference machine runs the call with the compiled program's
weights given as data. The value is `Real` for a codomain of width one and
`Real[Fin width]` otherwise, and it is bound before the expression that reads it.

<!-- compile: qiec -->
```qvr
object Feature : Real 2
object Score : Real 1

morphism proj : Feature * Feature -> Score [role=function, param_source=mlp(4), output=tanh]

program p : Feature -> Score
    let a <- sample Normal(loc=0.0, scale=1.0) [over=Feature]
    let b <- sample Normal(loc=0.0, scale=1.0) [over=Feature]
    let z = 2.0 * proj(a, b) + 1.0
    observe y <- Normal(loc=z, scale=0.5)
    return z
```

A function contributes no site. A `sample` or `observe` that draws from one is refused, as are a
call inside a `factor` or lambda body (bind the call in a `let` of its own) and a call whose
arguments miss a factor of its domain. As a scan's cell, or as a link of a chain, a function is
applied, not drawn from.

Every transpile target refuses a function with weights under `param-source:linear` or
`param-source:mlp`, because the weights are neither sites nor data a target is given. A function
with `param_source=identity` has no weights, being its output nonlinearity applied to its argument,
and every target renders it.

## Sequence functions

A learned function declared with `param_source=self_attention` or `param_source=positions(N)` reads
a whole sequence. A program calls it in a `let` with one argument, a table `Real[Fin T, Fin d]`
whose row width $d$ is the width of its domain and whose length $T$ is any extent, open or fixed. A
data input passed straight to it is a table `Real[Fin <name>_extent, Fin d]`. The value is the
table `Real[Fin T, Fin m]` for a codomain of width $m$.

<!-- compile: qiec -->
```qvr
object Model : Real 8

morphism attn : Model -> Model [role=function, param_source=self_attention, heads=2, causal=true]
morphism positions : Model -> Model [role=function, param_source=positions(32)]
```

Self-attention [@vaswani2017attention] with $h$ heads, each of width $e = m / h$, elaborates to
comprehensions over the $T$ positions. For an input table $x$ with rows $x_i \in \mathbb{R}^d$:

1. The query, key, and value tables apply one affine map to each row, $q_i = W_q x_i + b_q$, and
   likewise $k_i$ and $v_i$, with weights `attn_param_query_weight` of shape $(m, d)$ and bias
   `attn_param_query_bias` of shape $(m)$, and the same for `key` and `value`.
2. For head $g$ and positions $i$ and $j$, the score is
   $s^{(g)}_{ij} = \frac{1}{\sqrt{e}} \sum_{u=0}^{e-1} q_{i, ge+u}\, k_{j, ge+u}$, and the weights
   $a^{(g)}_{ij}$ are the softmax of $s^{(g)}_{i \cdot}$ over $j$. Under `causal=true`, the softmax
   runs over $j \le i$ only, and $a^{(g)}_{ij} = 0$ for $j > i$. It is computed as
   $\exp\bigl(s^{(g)}_{ij} - \max_{j' \le i} s^{(g)}_{ij'}\bigr)$ for $j \le i$, normalized to sum
   to one.
3. The context joins the heads' weighted values end to end,
   $c_{i, c'} = \sum_j a^{(\lfloor c'/e \rfloor)}_{ij}\, v_{j, c'}$ for each column $c'$.
4. The output is the projection $W_o c_i + b_o$ at every position, with $W_o$ the weight
   `attn_param_weight` of shape $(m, m)$ and $b_o$ the bias `attn_param_bias`.

A position table elaborates to $x_{ik} + P_{ik}$, with $P$ the table
`positions_param_positions` of shape $(N, d)$, a program input of role `weight`. A sequence longer
than $N$ is refused when it is read. The weights are typed program inputs, so the reference machine
runs a call with the compiled program's weights given as data, and the compiled runtime holds the
network as the submodule `_function_<f>` (with parameters `source.query`, `source.key`,
`source.value`, `source.output`, or `source.table`). Each call is bound as `<f>__call<n>`.

A sequence function contributes no site. These uses are refused: drawing from one, a call whose
argument is not one table of rows of width $d$ (a single vector, for instance), a call inside a
`factor` or lambda body, and a sequence function composed in a chain or used as a scan's cell, which
would apply its morphism one position at a time (`chain:sequence-function:<f>`, where the chain is
drawn). The options `heads`, a positive divisor of $m$, and `causal`, `true` or `false` and
required, belong to `self_attention`. The options `output`, `activation`, and `weights=latent` are
refused for both kinds of network.

Every transpile target refuses a sequence function with `param-source:self_attention` or
`param-source:positions`, because its weights are neither sites nor data a target is given.

## Latent network weights

A network kernel or a learned function declared `[weights=latent, prior_scale=s]` draws its
network's weights as sites, which places a prior on every weight, as in a Bayesian neural network
[@mackay1992bayesian]. Before elaboration, each program without value parameters that reaches the
morphism (through a draw, a `let` call, a `define` with a scan, a scan's cell, or a called program)
gains one draw per layer at the head of its body:

<!-- compile: false, because it shows the draws the elaboration adds to a program, over the layer objects net__w<k>_rows and net__w<k>_cols that it generates and source does not declare -->
```qvr
let net_param_layer0_weight : net__w0_rows <- sample Normal(loc=0.0, scale=s) [over=net__w0_cols, iid_over=net__w0_rows]
let net_param_layer0_bias <- sample Normal(loc=0.0, scale=s) [over=net__w0_rows]
```

Here `net__w<k>_rows` and `net__w<k>_cols` are finite objects of the layer's height and width. The
network's elaboration then reads these bindings where it would otherwise declare `weight` and `bias`
program inputs, so the well-typed computation has no such inputs, and the reference machine draws or
replays the weights as sites. The compiled runtime applies the network at the weights drawn in the
run. A kernel with latent weights is drawn from with its inputs named. A morphism with latent weights
composed in a `define` without a scan, or in a morphism's `~ <expression>`, is refused. Every
transpile target refuses the network as `param-source:linear:latent` or `param-source:mlp:latent`.

## Running and scoring

An invocation installs a handler for `random` that draws or replays each site and scores it, and an
accumulator for `score`. Given `--site name=value`, that site is replayed at the value and scored,
and every site not given is drawn from its distribution in the model and scored. The result holds
the program's value, its log joint, and its
[execution trace](../../guides/inference-foundations.md#trace-and-sample-sites).
[`run_program`][quivers.qiec.program_runtime.run_program] is the stricter replay that requires a
value for every site. A posterior given observed data is computed by an
[inference driver](../../guides/inference-foundations.md), not by an invocation. The command line
and Python forms are under [run an entry](execution-and-tooling.md#run-an-entry), and the support
of each target under [transpilation](execution-and-tooling.md#transpilation) and in the
[transpilation support matrix](../../transpile-support.md).
