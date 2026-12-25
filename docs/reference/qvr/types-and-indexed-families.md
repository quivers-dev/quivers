# Types and indexed families

`Measurement(Observed)` and `Measurement(Missing)` are distinct types in one *indexed
family*. Each constructor determines the index of its result, and
[case analysis](#indexed-case-analysis) refines the index in the corresponding branch.
Vector lengths are another example. Such families are
[inductive families](https://ncatlab.org/nlab/show/inductive+family) in
[dependent type theory](https://en.wikipedia.org/wiki/Dependent_type) [@dybjer1994inductive]
and [generalized algebraic data types](https://en.wikipedia.org/wiki/Generalized_algebraic_data_type)
(GADTs) in languages without dependent types [@xi2003guarded].

## Kinds and binders

A *telescope* is an ordered list of binders in which later types may mention earlier binders
[@debruijn1991telescopic]. Computations and programs write static binders in square
brackets and runtime binders in round brackets. Family declarations additionally
use round brackets for their refinable static indices:

| Form | Meaning | Used by |
| --- | --- | --- |
| `[A : Type]` | static type binder | families, constructors, effects, operations, [handlers](effects-and-handlers.md#handler-declarations), computations, programs |
| `[n : Nat]` | static index binder | families, constructors, effects, operations, handlers, computations, programs |
| `[Row : FinSet]`, `[f : Mor[A, B]]` | static object or morphism binder | programs |
| `[E : Effect]` | static binder for an effect interface | declarations, including programs, that abstract over an effect |
| `[r : Row]` | static binder for a [row](records-variants-and-functions.qvr.md#rows) of record fields or variant alternatives | computations |
| `(n : Nat)` | family index, refined by case analysis | family declarations and case motives |
| `(x : T)` | runtime value parameter | computations, programs, and handler clauses |

Static arguments are written in brackets, as in `length[Real, S(Z)](xs)`, and runtime values in
parentheses. An integer literal may fill a `Nat` static binder, so `window[32](xs)` is valid when
`window` binds `[n : Nat]`.

The distinction is semantic: a static argument determines the specialized types,
whereas a runtime argument inhabits those types. Whether an argument is written
explicitly or inferred is independent of that distinction. The
[cross-construct parameter reference](index.md#parameter-telescopes) relates
program inputs to constructors, effects, handlers, and family indices.

The built-in value types are `Unit`, `Bool`, `Int`, `Real`, [`Complex`](complex-numbers.md), `String`, `LogWeight`,
`A[Fin d1, Fin ...]`, `Sampleable[A]`, and `Site[A]`. A
[product type](../../guides/core.md#productset-and-coproductset) is written `A * B`. A tuple value
is written `(a, b)`, and `pair[0]` and `pair[1]` project its components. The
[sum](finite-axes.md#sum-axes) `A + B` of finite types is their coproduct, its elements laid out
summand by summand in the written order. An unparenthesized chain is one sum, so `A + B + C` and
`(A + B) + C` are isomorphic but different types, and `reindex_axis` converts between them.
Record types `{l : A, m : B}`, variant types `<l : A, m>`, and function types `A -> B !{e}` are
described in [Records, variants, and function values](records-variants-and-functions.qvr.md).

In a program runtime header, `(count : Nat)` additionally restricts the integer
carrier `Int` to nonnegative values. The checked input contract preserves this
restriction and execution validates the values given. This use differs from a
static extent `[n : Nat]` and from the inductive index declaration below.

## Index types

An `index` declaration introduces a type of static indices together with all of its constructors:

<!-- compile: qiec -->
```qvr
index Nat = Z | S(Nat)
index Availability = Observed | Missing
```

A constructor may be nullary or recursive. No constructor can be added after the declaration, so
the checker knows every constructor a `case` must cover. Index values are static terms, not runtime
integers. A `Nat` literal stands for an index only where a declaration binds a `Nat`.

## Natural-number extent arithmetic

The built-in Nat sort admits `nat_add(a, b)` in index positions. It states
an exact shape relation, rather than adding runtime integer values:

<!-- compile: qiec -->
```qvr
define keep_padded[n : Nat](
    x : Real[Fin nat_add(n, 1)],
) : Real[Fin nat_add(1, n)] !{} =
    return x
```

The checker folds closed additions, flattens nested sums, and preserves
nominal variable identities. Thus the two types above agree before `n`
is specialized. A static `n=2` gives a vector of length three.
Read where a value belongs, a `Nat` binder is the `Int` it counts, so
`return 2 * n + 1` in a computation `[n : Nat]` returns five at `n=2`.
A program header may use the same shape relation; binding can infer `n`
from exact tensor-length evidence. Coupled equations such as
`n + m = 5` and `n + 2m = 8` determine both extents, while one equation
`n + m = 5` leaves them underdetermined. Conflicting, negative, and
nonintegral solutions are refused.

`nat_mul(a, b)` multiplies two Nat indices in the same positions. A size is
held as a [polynomial](https://en.wikipedia.org/wiki/Polynomial) in its Nat
variables, so the checker identifies sizes that differ only by commuting,
associating, or distributing: `Fin nat_mul(n, m)` and `Fin nat_mul(m, n)` are one
axis, and `nat_mul(nat_add(n, 1), m)` is `nat_add(m, nat_mul(m, n))`, the form
types and messages print. A product that is not the size a position requires
is refused as a type mismatch (`qiec-type`):

<!-- compile: qiec -->
```qvr
define transpose_size[n : Nat, m : Nat](
    x : Real[Fin nat_mul(n, m)],
) : Real[Fin nat_mul(m, n)] !{} =
    return x
```

Binding infers a factor from tensor-length evidence once the other factors
are known: an axis `Fin nat_mul(n, m)` of length 12 beside an axis `Fin n` of
length 3 fixes `m` at 4. A product alone, with no other evidence, leaves its
factors undetermined, and a length that is no multiple of the known factors is
refused. [Product axes](finite-axes.md#product-axes) uses these sizes for the
axis that merges two positional axes.

A Nat used only in tensor shapes may specialize to zero. It does not
introduce a finite-set object; using it in a categorical finite-object
position retains that position's cardinality requirements. Nat addition
neither creates an axis nor identifies two unrelated axes. There is no
unconstrained Nat subtraction: cancellation may remove a constant already
present in a checked sum, but `n - 1` requires evidence absent from a bare
Nat binder.

Both use the index-application grammar. In a user-defined index sort, a
constructor named `nat_add` or `nat_mul` remains a nominal constructor; it
is not reinterpreted as arithmetic. Program calls retain their current
restriction to names and numeric literals as explicit static actuals;
this addition extends checked index expressions, without changing that
call grammar or converting indices into runtime values.

## Transparent type aliases

A family declared with `= TYPE` is a type alias. Quivers substitutes the arguments and
expands the body at each use. Here `b` and `w` set the sizes of the tensor axes.

<!-- compile: qiec -->
```qvr
family BatchedSquare[b : Nat, w : Nat] : Type = Real[Fin b, Fin w, Fin w]

define keep_square[b : Nat, w : Nat](x : BatchedSquare[b, w]) : BatchedSquare[b, w] !{} =
    return x
```

Use `export family` to make the alias available to importing modules.

## Family declarations

`Vec[A](n)` is a list of elements of type `A` whose type also records its length `n`. `Nil` has
length `Z`, and `Cons` has length one more than its tail, so a computation that requires a nonempty
vector cannot receive `Nil`. In the terms of inductive families, `A` is a *parameter*, fixed across
all constructors, and `n` is an *index*, which each constructor sets [@dybjer1994inductive]. QVR
writes parameters in brackets and indices in parentheses:

<!-- compile: qiec -->
```qvr
index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A, Vec[A](m) -> Vec[A](S(m))
```

A case branch cannot change `A`. It can learn `n`: matching `Nil` proves that the index is `Z`, and
matching `Cons[m]` proves that it is `S(m)`. A constructor's fields precede `->`, and a nullary
constructor has none. The [declaration form of a computation](computations.md#declaration-form)
shows how static arguments are received, and the
[finite collection operations](collection-expressions.qvr.md#operation-reference) use the extents they
fix to compute result shapes.

Family names and constructor names live in separate namespaces. A constructor is an ordinary
name: `Cons(x, xs)` applies it to its fields, and `Nil` alone is a nullary constructor wherever no
local of that name is in scope. Its static arguments are the family's parameters followed by the
constructor's own telescope, and the elaborator infers them
[bidirectionally](../../semantics/typing.md#52-bidirectional-elaboration-of-values)
[@dunfield2021bidirectional]. Where a position expects a type, as a `return` does, a typed
argument, or an annotation, the expected type selects the family and fixes its arguments. Where none
is expected, the fields determine them by unification over the constructor's telescope. A real
vector of three elements is thus built as follows:

<!-- compile: qiec -->
```qvr
index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A, Vec[A](m) -> Vec[A](S(m))

define triple(a : Real, b : Real, c : Real) : Vec[Real](S(S(S(Z)))) !{} =
    return Cons(a, Cons(b, Cons(c, Nil)))
```

Static arguments may also be written in brackets, `Cons[Real, Z](c, Nil)`, and any value may be
checked against a type with an annotation, `(e : T)`. The two together state every argument the
elaborator would otherwise infer:

<!-- compile: qiec -->
```qvr
index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A, Vec[A](m) -> Vec[A](S(m))

define single(c : Real) : Real !{} =
    let last = (Cons[Real, Z](c, Nil) : Vec[Real](S(Z)))
    case last
        Cons(x, _) =>
            return x
```

An explicit static argument is checked against what the expected type and the fields imply; a
conflict is refused with both, as in `static argument 'A' of constructor 'Cons' is given as Real but
inferred as Int from the expected type Vec[Int, S(Z)]`. A static argument nothing determines, as in
`let v = Nil`, is refused with a request for an annotation.

Two families may declare constructors of one name. Where the expected type is a family, it selects
the constructor; a pattern is always checked against its scrutinee's type, so it is never
ambiguous. Elsewhere the name is refused with every candidate listed, and is resolved by qualifying
it with its family, `Tree.Leaf(n)`, or by an annotation. The elaborator never picks one.

A constructor passed where a collection operation expects a lambda stands for the lambda that
applies the constructor to each element. `map(xs, Leaf)` constructs a leaf at each
position. With `map(xs, Pair(c))`, the constructor already has its first argument
and the element fills the other.

## Indexed case analysis

A `case` expression is checked against a *motive*, the result type written as a function of the
scrutinee's indices [@mcbride2002elimination]. When the `case` is checked against a known type, as
the body of a `define` is, the motive may be left out: it is that type at every index. The same
form, written out, allows a result type that depends on the index:

<!-- compile: qiec -->
```qvr
index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A, Vec[A](m) -> Vec[A](S(m))

define length[A : Type, n : Nat](xs : Vec[A](n)) : Int !{} =
    case xs
        Nil =>
            return 0
        Cons[k](head, tail) =>
            let rest <- length[A, k](tail)
            return 1 + rest

define copy[A : Type, n : Nat](xs : Vec[A](n)) : Vec[A](n) !{} =
    case xs motive (m : Nat) => Vec[A](m)
        Nil =>
            return Nil
        Cons(head, tail) =>
            return Cons(head, tail)
```

Matching `Cons[k]` shows that the vector has a head and a tail and that its length is one more than
the tail's. The branch binder `k` is a *rigid* index, a fresh variable that stands for an unknown
index inside one branch [@peytonjones2006simple]. It may fix the type of `tail` and the static
argument of the recursive call, but it cannot appear in the type of the branch's result. Without
the motive in `copy`, each branch returns `Vec[A](n)` read under its own equations: in the `Nil`
branch `n` is `Z`, so `Nil`, of type `Vec[A](Z)`, is accepted there too. The motive is needed only
where the result type depends on the index in a way those equations do not settle. The same
equations hold wherever the branch checks a type. In the `Cons[k]` branch over a
`Vec[A](S(n))`, the equation `k = n` makes `tail : Vec[A](k)` a `Vec[A](n)`, so `tail` may be
passed to `length[A, n]` or bound by `let rest : Vec[A](n) = tail`. A rigid index that no equation
relates to an index outside the branch, such as a constructor binder the result index does not
mention, converts to nothing but itself.

A constructor may be omitted only when its result index cannot equal the scrutinee's, which the
checker decides by unification, from the facts that distinct constructors never build equal indices
and that constructors are injective. This rule permits a total `head` with no `Nil` branch:

<!-- compile: qiec -->
```qvr
index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A, Vec[A](m) -> Vec[A](S(m))

define head[A : Type, n : Nat](xs : Vec[A](S(n))) : A !{} =
    case xs motive (m : Nat) => A
        Cons[k](first, rest) =>
            return first
```

`Nil` has index `Z`, which is distinct from `S(n)`, so no value of `Vec[A](S(n))` was built by
`Nil`, and the single branch covers every value of the declared input type.

## Patterns

A branch of a `case` is a pattern, an optional guard `if e`, and a body. The first branch whose
pattern matches and whose guard holds is taken. Patterns are checked against the scrutinee's type,
so a name is read among that type's constructors. In a module or functor body, a constructor name
follows the [module scope](modules.md#imports). A constructor available only through a qualified
import must be written with that qualification, as in `L.Empty`.

| Pattern | Matches | Binds |
| --- | --- | --- |
| `_` | anything | nothing |
| `x`, `x : T` | anything, unless the type has a nullary constructor `x` | `x` |
| `C(p, q)`, `C[k](p, q)` | values built by `C` whose fields match `p` and `q` | the sub-patterns' names, and `k` to `C`'s static binder |
| `3`, `-1`, `"name"`, `true`, `unit` | that literal, for `Int`, `String`, `Bool`, `Unit` | nothing |
| `(p, q)` | tuples whose components match | the components' names |
| `{l = p, m, ..}` | records whose labels match; `m` alone binds the label; `..` leaves the rest | the labels' names |
| `p \| q` | values either alternative matches, tried left to right | the same names, at the same types, in both |
| `p as x` | values `p` matches | `x` to the whole value, with `p`'s names |
| `x. p`, `x y. p` | a constructor field that binds variables, as `Lam(x. body)` | the bound variables, and `p`'s names |

Nested, literal, or-, as-, and guarded patterns combine freely:

<!-- compile: qiec -->
```qvr
family Term : Type
    constructor Var : Int -> Term
    constructor Name : String -> Term
    constructor Lam : Term -> Term
    constructor App : Term, Term -> Term

define classify(t : Term, k : Int) : Int !{} =
    case t
        App(Lam(body), Var(n)) if n > k =>
            return 1
        App(Var(_) | Name(_), arg) as whole =>
            return 2
        Name("it") =>
            return 3
        Name(other) =>
            return 4
        Var(0) =>
            return 5
        _ =>
            return 0
```

A `case` on a `String` or an `Int` dispatches on literals and, since those types are not finite,
ends in a wildcard or a variable. A tuple pattern matches several values at once:

<!-- compile: qiec -->
```qvr
define both(x : Bool, y : Bool, n : Int) : Int !{} =
    case (x, y, n)
        (true, true, 0) =>
            return 3
        (true, _, m) | (_, true, m) =>
            return m
        _ =>
            return 0
```

A record pattern names labels of a record type, and a binder pattern opens a field that a
[syntax](object-languages.md#syntax-declarations) declares binding, giving its bound variable a name:

<!-- compile: qiec -->
```qvr
syntax Lambda
    sorts
        Term : object [dim=8]
    constructors
        Lam : (x : Term).Term -> Term
        App : Term, Term -> Term

define weight(r : {scale : Real, active : Bool}) : Real !{} =
    case r
        {scale, active = true} =>
            return scale
        {active = false, ..} =>
            return 0.0

define bound(t : Lambda.Term) : Lambda.Term !{} =
    case t
        Lam(x. App(f, a)) =>
            return x
        other =>
            return other
```

In `Lam(x. App(f, a))`, `x` is the variable the `Lam` binds, `Lambda.Term.var(0)` in the body's
scope; with several names, as `x y. p`, the last is the innermost.

A `let` destructures with any pattern other than a bare name, which is an ordinary local binding,
and the pattern must match every value of the bound type:

<!-- compile: qiec -->
```qvr
define swap(p : Int * Real) : Real * Int !{} =
    let (n, x) = p
    return (x, n)
```

`pattern P(x, y) = p` names a pattern. A use `P(a, b)` matches `p` with `a` and `b` in place of
`x` and `y`, and as an expression builds the value `p` describes, when `p` contains no wildcard,
or-, as-, binder, or record pattern [@pickering2016synonyms]. Coverage sees the pattern a synonym
stands for, so a synonym loses no exhaustiveness information:

<!-- compile: qiec -->
```qvr
family Term : Type
    constructor Var : Int -> Term
    constructor Lam : Term -> Term
    constructor App : Term, Term -> Term

pattern Redex(body, arg) = App(Lam(body), arg)

define step(t : Term) : Term !{} =
    case t
        Redex(body, arg) =>
            return body
        other =>
            return other

define example(n : Int) : Term !{} =
    let t <- step(Redex(Var(n), Var(0)))
    return t
```

### Coverage and redundancy

A `case` must cover its scrutinee's type, and every branch must be reachable. Both are computed with
guard trees, as in Lower Your Guards [@graf2020lower]: a guard does not count toward coverage, and
a constructor the scrutinee's indices rule out is not demanded. A missing case is refused with a
value no branch matches, and a redundant branch is refused at its line:

```text
case is not exhaustive: no branch matches App(Name(_), _); add a branch for it
the branch at line 12 is redundant: every value it matches is matched by an earlier branch
the branch at line 14 is unreachable: the index equations its constructors establish contradict Vec[Real, S(S(Z))]
```

A misspelled constructor is a variable, so it matches everything and makes every later branch
redundant, which is how the typo is found. The indices of a value nested inside a match are read
under the equations every enclosing match established: matching `Cons[k]` on a `Vec[A](S(S(Z)))`
shows `S(S(Z)) = S(k)`, so the tail `Vec[A](k)` has length `S(Z)` and is never `Nil`:

<!-- compile: qiec -->
```qvr
index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A, Vec[A](m) -> Vec[A](S(m))

define second(xs : Vec[Real](S(S(Z)))) : Real !{} =
    let Cons(_, Cons(b, _)) = xs
    return b
```

A branch whose constructors those equations rule out is refused as unreachable, as a
`Cons(_, Cons(_, Cons(_, _)))` branch would be here.

### Compilation

Nested patterns compile to a decision tree over the core's one-level `case` and `if`, which tests
each value at most once on every path [@maranget2008compiling]; literal patterns become equality
tests. A branch body is lowered once: when the tree would reach a body from several places, the
tree returns the selected branch and its bindings as a value of a generated family, and one flat
`case` on that value runs the body. A default shared by several constructors is compiled once in
the same way, so a match of `n` columns whose branch `i` names column `i` lowers to a tree linear
in `n`. Bindings that travel this way carry their types with the enclosing index equations solved,
so a body sees the tail of a `Cons` over `Vec[A](S(S(Z)))` at `Vec[A](S(Z))`. When the equations
would constrain a static variable bound outside the match, which a generated value cannot carry,
that part of the tree is lowered without sharing. The reference machine and every target see only
the core's existing terms.

## Pure expressions

Computation values and `program` expressions draw on one registry of checked primitives, the
portable set that lowering to the [Quivers Indexed Effect Core](index.md) (QIEC) and program elaboration share. The eager PyTorch compiler accepts
further names of its own, and those names do not become QIEC primitives.

Operators associate to the left within each precedence level:

| Precedence, low to high | Forms |
| --- | --- |
| Boolean disjunction | `||` |
| Boolean conjunction | `&&` |
| comparison | `==`, `!=`, `<`, `<=`, `>`, `>=` |
| additive | `+`, `-` |
| multiplicative | `*`, `/`, `%` |
| unary | `-`, `not` |

For a closed family without parameters or indices, `==` compares constructor
identities and their fields recursively. Fields must be `Bool`, `Int`,
`String`, `Unit`, or another such family. Use `!=` for the negation of
this comparison. A rule guard can use these operators on any two values
its rule matched: items, including recursive categories or object terms,
strings, and values of the families a deduction's slots hold.

The registry holds typed scalar primitives, reductions, rowwise operations, and the collection forms
of fixed shape `map`, `fold`, `length`, and `logsumexp_over`.

| Form | Result |
| --- | --- |
| `sum`, `mean`, `prod`, `max`, `min`, `logsumexp` | collapse the last axis, so shape `(n, k)` becomes `(n,)` and a vector becomes a number, or the axis `axis=k` names |
| `softmax`, `log_softmax`, `cumsum`, `sort`, `normalize` | act along the last axis, or the one `axis=k` names, and keep the shape |
| `median`, `quantile`, `var`, `std`, `argsort`, `topk`, `cummax`, ... | the [axis and order-statistic builtins](axes-and-order-statistics.md), along any axis |
| `gather`, `scatter_add`, `segment_sum`, `interpolate`, `compact`, `runs` | the [indexing, segment, interpolation, and compaction builtins](axes-and-order-statistics.md#catalogue) |
| `concat(a, b, ...)` | join tensors along the last axis, or the one `axis=k` names, into the axis over the sum of their types, `A + B + ...`, with the other axes equal |
| `reindex_axis[U](x)` | move the last axis, or the one `axis=k` names, to the [type `U` of the same size](finite-axes.md#sum-axes), keeping every entry |
| `slice(v, start, length)` | keep `length` entries of the last axis, or the one `axis=k` names, from `start`, an `Int` literal or one computed at run time and checked before any entry is read |
| `select(c, a, b)` | `a` where the `Bool` `c` holds and `b` elsewhere, entry by entry, with both evaluated |
| `real(c)`, `int(c)` | read a `Bool` as one or zero |
| `matmul(a, b)` | sum the last axis of `a` against the row axis of `b`, or its only axis for a vector |
| `cholesky(a)` | the lower Cholesky factor of each symmetric positive-definite matrix in the last two axes of a real tensor |
| `solve`, `inverse`, `eigh`, `svd`, `qr`, `expm`, ... | the [dense linear-algebra builtins](linear-algebra.md), batched over leading axes |
| `layer_norm(v)`, `rms_norm(v)` | normalize each row along the last axis, with an optional real `eps` |

The Torch evaluator can reduce the last axis of a dense floating-point
tensor in one operation, including some arithmetic expressions over
bound tensors. In `logsumexp`, a row containing only
negative infinities returns negative infinity and contributes zero gradient.
For `min` and `max`, the first entry among ties receives the gradient.

For a bound dense floating-point matrix with `N` rows and an integer
column vector with `N` entries, the Torch evaluator can run
`for i : Fin N. matrix[i, columns[i]]` as one gather. Column indices are
checked against the width of the matrix, and gradients pass to the selected
entries.

With bound integer index tensors of the same shape, pointwise selection
such as `matrix[rows, columns]` can use one Torch indexing operation.
Index checks preserve the error reported by the checked evaluator.

For matrix operands of `matmul`, the leading axes form the batch and the
last two axes are rows and columns. Batch axes align from the right and
must have matching index sorts where both operands carry them. An operand
with fewer batch axes is reused along the missing outer axes.

The Torch evaluator uses a dense matrix product for compatible real and
complex operands of `matmul`. The result keeps the run's dtype and device,
and gradients pass through both operands. Fused floating-point arithmetic
can round differently from scalar sums of products. Exact rational
evaluation and empty contractions use the scalar rules.

`traverse` is computation syntax, not a pure value. The collection forms and their restrictions
are specified in [Finite collection expressions](collection-expressions.qvr.md), and every primitive is
listed in the
[let-expression guide](../../guides/dsl-programs-and-lets.md#checked-primitive-reference).
Integer division and remainder truncate toward zero on every target. The numeric types are
ordered `Int < Real < Complex`, and an operation with operands of two of them converts the lower
one to the higher where the surrounding form allows it; no conversion runs downward
([Complex numbers](complex-numbers.md#promotion)). A
comparison with a negative literal is written `x < (-1)`, because `<-` is the token of effectful
binding.

### Reserved words

A let expression reads five words as something other than a name:

| Word | Meaning in an expression |
| --- | --- |
| `unit` | the unit value, of type `Unit` |
| `true`, `false` | the Boolean literals |
| `not` | Boolean negation |
| `factor` | the start of a factor comprehension |

None of them may name a binder: a `sample`, `observe`, or `marginalize` variable (alone or in a
tuple pattern), a `let` or `score` name, a factor binder, a lambda parameter, or a program
parameter. Every later reference to such a binder would read the literal or the keyword, so the
source is refused where the binder is written, as in
`reserved word at line 5, col 11: 'unit' names the unit value in expressions, so it cannot name a sample site`.
Names that contain or capitalize a reserved word (`units`, `Unit`, `is_true`) are ordinary names,
and so is `in`, which is a keyword only between a factor's binders and its body.

List literals build tensors over positional axes. `[1, 2, 3]` is an `Int[Fin 3]`,
`[1.0, 2.0, 3.0]` a `Real[Fin 3]`, and nested lists add axes. A tensor whose axes are finite types,
such as `Real[World]`, is built by tabulation and read by value
([Tensors indexed by finite types](finite-axes.md)). A distribution family application builds a `Sampleable`
value, `site("x")` builds a typed site, and `log_prob(distribution, value)` returns a `LogWeight`.
`log_mass(distribution)` returns its total log mass without introducing
a scoring effect; raw restrictions retain their mass until explicitly
normalized ([mass queries](computations.md#built-in-values-and-distributions)).

## Common failures

- **Missing branch.** Add a branch for the reported value, unless its result index provably
  differs from the scrutinee's.
- **Redundant branch.** Remove it, or correct a misspelled constructor in an earlier branch, which
  matches everything as a variable.
- **Unreachable branch.** Remove it: the indices the scrutinee's type and the enclosing matches
  fix rule out its constructors.
- **Ambiguous constructor.** Qualify it with its family, `F.c(...)`, or annotate the value.
- **Escaped index.** Return a type that does not mention a static binder local to a branch, or
  package the index inside a family whose outer type is fixed.
- **Wrong constructor telescope.** Give the family's parameters first, then the constructor's own
  binders.
- **Value and static arguments confused.** Put types and indices in `[...]` and runtime values in
  `(...)`.
- **Shadowed primitive type.** A telescope binder named `Real` is a local type variable, not the
  primitive type. Rename it unless that abstraction is intended.

[Computations](computations.md) covers recursion and binding, and
[Effects and handlers](effects-and-handlers.md) covers indexed computations that perform requests.
