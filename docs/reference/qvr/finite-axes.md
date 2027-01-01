# Tensors indexed by finite types

`Real[World]` stores one real for each value of the finite type `World`. An index of type
`World` selects the corresponding entry regardless of the order in which the values were
declared. An axis over positions `Fin n` instead takes an `Int` index. This treatment follows
[Dex](https://github.com/google-research/dex-lang)'s arrays as functions from finite index
types [@paszke2021getting] and [named tensor notation](https://doi.org/10.48550/arXiv.2102.13196)'s
use of axis names [@chiang2023named]. [Finite axes](../../semantics/finite-axes.md) gives the rules.

## Tensor types

A tensor type is its element type applied to its axes:

| Type | Axes |
| --- | --- |
| `Real[Fin 3, Fin 2]` | three positions by two positions, read by `Int` |
| `Real[World]` | one axis over the finite type `World` |
| `Real[Subject, Item]` | one axis over `Subject` and one over `Item` |
| `Real[Fin n]` | `n` positions, for an extent `n : Nat` in scope |
| `(Pair[Int])[World]` | a tensor of a compound element type, parenthesized |

An axis is `Fin n`, an [index sort](types-and-indexed-families.md) whose constructors take no
arguments, a closed [family](types-and-indexed-families.md) whose constructors bind no statics of
their own and carry finite fields, an enumerated object, `Bool`, `Unit`, a product `A * B`, or a
closed [record or variant](records-variants-and-functions.qvr.md) of finite types. An axis over any other
type is refused with `qiec-axis`, which reports the property that fails: `Real` and `Int` have infinitely
many values, a recursive index sort has infinitely many elements, the elements of a recursive
family are not enumerated, an indexed family's constructors depend on its indices, an open row has
unknown fields. A family is recursive when a value of it holds another value of it, at any
arguments. A family applied to itself is not: `Real[Option[Option[Bool]]]` has the four entries
`None`, `Some(None)`, `Some(Some(false))` and `Some(Some(true))`.

An enumerated object `object Sigma : {a, i, b}` used as a type is the closed family of its
symbols, in declared order: `Real[Sigma]` has one entry per symbol, `Sigma.i` is a symbol, and a
`case` on a `Sigma` value has one branch per symbol. A symbol that is not an identifier is named by
quoting it, `Sigma."tʃ"`, as a value, an index, or a pattern; the name is one token, so no space
is written around its `.`, and `Sigma."i"` is the same name as `Sigma.i`. A name that is no symbol
of the object is refused, listing the object's symbols. An object declared as another
(`object V : Sigma`) is the same type, and an object that repeats a symbol is refused as a type.

The order of axes in a type is not significant. `Real[Subject, Item]` and `Real[Item, Subject]` are
one type, laid out in the canonical order: axes named by types first, sorted by the type's
spelling, then positional axes in the order written. The order of a type's elements is also fixed
by the type:

| Type | Elements in order |
| --- | --- |
| `Fin n` | `0` to `n - 1` |
| `Unit` | its one element |
| `Bool` | `false`, `true` |
| an index sort or a family | its constructors in declaration order, fields varying lexicographically |
| `A * B` | pairs, `A` varying slowest |
| `{a : A, b : B}` | records, fields in label order, the first label varying slowest |
| `<a : A, b : B>` | the labels in order, each with its payload's elements |
| `A + B` | the summands in order, each with its elements |

This enumeration is the one order of a finite type: `int` and `from_int` convert along it, an axis
over the type lays out its entries in it, and a host gives an element by its position in it
([JSON arguments](execution-and-tooling.md#json-arguments)).

`from_int[T](k)` is the element of the finite type `T` at the position `k`. Given a tensor of
positions it is the tensor of their elements, so a program whose data holds integers converts
them once, `let c = from_int[Fin 3](codes)`, and reads `c` as elements from there on. A position
outside `T` is refused when the conversion runs.

A tensor whose entries are elements selects entrywise: with `ks : (Fin 3)[Fin 2]`, `xs[ks]` reads
`xs : Real[Fin 3]` at each entry of `ks` and is a `Real[Fin 2]`.

`int(v)` of an element `v` of a finite type is its position in this order, the position at which
`xs[v]` reads a tensor `xs` over the type: `int(Sigma.b)` is 2 for `object Sigma : {a, i, b}`, and
`int((Sigma.i, true))` is 3. A binder over the type has its position, including a binder over an
abstract `alphabet` of a signature, so `sum over c : B.Component. select(int(c) == k, xs[c], 0.0)`
reads `xs : Real[B.Component]` at position `k` in a functor over `B`. A value of an abstract alphabet
that is not a binder over it has no known position and is refused, and so is a run-time value of a
family or variant, as below. `int` keeps its conversions of `Real` and `Bool`, and is the identity
on `Int`.

For a [local finite arrow](probabilistic-programs.md#local-finite-arrow-composition),
domain and codomain come from the binding or an explicit annotation. An unordered
pair of named tensor axes does not determine those roles.

A tensor over a finite type is a different type from one over `Fin n` of the same size, and from
one over another type of that size, so `Real[World]` is never passed where `Real[Fin 4]` is
expected. A list literal checked against a tensor over finite types, such as
`let t : Real[Place] = [1.0, 2.0]`, lists one entry per element of the leading axis's type in that
type's element order and has the type it is checked against; one of another length is refused,
and the refusal reports the type. An unannotated list literal is positional (`Real[Fin 2]`).
`Fin n` is written only as an axis; the positions it ranges over are `Int` values.

A family's constructor may carry a tensor over a record or over a family of nullary constructors,
and the axis's type may be declared before or after the family that uses it. A prior over worlds
and a table over places are fields like any other:

<!-- compile: qiec -->
```qvr
family Prior : Type
    constructor Table : Real[World] -> Prior

family Box : Type
    constructor Cell : Real[Place] -> Box

record World {linguist : Bool, knows : Bool}

family Place : Type
    constructor Here : Place
    constructor There : Place

define weight(p : Prior, w : World) : Real !{} =
    case p
        Table(t) =>
            return t[w]

define total(b : Box) : Real !{} =
    case b
        Cell(t) =>
            return sum over x : Place. t[x]
```

The number of entries of such a field is the number of values of its axis's type, so that type
cannot reach back to the family: a family whose constructor carries `Real[F]` with `F` the family
itself, or `Real[G]` with `G` carrying a tensor over the first family, is refused with `qiec-axis`.

## Tabulation

`for w : World. e` is the tensor whose entry at each element `w` of `World` is `e`. Several
binders tabulate over several axes:

<!-- compile: qiec -->
```qvr
record World {linguist : Bool, knows : Bool}

define weights() : Real[World] !{} =
    return for w : World. select(w.knows, 0.8, 0.2) * select(w.linguist, 0.3, 0.7)

define table() : Real[Bool, World] !{} =
    return for b : Bool, w : World. select(b, 1.0, 0.0)
```

Inside the body, `w` is the element: a record, a constructor value, a Boolean. A binder over an
index sort is a static element; it selects and compares but is not a run-time value. A body whose
value is a tensor adds its own axes, and the result is put in canonical order. The space after the
`.` is required, since `World.e` is one qualified name.

## Selection by value

`t[w]` reads the entry of `t` at `w`. Each index is matched to the axis of its type, so the order
indices are written in does not matter, and an `Int` reads the next positional axis. Axes of one
type are read in the order of the tensor's type: an index of that type, closed or built around
binders, reads the first such axis left. An index that is an element of axes of distinct types, as
`<a = c>` is of two variants that both have an `a` alternative, is refused; written `(<a = c> : V)`,
it reads the axis over `V`. An index may
be a binder of an enclosing tabulation or reduction, an index sort's constructor, a constructed
value, or a run-time value whose type is built from `Bool`, `Unit`, products, and records. Indices
that leave some axes unselected read a tensor over the rest:

<!-- compile: qiec -->
```qvr
index Subject = Ann | Bo | Cy
index Item = Easy | Hard

define predict(ability : Real[Subject], difficulty : Real[Item]) : Real[Item, Subject] !{} =
    return for i : Item, s : Subject. ability[s] - difficulty[i]

define hardest(scores : Real[Item, Subject]) : Real[Subject] !{} =
    return scores[Hard]

define bo(scores : Real[Item, Subject]) : Real !{} =
    return scores[Easy, Bo]
```

A tensor is also selected by a value given at run time: with `s : Subject` a parameter,
`ability[s]` is the entry at that subject, and `int(s)` is its position. Elements compare with `==` and `!=` against a binder:
`for s : Subject. select(s == Bo, 1.0, 0.0)` is one at `Bo`.

A symbol of an enumerated object may be written bare wherever a value of that object is expected:
as an index of its axis, or compared with a binder over it. `v[late]` reads the axis of the object
whose symbol `late` is, and `Component.late` is the same element written in full. A bare symbol
that names elements of two axes of the tensor is refused, asking for the qualified form. A
constructed index may combine binders and closed parts: `r[<venous = v>]` reads the `venous`
alternative at the binder `v`, and `t[(a, Pair.second)]` reads a product axis at a pair.

A `case` function applies to a binder over a variant, one branch per alternative, each reading the
alternative's payload as a binder over its own type:

<!-- compile: qiec -->
```qvr
object Flow : {s, f}
object Venous : {v, q, w}
family Component : Type = <coupled : Flow, venous : Venous>

define assemble(a : Real[Flow], b : Real[Venous]) : Real[Component] !{} =
    let pick = case { coupled(c) => a[c], venous(v) => b[v] }
    return for k : Component. pick(k)
```

The alternatives are laid out in their order, each over its payload's elements, so `assemble` lists
the entries of `a` and then those of `b`. A case function on any other binder is refused, as is one
without a branch for each alternative.

## Product axes

`A * B` is an axis over pairs, `A` varying slowest, and `Fin nat_mul(n, m)` the positional axis of
`n` times `m` positions ([size arithmetic](types-and-indexed-families.md#natural-number-extent-arithmetic)).
`flatten(x)` merges the last two axes of `x` into their product, and `unflatten(y)` splits its last
axis, a product, into the outermost factor and the rest. An `axis` option names another position:
`flatten(x, axis=0)` merges the first two axes. Neither moves an entry, so each undoes the other:

<!-- compile: qiec -->
```qvr
object A : {a1, a2}
object B : {b1, b2, b3}

define pairs(x : Real[A, B]) : Real[A * B] !{} =
    return flatten(x)

define table(y : Real[A * B]) : Real[A, B] !{} =
    return unflatten(y)

define rows[n : Nat, m : Nat](x : Real[Fin nat_mul(n, m)]) : Real[Fin n, Fin m] !{} =
    return unflatten(x, inner=m)
```

An axis named by a type splits into the factors its type names. A positional axis splits at a
written extent: `inner` is the size of the inner factor, `outer` that of the outer one, and the
factor not written is the exact quotient of the axis by the one written. A split whose factors do
not multiply to the axis is refused with `kernel:unflatten:extent`, writing `inner` or `outer` for a
named axis with `kernel:unflatten:option`, and merging an axis named by a type with a positional
one with `kernel:flatten:axis-product`. The axes `unflatten` produces are put in canonical order.

An axis over a product is named by its type, so an `Int` does not read it. It is read at a pair,
`y[(a, b)]` with `a` and `b` elements of its factors, or at `from_int[A * B](k)` for the position
`k`; or `reindex_axis[Fin 6](y)` makes it the positional axis of the same size, whose `Int`
positions are the pairs' positions, `A` varying slowest. An `Int` written where only named axes are
left is refused with these two forms for the next of them.

`matmul` contracts a product axis like any other, so `Real[Fin 2, Fin nat_mul(n, m)]` multiplies
`Real[Fin nat_mul(m, n), Fin 2]`, and `kron` of matrices over `A, B` and `C, D` is a matrix over
`A * C, B * D`, positional sizes multiplying.

## Sum axes

`A + B` is an axis over the positional sum of `A` and `B`: the elements of `A` and then those of
`B`, each in its own order, so a tensor over `A + B` holds a tensor over `A` followed by one over
`B`. Its size is the sum of the summands' sizes. `Fin` takes one extent, so `Fin n + Fin m` is a sum
of two types and `Fin nat_add(n, m)` one positional axis of the same size. A chain is read as
written: `A + B + C` is one sum of three summands, and `(A + B) + C` a sum of two whose first
summand is itself a sum. The two lay out their entries in one order and are isomorphic, but they are
different types, and `reindex_axis` moves a tensor from one to the other without moving an entry.

`concat(a, b, ...)` joins tensors over `A`, `B`, and so on into one over their sum, a single sum of
all its parts, which is the type an author writes for the result:

<!-- compile: qiec -->
```qvr
object A : {a1, a2}
object B : {b1}

define joined(x : Real[A], y : Real[B], z : Real[Bool]) : Real[A + B + Bool] !{} =
    return concat(x, y, z)

define stacked[n : Nat, m : Nat](x : Real[Fin n], y : Real[Fin m]) : Real[Fin n + Fin m] !{} =
    return concat(x, y)
```

A join of a join, `concat(concat(x, y), z)`, is over `(A + B) + Bool`. Over abstract alphabets the
size of a sum is the sum of their sizes, fixed at the application. An index sort is no summand: a sum
is formed from types, and no type has the terms of an index sort as its elements, so for an index
sort `Item` both `Real[Item + Bool]` and the `concat` of a tensor over `Item` are refused; the axis
over the index sort alone is written `Real[Item]`.

`reindex_axis[U](x, axis=k)` moves the axis at `k` (the last when `axis` is omitted) to the type `U`
of the same size, position by position, keeping every entry where it is. `U` is written as an axis
is written in a tensor type, so the result axis is `U` itself: a flat sum and a nested one convert
both ways, and a join becomes the positional axis its size sum counts:

<!-- compile: qiec -->
```qvr
object A : {a1, a2}
object B : {b1}

define flat(v : Real[(A + B) + Bool]) : Real[A + B + Bool] !{} =
    return reindex_axis[A + B + Bool](v)

define positional[n : Nat, m : Nat](x : Real[Fin n], y : Real[Fin m]) : Real[Fin nat_add(n, m)] !{} =
    return reindex_axis[Fin nat_add(n, m)](concat(x, y))
```

The two sizes are compared as polynomials in the static extents and the alphabets' sizes, so
`Fin nat_add(n, m)` and `Fin nat_add(m, n)` are one size; sizes without one normal form are refused
with `kernel:reindex_axis:size`. A size where the axis belongs, `reindex_axis[5](v)`, is refused and
written `reindex_axis[Fin 5](v)`.

## Abstract alphabets

A functor parameter's `alphabet` item is a finite type whose symbols are known only once the functor
is applied, and so is its `family T : FinSet` item
([finite types](signatures-and-functors.md#finite-types)). A body may tabulate, reduce, and select along it, and may build variants, records,
products, and families over such alphabets; the size of each is the sum or product of its parts'
sizes, fixed at the application. A binder over an abstract alphabet compares with other binders but
not with a symbol, which the body cannot name. Axes over two different parameters' alphabets are
distinct even when an application gives them equal sizes, unless an alphabet constraint
([sharing](signatures-and-functors.md#sharing)) makes them one. A `family T : Type` item is no axis,
since its signature does not state that `T` is finite. An `alphabet` item is matched by an
enumerated object or by an index sort whose constructors take no arguments; generic code that forms
values of the alphabet, such as a variant's payload, needs an enumerated object, since index
constructors are static.

## Typed reductions

`op over w : World. e` reduces `e` over the elements of `World`, where `op` is `sum`, `mean`,
`max`, `min`, `prod`, or `logsumexp`. A body that is a tensor keeps its own axes:

<!-- compile: qiec -->
```qvr
record World {linguist : Bool, knows : Bool}

define normalize(log_weight : Real[World]) : Real[World] !{} =
    let evidence = logsumexp over w : World. log_weight[w]
    return for w : World. exp(log_weight[w] - evidence)

define marginal(joint : Real[Bool, World]) : Real[Bool] !{} =
    return sum over w : World. joint[w]
```

The collection operations of [Finite collection expressions](collection-expressions.qvr.md) run along
a tensor's leading axis and keep its name: `map` over a `Real[World]` returns a tensor over
`World`.

## Programs and data

A finite type names a plate wherever an object does. `let ability : Subject <- sample ...` draws
one value per element of `Subject`, a `Real[Subject]`, in a plate named `Subject`:

<!-- compile: true -->
```qvr
index Subject = Ann | Bo | Cy
index Item = Easy | Hard

define predict(ability : Real[Subject], difficulty : Real[Item]) : Real[Item, Subject] !{} =
    return for i : Item, s : Subject. ability[s] - difficulty[i]

object Out : Real 1

program irt(y : Real[Item, Subject]) : Out -> Out
    let ability : Subject <- sample Normal(loc=0.0, scale=1.0)
    let difficulty : Item <- sample Normal(loc=0.0, scale=1.0)
    let eta <- predict(ability, difficulty)
    score fit = sum over s : Subject, i : Item. eta[s, i] * y[s, i]
    return ability

export irt
```

A parameter whose type has an axis named by a type is bound to labeled data and never by position.
`qvr run --data` and [`invoke_entry`][quivers.qiec.entries.invoke_entry] read

- a labeled array: an [xarray](https://docs.xarray.dev) `DataArray` [@hoyer2017xarray], or its
  dictionary form, as `DataArray.to_dict()` writes it;
- a table: a data frame, or `{"columns": {...}}`, with one column per axis and one value column. A
  record axis may be given as one column per field.

```bash
qvr run irt.qvr irt --seed 1 --data 'y={"columns": {"Subject": ["Bo", "Ann", "Cy", "Ann", "Bo", "Cy"], "Item": ["Easy", "Hard", "Hard", "Easy", "Hard", "Easy"], "value": [1, 0, 1, 1, 1, 0]}}'
```

An axis's name is the name it is written with (`Subject`, `World`), the spelling of a type written
in place (`Bool * Bool`), or `Fin n`, and its coordinates are its elements' spellings (`Bo`, `{knows = true, linguist = false}`, `true`)
or positions. The dimension names must be the axes of the type, and every axis must state each of
its coordinates exactly once: a missing, unknown, or repeated coordinate fails the run with
`qiec-run-data`, which reports the axis and the coordinate. Labeled data is put in the canonical order the
type fixes, so the order of a table's rows changes neither the run nor the key a cached run is
stored under ([`FitCache`][quivers.incremental.fits.FitCache]).
[`align_value`][quivers.qiec.axis_data.align_value] performs the alignment for a Python caller.

An observed morphism `morphism h : Color -> Size [role=observed] ~ from_data("H")` reads labeled data
the same way: each factor of its domain and codomain is an axis named by its object, whose
coordinates are its element names for an enumerated object (`object Color : {red, green, blue}`)
and its positions otherwise. Data bound to `"H"` as a labeled array or table is aligned to those
axes, and a missing or unknown coordinate is a compile error naming it.

## Transpilation

Every transpile target receives positional arrays: axis names stop at the first-order boundary
([`first_order_module`][quivers.qiec.elimination.first_order_module]), and each array is laid out in
the canonical order of its type. `qvr transpile --index-map FILE` writes the layout of every
tensor-typed parameter as JSON, each axis with its name, its extent, and its coordinate at each
position, so data can be laid out for a target and results read back.
[`index_map`][quivers.transpile.axis_layout.index_map] returns the same map. A record type is known by
its fields, so `Real[World]` is the type `Real[{knows : Bool, linguist : Bool}]`, but the axis keeps
the name it is written with: the map names it `World`, with coordinates such as
`{knows = false, linguist = true}`, and a target names its plate or dimension `World`. The name is
not part of the type. Two records with the same fields are one type, each axis named where it is
written, and the name enters no content hash.

An element of a finite type is an input of the emitted program as its position, an integer from
zero in the canonical order, on every target. A product is an array of its components' positions,
and `Bool` is a Boolean.
[`encode_inputs`][quivers.transpile.element_inputs.encode_inputs] turns the values a run of the
program takes into these inputs. The emitted program refuses a number that is not a position:

| Target | How an input `c` of a type with `n` elements is held to its range |
| --- | --- |
| Stan | declared `int<lower=0, upper=n - 1> c` |
| Pyro, NumPyro, PyMC, Edward2, Turing, Gen, Church, WebPPL | the program raises before its first draw; for a symbolic PyMC input, the joint density is zero |
| JAGS | an observed indicator, impossible when `c` is out of range |
| BUGS | `c ~ dunif(-0.5, n - 0.5)`, which adds the constant $-\log n$ per entry |

Stan, BUGS and JAGS declare an input over one carrier, so a parameter of a product type is refused
there, as is an array of products on every target; declare one parameter for each component.
