# Finite axes

A tensor indexed by finite types represents a function from those types
[@paszke2021getting]. The order of their elements determines the array layout.
That order also governs selection, reduction, and the alignment of bound data.
The [finite tensor reference](../reference/qvr/finite-axes.md) gives the source
forms for these operations and tabulation.

## 1. Finite types and their order

A type $T$ is finite when one of the following holds, and then $|T|$ and the enumeration
$e_T : \{0, \dots, |T| - 1\} \to T$ are:

| $T$ | $\lvert T \rvert$ | $e_T$ |
| --- | --- | --- |
| `Bool` | $2$ | `false`, `true` |
| `Unit` | $1$ | `unit` |
| an index sort of nullary constructors $c_1 \mid \dots \mid c_k$ | $k$ | $c_1, \dots, c_k$ |
| $A_1 \times \dots \times A_m$ | $\prod_j \lvert A_j \rvert$ | lexicographic, $A_1$ slowest |
| a closed record over labels $l_1 < \dots < l_m$ | $\prod_j \lvert A_{l_j} \rvert$ | lexicographic in label order |
| a closed variant over labels $l_1 < \dots < l_m$ | $\sum_j \lvert A_{l_j} \rvert$ | $l_1$'s elements, then $l_2$'s, ... |
| a closed, unindexed family with constructors $C_1, \dots, C_k$ | $\sum_i \prod_j \lvert F_{ij} \rvert$ | $C_1$'s elements, then $C_2$'s, ...; within $C_i$, lexicographic in its fields $F_{i1}, F_{i2}, \dots$ |

A family is finite only when no constructor binds statics of its own and the enumeration of its
fields does not reach the family again; an index sort with a constructor that takes arguments is
recursive. Every other type (`Int`, `Real`, `String`, functions, tensors, open rows, abstract
type variables) is refused as an axis. Since the enumeration is fixed by the type, a position on an
axis and an element of its type determine each other: $e_T$ is a bijection, and its inverse is the
mixed-radix rank `element_ordinal` computes ([`quivers.qiec.axes`][quivers.qiec.axes]).

## 2. Tensor types

A tensor type $E[T_1, \dots, T_k]$ has one dimension per axis. In the core, the dimension of an axis
$T$ is the extent $|T|$ carried together with $T$ (an
[`AxisExtent`][quivers.qiec.types.AxisExtent]), and the dimension of `Fin n` is the extent $n$
alone. Two tensor types are equal when their element types and dimensions are, so
$E[T] \neq E[U]$ for $T \neq U$ and $E[T] \neq E[\mathrm{Fin}\ |T|]$. The kernel checks that the
extent of a named dimension is the cardinality of its type (`qiec-axis`).

The elaborator puts the dimensions of every written tensor type in canonical order: named axes
first, stably sorted by the spelling of their types, then positional axes in written order. A
permutation of the axes of a written type therefore elaborates to the same type, and a tensor
type has one layout: the entry at elements $(t_1, \dots, t_k)$ of the axes in canonical order is
at positions $(e_{T_1}^{-1}(t_1), \dots, e_{T_k}^{-1}(t_k))$.

Because a dimension carries its axis, every operation on shapes keeps axis names: slicing off a
leading axis, the extent of a comprehension, the broadcast shape of a primitive applied to equally
shaped tensors, and the size of a plate. A static extent argument is an extent, not an axis, so a computation over
$E[\mathrm{Fin}\ n]$ instantiated at $n = |T|$ takes a positional tensor and refuses one over $T$.

## 3. Tabulation, selection, and reduction

$$
\frac{\Gamma, w : T \vdash e : B}{\Gamma \vdash \texttt{for}\ w : T.\ e \;:\; B[T]}
\qquad
\frac{\Gamma \vdash t : E[T_1, \dots, T_k] \quad \Gamma \vdash a : T_j}
     {\Gamma \vdash t[a] : E[T_1, \dots, T_{j-1}, T_{j+1}, \dots, T_k]}
$$

where $B[T]$ adds $T$ to the axes of a tensor-typed $B$ and the result is in canonical order, and
the axis $T_j$ selected by $a$ is the first unselected axis whose type is $a$'s ($\mathrm{Fin}\ n$
for an `Int`). Elaboration produces the kernel's existing terms:

- `for w : T. e` is a [`Comprehension`][quivers.qiec.terms.Comprehension] over the extent of $T$
  whose index $i$ is $w$'s position; $w$ is bound to $e_T(i)$ (Boolean comparisons, mixed-radix
  digits, and a conditional over constructor or label ranges) only when the body reads it as a
  value. A body that is a tensor whose axes would follow $T$ out of canonical order is tabulated
  first and then permuted by a comprehension over the canonical axes.
- `t[a]` is a chain of [`Gather`][quivers.qiec.terms.Gather] terms in canonical order, under a
  comprehension over the unselected axes. The position of $a$ is the binder's index when $a$ is a
  tabulation or reduction binder over $T_j$, a literal when $a$ is closed, and otherwise the
  mixed-radix rank of its parts, which a pure term computes only when $T_j$ is built from `Bool`,
  `Unit`, products, and records. A family or variant value is read only by a case analysis, so
  selecting by a run-time one is refused.
- `op over w : T. e` tabulates $e$ over $w$ and applies the kernel
  [`Reduction`][quivers.qiec.terms.Reduction] `op` to each slice along $w$'s axis. Several binders
  reduce one at a time, `op over v, w. e` as `op over v. op over w. e`, which every reduction
  admits since each is associative and commutative and its slices have one size.
- `w == a` for a binder $w$ over $T$ compares positions: $e_T$ is injective, so equal positions
  are equal elements.

Each form denotes the function it builds: the entry of `for w : T. e` at position $i$ is $e$ with
$w := e_T(i)$, and `(for w : T. e)[a]` is $e$ with $w := a$.

The machine computes that function on whole tensors. A comprehension and those directly nested in
it form one table over the product of their ranges, and its body runs once, mapped over the indices
by [`torch.func.vmap`][torch.func.vmap]. Two rewrites shape the mapped body, and both are exact
because the body is pure.

1. A comprehension inside the body that reads only enclosing indices and values in scope is a table
   of its own, over the enclosing indices it reads and its own indices. It is evaluated first, and
   the body selects its entry. A `let` of the body that it reads is substituted into it first.
   A comprehension under a function, a fold, or a conditional arm is not hoisted, because that part
   need not run at every index.
2. A selection `x[i, j]` of a tensor in scope by distinct indices becomes the slice of `x` that the
   mapping selects, which is a view. `for k, c, n. x[c, n] * tapers[k, n]` thus allocates its
   $K \times C \times N$ entries and nothing else.

A body that selects between two values is mapped once over the flattened product of the ranges. A
conditional whose condition varies with the index evaluates each arm only at the indices that take
it, so an arm never checks, refuses, or contributes a gradient where it is not selected. A check the
body makes holds at every index, as it would at one index. A nested table's checks are also checks
of the enclosing table's indices. Entries whose type is numbers, tensors, products, records, or
(under a tensor backend) laws are held as their tensors, stacked field by field. Other entry types
are host values whose content or payload shape varies with the index: strings, variants, families
of several constructors, functions, and laws under the reference backend. A table of them is a
tuple of host values, built one index at a time. The body is also evaluated one index at a time
over exact numbers, for a comprehension that builds laws under the reference backend (which reads
their arguments as host numbers), and for a comprehension holding a typed hole (each entry is a
separate suspension). In every other case, a value with no tensor form fails with
`tabulation:host-entry`, and a value varying with the index that is read as a host value fails with
`tabulation:host-control`.

## 4. The first-order boundary

The reference machine runs the checked module, whose types carry axis names. The compiled runtime
and every transpile target read the first-order module, in which
[`erase_axes`][quivers.qiec.erasure.erase_axes] has replaced every named extent by its plain extent.
A named and a positional dimension of one extent have one layout, so every run agrees with the
reference machine on the same positional arrays. A tensor type with positional axes only is the same
core type, byte for byte, whichever spelling wrote it.

An element of a finite family or sum has two forms in an erased module, and the module records which
one it holds in its [`ErasedForm`][quivers.qiec.erasure.ErasedForm]. A transpile target reads the
form in which every element is its position in the canonical order. A module that a host runs, such as
the result of [`discharge_module`][quivers.qiec.discharge.discharge_module], keeps each element as
itself, so that the host passes a constructor, or a law over constructors, at the type the source
declares. Checking an erased module checks the record first: the module must be unchanged by the
erasure it states, and only then are its terms typed up to that erasure.

## 5. Data binding

Labeled data for a tensor type is aligned to the canonical layout by
[`align_value`][quivers.qiec.axis_data.align_value]: the data's dimension names must be the type's
axis names, and on each axis the stated coordinates must be exactly the labels of $e_T$, each
stated once. A missing, an unknown, or a repeated coordinate, or a missing or repeated cell of a
table, is refused with the coordinate named, and nothing is reordered except by labels.

The aligned value is a function of the stated cells alone. Two tables that state the same cells
in different row orders, or an array and a table that state the same cells, align to equal values,
so a run and the digest of its data ([`FitCache`][quivers.incremental.fits.FitCache]) do not
depend on the order the data was written in.
