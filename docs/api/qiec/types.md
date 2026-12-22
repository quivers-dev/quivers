# Types

Static terms describe types, indices, shapes, and effect references in the core
([family declarations](../../reference/qvr/types-and-indexed-families.md#family-declarations)).
A [vector's length index](../../tutorials/qvr/09-indexed-data.md#2-fold-without-a-shape-check),
for instance, constrains how many elements it contains. The checker carries that constraint
through constructor applications and computations. The module also renders these terms as text.

A size is a polynomial in Nat variables. [`IndexProduct`][quivers.qiec.types.IndexProduct]
is a monomial, a product of variables in canonical order, and
[`IndexSum`][quivers.qiec.types.IndexSum] a sum of variables and monomials with
a nonnegative constant. [`add_indices`][quivers.qiec.types.add_indices] and
[`multiply_indices`][quivers.qiec.types.multiply_indices] return the normal
form of a sum or product, so equal sizes are equal terms;
[`divide_indices`][quivers.qiec.types.divide_indices] gives the exact
quotient by a monomial, when there is one;
[`shift_index`][quivers.qiec.types.shift_index] adds an offset or removes one
already proved present in the constant part; and
[`evaluate_index`][quivers.qiec.types.evaluate_index] gives the number a size
denotes once its variables have values. Rigid identities survive every
operation. The checked source forms are `nat_add(n, 1)` and `nat_mul(n, m)`,
described in the
[index reference](../../reference/qvr/types-and-indexed-families.md#natural-number-extent-arithmetic).

`solve_index_equation` cancels affine terms only when the solution remains
a representable nonnegative Nat expression. `infer_index_extents` solves
exact shape equations, a product once all but one of its factors are known,
reports inconsistent or nonintegral evidence, and leaves underdetermined
variables unbound. Neither helper guesses that
unrelated axes coincide because their extents happen to agree.
[`solve_extent`][quivers.qiec.index_arithmetic.solve_extent] solves an
equation in which one side may be an extent outside Nat arithmetic, such as
an abstract alphabet's hidden cardinality: it binds an open variable that is
a whole side to the other side, and leaves every other such equation
unsolved.

::: quivers.qiec.types

::: quivers.qiec.index_arithmetic
