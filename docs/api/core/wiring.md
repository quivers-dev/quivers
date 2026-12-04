# Wiring

The repeated label in the [einsum](https://docs.pytorch.org/docs/stable/generated/torch.einsum.html)
expression [`ij,jk->ik`](../../guides/dsl-contractions.md#worked-example-bilinear-scoring)
identifies the two tensors' axes for `j`. The result keeps `i` and `k` and
reduces over `j`. A [wiring](../../guides/transformations.md#wiring-spec) sets
these axis correspondences, while the composition rule gives the reduction,
for instance a sum or a minimum.

The same notation extends binary composition to any number of input tensors.
An algebra of wiring diagrams requires the equations of that algebra to hold
[@spivak2013operad; @vagner2015algebras].

::: quivers.core.wiring
