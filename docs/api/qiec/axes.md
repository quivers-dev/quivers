# Finite axes

An axis name in a checked tensor type determines its position and the order of its coordinates.
These operations give the corresponding layout to data readers and transpile targets. The
[finite-axis rules](../../semantics/finite-axes.md) state which types can index an axis and when
the names are erased.

::: quivers.qiec.axes

## Erasure

[`erase_axes`][quivers.qiec.erasure.erase_axes] removes the names once checking has used them, and holds
an element of a finite family or sum as its position in the canonical order.

::: quivers.qiec.erasure
