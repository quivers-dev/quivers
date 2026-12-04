# Optics

A [lens](https://ncatlab.org/nlab/show/lens+%28in+computer+science%29)
[focuses on a product component](../../guides/enriched.md#optics) and keeps the information
needed to rebuild the product. `Lens.put` writes the component back. The lens laws specify how
this operation interacts with reading [@foster2007combinators]. A `Prism` selects a tagged
alternative, and an `Adapter` checks that its two morphisms are inverses. The finite-tensor
implementations also include `Grate`. `compose_optics` combines two optics in a `ComposedOptic`.

::: quivers.enriched.optics
