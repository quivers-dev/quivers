# Yoneda

A representable [presheaf](https://ncatlab.org/nlab/show/presheaf) records maps into a given
object. By the [Yoneda lemma](https://ncatlab.org/nlab/show/Yoneda+lemma), to specify a
[natural transformation](https://ncatlab.org/nlab/show/natural+transformation) out of that
presheaf it suffices to give its value at the object's identity map [@kelly1982basic]. The
[finite implementation](../../guides/enriched.md#yoneda) uses tensors for these maps and
evaluates the corresponding equations.

::: quivers.enriched.yoneda
