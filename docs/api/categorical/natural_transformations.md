# Natural Transformations

For each object, a
[natural transformation](https://ncatlab.org/nlab/show/natural+transformation) gives a map from
the output of one [functor](https://ncatlab.org/nlab/show/functor) to the output of another
[@maclane1998categories]. The
[naturality equation](../../guides/categorical.md#natural-transformations) requires the
component maps to commute with the images of each arrow. The module defines the
`NaturalTransformation` interface and implementations specified by their components.

::: quivers.categorical.natural_transformations
