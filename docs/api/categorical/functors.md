# Functors

When we [map functions over a list](../../guides/categorical.md#functors), mapping $f$ and then
$g$ agrees with mapping their composite. A [functor](https://ncatlab.org/nlab/show/functor) is a
map of objects and arrows that preserves this equation and identities [@maclane1998categories].
`Functor` has identity, composite, and [free monoid](https://en.wikipedia.org/wiki/Free_monoid)
instances. Its word instance maps words to words of the same length and satisfies the functor
equations when the `Algebra` is a `Semiring`.

::: quivers.categorical.functors
    options:
      filters:
        - "!^_"
        - "!^[A-Z][A-Z0-9_]*$"

## Package constants

The singletons of `quivers.categorical`.

::: quivers.categorical
    options:
      members:
        - IDENTITY
        - EMPTY
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
