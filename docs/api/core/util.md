# Utilities

Clamping keeps fuzzy computations away from singularities such as the logarithm
of zero. It also moves exact boundary values and changes
[gradients](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html#computing-gradients)
near those values [@pytorchAutogradTutorial]. The change can affect a model that
distinguishes impossible events from very unlikely ones, or one that
[learns morphism parameters](../../guides/morphisms.md#learning-and-gradients).
The helpers are importable from `quivers.core`. The
[core overview](objects.md#package-constants) gives the default margin `EPS`.

::: quivers.core._util
    options:
      filters:
        - "!^_"
        - "!^EPS$"
