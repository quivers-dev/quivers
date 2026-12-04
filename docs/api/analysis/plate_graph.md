# Plate graphs

A [plate graph](../../guides/repl-and-lsp.md#program-exploration) records the dependencies of
sample sites and the index sets over which they repeat [@koller2009probabilistic]. In
[plate notation](https://en.wikipedia.org/wiki/Plate_notation), for instance, the model's
[indexing](../../guides/dsl-programs-and-lets.md#indexed-bind-plate) distinguishes an item
effect drawn per observation from one shared across observations. That distinction determines
the conditional independences of the observations.

::: quivers.analysis.plate_graph
