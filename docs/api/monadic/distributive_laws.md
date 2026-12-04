# Distributive Laws

To turn a list of optional values into an optional list, we need a rule for how a missing
element affects the whole list. A
[distributive law](https://ncatlab.org/nlab/show/distributive+law) governs this exchange of two
layers. It must preserve the units and multiplications of the two structures
[@beck1969distributive]. The [guide](../../guides/monadic.md#distributive-laws) and the abstract
`DistributiveLaw` interface describe the required equations.

::: quivers.monadic.distributive_laws
