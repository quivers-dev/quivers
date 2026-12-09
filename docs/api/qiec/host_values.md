# Host values

A run's argument, an experiment's data, and a fit's input arrive as JSON and are read at the checked
type of the parameter they fill, as [JSON arguments](../../reference/qvr/execution-and-tooling.md#json-arguments)
describes. A stored run's value is read back at its type into the same form, so the value one
experiment returns can be the data of another ([reading another
experiment](../../reference/qvr/experiments.md#reading-another-experiment)).

::: quivers.qiec.host_values
