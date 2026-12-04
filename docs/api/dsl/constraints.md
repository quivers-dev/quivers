# Constraint Solver

`check_constraints(module)` checks well-formedness directly on a parsed `Module`. An invalid
residuated context, an effect name that violates the naming convention, or a misspelled bundle
member can thus produce a diagnostic before
[compilation](../../guides/dsl-overview.md#error-handling). Elaboration and type checking apply
further constraints after name resolution.

```python
from quivers.dsl import Violation, check_constraints
```

::: quivers.dsl.constraints
