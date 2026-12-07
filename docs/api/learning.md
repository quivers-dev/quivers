# Finite learning

Learning plans specialize a checked edit channel and a typed proof query.
QVR computations declared with `infer learn` use the same plan checker and
executor as the Python API.

Python options and checked plans are immutable `dx.Model` records. Use
`spec.with_(steps=12)` to validate a revised specification before checking
its edit and proof support.

::: quivers.learning.plan.TrainingSpec

::: quivers.learning.plan.CheckedPlan

::: quivers.learning.structured.check_plan

::: quivers.learning.run_plan
