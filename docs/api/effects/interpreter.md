# Interpreter

`run_program` represents a `MonadicProgram` as a [Quivers Indexed Effect Core](../qiec/index.md)
(QIEC) computation and evaluates it on the
[reference machine](../../developer/qiec.md#reference-evaluator)
[@plotkin2009handlers; @bauer2015programming]. It installs the active `random` and `score`
handlers around the computation and executes Python steps through `Compute` handlers over
PyTorch. The installed handlers determine what value a draw receives and
[what score an observation adds](../../guides/inference-foundations.md#conditioning-on-observations).
Install a `TraceHandler` first to obtain an
[execution trace](../../tutorials/python/05-variational-inference.md#tracing-the-model).

::: quivers.effects.interpreter

## Data layout

`host_layout` decides whether a datum is one value every run of a call shares or one value per
run, for programs compiled to native steps and for programs that run their checked computation.
[Input rows are independent runs](../../guides/inference-foundations.md#input-rows-are-independent-runs)
states the rule.

::: quivers.effects.host_layout
