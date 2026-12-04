# Checked programs

The compiler returns a `CheckedProgram` when a program's calls cannot be expressed as compiled
steps. The morphism
[runs and scores](../../reference/qvr/probabilistic-programs.md#running-and-scoring) the checked
[Quivers Indexed Effect Core](../qiec/index.md) (QIEC) computation on the
[reference machine](../../developer/qiec.md#reference-evaluator). It passes tensor values
through the [effect handler](../../guides/effects.md#algebraic-effects-handlers) stack.
Inference algorithms such as MCMC and SVI read the latents from its trace and use the log joint
and its gradients as usual. The
[runtime provider reference](../../reference/qvr/execution-and-tooling.md#runtime-providers)
describes that interface.

The evaluator shares a pass across runs when the control flow and handlers permit it.
Its work report counts the passes, and a sampling run that reaches a different set of sites
from its trace raises an error.

::: quivers.effects.checked_program
