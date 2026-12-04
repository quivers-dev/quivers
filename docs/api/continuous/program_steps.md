# Program Steps

The records below describe what a
[`MonadicProgram`](programs.md#quivers.continuous.programs.MonadicProgram) does in an
environment of named values ([program structure](../../guides/programs.md#program-structure)).
[`Draw`](#quivers.continuous.program_steps.Draw) binds a sample. An
[`Observe`](#quivers.continuous.program_steps.Observe) scores a response and
[`Score`](#quivers.continuous.program_steps.Score) adds a log weight directly.
[`Let`](#quivers.continuous.program_steps.Let) binds a deterministic value. A
[`Call`](#quivers.continuous.program_steps.Call) evaluates a subprogram in place, and a
[`Scan`](#quivers.continuous.program_steps.Scan) runs a step program at each position
of a sequence.

To declare a score that sums over [units](../../semantics/programs.md#271-units-and-row-scores),
use [`UnitFactorization`](#quivers.continuous.program_steps.UnitFactorization).
An observation whose density comes from a score draws through a
[`ResponseLaw`](#quivers.continuous.program_steps.ResponseLaw).
[`RunConditions`](#quivers.continuous.program_steps.RunConditions) identifies factors
omitted in a particular run. Each step that owns a factor defines its function
under those conditions.

[`Indexed`](#quivers.continuous.program_steps.Indexed) selects from a collection.
[`reading`](#quivers.continuous.program_steps.reading) declares the bindings a step
function reads. The `batched` field or
[`mappable`](#quivers.continuous.program_steps.mappable) states whether it can
evaluate [many positions](../../guides/inference-mcmc.md#densities-at-many-positions)
at once. The QVR compiler emits the same step records used to assemble a
[program in Python](../../guides/programs.md#building-programs-in-python).

::: quivers.continuous.program_steps
