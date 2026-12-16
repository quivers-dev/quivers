# Scan Morphism

`ScanMorphism(cell)` applies a [scan cell](../../reference/qvr/probabilistic-programs.md#scans)
at each position. Like a [time-series transition](../../tutorials/qvr/05-time-series.md#scan-for-left-to-right-evaluation),
the cell reads the current input and previous state to draw the next state.
`ScanMorphism.rsample(x)` returns the final state by default. Set `outputs="all"`
for the trajectory of shape `(batch, seq_len, hidden_dim)`. With `reverse=True`,
the scan visits positions from last to first and still returns and scores
trajectories in input order.

`ScanMorphism.rsample_trajectory(x)` draws every state, and `ScanMorphism.log_prob(x, trajectory)`
scores a trajectory as the sum of the log densities of its steps. A final state alone is refused,
since its density is a marginal over the earlier states.
`ScanMorphism.log_joint(x, hidden_states)` sums the same log densities and accepts the trajectory
of hidden states either as a positional tensor or as a `{state_key: tensor}` dictionary, with
`state_key` defaulting to `"h"`.

`ScanMorphism` is the scan as a standalone morphism. Inside a
[`MonadicProgram`][quivers.continuous.MonadicProgram], the compiler binds
every scan with a [`Scan`][quivers.continuous.Scan] step instead, whose
step's sites are sites of the program, each one stacked site under its
label whose value has the shape `(batch, T, ...)`. A
stochastic morphism cell draws at the scan's binding, and a program cell's
sites keep their own labels. A program refuses a draw from a
`ScanMorphism`.

::: quivers.continuous.scan
