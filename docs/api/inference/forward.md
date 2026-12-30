# Forward runs

Use `forward_runs` to run a program forward many times at once. An input of `B`
rows run `repeats` times makes `repeats * B` independent runs. They are made as
one run mapped over positions, so no Python loop visits a run or a draw. A value
given at a site, a `let` binding, or host data is given either one per run, along
a leading axis of length `B`, or once for every run to share.

```python
import torch
from quivers.dsl import loads
from quivers.inference import forward_runs

program = loads("""object Row : FinSet 5
program model : Row -> Real 1
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Normal(loc=mu, scale=1.0)
    report mean_y = mean(y)
    return y
export model
""").morphism

prior = forward_runs(program, torch.zeros(1, 1), repeats=1000)
assert prior.sites["mu"].shape == (1000, 1)

particles = torch.randn(1000, 1)
simulated = forward_runs(program, torch.zeros(1000, 1), {"mu": particles})
assert simulated.sites["y"].shape == (1000, 5)
assert simulated.bindings["mean_y"].shape[0] == 1000
assert simulated.log_densities["mu"].shape == (1000,)
```

The runs draw and do not score their draws. A value given at a site is checked
against its family's support, and its log density is returned in
`ForwardRuns.log_densities`. Use [`trace`](trace.md) to record the density of
every site.

A program whose run is a straight chain of binds with no handler on the stack
beyond interventions compiles to a plan. Its mapped run is recorded once per
layout of the values given, as the operations beneath the mapping, and later calls
replay that record. Any other program runs on the reference machine, mapped the
same way.

::: quivers.inference.forward

::: quivers._positions.RefusedRunError
