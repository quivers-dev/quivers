# `quivers.diagnostics.calibration`

To check an inference procedure with
[simulation-based calibration](../../guides/analysis-fitting-and-diagnostics.md#simulation-based-calibration),
draw parameters from the prior, simulate data, and fit the program to the simulated
data [@talts2018sbc]. Rank each simulated quantity among its $L$ posterior draws.
An exact procedure gives a uniform rank on `{0, ..., L}` when ties are broken
at random, including for discrete quantities.

The simultaneous ECDF statistic uses the exact discrete null [@sailynoja2022graphical].
Clopper-Pearson intervals assess coverage of the central rank band against its exact
null mass [@clopper1934binomial]. Quantities that also read the data can expose
miscalibration that parameter ranks miss [@modrak2025sbc].

::: quivers.diagnostics.calibration
