# Point-Estimate Fitting

To fit the learnable log weights $\mathbf{w}$, `adam_fit_deduction` maximizes
$\sum_n \log Z(s_n; \mathbf{w})$, optionally with an isotropic Normal
[prior](bayes.md). This objective is a corpus log likelihood when the grammar is
normalized. Each $\log Z$ is the chart's exact
[fixed point](https://en.wikipedia.org/wiki/Fixed_point_(mathematics)) in the
[log semiring](https://en.wikipedia.org/wiki/Log_semiring)
([charts as differentiable values](../../../guides/deduction.md#charts-as-first-class-differentiable-values)).
Differentiating the chart gives $\nabla_\mathbf{w} \log Z(s; \mathbf{w}) = \mathbb{E}_{d \mid s}[\phi(d)]$,
the expected feature counts computed by inside-outside [@goodman1999semiring].

::: quivers.stochastic.deduction.fit
