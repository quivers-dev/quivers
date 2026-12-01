# Experiments

`quivers.experiments` resolves, hashes, runs, checks, and exports `experiment` declarations: the
[plan](plan.md) resolves an experiment against its program and computes every point's hash, the
[runner](runner.md) runs the points and stores their records under those hashes, the
[data](data.md) module reads pinned data files, the [method table](methods.md) declares the
inference methods an `infer` clause can name, the [reference check](check.md) compares runs with
stored results, and [provenance](provenance.md) exports W3C PROV accounts and Workflow Run
RO-Crates. The surface is in [Experiments](../../reference/qvr/experiments.md), the rules in
[the semantics](../../semantics/experiments.md), and the commands in
[`qvr experiment`](../cli.md#qvr-experiment).
