# Experiments

The [planner](plan.md) resolves each `experiment` declaration against its program and hashes
each point. The [runner](runner.md) executes those points and stores the result records by hash.
Inputs come from [pinned data readers](data.md), and an `infer` clause selects an inference
method from the [method table](methods.md). To compare records, use the
[reference checker](check.md). To export their provenance, use the
[W3C PROV and Workflow Run RO-Crate exporters](provenance.md). For authoring and execution, see
the [QVR forms](../../reference/qvr/experiments.md), their
[semantics](../../semantics/experiments.md), and the
[`qvr experiment` commands](../cli.md#qvr-experiment).