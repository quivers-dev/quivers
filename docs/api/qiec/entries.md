# Entry points

A checked module exposes each named program or computation as an *entry point* with a description
of [its inputs](../../tutorials/qvr/13-release-workflow.md#2-inspect-the-public-boundary).
[`entry_points`](../../reference/qvr/execution-and-tooling.md#list-entry-points) lists them.
`invoke_entry` runs the chosen entry for the command line, the REPL, or Python. For posterior
inference, the caller also selects an algorithm and its settings. `run_drawing` runs a computation
as an entry and a test's call run it, serving from the seeded generator the `Random` instances its
row leaves open.

::: quivers.qiec.entries
