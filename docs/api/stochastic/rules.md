# Rule Systems

A [rule](../../semantics/schemas.md#5-rule-declarations) identifies the
constituent derived from its premises. A `RuleSystem` stores the binary and
unary rules as index tensors. The `+` operator combines two systems, retaining
the left operand's weight for any duplicate rule. To use the result as a
[probabilistic grammar](../../examples/schema-chart-parser.md), normalize its
rule weights.

When a rule system carries log weights, `ChartParser` adds them to the chart's
combination scores. It initializes one `nn.Parameter` entry per binary or unary
rule, or uses fixed buffers with `learnable_rule_weights=False`.

The functions `ccg_rules` and `lambek_rules` instantiate
[rule schema](biclosed.md) presets for a category system. A custom grammar
can combine schema primitives with `|`.

::: quivers.stochastic._rule_system

::: quivers.stochastic.rules
    options:
      filters: ["!^_", "!^RuleSystem$"]
