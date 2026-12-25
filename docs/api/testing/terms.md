# Test terms and values

A test term is a let-expression evaluated on the host.
[`TermEvaluator`](#quivers.testing.terms.TermEvaluator) sends an entry-point call to the
reference machine and constructs a data value for a constructor application, which the module's
checker types from the types its arguments state. Any other pure form
is typed by the module's checker through
[`elaborated_value`][quivers.dsl.term_elaboration.elaborated_value] and run on the reference
machine.
`quivers.testing.values` defines the values that tests use and how to compare and print them.

::: quivers.testing.terms

::: quivers.testing.values
