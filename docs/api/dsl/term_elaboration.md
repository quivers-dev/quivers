# Term elaboration

A tool that reads one pure expression outside a declaration, such as a test term or an experiment's
binding, types it with the module's own checker. `checked_elaborator` gives the elaborator of a
checked module, and `elaborated_value` lowers an expression in a context of typed locals to a
computation of the locals it reads, which the reference machine runs as it runs any computation of
the module.

::: quivers.dsl.term_elaboration
