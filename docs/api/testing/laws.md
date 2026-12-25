# Signature laws

[`law_at_instance`](#quivers.testing.laws.law_at_instance) tests one law of a signature at a
module that matches it, at generated values of the law's variables, when the law's carriers
cannot all be listed ([signatures and functors](../../reference/qvr/signatures-and-functors.md#laws)).
It reads the law as a [`SignatureLawText`][quivers.dsl.modules.SignatureLawText], which holds the law
as written and what realizes each name it takes from the signature's scope.
A law that cannot be typed at the instance raises
[`LawUntestable`](#quivers.testing.laws.LawUntestable), and a failing assignment is reported,
shrunk, as a [`LawFailure`](#quivers.testing.laws.LawFailure).

::: quivers.testing.laws
