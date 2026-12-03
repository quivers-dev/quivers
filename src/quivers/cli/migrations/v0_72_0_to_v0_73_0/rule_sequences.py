"""Name sequences in rule schemata.

The release adds a name sequence ``z ... n`` as the first of the two
arguments of an application in a rule pattern. ``e(z ... n, B)`` stands for
``B`` at ``n = 0`` and for ``e(z_1, e(z_2, ... e(z_n, B)))`` otherwise, the
right fold dual to the left fold a slash spine ``Y |e z ... n`` writes, so
``Lam(z ... n, App(F, G |App z ... n))`` is the composition combinator of
degree ``n``: it binds the ``n`` names the spine applies ``G`` to. The
sequence shares its variable's length with the rule's spines, and
instantiating the schema replaces it by the nested applications it stands
for (`quivers.dsl.deduction_schemata.instantiate`).

Hop kind: identity. The new production is an identifier followed by
``...`` among an application's arguments. v0.72.0 has no ``...`` token at
all (its grammar never writes one), so no v0.72.0 source contains the form,
and an application's arguments that v0.72.0 admits (object expressions and
numerals) keep their trees: the probe below parses rule patterns with
identifiers, numerals, nested applications, and binders at both revisions
to identical trees. A v0.72.0 deduction has no schema and so no sequence;
its rules instantiate to themselves and mean what they meant.

Probe: rule patterns whose applications take identifiers, numerals, nested
applications, and a binder application ``Lam(x, App(F, x))``, in premises
and conclusions; identical at v0.72.0 and HEAD.

Keywords: none (``...`` is punctuation, and the sequence's variable and
length are identifiers).

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

_APPLICATIONS = b"""object Word : FinSet 8

deduction Meanings : Word -> Word [start=S, depth=4, tolerance=0.0]
    atoms S, NP, Fwd, Bwd, span, App, Var, kim, sleeps
    binders Lam
    rule fa : span(I, K, Fwd(X, Y), F), span(K, J, Y, A) |- span(I, J, X, App(F, A))
    rule ba : span(I, K, Y, A), span(K, J, Bwd(X, Y), F) |- span(I, J, X, App(F, A))
    rule raise : span(I, J, NP, M) |- span(I, J, Fwd(S, Bwd(S, NP)), Lam(f, App(Var(f), M)))
    rule fc : span(I, K, Fwd(X, Y), F), span(K, J, Fwd(Y, Z), G) |- span(I, J, Fwd(X, Z), Lam(z, App(F, App(G, Var(z)))))
    rule start : |- span(0, 0, S, kim)
    lexicon
        "Kim" : NP = kim
        "sleeps" : Bwd(S, NP) = sleeps
"""

FEATURE = Feature(
    name="rule_sequences",
    probes=(IdentityProbe(name="rule-applications", source=_APPLICATIONS),),
)
"""The identity contribution of rule-schema name sequences to the release hop."""

__all__: list[str] = []
