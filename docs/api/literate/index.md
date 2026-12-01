# Literate modules

A literate `.qvr.md` module is read as text by `quivers.dsl.literate`
([blocks](blocks.md), [tangling](tangle.md), [prose references](prose.md), and
[directives](directives.md)), and checked by `quivers.literate`: its [examples](examples.md) run
as tests, its [references](references.md) resolve like code, its experiment results are
[woven](weave.md) and checked for staleness, and the documentation's pages compile as the
[modules they contain](documents.md). The surface is in
[Literate modules](../../reference/qvr/literate-modules.md) and the rules in
[the semantics](../../semantics/literate-modules.md).
