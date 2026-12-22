"""Migrate released v0.96.0 QVR to the working grammar.

One change of meaning needs no rewrite and is recorded here: the generated
``Σ.S.subst.V(t, index, value)`` weakens ``value`` only past the binders it
crosses. A call at an ``index`` above ``0`` with an open ``value`` returns
a different term than at v0.96.0, which also weakened ``value`` by
``index``; calls at index ``0``, ``Σ.S.instantiate.V``, and closed values
are unchanged. No source spells the old result, so the hop rewrites
nothing; a program that compensated for the old weakening by lowering its
value must drop that step. A search of the repository corpus and the
package workspaces found no call at a nonzero index.

Two engine fixes change what a released deduction derives, with no rewrite
either, since the released engines disagreed with each other and no source
chose between them. Goal-directed search, the agenda and the certificate
checker read an argument of an ``index`` sort as a de Bruijn reference, as
the closure and the generated term operations did, so shifting under a
binder renumbers it. And an instantiation ``P[t]`` whose body names the
parameter other than as a variable of its sort is ill-sorted and has no
instance, where the closure kept the occurrence and search replaced it. A
released deduction whose items hold an index-sorted argument under a
binder, or instantiate a body that names its parameter that way, may derive
different items in those engines; every engine now derives what the
closure did. A search of the repository corpus, its fenced documentation
blocks and test sources, and the package workspaces found no syntax with an
``index`` sort, so no released deduction holds such an argument.

Every other change of the release is a feature of this package, each
module stating its probe or its rewrite and refusal.
"""

from quivers.cli.migrations._features import discover_features, migrate_with

SOURCE_REVISION = "v0.96.0"
TARGET_REVISION = "HEAD"
FEATURES = discover_features(__name__, __path__)
SOURCE_RULE_COVERAGE: frozenset[str] = frozenset().union(
    *(feature.source_rule_coverage for feature in FEATURES)
)


def migrate(source: bytes) -> bytes:
    """Validate both revisions and apply the release's feature rewrites.

    Parameters
    ----------
    source : bytes
        A whole file of v0.96.0 source.

    Returns
    -------
    bytes
        The file in the working grammar, every feature's rewrites applied.

    Raises
    ------
    MigrationError
        If the source does not parse at v0.96.0, a feature refuses a
        construct, two edits overlap, the output ends a line in whitespace,
        or the output does not parse at HEAD.
    """
    return migrate_with(
        FEATURES,
        source,
        source_revision=SOURCE_REVISION,
        target_revision=TARGET_REVISION,
    )


__all__: list[str] = []
