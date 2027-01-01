"""Registry of structural one-hop ``.qvr`` source migrations.

Each adjacent-pair migrator is a callable ``bytes -> bytes`` built
on the panproto pipeline in `quivers.cli.migrations._common`:
parse with the source revision's tree-sitter parser, build the
target schema by walking the source parse tree and emitting target
vertices/edges/constraints, then emit canonical target bytes via
the target revision's ``emit_pretty``. The third stage is grammar-
bound by panproto: a target schema that does not satisfy the target
grammar's rules cannot emit.

The `CHAIN` tuple lists releases in chronological order with
``"HEAD"`` always last. Each adjacent pair ``(CHAIN[i], CHAIN[i+1])``
must have a registered migrator in `MIGRATORS`.
`compose_migration` walks ``CHAIN`` between any two listed
releases and composes the intermediate hops into a single
``bytes -> bytes`` callable.

During development the newest released revision migrates to ``"HEAD"``
through one release hop package (``v<released>_to_v<next>``), whose
feature modules each contribute span-edit collectors; see
`quivers.cli.migrations._features`. That edge is *open*: the working
grammar may or may not differ from the released one yet.

To prepare a release:

1. Freeze the working grammar as an immutable parser snapshot under
   ``grammars/qvr/vcs/parsers/v<next>`` and pin its asset hashes and
   panproto schema commit in `quivers._grammar_manifest`.
2. Set the release hop's ``TARGET_REVISION`` to ``"v<next>"``.
3. Insert ``"v<next>"`` immediately before ``"HEAD"`` in `CHAIN` and
   register the explicit identity migrator for ``("v<next>", "HEAD")``.

The ``qvr migrate`` CLI consumes `compose_migration` and is
agnostic to which pairs are registered.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import panproto

from quivers.cli.migrations import _identity
from quivers.cli.migrations import v0_2_0_to_v0_3_0 as _hop_2_3
from quivers.cli.migrations import v0_3_0_to_v0_4_0 as _hop_3_4
from quivers.cli.migrations import v0_4_0_to_v0_5_0 as _hop_4_5
from quivers.cli.migrations import v0_5_0_to_v0_6_0 as _hop_5_6
from quivers.cli.migrations import v0_6_0_to_v0_7_0 as _hop_6_7
from quivers.cli.migrations import v0_7_0_to_v0_9_0 as _hop_7_9
from quivers.cli.migrations import v0_10_0_to_v0_11_0 as _hop_10_11
from quivers.cli.migrations import v0_11_0_to_v0_14_0 as _hop_11_14
from quivers.cli.migrations import v0_14_0_to_v0_15_0 as _hop_14_15
from quivers.cli.migrations import v0_18_0_to_v0_19_0 as _hop_18_19
from quivers.cli.migrations import v0_19_0_to_v0_62_0 as _hop_19_62
from quivers.cli.migrations import v0_62_0_to_v0_64_2 as _hop_62_64
from quivers.cli.migrations import v0_64_2_to_v0_65_0 as _hop_64_65
from quivers.cli.migrations import v0_67_0_to_v0_68_0 as _hop_67_68
from quivers.cli.migrations import (
    explicit_model_bindings_to_site_estimator_groups as _hop_site_groups,
)
from quivers.cli.migrations import legacy_score_heads_to_head as _hop_score_heads
from quivers.cli.migrations import named_law_values_to_model_binds as _hop_model_binds
from quivers.cli.migrations import v0_71_0_to_named_law_values as _hop_law_values
from quivers.cli.migrations import weighted_total_long_to_head as _hop_weighted_total
from quivers.cli.migrations import v0_72_0_to_v0_73_0 as _hop_release
from quivers.cli.migrations import _v0_74_0_to_v0_75_0 as _hop_74_75
from quivers.cli.migrations import v0_75_0_to_v0_76_0 as _hop_75_76
from quivers.cli.migrations import v0_76_0_to_v0_77_0 as _hop_76_77
from quivers.cli.migrations import v0_77_0_to_v0_78_0 as _hop_77_78
from quivers.cli.migrations import v0_83_0_to_v0_84_0 as _hop_83_84
from quivers.cli.migrations import v0_85_0_to_v0_86_0 as _hop_85_86
from quivers.cli.migrations import v0_89_0_to_v0_90_0 as _hop_89_90
from quivers.cli.migrations import v0_96_0_to_v0_97_0 as _hop_96_97
from quivers.cli.migrations import v0_97_0_to_v0_98_0 as _hop_97_98
from quivers.cli.migrations import v0_98_0_to_v0_99_0 as _hop_98_99
from quivers.cli.migrations._common import MigrationError, parse_validated_source
from quivers.cli.migrations._features import Feature
from quivers.cli.migrations._finished import checking_results, handled_codes
from quivers.cli.migrations._unit import (
    CheckKey,
    CheckedFile,
    FileMigrationError,
    MigrationNote,
    MigrationUnit,
    UnitFile,
    UnitMigration,
    UnitMigrator,
)
from quivers._grammar_manifest import SCHEMA_COMMITS, revisions_are_identical
from quivers.cli.migrations._vcs import (
    BlameReport,
    DiffCoverageReport,
    _open_repo,
    blame_kind,
    check_chain_coverage,
    commit_id_for,
    diff_coverage,
)

if TYPE_CHECKING:
    from panproto._native import JsonValue

_Migrator = Callable[[bytes], bytes]


CHAIN: tuple[str, ...] = (
    "v0.2.0",
    "v0.3.0",
    "v0.4.0",
    "v0.5.0",
    "v0.6.0",
    "v0.7.0",
    "v0.9.0",
    "v0.10.0",
    "v0.11.0",
    "v0.14.0",
    "v0.15.0",
    "v0.16.0",
    "v0.17.0",
    "v0.18.0",
    "v0.19.0",
    "v0.62.0",
    "v0.64.2",
    "v0.65.0",
    "v0.66.0",
    "v0.67.0",
    "v0.68.0",
    "v0.69.0",
    "v0.70.0",
    _hop_weighted_total.SOURCE_REVISION,
    _hop_score_heads.SOURCE_REVISION,
    _hop_law_values.SOURCE_REVISION,
    _hop_model_binds.SOURCE_REVISION,
    _hop_site_groups.SOURCE_REVISION,
    _hop_site_groups.TARGET_REVISION,
    _hop_release.TARGET_REVISION,
    _hop_74_75.SOURCE_REVISION,
    _hop_74_75.TARGET_REVISION,
    _hop_75_76.TARGET_REVISION,
    _hop_76_77.TARGET_REVISION,
    _hop_77_78.TARGET_REVISION,
    "v0.79.0",
    "v0.80.0",
    "v0.81.0",
    "v0.82.0",
    _hop_83_84.SOURCE_REVISION,
    _hop_83_84.TARGET_REVISION,
    _hop_85_86.SOURCE_REVISION,
    _hop_85_86.TARGET_REVISION,
    "v0.87.0",
    "v0.88.0",
    "v0.89.0",
    _hop_89_90.TARGET_REVISION,
    "v0.91.0",
    "v0.92.0",
    "v0.93.0",
    "v0.94.0",
    "v0.95.0",
    _hop_96_97.SOURCE_REVISION,
    _hop_96_97.TARGET_REVISION,
    _hop_97_98.TARGET_REVISION,
    _hop_98_99.TARGET_REVISION,
    "v0.100.0",
    "HEAD",
)
"""The QVR grammar releases a migration can start or end at, oldest
first, with ``"HEAD"`` (the current grammar) always last."""


# Commit-id index: maps each `CHAIN` release name to its
# panproto VCS commit id, computed once at module-import time.
# Released tags resolve directly; releases whose grammar is byte-
# identical to a predecessor share that predecessor's commit;
# the explicit final ``HEAD`` entry resolves to the VCS head.
_COMMIT_IDS: dict[str, str] = {}


def _build_commit_index() -> dict[str, str]:
    """Resolve `CHAIN` through its explicit schema-commit manifest."""
    if set(CHAIN) != set(SCHEMA_COMMITS):
        raise MigrationError(
            "migration chain and schema-commit manifest have different revisions"
        )
    out: dict[str, str] = {}
    for ref in CHAIN:
        expected = SCHEMA_COMMITS[ref]
        resolved = commit_id_for(ref)
        if resolved and resolved != expected:
            raise MigrationError(
                f"schema ref {ref!r} resolves to {resolved}, but the migration "
                f"manifest pins {expected}"
            )
        # Some releases deliberately share a schema commit and therefore
        # have no separate panproto tag. The manifest is the only permitted
        # alias mechanism; never infer an alias from tag ordering.
        out[ref] = expected
    return out


def commit_id(ref: str) -> str:
    """Resolve a release name to its pinned panproto VCS commit id.

    The commit ids come from the schema-commit manifest and are
    computed once, on first call.

    Parameters
    ----------
    ref : str
        A release name in `CHAIN`, such as ``"v0.19.0"`` or ``"HEAD"``.

    Returns
    -------
    str
        The commit id, or ``""`` when ``ref`` is not in `CHAIN`.

    Raises
    ------
    MigrationError
        When the manifest disagrees with `CHAIN` or with the VCS tags.
    """
    if not _COMMIT_IDS:
        _COMMIT_IDS.update(_build_commit_index())
    return _COMMIT_IDS.get(ref, "")


MIGRATORS: dict[tuple[str, str], _Migrator] = {
    ("v0.2.0", "v0.3.0"): _hop_2_3.migrate,
    ("v0.3.0", "v0.4.0"): _hop_3_4.migrate,
    ("v0.4.0", "v0.5.0"): _hop_4_5.migrate,
    ("v0.5.0", "v0.6.0"): _hop_5_6.migrate,
    ("v0.6.0", "v0.7.0"): _hop_6_7.migrate,
    ("v0.7.0", "v0.9.0"): _hop_7_9.migrate,
    ("v0.9.0", "v0.10.0"): _identity.migrator(
        "v0.9.0", "v0.10.0", resolve_commit=commit_id
    ),
    ("v0.10.0", "v0.11.0"): _hop_10_11.migrate,
    ("v0.11.0", "v0.14.0"): _hop_11_14.migrate,
    ("v0.14.0", "v0.15.0"): _hop_14_15.migrate,
    ("v0.15.0", "v0.16.0"): _identity.migrator(
        "v0.15.0", "v0.16.0", resolve_commit=commit_id
    ),
    ("v0.16.0", "v0.17.0"): _identity.migrator(
        "v0.16.0", "v0.17.0", resolve_commit=commit_id
    ),
    ("v0.17.0", "v0.18.0"): _identity.migrator(
        "v0.17.0", "v0.18.0", resolve_commit=commit_id
    ),
    ("v0.18.0", "v0.19.0"): _hop_18_19.migrate,
    ("v0.19.0", "v0.62.0"): _hop_19_62.migrate,
    ("v0.62.0", "v0.64.2"): _hop_62_64.migrate,
    ("v0.64.2", "v0.65.0"): _hop_64_65.migrate,
    ("v0.65.0", "v0.66.0"): _identity.migrator(
        "v0.65.0", "v0.66.0", resolve_commit=commit_id
    ),
    ("v0.66.0", "v0.67.0"): _identity.migrator(
        "v0.66.0", "v0.67.0", resolve_commit=commit_id
    ),
    ("v0.67.0", "v0.68.0"): _hop_67_68.migrate,
    ("v0.68.0", "v0.69.0"): _identity.migrator(
        "v0.68.0", "v0.69.0", resolve_commit=commit_id
    ),
    ("v0.69.0", "v0.70.0"): _identity.migrator(
        "v0.69.0", "v0.70.0", resolve_commit=commit_id
    ),
    ("v0.70.0", _hop_weighted_total.SOURCE_REVISION): _hop_weighted_total.from_release,
    (
        _hop_weighted_total.SOURCE_REVISION,
        _hop_score_heads.SOURCE_REVISION,
    ): _hop_weighted_total.migrate,
    (
        _hop_score_heads.SOURCE_REVISION,
        _hop_law_values.SOURCE_REVISION,
    ): _hop_score_heads.migrate,
    (
        _hop_law_values.SOURCE_REVISION,
        _hop_law_values.TARGET_REVISION,
    ): _hop_law_values.migrate,
    (
        _hop_model_binds.SOURCE_REVISION,
        _hop_site_groups.SOURCE_REVISION,
    ): _hop_model_binds.migrate,
    (_hop_site_groups.SOURCE_REVISION, _hop_site_groups.TARGET_REVISION): (
        _hop_site_groups.migrate
    ),
    (_hop_release.SOURCE_REVISION, _hop_release.TARGET_REVISION): (
        _hop_release.migrate
    ),
    (_hop_release.TARGET_REVISION, "v0.74.0"): _identity.migrator(
        _hop_release.TARGET_REVISION, "v0.74.0", resolve_commit=commit_id
    ),
    ("v0.74.0", "v0.75.0"): _hop_74_75.migrate,
    (_hop_75_76.SOURCE_REVISION, _hop_75_76.TARGET_REVISION): _hop_75_76.migrate,
    (_hop_76_77.SOURCE_REVISION, _hop_76_77.TARGET_REVISION): _hop_76_77.migrate,
    (_hop_77_78.SOURCE_REVISION, _hop_77_78.TARGET_REVISION): _hop_77_78.migrate,
    ("v0.78.0", "v0.79.0"): _identity.migrator(
        "v0.78.0", "v0.79.0", resolve_commit=commit_id
    ),
    ("v0.79.0", "v0.80.0"): _identity.migrator(
        "v0.79.0", "v0.80.0", resolve_commit=commit_id
    ),
    ("v0.80.0", "v0.81.0"): _identity.migrator(
        "v0.80.0", "v0.81.0", resolve_commit=commit_id
    ),
    ("v0.81.0", "v0.82.0"): _identity.migrator(
        "v0.81.0", "v0.82.0", resolve_commit=commit_id
    ),
    ("v0.82.0", "v0.83.0"): _identity.migrator(
        "v0.82.0", "v0.83.0", resolve_commit=commit_id
    ),
    (_hop_83_84.SOURCE_REVISION, _hop_83_84.TARGET_REVISION): _hop_83_84.migrate,
    # The registry release reuses the v0.84.0 parser assets and schema commit.
    (_hop_83_84.TARGET_REVISION, _hop_85_86.SOURCE_REVISION): _identity.migrator(
        _hop_83_84.TARGET_REVISION, _hop_85_86.SOURCE_REVISION, resolve_commit=commit_id
    ),
    (_hop_85_86.SOURCE_REVISION, _hop_85_86.TARGET_REVISION): _hop_85_86.migrate,
    (_hop_85_86.TARGET_REVISION, "v0.87.0"): _identity.migrator(
        _hop_85_86.TARGET_REVISION, "v0.87.0", resolve_commit=commit_id
    ),
    ("v0.87.0", "v0.88.0"): _identity.migrator(
        "v0.87.0", "v0.88.0", resolve_commit=commit_id
    ),
    ("v0.88.0", "v0.89.0"): _identity.migrator(
        "v0.88.0", "v0.89.0", resolve_commit=commit_id
    ),
    (_hop_89_90.SOURCE_REVISION, _hop_89_90.TARGET_REVISION): _hop_89_90.migrate,
    (_hop_89_90.TARGET_REVISION, "v0.91.0"): _identity.migrator(
        _hop_89_90.TARGET_REVISION, "v0.91.0", resolve_commit=commit_id
    ),
    ("v0.91.0", "v0.92.0"): _identity.migrator(
        "v0.91.0", "v0.92.0", resolve_commit=commit_id
    ),
    ("v0.92.0", "v0.93.0"): _identity.migrator(
        "v0.92.0", "v0.93.0", resolve_commit=commit_id
    ),
    ("v0.93.0", "v0.94.0"): _identity.migrator(
        "v0.93.0", "v0.94.0", resolve_commit=commit_id
    ),
    ("v0.94.0", "v0.95.0"): _identity.migrator(
        "v0.94.0", "v0.95.0", resolve_commit=commit_id
    ),
    ("v0.95.0", "v0.96.0"): _identity.migrator(
        "v0.95.0", "v0.96.0", resolve_commit=commit_id
    ),
    (_hop_96_97.SOURCE_REVISION, _hop_96_97.TARGET_REVISION): _hop_96_97.migrate,
    (_hop_97_98.SOURCE_REVISION, _hop_97_98.TARGET_REVISION): _hop_97_98.migrate,
    (_hop_98_99.SOURCE_REVISION, _hop_98_99.TARGET_REVISION): _hop_98_99.migrate,
    ("v0.99.0", "v0.100.0"): _identity.migrator(
        "v0.99.0", "v0.100.0", resolve_commit=commit_id
    ),
    ("v0.100.0", "HEAD"): _identity.migrator(
        "v0.100.0", "HEAD", resolve_commit=commit_id
    ),
}
"""The one-hop migrator registered for each adjacent pair of `CHAIN`,
a ``bytes -> bytes`` rewrite of ``.qvr`` source."""

COVERAGE: dict[tuple[str, str], frozenset[str]] = {
    ("v0.2.0", "v0.3.0"): _hop_2_3.SOURCE_RULE_COVERAGE,
    ("v0.3.0", "v0.4.0"): _hop_3_4.SOURCE_RULE_COVERAGE,
    ("v0.4.0", "v0.5.0"): _hop_4_5.SOURCE_RULE_COVERAGE,
    ("v0.5.0", "v0.6.0"): _hop_5_6.SOURCE_RULE_COVERAGE,
    ("v0.6.0", "v0.7.0"): _hop_6_7.SOURCE_RULE_COVERAGE,
    ("v0.7.0", "v0.9.0"): _hop_7_9.SOURCE_RULE_COVERAGE,
    ("v0.9.0", "v0.10.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.10.0", "v0.11.0"): _hop_10_11.SOURCE_RULE_COVERAGE,
    ("v0.11.0", "v0.14.0"): _hop_11_14.SOURCE_RULE_COVERAGE,
    ("v0.14.0", "v0.15.0"): _hop_14_15.SOURCE_RULE_COVERAGE,
    ("v0.15.0", "v0.16.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.16.0", "v0.17.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.17.0", "v0.18.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.18.0", "v0.19.0"): _hop_18_19.SOURCE_RULE_COVERAGE,
    ("v0.19.0", "v0.62.0"): _hop_19_62.SOURCE_RULE_COVERAGE,
    ("v0.62.0", "v0.64.2"): _hop_62_64.SOURCE_RULE_COVERAGE,
    ("v0.64.2", "v0.65.0"): _hop_64_65.SOURCE_RULE_COVERAGE,
    ("v0.65.0", "v0.66.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.66.0", "v0.67.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.67.0", "v0.68.0"): _hop_67_68.SOURCE_RULE_COVERAGE,
    ("v0.68.0", "v0.69.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.69.0", "v0.70.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.70.0", _hop_weighted_total.SOURCE_REVISION): frozenset(),
    (
        _hop_weighted_total.SOURCE_REVISION,
        _hop_score_heads.SOURCE_REVISION,
    ): _hop_weighted_total.SOURCE_RULE_COVERAGE,
    (_hop_score_heads.SOURCE_REVISION, _hop_law_values.SOURCE_REVISION): (
        _hop_score_heads.SOURCE_RULE_COVERAGE
    ),
    (
        _hop_law_values.SOURCE_REVISION,
        _hop_law_values.TARGET_REVISION,
    ): _hop_law_values.SOURCE_RULE_COVERAGE,
    (
        _hop_model_binds.SOURCE_REVISION,
        _hop_site_groups.SOURCE_REVISION,
    ): _hop_model_binds.SOURCE_RULE_COVERAGE,
    (_hop_site_groups.SOURCE_REVISION, _hop_site_groups.TARGET_REVISION): (
        _hop_site_groups.SOURCE_RULE_COVERAGE
    ),
    (_hop_release.SOURCE_REVISION, _hop_release.TARGET_REVISION): (
        _hop_release.SOURCE_RULE_COVERAGE
    ),
    (_hop_release.TARGET_REVISION, "v0.74.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.74.0", "v0.75.0"): _hop_74_75.SOURCE_RULE_COVERAGE,
    (_hop_75_76.SOURCE_REVISION, _hop_75_76.TARGET_REVISION): (
        _hop_75_76.SOURCE_RULE_COVERAGE
    ),
    (_hop_76_77.SOURCE_REVISION, _hop_76_77.TARGET_REVISION): (
        _hop_76_77.SOURCE_RULE_COVERAGE
    ),
    (_hop_77_78.SOURCE_REVISION, _hop_77_78.TARGET_REVISION): (
        _hop_77_78.SOURCE_RULE_COVERAGE
    ),
    ("v0.78.0", "v0.79.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.79.0", "v0.80.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.80.0", "v0.81.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.81.0", "v0.82.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.82.0", "v0.83.0"): _identity.SOURCE_RULE_COVERAGE,
    (_hop_83_84.SOURCE_REVISION, _hop_83_84.TARGET_REVISION): (
        _hop_83_84.SOURCE_RULE_COVERAGE
    ),
    (_hop_83_84.TARGET_REVISION, _hop_85_86.SOURCE_REVISION): (
        _identity.SOURCE_RULE_COVERAGE
    ),
    (_hop_85_86.SOURCE_REVISION, _hop_85_86.TARGET_REVISION): (
        _hop_85_86.SOURCE_RULE_COVERAGE
    ),
    (_hop_85_86.TARGET_REVISION, "v0.87.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.87.0", "v0.88.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.88.0", "v0.89.0"): _identity.SOURCE_RULE_COVERAGE,
    (_hop_89_90.SOURCE_REVISION, _hop_89_90.TARGET_REVISION): (
        _hop_89_90.SOURCE_RULE_COVERAGE
    ),
    (_hop_89_90.TARGET_REVISION, "v0.91.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.91.0", "v0.92.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.92.0", "v0.93.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.93.0", "v0.94.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.94.0", "v0.95.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.95.0", "v0.96.0"): _identity.SOURCE_RULE_COVERAGE,
    (_hop_96_97.SOURCE_REVISION, _hop_96_97.TARGET_REVISION): (
        _hop_96_97.SOURCE_RULE_COVERAGE
    ),
    (_hop_97_98.SOURCE_REVISION, _hop_97_98.TARGET_REVISION): (
        _hop_97_98.SOURCE_RULE_COVERAGE
    ),
    (
        _hop_98_99.SOURCE_REVISION,
        _hop_98_99.TARGET_REVISION,
    ): _hop_98_99.SOURCE_RULE_COVERAGE,
    ("v0.99.0", "v0.100.0"): _identity.SOURCE_RULE_COVERAGE,
    ("v0.100.0", "HEAD"): _identity.SOURCE_RULE_COVERAGE,
}
"""The source-side grammar rules each hop's converters cover, keyed by
adjacent pair of `CHAIN`. `vcs_coverage_report` checks these against
the schema diff between the two revisions."""


FEATURE_HOPS: dict[tuple[str, str], tuple[Feature, ...]] = {
    (hop.SOURCE_REVISION, hop.TARGET_REVISION): hop.FEATURES
    for hop in (_hop_release, _hop_85_86, _hop_97_98, _hop_98_99)
}
"""Every hop built from features of which one may change meaning, by adjacent
pair of `CHAIN`, with its features in composition order. The hash gate checks
each such hop through its syntactic features and each feature alone, so a
feature that may change meaning neither hides an older hop nor escapes the
gate."""

SEMANTIC_HOPS: dict[tuple[str, str], str] = {
    pair: "; ".join(
        f"{feature.name}: {feature.semantic}"
        for feature in features
        if feature.semantic
    )
    for pair, features in FEATURE_HOPS.items()
    if any(feature.semantic for feature in features)
}
"""The adjacent pairs of `CHAIN` whose hop may change the checked meaning of
the source, with the reason each of its features gives (`Feature.semantic`). A
hop absent from this table must preserve the content hash of every declaration
it rewrites. A feature that refuses source and rewrites none gives no reason."""


def _declared_identity_pairs() -> frozenset[tuple[str, str]]:
    """Recover identity edges from the callables registered for each hop."""
    pairs: set[tuple[str, str]] = set()
    for registry_pair, migration in MIGRATORS.items():
        declared_pair = getattr(migration, "_qvr_identity_pair", None)
        if declared_pair is None:
            continue
        if declared_pair != registry_pair:
            raise MigrationError(
                f"identity migrator for {declared_pair!r} is registered as "
                f"{registry_pair!r}"
            )
        pairs.add(registry_pair)
    return frozenset(pairs)


IDENTITY_PAIRS: frozenset[tuple[str, str]] = _declared_identity_pairs()
"""The adjacent pairs of `CHAIN` whose grammars are identical, so that
their registered migrator returns its source unchanged."""


_SEMANTIC_PAIRS = frozenset({("v0.62.0", "v0.64.2")})
"""Option-vocabulary migrations with byte-identical grammar assets."""

_OPEN_PAIRS = frozenset(
    (hop.SOURCE_REVISION, hop.TARGET_REVISION)
    for hop in (_hop_77_78, _hop_83_84, _hop_85_86, _hop_89_90, _hop_96_97, _hop_97_98)
    if hop.TARGET_REVISION == "HEAD"
)
"""The release hop's edge while it targets the working grammar, which may
still equal the released grammar."""


UNIT_MIGRATORS: dict[tuple[str, str], UnitMigrator] = {
    (_hop_97_98.SOURCE_REVISION, _hop_97_98.TARGET_REVISION): _hop_97_98.migrate_unit,
    (_hop_98_99.SOURCE_REVISION, _hop_98_99.TARGET_REVISION): _hop_98_99.migrate_unit,
}
"""The hops that read what a unit's source means, by pair. A hop listed
here migrates a whole unit at once; every other hop of `MIGRATORS`
rewrites each file of a unit on its own."""


def _validate_registry() -> frozenset[tuple[str, str]]:
    """Fail closed when the executable chain drifts from its manifests."""
    expected_edges = set(zip(CHAIN, CHAIN[1:]))
    if not set(UNIT_MIGRATORS) <= expected_edges:
        raise MigrationError(
            "unit migrators name pairs that are not adjacent CHAIN edges: "
            f"{sorted(set(UNIT_MIGRATORS) - expected_edges)!r}"
        )
    migration_edges = set(MIGRATORS)
    coverage_edges = set(COVERAGE)
    if migration_edges != expected_edges:
        raise MigrationError(
            "migration registry does not match adjacent CHAIN edges: "
            f"missing={sorted(expected_edges - migration_edges)!r}, "
            f"extra={sorted(migration_edges - expected_edges)!r}"
        )
    if coverage_edges != expected_edges:
        raise MigrationError(
            "coverage registry does not match adjacent CHAIN edges: "
            f"missing={sorted(expected_edges - coverage_edges)!r}, "
            f"extra={sorted(coverage_edges - expected_edges)!r}"
        )
    declared_identity = _declared_identity_pairs()
    manifest_identity = frozenset(
        pair for pair in expected_edges if revisions_are_identical(*pair)
    )
    if not _SEMANTIC_PAIRS <= manifest_identity:
        raise MigrationError(
            "semantic migration pairs must have identical grammar assets"
        )
    if declared_identity & _OPEN_PAIRS:
        raise MigrationError("the open release edge cannot be an identity migrator")
    if declared_identity != manifest_identity - _SEMANTIC_PAIRS - _OPEN_PAIRS:
        raise MigrationError(
            "registered identity migrators do not match the grammar/schema "
            f"manifest: declared={sorted(declared_identity)!r}, "
            f"manifest={sorted(manifest_identity)!r}"
        )
    return declared_identity


def _rule_names(value: JsonValue) -> tuple[str, ...]:
    """Read a sorted list of rule names from a schema diff entry."""
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise MigrationError(f"schema diff lists non-rule vertices: {value!r}")
    return tuple(sorted(str(v) for v in value))


def vcs_coverage_report() -> list[DiffCoverageReport]:
    """Check every registered hop against the grammar's schema diff.

    For each adjacent pair of `CHAIN`, the report carries the schema
    diff between the two revisions and the removed source rules that
    the hop's `COVERAGE` entry does not cover. ``qvr migrate --check``
    runs this, and a CI test can run it to catch a migrator that has
    fallen behind a grammar change.

    Returns
    -------
    list[DiffCoverageReport]
        One report per adjacent pair of `CHAIN`, in chain order.

    Raises
    ------
    MigrationError
        When `MIGRATORS`, `COVERAGE`, or `IDENTITY_PAIRS` disagree with
        `CHAIN` or with the grammar manifest.
    """
    identity_pairs = _validate_registry()
    reports: list[DiffCoverageReport] = []
    for i in range(len(CHAIN) - 1):
        from_ref = CHAIN[i]
        to_ref = CHAIN[i + 1]
        if (from_ref, to_ref) in identity_pairs:
            _identity.validate_identity_pair(from_ref, to_ref, resolve_commit=commit_id)
        decl = COVERAGE.get((from_ref, to_ref), frozenset())
        from_id = commit_id(from_ref)
        to_id = commit_id(to_ref)
        if from_id == to_id:
            reports.append(
                DiffCoverageReport(
                    from_ref=from_ref,
                    to_ref=to_ref,
                    added_rules=(),
                    removed_rules=(),
                    uncovered_removed=(),
                )
            )
            continue
        # Re-implement diff_coverage's body using the resolved
        # commit ids directly to avoid double-resolution.

        repo = _open_repo()
        src_schema = repo.schema_at(from_id)
        tgt_schema = repo.schema_at(to_id)
        diff_dict = panproto.diff_schemas(src_schema, tgt_schema).to_dict()
        added = _rule_names(diff_dict.get("added_vertices", []))
        removed = _rule_names(diff_dict.get("removed_vertices", []))
        uncovered = tuple(r for r in removed if r not in decl)
        reports.append(
            DiffCoverageReport(
                from_ref=from_ref,
                to_ref=to_ref,
                added_rules=added,
                removed_rules=removed,
                uncovered_removed=uncovered,
            )
        )
    return reports


def _resolve_ref(ref: str) -> str:
    """Normalize a user-facing revision string against `CHAIN`.

    ``"HEAD"`` is an explicit final entry of `CHAIN`; every value must
    therefore already be a member of the chain."""
    return ref


def _chain_slice(from_ref: str, to_ref: str) -> list[tuple[str, str]]:
    """Return the ordered list of adjacent ``(src, dst)`` pairs that
    walk `CHAIN` from ``from_ref`` to ``to_ref``."""
    from_ref = _resolve_ref(from_ref)
    to_ref = _resolve_ref(to_ref)
    if from_ref not in CHAIN:
        raise MigrationError(
            f"unknown source revision {from_ref!r}; known: {CHAIN}",
        )
    if to_ref not in CHAIN:
        raise MigrationError(
            f"unknown target revision {to_ref!r}; known: {CHAIN}",
        )
    i_from = CHAIN.index(from_ref)
    i_to = CHAIN.index(to_ref)
    if i_to < i_from:
        raise MigrationError(
            f"backward migration ({from_ref} -> {to_ref}) is not yet "
            "implemented; only forward composition through CHAIN is "
            "supported",
        )
    return [(CHAIN[i], CHAIN[i + 1]) for i in range(i_from, i_to)]


def compose_migration(from_ref: str, to_ref: str) -> _Migrator:
    """Compose the hops between two releases into one migrator.

    Parameters
    ----------
    from_ref : str
        The source release, a member of `CHAIN`.
    to_ref : str
        The target release, a member of `CHAIN` no earlier than
        ``from_ref``.

    Returns
    -------
    Callable[[bytes], bytes]
        A rewrite of ``.qvr`` source from ``from_ref``'s grammar to
        ``to_ref``'s, applying every registered hop in between.

    Raises
    ------
    MigrationError
        When either release is not in `CHAIN`, when ``to_ref`` precedes
        ``from_ref``, or when a hop between them has no migrator.
    """
    pairs = _chain_slice(from_ref, to_ref)
    if not pairs:
        return _identity.migrator(from_ref, to_ref, resolve_commit=commit_id)
    missing = [pair for pair in pairs if pair not in MIGRATORS]
    if missing:
        raise MigrationError(
            "missing migrator(s) for pair(s): "
            + ", ".join(f"{a} -> {b}" for a, b in missing),
        )
    migrators = [MIGRATORS[pair] for pair in pairs]

    def _composite(source: bytes) -> bytes:
        for step in migrators:
            source = step(source)
        return source

    return _composite


def lift_file_migrator(migrator: _Migrator) -> UnitMigrator:
    """Lift a migrator of single files to one of units.

    Parameters
    ----------
    migrator : Callable[[bytes], bytes]
        A rewrite of one complete file.

    Returns
    -------
    Callable[[MigrationUnit], UnitMigration]
        The rewrite of each file of a unit alone, in the unit's order; a
        refusal names the file it was raised in.
    """

    def run(unit: MigrationUnit) -> UnitMigration:
        files: list[UnitFile] = []
        for item in unit.files:
            try:
                files.append(UnitFile(path=item.path, source=migrator(item.source)))
            except MigrationError as error:
                raise FileMigrationError.located(item.path, error) from error
        return UnitMigration(files=tuple(files))

    return run


def compose_unit_migration(from_ref: str, to_ref: str) -> UnitMigrator:
    """Compose the hops between two releases into one migrator of units.

    Parameters
    ----------
    from_ref : str
        The source release, a member of `CHAIN`.
    to_ref : str
        The target release, a member of `CHAIN` no earlier than
        ``from_ref``.

    Returns
    -------
    Callable[[MigrationUnit], UnitMigration]
        A rewrite of every file of a unit from ``from_ref``'s grammar to
        ``to_ref``'s. A hop of `UNIT_MIGRATORS` reads the unit as the
        earlier hops left it; every other hop rewrites each file alone.
        A file that does not parse at ``from_ref`` but parses at
        ``to_ref`` is not rewritten: it is left as written, read with
        the unit as context, and noted. The notes of every hop are kept,
        in hop order, after those notes. The migrator raises
        `FileMigrationError` for a file that parses at neither revision,
        giving both failures.

    Raises
    ------
    MigrationError
        When either release is not in `CHAIN`, when ``to_ref`` precedes
        ``from_ref``, or when a hop between them has no migrator.
    """
    pairs = _chain_slice(from_ref, to_ref)
    if not pairs:
        return lift_file_migrator(compose_migration(from_ref, to_ref))
    missing = [pair for pair in pairs if pair not in MIGRATORS]
    if missing:
        raise MigrationError(
            "missing migrator(s) for pair(s): "
            + ", ".join(f"{a} -> {b}" for a, b in missing),
        )
    steps = [
        UNIT_MIGRATORS.get(pair) or lift_file_migrator(MIGRATORS[pair])
        for pair in pairs
    ]

    def _composite(unit: MigrationUnit) -> UnitMigration:
        pending: list[UnitFile] = []
        settled: list[UnitFile] = []
        for item in unit.files:
            if _at_target(item, from_ref, to_ref):
                settled.append(item)
            else:
                pending.append(item)
        notes: list[MigrationNote] = [
            MigrationNote(
                path=item.path,
                line=1,
                column=1,
                message=(
                    f"not rewritten: the source parses at {to_ref} and not at "
                    f"{from_ref}, so it is left as written"
                ),
            )
            for item in settled
        ]
        files = tuple(pending)
        context = (
            *((item.path, item.source) for item in unit.context),
            *((item.path, item.source) for item in settled),
        )
        finished: MigrationUnit | None = None
        kept: dict[CheckKey, CheckedFile] = {}
        if files:
            for step in steps:
                result = step(
                    MigrationUnit.of(
                        ((item.path, item.source) for item in files),
                        roots=unit.roots,
                        context=context,
                        build=unit.build,
                        kept=kept,
                    )
                )
                if result.finished is not None or result.files != files:
                    finished = result.finished
                files = result.files
                notes.extend(result.notes)
        migrated = {item.path: item for item in (*files, *settled)}
        return UnitMigration(
            files=tuple(migrated[item.path] for item in unit.files),
            notes=tuple(notes),
            finished=finished,
            left=tuple(item.path for item in settled),
        )

    return _composite


def compose_checked_migration(from_ref: str, to_ref: str) -> UnitMigrator:
    """Compose the hops to the current language and check what they write.

    Parameters
    ----------
    from_ref : str
        The source release, a member of `CHAIN`.
    to_ref : str
        The target release, as `compose_unit_migration` takes it.

    Returns
    -------
    Callable[[MigrationUnit], UnitMigration]
        The migrator `compose_unit_migration` gives. When the target is the
        current language, whose compiler is the one running, it also checks
        every finished file (`quivers.cli.migrations._finished`); no check
        of the text of an earlier release is made.

    Raises
    ------
    MigrationError
        As `compose_unit_migration` raises it.
    """
    migrate = compose_unit_migration(from_ref, to_ref)
    if _resolve_ref(to_ref) != CHAIN[-1]:
        return migrate
    return checking_results(
        migrate,
        handled_codes(
            feature
            for pair in _chain_slice(from_ref, to_ref)
            for feature in FEATURE_HOPS.get(pair, ())
        ),
    )


def _at_target(item: UnitFile, from_ref: str, to_ref: str) -> bool:
    """Whether a unit's file is already written at the target surface.

    Parameters
    ----------
    item : UnitFile
        The file.
    from_ref : str
        The source revision.
    to_ref : str
        The target revision.

    Returns
    -------
    bool
        False when the file parses at ``from_ref``, so it is migrated;
        True when it does not but parses at ``to_ref``, so it is left as
        written.

    Raises
    ------
    FileMigrationError
        If the file parses at neither revision; the message gives both
        failures.
    """
    try:
        parse_validated_source(from_ref, item.source)
    except MigrationError as at_source:
        try:
            parse_validated_source(to_ref, item.source)
        except MigrationError as at_target:
            raise FileMigrationError(
                item.path, f"{at_source}; and {at_target}"
            ) from at_target
        return True
    return False


def available_targets(from_ref: str) -> tuple[str, ...]:
    """List the releases a migration from ``from_ref`` can target.

    Parameters
    ----------
    from_ref : str
        The source release.

    Returns
    -------
    tuple[str, ...]
        ``from_ref`` and every later release of `CHAIN`, or the empty
        tuple when ``from_ref`` is not in `CHAIN`.
    """
    if from_ref not in CHAIN:
        return ()
    i = CHAIN.index(from_ref)
    return CHAIN[i:]


__all__ = [
    "BlameReport",
    "CHAIN",
    "COVERAGE",
    "DiffCoverageReport",
    "IDENTITY_PAIRS",
    "MIGRATORS",
    "MigrationError",
    "SEMANTIC_HOPS",
    "available_targets",
    "blame_kind",
    "check_chain_coverage",
    "commit_id",
    "compose_migration",
    "diff_coverage",
    "vcs_coverage_report",
]
