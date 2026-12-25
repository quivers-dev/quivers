"""The 0.98.0 hop keeps what the laws of a released signature mean.

A signature's laws were object terms at v0.97.0 and are value expressions in
the working grammar. A bare name parses in both and can mean two things, so
a missed rewrite passes the parse gate; these tests pin the exact bytes of
each released form, load the migrated file, and check that a law a module
breaks is still broken after migration.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, RewriteExample, migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit, UnitMigration
from quivers.dsl import loads
from quivers.dsl.modules.errors import ModuleError
from tests.cli._release_0_98_support import feature, released_edits

FEATURE = feature("signature_laws")


def _migrated(*files: tuple[str, str]) -> UnitMigration:
    return migrate_unit_with(
        (FEATURE,),
        MigrationUnit.of([(path, text.encode()) for path, text in files]),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )


def _one(text: str) -> str:
    return _migrated(("<source>", text)).files[0].source.decode()


@pytest.mark.parametrize(
    "example", FEATURE.rewrites, ids=[item.name for item in FEATURE.rewrites]
)
def test_each_released_form_rewrites_to_its_exact_bytes_and_loads(
    example: RewriteExample,
) -> None:
    """Migrate a released file and load the result.

    Parameters
    ----------
    example
        A released file and its migrated bytes.
    """
    migrated = _one(example.source.decode())
    assert migrated == example.expected.decode()
    loads(migrated)


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_a_form_without_a_value_expression_is_refused_where_it_is_written(
    cut: Cut,
) -> None:
    """Refuse a released form the working grammar cannot state.

    Parameters
    ----------
    cut
        A released file, the refusal's position and what it says to write.
    """
    with pytest.raises(MigrationError) as caught:
        _one(cut.source.decode())
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}: " in message
    assert cut.replacement in message


LAWS = """signature Pointed
    family M : Type
    define zero() : M !{{}}
    define plus(a : M, b : M) : M !{{}}
    equations{options}
{body}
module Bits : Pointed
    export family M : Type = Bool
    export define zero() : M !{{}} =
        return false
    export define plus(a : M, b : M) : M !{{}} =
        return a && b
"""


def test_a_broken_law_is_broken_after_migration() -> None:
    # `true && false` is `false`, so zero is no unit of the module's `plus`.
    migrated = _one(LAWS.format(options="", body="        left : plus(zero, x) = x\n"))
    assert "left : plus(zero(), x) = x" in migrated
    with pytest.raises(ModuleError, match="violates the law 'left' at x = true"):
        loads(migrated)


def test_a_variable_with_a_constructors_name_stays_a_variable() -> None:
    outer = "family Bit : Type\n    constructor On : Bit\n\n"
    law = "        same : plus(On, On) = On\n"
    migrated = _one(outer + LAWS.format(options="", body=law))
    assert "same : plus(On_1, On_1) = On_1" in migrated
    loads(migrated)


def test_a_new_name_avoids_every_name_of_the_file() -> None:
    law = "        same : plus(true, true_1) = plus(true_1, true)\n"
    migrated = _one(LAWS.format(options="", body=law))
    assert "same : plus(true_2, true_1) = plus(true_1, true_2)" in migrated


def test_the_computation_of_an_included_signature_in_another_file_is_called(
    tmp_path: Path,
) -> None:
    base = """export signature Pointed
    family M : Type
    define zero() : M !{}
"""
    use = """import base

signature Added
    include base.Pointed
    define plus(a : M, b : M) : M !{}
    equations
        left : plus(zero, x) = x
"""
    (tmp_path / "base.qvr").write_text(base)
    (tmp_path / "use.qvr").write_text(use)
    files = tuple(
        (str(tmp_path / name), text)
        for name, text in (("base.qvr", base), ("use.qvr", use))
    )
    migrated = _migrated(*files)
    assert migrated.files[1].source.decode() == use.replace("(zero,", "(zero(),")


def test_a_signature_over_another_whose_laws_are_not_yet_rewritten(
    tmp_path: Path,
) -> None:
    base = """export signature Scalar
    family S : Type
    define one() : S !{}
    define times(a : S, b : S) : S !{}
    equations
        unit : times(one, x) = x
"""
    use = """import base

signature Kept
    include base.Scalar
    equations
        idempotent : times(one, one) = one

signature Space
    module Scalars : base.Scalar
    family V : Type
    define scale(a : Scalars.S, v : V) : V !{}
    equations
        unit : scale(Scalars.one, v) = v
"""
    files = []
    for name, text in (("base.qvr", base), ("use.qvr", use)):
        (tmp_path / name).write_text(text)
        files.append((str(tmp_path / name), text))
    migrated = [item.source.decode() for item in _migrated(*files).files]
    assert "unit : times(one(), x) = x" in migrated[0]
    assert "idempotent : times(one(), one()) = one()" in migrated[1]
    assert "unit : scale(Scalars.one(), v) = v" in migrated[1]


def test_dropped_settings_are_noted_where_they_were() -> None:
    result = _migrated(
        (
            "<source>",
            LAWS.format(
                options=" [confluence = false]",
                body="        same : plus(x, x) = x\n        assume terminating\n",
            ),
        )
    )
    assert "terminating" not in result.files[0].source.decode()
    assert [(note.line, note.column) for note in result.notes] == [(5, 14), (7, 1)]
    assert "`[confluence = false]`" in result.notes[0].message
    assert "`assume terminating`" in result.notes[1].message


def test_a_block_of_settings_alone_is_dropped() -> None:
    text = LAWS.format(options="", body="        assume terminating\n")
    result = _migrated(("<source>", text))
    assert "equations" not in result.files[0].source.decode()
    assert "states no law" in result.notes[0].message


def test_the_equations_of_a_theory_are_left_alone() -> None:
    probe = next(
        item for item in FEATURE.probes if item.name == "equations-of-a-theory"
    )
    assert released_edits(probe.source, (FEATURE,)) == ()
