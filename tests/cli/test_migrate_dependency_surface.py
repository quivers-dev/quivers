"""A run reads a package outside it at the surface its manifest states.

``constructor Both : Int * Int -> Pair`` declares two integers at v0.97.0 and
one pair of them at every later release. The text parses at each, so which
release a dependency is read at shows in whether its reader checks: a reader
that matches ``Both(both)`` needs one field, and one that matches
``Both(left, right)`` needs two. The rule is the same for a path dependency
and for a package a file reaches by an import root.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

import quivers.cli.migrate as migrate_cli
from quivers.packages.workspace import package_module_of

_PAIR = """export family Pair : Type
    constructor Both : Int * Int -> Pair
"""
_ONE_FIELD = """import base (Pair, Both)

define swap(pair : Pair) : Int !{} =
    case pair
        Both(both) =>
            return 1
"""
_TWO_FIELDS = _ONE_FIELD.replace("Both(both)", "Both(left, right)")
_REACHED = pytest.mark.parametrize("reached", ["path", "root"])


def _package(directory: Path, name: str, source: str, *fields: str) -> Path:
    """Write a package of one module and give its module's file."""
    (directory / "src").mkdir(parents=True)
    (directory / "qvr.toml").write_text(
        f'[package]\nname = "{name}"\nversion = "0.1.0"\nmodules = ["{name}"]\n'
        + "".join(f"{field}\n" for field in fields if not field.startswith("["))
        + 'source = "src"\n'
        + "".join(field for field in fields if field.startswith("["))
    )
    module = directory / "src" / f"{name}.qvr"
    module.write_text(source)
    return module


def _run(
    tmp_path: Path,
    reached: str,
    reader: str,
    *fields: str,
    source: str = _PAIR,
    from_ref: str = "v0.97.0",
    to_ref: str = "HEAD",
) -> int:
    """Migrate a reader of a package that states ``fields``."""
    base = _package(tmp_path / "base", "base", source, *fields)
    if reached == "path":
        app = _package(
            tmp_path / "app",
            "app",
            reader,
            'quivers = ">=0.97"',
            '[dependencies]\nbase = { path = "../base" }\n',
        )
        roots = None
    else:
        app = tmp_path / "loose" / "app.qvr"
        app.parent.mkdir()
        app.write_text(reader)
        roots = [str(base.parent)]
    before = base.read_bytes()
    code = migrate_cli.main(
        argparse.Namespace(
            check=False,
            roots=roots,
            from_ref=from_ref,
            to_ref=[to_ref],
            paths=[str(app)],
            output=None,
            dry_run=False,
        )
    )
    assert base.read_bytes() == before
    return code


@_REACHED
@pytest.mark.parametrize(
    "stated",
    ['quivers = ">=0.99"', 'quivers = ">=0.99,<2"', 'language = "v0.99.0"'],
)
def test_a_package_at_the_target_surface_is_read_as_written(
    tmp_path: Path, reached: str, stated: str
) -> None:
    assert _run(tmp_path, reached, _ONE_FIELD, stated) == 0


@_REACHED
def test_a_package_at_a_later_release_is_migrated_from_it(
    tmp_path: Path, reached: str
) -> None:
    assert _run(tmp_path, reached, _ONE_FIELD, 'quivers = ">=0.98"') == 0


@_REACHED
@pytest.mark.parametrize(
    "stated",
    [
        pytest.param((), id="nothing"),
        pytest.param(('quivers = "<2"',), id="no-lower-bound"),
        pytest.param(('quivers = ">=0.90"',), id="earlier-bound"),
        pytest.param(('quivers = ">=0.97"',), id="the-run's"),
    ],
)
def test_a_package_that_states_no_later_surface_is_read_at_the_runs(
    tmp_path: Path, reached: str, stated: tuple[str, ...]
) -> None:
    assert _run(tmp_path, reached, _TWO_FIELDS, *stated) == 0


@_REACHED
def test_a_package_that_admits_an_earlier_release_is_read_at_the_runs(
    tmp_path: Path, reached: str
) -> None:
    assert (
        _run(tmp_path, reached, _ONE_FIELD, 'quivers = ">=0.97"', from_ref="v0.98.0")
        == 0
    )


@_REACHED
def test_a_package_that_names_an_earlier_surface_is_migrated_from_it(
    tmp_path: Path, reached: str
) -> None:
    assert (
        _run(tmp_path, reached, _TWO_FIELDS, 'language = "v0.97.0"', from_ref="v0.98.0")
        == 0
    )


@_REACHED
def test_a_package_that_names_an_unknown_surface_is_refused(
    tmp_path: Path, reached: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(tmp_path, reached, _TWO_FIELDS, 'language = "v7.0.0"') != 0
    refusal = capsys.readouterr().err
    assert str(tmp_path / "base/src/base.qvr") in refusal
    assert "the QVR surface v7.0.0, which this Quivers does not have" in refusal


@_REACHED
@pytest.mark.parametrize(
    ("stated", "described"),
    [
        ('quivers = ">=0.99"', "requires quivers = '>=0.99'"),
        ('language = "v0.99.0"', "names the surface v0.99.0"),
    ],
)
def test_a_module_that_does_not_parse_where_it_is_written_is_refused(
    tmp_path: Path,
    reached: str,
    stated: str,
    described: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken = _PAIR.replace("constructor Both :", "constructor Both")
    assert _run(tmp_path, reached, _ONE_FIELD, stated, source=broken) != 0
    refusal = capsys.readouterr().err
    assert str(tmp_path / "base/src/base.qvr") in refusal
    assert described in refusal
    assert "does not parse there" in refusal


@_REACHED
def test_the_target_surface_is_the_one_the_run_migrates_to(
    tmp_path: Path, reached: str
) -> None:
    """A run to v0.98.0 reads a package written there as it is written."""
    code = _run(tmp_path, reached, _ONE_FIELD, 'quivers = ">=0.98"', to_ref="v0.98.0")
    assert code == 0


def test_a_package_later_than_the_target_is_read_as_written(tmp_path: Path) -> None:
    """No hop of a run to v0.97.0 changes a package written at v0.98.0."""
    module = _package(tmp_path / "base", "base", _PAIR, 'quivers = ">=0.98"')
    found = package_module_of(module)
    assert found is not None
    span = migrate_cli._Span(source="v0.96.0", target="v0.97.0")
    assert span.written(found[0].sources.root_package()) == "v0.97.0"


@_REACHED
def test_a_range_later_than_the_target_is_read_at_the_target(
    tmp_path: Path, reached: str
) -> None:
    code = _run(tmp_path, reached, _ONE_FIELD, 'quivers = ">=0.99"', to_ref="v0.98.0")
    assert code == 0


@_REACHED
@pytest.mark.parametrize("to_ref", ["v0.98.0", "HEAD"])
def test_text_of_an_earlier_surface_is_refused_where_its_range_starts_later(
    tmp_path: Path, reached: str, to_ref: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """``origin : -> W`` is a constant at v0.97.0 and at no later release."""
    old = _PAIR + (
        "\nexport theory Pointed\n    sorts W\n    operations\n        origin : -> W\n"
    )
    code = _run(
        tmp_path, reached, _ONE_FIELD, 'quivers = ">=0.99"', source=old, to_ref=to_ref
    )
    assert code != 0
    refusal = capsys.readouterr().err
    assert f"{tmp_path / 'base/src/base.qvr'}: base 0.1.0" in refusal
    assert "requires quivers = '>=0.99'" in refusal
    assert "does not parse there" in refusal
    assert "line 7, column " in refusal
