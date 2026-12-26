"""Manifests, versions, and lockfiles: what they accept and what they refuse."""

from __future__ import annotations

import pytest

from quivers.packages.lockfile import (
    LockedIndex,
    LockedModule,
    LockedPackage,
    Lockfile,
    LockfileError,
    parse_lockfile,
    render_lockfile,
)
from quivers.packages.manifest import (
    DEFAULT_INDEX_NAME,
    DEFAULT_INDEX_URL,
    GitSource,
    IndexSource,
    ManifestError,
    PackageSource,
    PathSource,
    parse_manifest,
)
from quivers.packages.versions import (
    ChangeLevel,
    Version,
    VersionError,
    level_at_least,
    parse_requirement,
)

MANIFEST = """[package]
name = "discourse"
version = "1.2.0"
modules = ["discourse.score", "discourse.model"]
source = "src"

[holes]
Worlds = { default = "worlds.boolean" }

[links]
Lexicon = "lexicon.core"

[dependencies]
worlds = { path = "../worlds" }
lexicon = { git = "https://example.org/lexicon.git", rev = "v2.0.0" }
grammar = { version = "1.4.0" }
logic = { version = "1.0.0", package = "@alice.example/logic" }

[indexes]
main = "https://example.org/qvr-index.git"
"""


def test_a_manifest_reads_every_table() -> None:
    manifest = parse_manifest(MANIFEST)
    assert manifest.name == "discourse"
    assert manifest.version == Version(major=1, minor=2, patch=0)
    assert manifest.modules == ("discourse.model", "discourse.score")
    assert manifest.source == "src"
    assert [(hole.path, hole.default) for hole in manifest.holes] == [
        ("Worlds", "worlds.boolean")
    ]
    assert [(link.hole, link.module) for link in manifest.links] == [
        ("Lexicon", "lexicon.core")
    ]
    sources = {item.name: item.source for item in manifest.dependencies}
    assert sources["worlds"] == PathSource(path="../worlds")
    assert sources["lexicon"] == GitSource(
        url="https://example.org/lexicon.git", rev="v2.0.0"
    )
    assert sources["grammar"] == IndexSource(
        index="main", minimum=Version(major=1, minor=4, patch=0)
    )
    assert sources["logic"] == PackageSource(
        publisher="alice.example", minimum=Version(major=1, minor=0, patch=0)
    )
    assert manifest.index_url("main") == "https://example.org/qvr-index.git"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('[package]\nname = "Discourse"\nversion = "1.0.0"\n', "not a package name"),
        ('[package]\nname = "d"\nversion = "1.0"\n', "is not a version"),
        ('[package]\nname = "d"\nversion = "01.0.0"\n', "is not a version"),
        (
            '[package]\nname = "d"\nversion = "1.0.0"\nmodules = ["other.m"]\n',
            "outside the package's namespace",
        ),
        (
            '[package]\nname = "d"\nversion = "1.0.0"\nflavor = "x"\n',
            "unknown key 'flavor'",
        ),
        ('[packages]\nname = "d"\n', "unknown key 'packages'"),
        (
            '[package]\nname = "d"\nversion = "1.0.0"\n[dependencies]\n'
            'w = { path = "../w", git = "u" }\n',
            "exactly one of path, git, or version",
        ),
        (
            '[package]\nname = "d"\nversion = "1.0.0"\n[dependencies]\n'
            'w = { version = ">=1.0.0" }\n[indexes]\nmain = "u"\n',
            "is a version range",
        ),
        (
            '[package]\nname = "d"\nversion = "1.0.0"\n[dependencies]\n'
            'w = { version = "1.0.0" }\n[indexes]\na = "a"\nb = "b"\n',
            "must name its index",
        ),
        (
            '[package]\nname = "d"\nversion = "1.0.0"\n[dependencies]\n'
            'w = { version = "1.0.0", index = "other" }\n[indexes]\nmain = "u"\n',
            "names the index 'other'",
        ),
        (
            '[package]\nname = "d"\nversion = "1.0.0"\n[dependencies]\n'
            'd = { path = "." }\n',
            "cannot depend on itself",
        ),
        (
            '[package]\nname = "d"\nversion = "1.0.0"\n[dependencies]\n'
            'w = { version = "1.0.0", index = "main", package = "@a.example/w" }\n'
            '[indexes]\nmain = "u"\n',
            "gives both index and package",
        ),
        (
            '[package]\nname = "d"\nversion = "1.0.0"\n[dependencies]\n'
            'w = { version = "1.0.0", package = "@a.example/worlds" }\n',
            "names the package worlds; a dependency is named by its package's own",
        ),
        (
            '[package]\nname = "d"\nversion = "1.0.0"\n[dependencies]\n'
            'w = { version = "1.0.0", package = "a.example/w" }\n',
            "dependencies.w.package: 'a.example/w' is not a package reference",
        ),
        (
            '[package]\nname = "d"\nversion = "1.0.0"\n[indexes]\n'
            'main = "at://index.example/dev.quivers.index.entry"\n',
            "naming the index's account alone",
        ),
        (
            '[package]\nname = "d"\nversion = "1.0.0"\n[dependencies]\nw = "1.0"\n',
            "dependencies.w: .* is not a version",
        ),
        (
            '[package]\nname = "d"\nversion = "1.0.0"\nsource = "../elsewhere"\n',
            "must be a directory inside the package",
        ),
        (
            '[package]\nname = "d"\nversion = "1.0.0"\n[holes]\nW = "m"\n',
            "must be a table",
        ),
        ("[package\n", "qvr.toml"),
    ],
)
def test_a_malformed_manifest_is_refused_naming_the_key(
    text: str, message: str
) -> None:
    with pytest.raises(ManifestError, match=message):
        parse_manifest(text)


def test_compatibility_lines_follow_the_leftmost_nonzero_component() -> None:
    assert Version.parse("1.4.2").line() == (1,)
    assert Version.parse("0.3.7").line() == (0, 3)
    assert Version.parse("0.0.4").line() == (0, 0, 4)
    assert Version.parse("1.0.0").compatible(Version.parse("1.9.3"))
    assert not Version.parse("1.0.0").compatible(Version.parse("2.0.0"))
    assert not Version.parse("0.3.0").compatible(Version.parse("0.4.0"))
    assert Version.parse("1.4.2").render_line() == "1.x"
    assert Version.parse("0.3.1").render_line() == "0.3.x"


@pytest.mark.parametrize(
    ("version", "level", "expected"),
    [
        ("1.4.2", "major", "2.0.0"),
        ("1.4.2", "minor", "1.5.0"),
        ("1.4.2", "patch", "1.4.3"),
        ("1.4.2", "none", "1.4.2"),
        ("0.3.1", "major", "0.4.0"),
        ("0.3.1", "minor", "0.3.2"),
        ("0.3.1", "patch", "0.3.2"),
        ("0.0.4", "major", "0.0.5"),
    ],
)
def test_a_change_bumps_the_component_its_level_names(
    version: str, level: ChangeLevel, expected: str
) -> None:
    assert Version.parse(version).bumped(level).render() == expected


def test_levels_between_versions_and_their_order() -> None:
    assert Version.parse("1.4.2").level_to(Version.parse("2.0.0")) == "major"
    assert Version.parse("1.4.2").level_to(Version.parse("1.5.0")) == "minor"
    assert Version.parse("1.4.2").level_to(Version.parse("1.4.3")) == "patch"
    assert Version.parse("0.3.1").level_to(Version.parse("0.4.0")) == "major"
    with pytest.raises(VersionError, match="only moves forward"):
        Version.parse("1.4.2").level_to(Version.parse("1.4.1"))
    assert level_at_least("patch", "minor") == "minor"
    assert level_at_least("major", "none") == "major"


@pytest.mark.parametrize("text", ["^1.2.0", ">=1.0.0", "1.*", "1.0.0, <2", "~1.2"])
def test_a_requirement_is_a_minimum_never_a_range(text: str) -> None:
    with pytest.raises(VersionError):
        parse_requirement(text)


LOCK = Lockfile(
    root="experiments",
    dependencies=("discourse", "std", "worlds"),
    indexes=(
        LockedIndex(name="main", url="https://example.org/i.git", commit="a" * 40),
    ),
    packages=(
        LockedPackage(
            name="worlds",
            version=Version.parse("1.0.0"),
            source="git",
            location="https://example.org/w.git",
            commit="b" * 40,
            revision="v1.0.0",
            dependencies=("std",),
            modules=(
                LockedModule(path="worlds.boolean", core="c" * 64, interface="d" * 64),
            ),
        ),
        LockedPackage(
            name="discourse",
            version=Version.parse("0.3.0"),
            source="path",
            location="../discourse",
            dependencies=("std", "worlds"),
        ),
    ),
)


def test_a_lockfile_renders_deterministically_and_reads_back() -> None:
    text = render_lockfile(LOCK)
    assert text == render_lockfile(LOCK.with_(packages=tuple(reversed(LOCK.packages))))
    read = parse_lockfile(text)
    assert read.root == LOCK.root
    assert read.package("worlds") == LOCK.package("worlds")
    assert read.package("discourse") == LOCK.package("discourse")
    assert read.index("main") == LOCK.indexes[0]
    assert text.index('name = "discourse"') < text.index('name = "worlds"')


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('lock-version = 6\nroot = "x"\n', "lock-version must be one of 1, 2, 3, 4, 5"),
        ("lock-version = 1\n", "root must be a string"),
        (
            'lock-version = 1\nroot = "x"\n[[package]]\nname = "w"\nversion = "1.0.0"\n'
            'source = "ftp"\n',
            "is not a source kind",
        ),
    ],
)
def test_a_malformed_lockfile_is_refused(text: str, message: str) -> None:
    with pytest.raises(LockfileError, match=message):
        parse_lockfile(text)


def test_registry_default_and_manifest_override() -> None:
    text = (
        '[package]\nname = "app"\nversion = "0.1.0"\n[dependencies]\ncore = "1.0.0"\n'
    )
    implicit = parse_manifest(text)
    assert implicit.dependencies[0].source == IndexSource(
        index=DEFAULT_INDEX_NAME, minimum=Version.parse("1.0.0")
    )
    assert implicit.index_url(DEFAULT_INDEX_NAME) == DEFAULT_INDEX_URL
    override = parse_manifest(
        text + '[indexes]\nother = "elsewhere"\ndefault = "local"\n'
    )
    assert override.dependencies == implicit.dependencies
    assert override.index_url(DEFAULT_INDEX_NAME) == "local"


@pytest.mark.parametrize("constraint", ['""', '">="', '"0.86"', "3", '"^0.85"'])
def test_invalid_runtime_constraint_is_refused(constraint: str) -> None:
    with pytest.raises(ManifestError, match="quivers"):
        parse_manifest(
            MANIFEST.replace("[package]", f"[package]\nquivers = {constraint}")
        )


# Catalog fields ----------------------------------------------------------

_CATALOG = '[package]\nname = "worlds"\nversion = "1.0.0"\nquivers = ">=0.91"\n'


def test_description_and_examples_are_read_in_order() -> None:
    manifest = parse_manifest(
        _CATALOG + 'description = "  Finite worlds. "\n'
        'examples = ["questions", "answers", "Charts_2"]\n'
    )
    assert manifest.description == "Finite worlds."
    assert manifest.examples == ("questions", "answers", "Charts_2")
    plain = parse_manifest(_CATALOG)
    assert (plain.description, plain.examples) == ("", None)
    assert parse_manifest(_CATALOG + "examples = []\n").examples == ()


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("description = 3\n", "description must be a string"),
        ('description = "  "\n', "description is empty"),
        ('description = "one\\ntwo"\n', "single line of at most 640 bytes"),
        ('description = "tab\\there"\n', "single line"),
        ('description = "para\\u2029graph"\n', "single line"),
        (f'description = "{"é" * 321}"\n', "640 bytes"),
        ('examples = "questions"\n', "list of example names"),
        ("examples = [1]\n", "list of example names"),
        ('examples = ["2nd"]\n', "is not an example name"),
        ('examples = ["a-b"]\n', "is not an example name"),
        ('examples = ["../secret"]\n', "is not an example name"),
        (f'examples = ["{"x" * 129}"]\n', "is not an example name"),
        ('examples = ["a", "b", "a"]\n', "lists 'a' twice"),
        (
            "examples = [" + ", ".join(f'"e{n}"' for n in range(65)) + "]\n",
            "more than 64 examples",
        ),
        ('readme = "README.md"\n', "unknown key 'readme'"),
    ],
)
def test_catalog_field_refusals(extra: str, message: str) -> None:
    with pytest.raises(ManifestError, match=message):
        parse_manifest(_CATALOG + extra)


@pytest.mark.parametrize(
    "quivers",
    [
        None,
        ">=0.90",
        ">0.90.0",
        "<1",
        "!=0.90.0",
        ">=0.90,!=0.90.1",
        "==0.90.*",
        "~=0.90",
    ],
)
@pytest.mark.parametrize("key", ['description = "Worlds."', 'examples = ["a"]'])
def test_catalog_fields_require_a_release_that_reads_them(
    quivers: str | None, key: str
) -> None:
    head = '[package]\nname = "worlds"\nversion = "1.0.0"\n'
    constraint = f'quivers = "{quivers}"\n' if quivers else ""
    with pytest.raises(ManifestError, match="require Quivers 0.91.0 or later"):
        parse_manifest(head + constraint + key + "\n")


@pytest.mark.parametrize(
    "quivers",
    [">=0.91", ">=0.91,<2", ">0.91.0", "~=0.91", "==0.91.*", "==1.0.0", ">=1"],
)
def test_catalog_fields_accept_a_bound_at_or_after_the_release(quivers: str) -> None:
    head = '[package]\nname = "worlds"\nversion = "1.0.0"\n'
    manifest = parse_manifest(
        head + f'quivers = "{quivers}"\ndescription = "Worlds."\n'
    )
    assert manifest.description == "Worlds."
