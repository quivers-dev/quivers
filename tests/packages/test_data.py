"""Data dependencies: the ``[data]`` table, its lockfile pins, and builds.

A package ships data beside its code: files inside the package, and Layers
collections read from a Lairs dataset directory. ``qvr lock`` pins each by
its BLAKE3 digest, and a build refuses data whose content moved under its
pin, or a manifest whose ``[data]`` table moved away from the lockfile.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.experiments.data import PIN_ALGORITHM, file_digest
from quivers.layers import snapshot
from quivers.packages.data import PIN_ALGORITHM as PACKAGE_PIN_ALGORITHM
from quivers.packages.lockfile import (
    LockedData,
    LockedPackage,
    Lockfile,
    LockfileError,
    parse_lockfile,
    read_lockfile,
    render_lockfile,
)
from quivers.packages.manifest import (
    FileData,
    LayersData,
    ManifestError,
    parse_manifest,
)
from quivers.packages.versions import Version
from quivers.packages.workspace import PackageError, Workspace
from tests.packages._support import (
    DATA_CORPUS,
    DATA_NORMS,
    LIBRARY,
    data_app,
    data_manifest,
    package_manifest,
    write_package,
)

_COMMIT = "0" * 64

# -- the manifest ---------------------------------------------------------------


def test_the_data_table_reads_files_and_layers_collections() -> None:
    manifest = parse_manifest(
        data_manifest(
            'norms = { path = "data/norms.csv" }\n'
            f'corpus = {{ layers = "{DATA_CORPUS}", path = "data/corpus" }}\n'
            f'fixed = {{ layers = "{DATA_CORPUS}", path = "./data/corpus", '
            f'revision = "{_COMMIT}" }}\n'
        )
    )
    assert [datum.name for datum in manifest.data] == ["corpus", "fixed", "norms"]
    norms = manifest.datum("norms")
    assert norms is not None
    assert norms.source == FileData(path="data/norms.csv")
    fixed = manifest.datum("fixed")
    assert fixed is not None
    assert fixed.source == LayersData(
        uri=DATA_CORPUS, path="data/corpus", revision=_COMMIT
    )
    assert manifest.datum("absent") is None


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ('Norms = { path = "a.csv" }\n', "a data name is a lowercase identifier"),
        ('norms = "a.csv"\n', "must be a table naming a file or a Layers collection"),
        ('norms = { path = "../a.csv" }\n', "must be a path inside the package"),
        ('norms = { path = "/tmp/a.csv" }\n', "must be a path inside the package"),
        ('norms = { path = "a.csv", rev = "x" }\n', "unknown key 'rev'"),
        (
            (
                'corpus = { layers = "at://alice.example/pub.layers.corpus.corpus/x", '
                'path = "c" }\n'
            ),
            "is not a record AT-URI in DID form",
        ),
        (f'corpus = {{ layers = "{DATA_CORPUS}" }}\n', "must give path"),
        (
            f'corpus = {{ layers = "{DATA_CORPUS}", path = "c", revision = "HEAD" }}\n',
            "must be a full Lairs commit ID",
        ),
    ],
)
def test_a_malformed_data_entry_is_refused(data: str, message: str) -> None:
    with pytest.raises(ManifestError, match=message):
        parse_manifest(data_manifest(data))


# -- the lockfile ---------------------------------------------------------------


def _layers_pin(name: str = "corpus") -> LockedData:
    return LockedData(
        name=name,
        source="layers",
        location="data/corpus",
        blake3="a" * 64,
        uri=DATA_CORPUS,
        revision=_COMMIT,
        schema="b" * 64,
        records=10,
    )


def test_data_pins_round_trip_through_the_lockfile() -> None:
    lock = Lockfile(
        root="app",
        data=(
            _layers_pin(),
            LockedData(
                name="norms", source="file", location="data/norms.csv", blake3="c" * 64
            ),
        ),
        packages=(
            LockedPackage(
                name="lexicon",
                version=Version.parse("1.0.0"),
                source="path",
                location="../lexicon",
                data=(_layers_pin("lexemes"),),
            ),
        ),
    )
    text = render_lockfile(lock)
    assert "lock-version = 2" in text
    assert "[[package.data]]" in text
    reread = parse_lockfile(text)
    assert reread.data == tuple(sorted(lock.data, key=lambda item: item.name))
    assert reread.packages == lock.packages
    assert render_lockfile(reread) == text


def test_a_lockfile_without_data_keeps_the_first_layout() -> None:
    text = render_lockfile(Lockfile(root="app"))
    assert "lock-version = 1" in text
    assert parse_lockfile(text) == Lockfile(root="app")


def test_a_first_layout_lockfile_that_pins_data_is_refused() -> None:
    text = render_lockfile(Lockfile(root="app", data=(_layers_pin(),)))
    with pytest.raises(LockfileError, match="pins no data"):
        parse_lockfile(text.replace("lock-version = 2", "lock-version = 1"))


# -- files ----------------------------------------------------------------------


def test_files_share_the_digest_experiments_pin() -> None:
    assert PACKAGE_PIN_ALGORITHM == PIN_ALGORITHM


def test_a_data_file_is_locked_built_and_read(tmp_path: Path) -> None:
    root = data_app(tmp_path, 'norms = { path = "data/norms.csv" }\n')
    locked = Workspace(root).lock()
    pin = locked.datum("norms")
    assert pin is not None
    assert pin.blake3 == file_digest(DATA_NORMS.encode())
    assert read_lockfile(root) == locked
    Workspace(root).build()
    assert Workspace(root).data("norms") == DATA_NORMS.encode()


def test_a_data_file_changed_under_its_pin_is_refused(tmp_path: Path) -> None:
    root = data_app(tmp_path, 'norms = { path = "data/norms.csv" }\n')
    Workspace(root).lock()
    (root / "data" / "norms.csv").write_text(DATA_NORMS + "sat,388\n", encoding="utf-8")
    with pytest.raises(PackageError, match=r"package-data-mismatch.*data norms"):
        Workspace(root).build()
    with pytest.raises(PackageError, match="package-data-mismatch"):
        Workspace(root).data("norms")
    Workspace(root).lock()
    Workspace(root).build()


def test_a_missing_data_file_is_refused_at_lock(tmp_path: Path) -> None:
    root = data_app(tmp_path, 'norms = { path = "data/absent.csv" }\n')
    with pytest.raises(PackageError, match="package-data-unreadable.*cannot read"):
        Workspace(root).lock()


def test_a_data_table_that_moved_away_from_its_lockfile_is_refused(
    tmp_path: Path,
) -> None:
    root = data_app(tmp_path, 'norms = { path = "data/norms.csv" }\n')
    Workspace(root).lock()
    (root / "data" / "other.csv").write_text(DATA_NORMS, encoding="utf-8")
    (root / "qvr.toml").write_text(
        data_manifest(
            'norms = { path = "data/other.csv" }\nextra = { path = "data/norms.csv" }\n'
        )
    )
    with pytest.raises(PackageError, match="package-lock-stale") as refusal:
        Workspace(root).build()
    assert "data extra of app is new" in str(refusal.value)
    assert "data norms of app names another source" in str(refusal.value)
    with pytest.raises(PackageError, match="package-lock-stale"):
        Workspace(root).data("norms")
    with pytest.raises(PackageError, match="declares no data 'absent'"):
        Workspace(root).data("absent")


def test_a_dependency_ships_its_data_pinned_in_the_lockfile(tmp_path: Path) -> None:
    lexicon = write_package(
        tmp_path / "lexicon",
        package_manifest(
            "lexicon", "1.0.0", extra='[data]\nwords = { path = "words.json" }\n'
        ),
        {"lexicon.lib": LIBRARY.format(value=1.0)},
    )
    (lexicon / "words.json").write_text('["the", "cat"]', encoding="utf-8")
    root = data_app(
        tmp_path,
        'norms = { path = "data/norms.csv" }\n',
        'lexicon = { path = "../lexicon" }\n',
    )
    locked = Workspace(root).lock()
    package = locked.package("lexicon")
    assert package is not None
    assert [datum.name for datum in package.data] == ["words"]
    Workspace(root).build()
    (lexicon / "words.json").write_text('["the", "dog"]', encoding="utf-8")
    with pytest.raises(PackageError, match="pins data words of lexicon"):
        Workspace(root).build()


# -- Layers collections ---------------------------------------------------------


def test_a_layers_entry_without_a_dataset_directory_is_refused(
    tmp_path: Path,
) -> None:
    root = data_app(
        tmp_path, f'corpus = {{ layers = "{DATA_CORPUS}", path = "data/corpus" }}\n'
    )
    with pytest.raises(PackageError, match="is not a Lairs dataset directory"):
        Workspace(root).lock()


def test_a_layers_entry_without_lairs_installed_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    absent = ModuleNotFoundError("No module named 'lairs'", name="lairs")
    monkeypatch.setattr(snapshot, "_LAIRS_UNAVAILABLE", absent)
    root = data_app(
        tmp_path, f'corpus = {{ layers = "{DATA_CORPUS}", path = "data/corpus" }}\n'
    )
    (root / "data" / "corpus").mkdir()
    with pytest.raises(PackageError, match=r"install quivers\[layers\]"):
        Workspace(root).lock()
