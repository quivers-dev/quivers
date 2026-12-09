"""Data dependencies: the ``[data]`` table, its lockfile pins, and builds.

A package ships data beside its code: files inside the package, and Layers
collections read from a Lairs dataset directory. ``qvr lock`` pins each by
its BLAKE3 digest, and a build refuses data whose content moved under its
pin, or a manifest whose ``[data]`` table moved away from the lockfile.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quivers.experiments.data import PIN_ALGORITHM, file_digest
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
from tests.packages._support import LIBRARY, package_manifest, write_package

_LAYERS = (
    Path(__file__).parents[1]
    / "experiments"
    / "fixtures"
    / "reading-times.layers-records.json"
)
_CORPUS = "at://did:web:example.org/pub.layers.corpus.corpus/reading-demo"
_COMMIT = "0" * 64
_NORMS = "word,rt\nthe,312\ncat,401\n"


def _manifest(data: str, dependencies: str = "") -> str:
    return package_manifest("app", "0.1.0", dependencies, extra=f"[data]\n{data}")


def _app(tmp_path: Path, data: str, dependencies: str = "") -> Path:
    root = write_package(
        tmp_path / "app",
        _manifest(data, dependencies),
        {"app.lib": LIBRARY.format(value=0.0)},
    )
    (root / "data").mkdir(exist_ok=True)
    (root / "data" / "norms.csv").write_text(_NORMS, encoding="utf-8")
    return root


# -- the manifest ---------------------------------------------------------------


def test_the_data_table_reads_files_and_layers_collections() -> None:
    manifest = parse_manifest(
        _manifest(
            'norms = { path = "data/norms.csv" }\n'
            f'corpus = {{ layers = "{_CORPUS}", path = "data/corpus" }}\n'
            f'fixed = {{ layers = "{_CORPUS}", path = "./data/corpus", '
            f'revision = "{_COMMIT}" }}\n'
        )
    )
    assert [datum.name for datum in manifest.data] == ["corpus", "fixed", "norms"]
    norms = manifest.datum("norms")
    assert norms is not None
    assert norms.source == FileData(path="data/norms.csv")
    fixed = manifest.datum("fixed")
    assert fixed is not None
    assert fixed.source == LayersData(uri=_CORPUS, path="data/corpus", revision=_COMMIT)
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
        (f'corpus = {{ layers = "{_CORPUS}" }}\n', "must give path"),
        (
            f'corpus = {{ layers = "{_CORPUS}", path = "c", revision = "HEAD" }}\n',
            "must be a full Lairs commit ID",
        ),
    ],
)
def test_a_malformed_data_entry_is_refused(data: str, message: str) -> None:
    with pytest.raises(ManifestError, match=message):
        parse_manifest(_manifest(data))


# -- the lockfile ---------------------------------------------------------------


def _layers_pin(name: str = "corpus") -> LockedData:
    return LockedData(
        name=name,
        source="layers",
        location="data/corpus",
        blake3="a" * 64,
        uri=_CORPUS,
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
    root = _app(tmp_path, 'norms = { path = "data/norms.csv" }\n')
    locked = Workspace(root).lock()
    pin = locked.datum("norms")
    assert pin is not None
    assert pin.blake3 == file_digest(_NORMS.encode())
    assert read_lockfile(root) == locked
    Workspace(root).build()
    assert Workspace(root).data("norms") == _NORMS.encode()


def test_a_data_file_changed_under_its_pin_is_refused(tmp_path: Path) -> None:
    root = _app(tmp_path, 'norms = { path = "data/norms.csv" }\n')
    Workspace(root).lock()
    (root / "data" / "norms.csv").write_text(_NORMS + "sat,388\n", encoding="utf-8")
    with pytest.raises(PackageError, match=r"package-data-mismatch.*data norms"):
        Workspace(root).build()
    with pytest.raises(PackageError, match="package-data-mismatch"):
        Workspace(root).data("norms")
    Workspace(root).lock()
    Workspace(root).build()


def test_a_missing_data_file_is_refused_at_lock(tmp_path: Path) -> None:
    root = _app(tmp_path, 'norms = { path = "data/absent.csv" }\n')
    with pytest.raises(PackageError, match="package-data-unreadable.*cannot read"):
        Workspace(root).lock()


def test_a_data_table_that_moved_away_from_its_lockfile_is_refused(
    tmp_path: Path,
) -> None:
    root = _app(tmp_path, 'norms = { path = "data/norms.csv" }\n')
    Workspace(root).lock()
    (root / "data" / "other.csv").write_text(_NORMS, encoding="utf-8")
    (root / "qvr.toml").write_text(
        _manifest(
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
    root = _app(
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


def _layers_repository(directory: Path) -> str:
    from lairs.store.repository import Repository

    repository = Repository.init(directory)
    repository.save_many_raw(json.loads(_LAYERS.read_text()).items())
    return repository.commit("Record reading-time fixture")


def test_a_layers_collection_is_locked_at_a_revision_and_read(
    tmp_path: Path,
) -> None:
    pytest.importorskip("lairs")
    from quivers.experiments.layers import LayersSnapshot

    root = _app(tmp_path, "")
    revision = _layers_repository(root / "data" / "corpus")
    (root / "qvr.toml").write_text(
        _manifest(
            f'corpus = {{ layers = "{_CORPUS}", path = "data/corpus", '
            f'revision = "{revision}" }}\n'
        )
    )
    locked = Workspace(root).lock()
    pin = locked.datum("corpus")
    assert pin is not None
    expected = LayersSnapshot.from_repository(
        root / "data" / "corpus", revision=revision
    )
    assert pin.blake3 == expected.digest
    assert (pin.uri, pin.revision, pin.schema) == (_CORPUS, revision, expected.schema)
    assert pin.records == len(expected.records) == 10
    Workspace(root).build()
    content = Workspace(root).data("corpus")
    assert content == expected.to_bytes()
    snapshot = LayersSnapshot.from_bytes(content, digest=pin.blake3)
    assert _CORPUS in snapshot.records


def test_a_layers_pin_that_disagrees_with_the_snapshot_is_refused(
    tmp_path: Path,
) -> None:
    pytest.importorskip("lairs")
    root = _app(tmp_path, "")
    revision = _layers_repository(root / "data" / "corpus")
    (root / "qvr.toml").write_text(
        _manifest(
            f'corpus = {{ layers = "{_CORPUS}", path = "data/corpus", '
            f'revision = "{revision}" }}\n'
        )
    )
    locked = Workspace(root).lock()
    pin = locked.datum("corpus")
    assert pin is not None
    tampered = locked.with_(data=(pin.with_(blake3="f" * 64, records=9),))
    (root / "qvr.lock").write_text(render_lockfile(tampered), encoding="utf-8")
    with pytest.raises(
        PackageError, match=r"package-data-mismatch.*holds 10 records, not 9"
    ):
        Workspace(root).build()


def test_a_layers_revision_change_makes_the_lockfile_stale(tmp_path: Path) -> None:
    pytest.importorskip("lairs")
    root = _app(tmp_path, "")
    revision = _layers_repository(root / "data" / "corpus")

    def spec(commit: str) -> str:
        return (
            f'corpus = {{ layers = "{_CORPUS}", path = "data/corpus", '
            f'revision = "{commit}" }}\n'
        )

    (root / "qvr.toml").write_text(_manifest(spec(revision)))
    Workspace(root).lock()
    (root / "qvr.toml").write_text(_manifest(spec("1" * 64)))
    with pytest.raises(PackageError, match="package-lock-stale.*names revision"):
        Workspace(root).build()


def test_a_layers_collection_the_snapshot_lacks_is_refused(tmp_path: Path) -> None:
    pytest.importorskip("lairs")
    root = _app(tmp_path, "")
    revision = _layers_repository(root / "data" / "corpus")
    other = _CORPUS.replace("reading-demo", "elsewhere")
    (root / "qvr.toml").write_text(
        _manifest(
            f'corpus = {{ layers = "{other}", path = "data/corpus", '
            f'revision = "{revision}" }}\n'
        )
    )
    with pytest.raises(PackageError, match=f"has no record {other}"):
        Workspace(root).lock()


def test_a_dataset_pin_of_another_collection_is_refused(tmp_path: Path) -> None:
    pytest.importorskip("lairs")
    from lairs.data.snapshot import PIN_FILE, DatasetPin

    root = _app(tmp_path, "")
    _layers_repository(root / "data" / "corpus")
    pin = DatasetPin(
        corpus_uri=_CORPUS.replace("reading-demo", "elsewhere"),
        endpoint="https://pds.example.org",
        complete=True,
        created_at="2026-01-01T00:00:00Z",
    )
    (root / "data" / "corpus" / PIN_FILE).write_text(
        pin.model_dump_json(), encoding="utf-8"
    )
    (root / "qvr.toml").write_text(
        _manifest(f'corpus = {{ layers = "{_CORPUS}", path = "data/corpus" }}\n')
    )
    with pytest.raises(PackageError, match="pins the dataset of"):
        Workspace(root).lock()


def test_a_layers_entry_without_a_dataset_directory_is_refused(
    tmp_path: Path,
) -> None:
    root = _app(
        tmp_path, f'corpus = {{ layers = "{_CORPUS}", path = "data/corpus" }}\n'
    )
    with pytest.raises(PackageError, match="is not a Lairs dataset directory"):
        Workspace(root).lock()
