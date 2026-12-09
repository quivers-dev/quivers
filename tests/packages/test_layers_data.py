"""Layers collections as data dependencies, read through Lairs.

A ``[data]`` entry names a Layers collection by its record AT-URI and a local
Lairs dataset directory. ``qvr lock`` reads the directory at a full commit or
at its complete dataset pin into a portable snapshot and pins the snapshot's
digest, which also fixes the revision and the lexicon tree.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("lairs")

from lairs.data.snapshot import PIN_FILE, DatasetPin  # noqa: E402
from lairs.store.repository import Repository  # noqa: E402

from quivers.layers import LayersSnapshot  # noqa: E402
from quivers.packages.lockfile import render_lockfile  # noqa: E402
from quivers.packages.workspace import PackageError, Workspace  # noqa: E402
from tests.packages._support import (  # noqa: E402
    DATA_CORPUS,
    DATA_FIXTURE,
    data_app,
    data_manifest,
)


def _layers_repository(directory: Path) -> str:
    repository = Repository.init(directory)
    repository.save_many_raw(json.loads(DATA_FIXTURE.read_text()).items())
    return repository.commit("Record reading-time fixture")


def test_a_layers_collection_is_locked_at_a_revision_and_read(
    tmp_path: Path,
) -> None:
    root = data_app(tmp_path, "")
    revision = _layers_repository(root / "data" / "corpus")
    (root / "qvr.toml").write_text(
        data_manifest(
            f'corpus = {{ layers = "{DATA_CORPUS}", path = "data/corpus", '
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
    assert (pin.uri, pin.revision, pin.schema) == (
        DATA_CORPUS,
        revision,
        expected.schema,
    )
    assert pin.records == len(expected.records) == 10
    Workspace(root).build()
    content = Workspace(root).data("corpus")
    assert content == expected.to_bytes()
    snapshot = LayersSnapshot.from_bytes(content, digest=pin.blake3)
    assert DATA_CORPUS in snapshot.records


def test_a_layers_pin_that_disagrees_with_the_snapshot_is_refused(
    tmp_path: Path,
) -> None:
    root = data_app(tmp_path, "")
    revision = _layers_repository(root / "data" / "corpus")
    (root / "qvr.toml").write_text(
        data_manifest(
            f'corpus = {{ layers = "{DATA_CORPUS}", path = "data/corpus", '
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
    root = data_app(tmp_path, "")
    revision = _layers_repository(root / "data" / "corpus")

    def spec(commit: str) -> str:
        return (
            f'corpus = {{ layers = "{DATA_CORPUS}", path = "data/corpus", '
            f'revision = "{commit}" }}\n'
        )

    (root / "qvr.toml").write_text(data_manifest(spec(revision)))
    Workspace(root).lock()
    (root / "qvr.toml").write_text(data_manifest(spec("1" * 64)))
    with pytest.raises(PackageError, match="package-lock-stale.*names revision"):
        Workspace(root).build()


def test_a_layers_collection_the_snapshot_lacks_is_refused(tmp_path: Path) -> None:
    root = data_app(tmp_path, "")
    revision = _layers_repository(root / "data" / "corpus")
    other = DATA_CORPUS.replace("reading-demo", "elsewhere")
    (root / "qvr.toml").write_text(
        data_manifest(
            f'corpus = {{ layers = "{other}", path = "data/corpus", '
            f'revision = "{revision}" }}\n'
        )
    )
    with pytest.raises(PackageError, match=f"has no record {other}"):
        Workspace(root).lock()


def test_a_dataset_pin_of_another_collection_is_refused(tmp_path: Path) -> None:
    root = data_app(tmp_path, "")
    _layers_repository(root / "data" / "corpus")
    pin = DatasetPin(
        corpus_uri=DATA_CORPUS.replace("reading-demo", "elsewhere"),
        endpoint="https://pds.example.org",
        complete=True,
        created_at="2026-01-01T00:00:00Z",
    )
    (root / "data" / "corpus" / PIN_FILE).write_text(
        pin.model_dump_json(), encoding="utf-8"
    )
    (root / "qvr.toml").write_text(
        data_manifest(
            f'corpus = {{ layers = "{DATA_CORPUS}", path = "data/corpus" }}\n'
        )
    )
    with pytest.raises(PackageError, match="pins the dataset of"):
        Workspace(root).lock()
