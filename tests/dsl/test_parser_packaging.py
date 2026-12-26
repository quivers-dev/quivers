"""Native parser wheel integrity and fail-closed selection tests."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from quivers.cli.migrations import _grammar as migration_grammar
from quivers import _grammar_build as grammar_build


def test_verified_bundled_parser_wins_before_source_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    library = tmp_path / f"qvr_grammar{grammar_build._shared_lib_extension()}"
    library.write_bytes(b"native")
    monkeypatch.setattr(grammar_build, "_bundled_shared_lib", lambda: library)
    monkeypatch.setattr(
        grammar_build,
        "_build_shared_lib",
        lambda _grammar: pytest.fail("source compiler fallback was reached"),
    )
    grammar_dir, selected = grammar_build._parser_artifacts()
    assert grammar_dir == grammar_build._packaged_grammar_dir()
    assert selected == library


def test_incomplete_installed_package_does_not_compile_on_first_parse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    packaged = grammar_build._packaged_grammar_dir()
    monkeypatch.setattr(grammar_build, "_bundled_shared_lib", lambda: None)
    monkeypatch.setattr(grammar_build, "_grammar_dir", lambda: packaged)
    monkeypatch.setattr(
        grammar_build,
        "_build_shared_lib",
        lambda _grammar: pytest.fail("installed-package compiler fallback was reached"),
    )
    with pytest.raises(FileNotFoundError, match="matching platform wheel"):
        grammar_build._parser_artifacts()


def test_native_manifest_binds_library_to_generated_grammar(tmp_path: Path) -> None:
    source_grammar = Path(__file__).resolve().parents[2] / "grammars" / "qvr"
    grammar = tmp_path / "qvr"
    shutil.copytree(source_grammar / "src", grammar / "src")
    library = tmp_path / f"qvr_grammar{grammar_build._shared_lib_extension()}"
    library.write_bytes(b"native parser bytes")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(grammar_build._native_manifest_data(grammar, library)),
        encoding="utf-8",
    )

    grammar_build._validate_native_manifest(grammar, library, manifest)
    library.write_bytes(b"changed native parser bytes")
    with pytest.raises(ValueError, match="library_sha256"):
        grammar_build._validate_native_manifest(grammar, library, manifest)
    library.write_bytes(b"native parser bytes")
    with (grammar / "src" / "parser.c").open("ab") as stream:
        stream.write(b"\n/* changed */\n")
    with pytest.raises(ValueError, match="grammar_sha256"):
        grammar_build._validate_native_manifest(grammar, library, manifest)


def test_native_manifest_binds_parser_metadata(tmp_path: Path) -> None:
    source_grammar = Path(__file__).resolve().parents[2] / "grammars" / "qvr"
    grammar = tmp_path / "qvr"
    shutil.copytree(source_grammar / "src", grammar / "src")
    library = tmp_path / f"qvr_grammar{grammar_build._shared_lib_extension()}"
    library.write_bytes(b"native parser bytes")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(grammar_build._native_manifest_data(grammar, library)),
        encoding="utf-8",
    )

    with (grammar / "src" / "node-types.json").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="grammar_sha256"):
        grammar_build._validate_native_manifest(grammar, library, manifest)


def test_verified_migration_parser_wins_before_source_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source_grammar = Path(__file__).resolve().parents[2] / "grammars" / "qvr"
    snapshot = tmp_path / "v0.2.0"
    shutil.copytree(source_grammar / "src", snapshot / "source" / "src")
    library = snapshot / f"qvr{grammar_build._shared_lib_extension()}"
    library.write_bytes(b"native parser bytes")
    manifest = snapshot / "native-manifest.json"
    manifest.write_text(
        json.dumps(grammar_build._native_manifest_data(snapshot / "source", library)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        migration_grammar,
        "_compile_parser",
        lambda _snapshot, _revision: pytest.fail(
            "migration source compiler fallback was reached"
        ),
    )

    assert migration_grammar._library_for(snapshot, "v0.2.0") == library


def test_incomplete_installed_migration_snapshot_does_not_compile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    snapshot = tmp_path / "v0.2.0"
    (snapshot / "source" / "src").mkdir(parents=True)
    monkeypatch.setattr(migration_grammar, "is_packaged_vcs_path", lambda _path: True)
    monkeypatch.setattr(
        migration_grammar,
        "_compile_parser",
        lambda _snapshot, _revision: pytest.fail(
            "installed migration source compiler fallback was reached"
        ),
    )

    with pytest.raises(
        migration_grammar.HistoricalGrammarUnavailable,
        match="matching platform wheel",
    ):
        migration_grammar._library_for(snapshot, "v0.2.0")


def test_bundle_binds_both_parser_generations_to_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grammar = tmp_path / "grammar"
    snapshot = grammar / "vcs/parsers/previous/source"
    for source in (grammar, snapshot):
        (source / "src").mkdir(parents=True)
        (source / "src/parser.c").write_text(source.name)

    _as_process(monkeypatch, machine="arm64", system="darwin", archflags="-arch arm64")
    binary = b"\0asm\x01\0\0\0"

    def compile_parser(command, *, cwd, check):
        assert "-arch" not in command
        assert check and command[0] == "emcc" and "-sSIDE_MODULE=1" in command
        output = Path(command[command.index("-o") + 1])
        assert cwd == output.parent
        output.write_bytes(binary)

    monkeypatch.setattr(grammar_build.subprocess, "run", compile_parser)
    out = tmp_path / "out"
    files = grammar_build._bundle_parsers(
        grammar,
        out,
        compiler="emcc",
        flags=("-sSIDE_MODULE=1",),
        extension=".so",
        platform="emscripten-wasm32",
    )
    current = out / "current"
    old = out / "migrations/previous"
    folder = "quivers/cli/migrations/_grammar_vcs/parsers/previous"
    assert files[str(snapshot / "src")] == f"{folder}/source/src"
    assert files[str(old / "qvr.so")] == f"{folder}/qvr.so"
    assert len(files) == 5
    for source, library, manifest in (
        (grammar, current / "qvr_grammar.so", current / "manifest.json"),
        (snapshot, old / "qvr.so", old / "native-manifest.json"),
    ):
        grammar_build._validate_native_manifest(source, library, manifest)
        assert json.loads(manifest.read_bytes())["platform"] == "emscripten-wasm32"
        (source / "src/parser.c").write_text("changed")
        with pytest.raises(ValueError, match="grammar_sha256"):
            grammar_build._validate_native_manifest(source, library, manifest)

    binary = _mach_o("arm64")
    with pytest.raises(OSError, match="not a WebAssembly module"):
        grammar_build._compile_shared_lib_to(
            grammar,
            current / "bad.so",
            compiler="emcc",
            flags=("-sSIDE_MODULE=1",),
            wasm=True,
        )


_GRAMMAR = Path(__file__).resolve().parents[2] / "grammars" / "qvr"


def _library_for(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    machine: str,
    system: str = "darwin",
    archflags: str = "",
) -> Path:
    """The cached library path a process with the given identity uses.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Sets the process identity.
    tmp_path : Path
        The cache directory.
    machine : str
        What `platform.machine` answers.
    system : str
        What `sys.platform` is.
    archflags : str
        The ``ARCHFLAGS`` environment variable.

    Returns
    -------
    Path
        The library path.
    """
    monkeypatch.setattr(grammar_build.platform, "machine", lambda: machine)
    monkeypatch.setattr(grammar_build.sys, "platform", system)
    monkeypatch.setenv("ARCHFLAGS", archflags)
    return grammar_build._shared_lib_path(_GRAMMAR, tmp_path)


def test_the_library_cache_is_keyed_on_the_machine_architecture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    arm = _library_for(monkeypatch, tmp_path, machine="arm64")
    intel = _library_for(monkeypatch, tmp_path, machine="x86_64")
    assert arm != intel
    assert arm == _library_for(monkeypatch, tmp_path, machine="arm64")
    assert arm.parent == intel.parent == tmp_path


def test_the_library_cache_is_keyed_on_platform_and_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base = _library_for(monkeypatch, tmp_path, machine="x86_64")
    linux = _library_for(monkeypatch, tmp_path, machine="x86_64", system="linux")
    flagged = _library_for(
        monkeypatch, tmp_path, machine="x86_64", archflags="-arch arm64"
    )
    assert len({base, linux, flagged}) == 3


def test_a_library_is_published_whole_into_the_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _as_process(monkeypatch, machine="arm64", system="darwin", archflags="")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    cache = tmp_path / "quivers"
    written: list[Path] = []

    def compile_to(_grammar: Path, output: Path) -> None:
        # the compiler writes beside the cache, never at the published name
        assert output.parent.parent == cache
        assert not grammar_build._shared_lib_path(_GRAMMAR, cache).exists()
        output.write_bytes(_mach_o("arm64"))
        written.append(output)

    monkeypatch.setattr(grammar_build, "_compile_shared_lib_to", compile_to)
    library = grammar_build._build_shared_lib(_GRAMMAR)
    assert library == grammar_build._shared_lib_path(_GRAMMAR, cache)
    assert library.read_bytes() == _mach_o("arm64")
    assert written and written[0] != library
    assert sorted(path.name for path in cache.iterdir()) == [library.name]
    # a second process with the same identity finds it without compiling
    monkeypatch.setattr(
        grammar_build,
        "_compile_shared_lib_to",
        lambda _grammar, _output: pytest.fail("a cached library was rebuilt"),
    )
    assert grammar_build._build_shared_lib(_GRAMMAR) == library


_CPU_TYPES = {"arm64": 0x0100000C, "x86_64": 0x01000007}


def _mach_o(*architectures: str) -> bytes:
    """The header of a Mach-O library with the given slices.

    Parameters
    ----------
    *architectures : str
        One name for a thin library, several for a universal one.

    Returns
    -------
    bytes
        A 64-bit thin header, or a universal header listing each slice.
    """
    if len(architectures) == 1:
        return struct.pack("<II", 0xFEEDFACF, _CPU_TYPES[architectures[0]]) + bytes(24)
    entries = b"".join(
        struct.pack(">IIIII", _CPU_TYPES[name], 0, 4096 * (index + 1), 0, 14)
        for index, name in enumerate(architectures)
    )
    return struct.pack(">II", 0xCAFEBABE, len(architectures)) + entries


def _as_process(
    monkeypatch: pytest.MonkeyPatch, *, machine: str, system: str, archflags: str
) -> None:
    """Give this process the identity a build reads.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Sets the identity.
    machine : str
        What `platform.machine` answers.
    system : str
        What `sys.platform` is.
    archflags : str
        The ``ARCHFLAGS`` environment variable.
    """
    monkeypatch.setattr(grammar_build.platform, "machine", lambda: machine)
    monkeypatch.setattr(grammar_build.sys, "platform", system)
    monkeypatch.setenv("ARCHFLAGS", archflags)


@pytest.mark.parametrize(
    ("system", "archflags", "expected"),
    [
        ("darwin", "", ["-arch", "arm64"]),
        ("darwin", "-arch x86_64", ["-arch", "x86_64"]),
        ("linux", "", []),
    ],
)
def test_a_build_names_the_architecture_it_targets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    system: str,
    archflags: str,
    expected: Sequence[str],
) -> None:
    # under Rosetta the universal driver would otherwise compile for the
    # architecture its process tree inherited, not this interpreter's
    _as_process(monkeypatch, machine="arm64", system=system, archflags=archflags)
    command = grammar_build._compile_command(
        "cc", tmp_path, [tmp_path / "parser.c"], tmp_path / "qvr.dylib"
    )
    named = [value for flag, value in zip(command, command[1:]) if flag == "-arch"]
    assert named == list(expected[1::2])


@pytest.mark.parametrize(
    ("slices", "expected"),
    [
        (("arm64",), {"arm64"}),
        (("x86_64",), {"x86_64"}),
        (("x86_64", "arm64"), {"x86_64", "arm64"}),
    ],
)
def test_a_libraries_architectures_are_read_from_its_header(
    tmp_path: Path, slices: tuple[str, ...], expected: set[str]
) -> None:
    library = tmp_path / "qvr.dylib"
    library.write_bytes(_mach_o(*slices))
    assert grammar_build._mach_o_architectures(library) == expected


def test_a_file_that_is_not_mach_o_is_refused(tmp_path: Path) -> None:
    library = tmp_path / "qvr.dylib"
    library.write_bytes(b"\x7fELF" + bytes(60))
    with pytest.raises(OSError, match="not a 64-bit or universal Mach-O"):
        grammar_build._mach_o_architectures(library)


@pytest.mark.parametrize(
    ("slices", "archflags", "refused"),
    [
        (("x86_64",), "", True),
        (("arm64",), "", False),
        (("x86_64", "arm64"), "", False),
        (("x86_64",), "-arch x86_64", False),
        (("arm64",), "-arch arm64 -arch x86_64", True),
    ],
)
def test_a_library_lacking_a_target_architecture_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    slices: tuple[str, ...],
    archflags: str,
    refused: bool,
) -> None:
    _as_process(monkeypatch, machine="arm64", system="darwin", archflags=archflags)
    library = tmp_path / "qvr.dylib"
    library.write_bytes(_mach_o(*slices))
    if refused:
        with pytest.raises(OSError, match="was built for"):
            grammar_build._require_target_architectures(library)
    else:
        grammar_build._require_target_architectures(library)


def test_a_compiler_that_targets_another_architecture_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _as_process(monkeypatch, machine="arm64", system="darwin", archflags="")
    output = tmp_path / "out" / "qvr.dylib"

    def compile_for_rosetta(
        command: Sequence[str], **_options: Path | bool
    ) -> subprocess.CompletedProcess[bytes]:
        output.write_bytes(_mach_o("x86_64"))
        return subprocess.CompletedProcess(list(command), 0)

    monkeypatch.setattr(grammar_build.subprocess, "run", compile_for_rosetta)
    with pytest.raises(OSError, match="built for x86_64, but this process needs arm64"):
        grammar_build._compile_shared_lib_to(_GRAMMAR, output, compiler="clang")


def test_a_cached_library_for_another_architecture_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _as_process(monkeypatch, machine="arm64", system="darwin", archflags="")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    cache = tmp_path / "quivers"
    cache.mkdir()
    grammar_build._shared_lib_path(_GRAMMAR, cache).write_bytes(_mach_o("x86_64"))
    monkeypatch.setattr(
        grammar_build,
        "_compile_shared_lib_to",
        lambda _grammar, _output: pytest.fail("the cached library was rebuilt"),
    )
    with pytest.raises(OSError, match="remove it and build again"):
        grammar_build._build_shared_lib(_GRAMMAR)
