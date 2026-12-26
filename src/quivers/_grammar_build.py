"""Locate or build the authoritative QVR tree-sitter native parser.

The Pygments lexer ([`quivers.dsl.pygments_lexer`][quivers.dsl.pygments_lexer])
tokenizes with the real tree-sitter parser rather than a regex
approximation, so it needs a loadable ``TSLanguage``. Platform wheels bundle
that parser and validate it against the packaged generated grammar before
loading it. Editable source checkouts retain a content-addressed development
build fallback.
"""

from __future__ import annotations

# the wheel build runs this module on its own, before quivers is importable,
# so it hashes with the standard library rather than quivers.qiec.digests
import hashlib
import json
import os
import platform
import shlex
import struct
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import Any


_NATIVE_MANIFEST_VERSION = 1
_NATIVE_LIBRARY_STEM = "qvr_grammar"
# Every revision uses the same five C names for its layout
# scanner. Keep those pointers local even when a migration
# loads an older parser before the current one.
_EMSCRIPTEN_FLAGS = (
    "-sSIDE_MODULE=2",
    "-sEXPORTED_FUNCTIONS=_tree_sitter_qvr",
    "-fvisibility=hidden",
)


def _packaged_grammar_dir() -> Path:
    return Path(__file__).resolve().parent / "dsl" / "_grammar_data"


def _development_grammar_dir() -> Path | None:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "grammars" / "qvr"
        if (candidate / "src" / "parser.c").is_file():
            return candidate
    return None


def _grammar_dir() -> Path:
    """Return the path to the in-tree QVR grammar directory.

    An editable checkout's generated source is authoritative during grammar
    development. An installed wheel instead uses the package-local source
    snapshot under ``_grammar_data/src``.
    """
    development = _development_grammar_dir()
    if development is not None:
        return development
    packaged = _packaged_grammar_dir()
    if (packaged / "src" / "parser.c").is_file():
        return packaged
    here = Path(__file__).resolve()
    raise FileNotFoundError(
        "the packaged QVR parser source and grammars/qvr/src/parser.c "
        f"were both unavailable from {here}; install a complete quivers "
        "wheel or use an editable checkout"
    )


def _shared_lib_extension() -> str:
    if sys.platform == "darwin":
        return ".dylib"
    if sys.platform == "win32":
        return ".dll"
    return ".so"


def _compiler() -> str:
    configured = os.environ.get("CC")
    if configured:
        return configured
    candidates = (
        ("cl", "clang", "gcc", "cc")
        if sys.platform == "win32"
        else ("cc", "clang", "gcc")
    )
    compiler = next((path for name in candidates if (path := shutil.which(name))), None)
    if compiler is None:
        raise FileNotFoundError("no C compiler available for the QVR parser build")
    return compiler


def _compile_command(
    compiler: str,
    source_dir: Path,
    sources: list[Path],
    output: Path,
    *,
    wasm: bool = False,
) -> list[str]:
    if sys.platform == "win32" and Path(compiler).name.lower() in {"cl", "cl.exe"}:
        return [
            compiler,
            "/nologo",
            "/O2",
            "/LD",
            *shlex.split(os.environ.get("CL", ""), posix=False),
            f"/I{source_dir}",
            *(str(source) for source in sources),
            "/link",
            f"/OUT:{output}",
        ]
    flags = [
        *shlex.split(os.environ.get("CPPFLAGS", "")),
        *shlex.split(os.environ.get("CFLAGS", "")),
        *([] if wasm else _architecture_flags()),
        "-O2",
        "-shared",
    ]
    if sys.platform != "win32":
        flags.append("-fPIC")
    return [
        compiler,
        *flags,
        "-I",
        str(source_dir),
        *(str(source) for source in sources),
        *shlex.split(os.environ.get("LDFLAGS", "")),
        "-o",
        str(output),
    ]


_MACH_O_CPU_TYPES = {0x0100000C: "arm64", 0x01000007: "x86_64"}
"""The Mach-O ``cputype`` values of the architectures macOS runs."""


def _target_architectures() -> frozenset[str]:
    """Return the architectures a build in this process must produce.

    On macOS the compiler driver is a universal binary whose default target
    is the architecture of the process that launched it, and that choice is
    inherited down a process tree: a native arm64 interpreter started from
    an x86_64 process running under Rosetta still compiles x86_64 code by
    default, which it then cannot load. A build therefore names its target:
    the architectures ``ARCHFLAGS`` lists when it is set, otherwise the
    running interpreter's.

    Returns
    -------
    frozenset[str]
        The architecture names, as `platform.machine` spells them on macOS.
    """
    archflags = shlex.split(os.environ.get("ARCHFLAGS", ""))
    named = frozenset(
        value for flag, value in zip(archflags, archflags[1:]) if flag == "-arch"
    )
    return named or frozenset({platform.machine()})


def _architecture_flags() -> list[str]:
    """Return the compiler flags that fix the library's architecture.

    Returns
    -------
    list[str]
        ``ARCHFLAGS`` when it is set. Otherwise, on macOS, ``-arch`` with
        the running interpreter's architecture (see `_target_architectures`),
        and on other platforms nothing, since their compilers target the
        host they run on.
    """
    configured = shlex.split(os.environ.get("ARCHFLAGS", ""))
    if configured or sys.platform != "darwin":
        return configured
    return ["-arch", platform.machine()]


def _mach_o_architectures(library: Path) -> frozenset[str]:
    """Return the architectures a Mach-O shared library contains.

    Parameters
    ----------
    library : Path
        A thin or universal (fat) Mach-O file.

    Returns
    -------
    frozenset[str]
        The architecture names of its slices; a ``cputype`` outside
        `_MACH_O_CPU_TYPES` is named ``cputype-0x...``.

    Raises
    ------
    OSError
        If the file is not a 64-bit or universal Mach-O file.
    """
    with library.open("rb") as handle:
        header = handle.read(4096)
    if len(header) < 8:
        raise OSError(f"{library} is too short to be a Mach-O library")

    def named(cputype: int) -> str:
        return _MACH_O_CPU_TYPES.get(cputype, f"cputype-{cputype:#x}")

    (magic,) = struct.unpack_from("<I", header, 0)
    if magic == 0xFEEDFACF:
        return frozenset({named(struct.unpack_from("<I", header, 4)[0])})
    (fat_magic, count) = struct.unpack_from(">II", header, 0)
    if fat_magic in {0xCAFEBABE, 0xCAFEBABF}:
        stride = 20 if fat_magic == 0xCAFEBABE else 32
        if 8 + count * stride > len(header):
            raise OSError(f"{library} has a truncated universal header")
        return frozenset(
            named(struct.unpack_from(">I", header, 8 + index * stride)[0])
            for index in range(count)
        )
    raise OSError(f"{library} is not a 64-bit or universal Mach-O library")


def _require_target_architectures(library: Path) -> None:
    """Refuse a macOS library that lacks an architecture this process needs.

    The cache key names the interpreter's architecture (`_build_key`), so a
    library compiled for another one would be published under the wrong
    key and fail to load in every later process.

    Parameters
    ----------
    library : Path
        The compiled or cached parser library.

    Raises
    ------
    OSError
        If, on macOS, the library does not contain every architecture of
        `_target_architectures`.
    """
    if sys.platform != "darwin":
        return
    present = _mach_o_architectures(library)
    missing = _target_architectures() - present
    if missing:
        raise OSError(
            f"{library} was built for {', '.join(sorted(present))}, but this "
            f"process needs {', '.join(sorted(missing))}; remove it and build "
            "again from a process running natively on this machine"
        )


def _grammar_source_files(grammar_dir: Path) -> tuple[Path, ...]:
    source_dir = grammar_dir / "src"
    parser = source_dir / "parser.c"
    if not parser.is_file():
        raise FileNotFoundError(f"QVR generated parser source is missing: {parser}")
    sources = [parser]
    scanner = source_dir / "scanner.c"
    if scanner.is_file():
        sources.append(scanner)
    for name in ("grammar.json", "node-types.json"):
        metadata = source_dir / name
        if metadata.is_file():
            sources.append(metadata)
    sources.extend(sorted((source_dir / "tree_sitter").rglob("*.h")))
    return tuple(sources)


def _grammar_source_digest(grammar_dir: Path) -> str:
    """Return a path-sensitive digest of generated parser inputs."""

    digest = hashlib.sha256()
    for source in _grammar_source_files(grammar_dir):
        digest.update(source.relative_to(grammar_dir).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(source.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compile_shared_lib_to(
    grammar_dir: Path,
    output: Path,
    *,
    compiler: str | None = None,
    flags: tuple[str, ...] = (),
    wasm: bool = False,
) -> None:
    """Compile the generated parser into exactly ``output``."""

    source_files = _grammar_source_files(grammar_dir)
    sources = [source for source in source_files if source.suffix == ".c"]
    output.parent.mkdir(parents=True, exist_ok=True)
    command = _compile_command(
        compiler or _compiler(), grammar_dir / "src", sources, output, wasm=wasm
    )
    subprocess.run([*command, *flags], cwd=output.parent, check=True)
    if not output.is_file():
        raise FileNotFoundError(f"QVR parser compiler did not produce {output}")
    if wasm:
        # An Emscripten side module targets the worker even on a Mac.
        with output.open("rb") as library:
            if library.read(8) != b"\0asm\x01\0\0\0":
                raise OSError(f"{output} is not a WebAssembly module")
    else:
        _require_target_architectures(output)


def _native_manifest_data(grammar_dir: Path, library: Path) -> dict[str, Any]:
    """Construct the manifest bound to one generated source/native pair."""

    return {
        "format": _NATIVE_MANIFEST_VERSION,
        "grammar_sha256": _grammar_source_digest(grammar_dir),
        "library_sha256": _file_digest(library),
        "library": library.name,
        "platform": sysconfig.get_platform(),
    }


def _bundle_parsers(
    grammar_dir: Path,
    output_root: Path,
    *,
    compiler: str | None = None,
    flags: tuple[str, ...] = (),
    extension: str | None = None,
    platform: str | None = None,
) -> dict[str, str]:
    """Map current and historical parser assets to installation paths."""
    extension = extension or _shared_lib_extension()
    files: dict[str, str] = {}

    def bundle(
        source: Path, output: Path, stem: str, manifest_name: str, package: str
    ) -> None:
        library = output / f"{stem}{extension}"
        manifest = output / manifest_name
        _compile_shared_lib_to(
            source,
            library,
            compiler=compiler,
            flags=flags,
            wasm=platform == "emscripten-wasm32",
        )
        payload = _native_manifest_data(source, library)
        if platform is not None:
            payload["platform"] = platform
        manifest.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        files[str(library)] = f"{package}/{library.name}"
        files[str(manifest)] = f"{package}/{manifest.name}"

    bundle(
        grammar_dir,
        output_root / "current",
        _NATIVE_LIBRARY_STEM,
        "manifest.json",
        "quivers/dsl/_grammar_native",
    )
    for snapshot in sorted((grammar_dir / "vcs" / "parsers").iterdir()):
        source = snapshot / "source"
        if not (source / "src" / "parser.c").is_file():
            continue
        package = f"quivers/cli/migrations/_grammar_vcs/parsers/{snapshot.name}"
        files[str(source / "src")] = f"{package}/source/src"
        bundle(
            source,
            output_root / "migrations" / snapshot.name,
            "qvr",
            "native-manifest.json",
            package,
        )
    return files


def _validate_native_manifest(
    grammar_dir: Path,
    library: Path,
    manifest_path: Path,
) -> None:
    """Fail closed unless the bundled parser matches packaged generated source."""

    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid bundled QVR parser manifest: {error}") from error
    if (
        not isinstance(payload, dict)
        or payload.get("format") != _NATIVE_MANIFEST_VERSION
    ):
        raise ValueError("unsupported bundled QVR parser manifest format")
    expected = _native_manifest_data(grammar_dir, library)
    # The wheel tag and the platform's dynamic loader enforce binary
    # compatibility. ``sysconfig.get_platform()`` reflects the interpreter's
    # build target, which may legitimately differ from a compatible wheel's
    # deployment target (notably on macOS), so it remains informational.
    for key in ("grammar_sha256", "library_sha256", "library"):
        if payload.get(key) != expected[key]:
            raise ValueError(f"bundled QVR parser manifest mismatch for {key}")


def _bundled_shared_lib() -> Path | None:
    """Return the verified wheel-native parser, or ``None`` in source trees."""

    native_dir = Path(__file__).resolve().parent / "dsl" / "_grammar_native"
    library = native_dir / f"{_NATIVE_LIBRARY_STEM}{_shared_lib_extension()}"
    manifest = native_dir / "manifest.json"
    if not library.exists() and not manifest.exists():
        return None
    if not library.is_file() or not manifest.is_file():
        raise FileNotFoundError("the bundled QVR parser or its manifest is missing")
    grammar_dir = _packaged_grammar_dir()
    _validate_native_manifest(grammar_dir, library, manifest)
    return library


def _parser_artifacts() -> tuple[Path, Path]:
    """Return ``(grammar_dir, native_library)`` for the current platform.

    A verified wheel-native parser always wins. Compilation is permitted only
    from an editable source checkout; an incomplete installed wheel fails
    rather than compiling on the user's machine or selecting another grammar.
    """

    bundled = _bundled_shared_lib()
    if bundled is not None:
        return _packaged_grammar_dir(), bundled
    grammar_dir = _grammar_dir()
    if grammar_dir.resolve() == _packaged_grammar_dir().resolve():
        raise FileNotFoundError(
            "this quivers installation has generated QVR grammar data but no "
            "native parser for the current platform; install a matching "
            "platform wheel"
        )
    return grammar_dir, _build_shared_lib(grammar_dir)


_BUILD_ENVIRONMENT = ("CC", "CPPFLAGS", "CFLAGS", "ARCHFLAGS", "LDFLAGS", "CL")
"""The environment variables `_compile_command` reads, which shape the binary."""


def _build_key(grammar_dir: Path) -> str:
    """Return the key of the binary a build in this process produces.

    The key covers everything that determines the shared library: the
    generated parser sources, the operating system, the machine architecture
    and pointer width of the running interpreter (an x86_64 process under
    Rosetta and a native arm64 process on one Mac load different binaries),
    and the compiler and flags taken from the environment.

    Parameters
    ----------
    grammar_dir : Path
        The grammar directory whose generated sources are compiled.

    Returns
    -------
    str
        A hexadecimal SHA-256 digest.
    """
    identity = {
        "grammar": _grammar_source_digest(grammar_dir),
        "system": sys.platform,
        "machine": platform.machine(),
        "pointer_bits": 8 * struct.calcsize("P"),
        "environment": {name: os.environ.get(name, "") for name in _BUILD_ENVIRONMENT},
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _shared_lib_path(grammar_dir: Path, cache_root: Path) -> Path:
    """Return the cached library path a build in this process uses.

    Parameters
    ----------
    grammar_dir : Path
        The grammar directory whose generated sources are compiled.
    cache_root : Path
        The cache directory.

    Returns
    -------
    Path
        ``qvr_grammar-<key>`` with the platform's library extension, the
        key from `_build_key`.
    """
    key = _build_key(grammar_dir)
    return cache_root / f"qvr_grammar-{key[:24]}{_shared_lib_extension()}"


def _build_shared_lib(grammar_dir: Path) -> Path:
    """Compile ``parser.c`` to a shared library cached by its build key.

    The library is compiled into a temporary directory inside the cache and
    moved into place with one ``os.replace``, so a process never loads a
    partly written file and two processes building the same key publish
    the same bytes.

    Parameters
    ----------
    grammar_dir : Path
        The grammar directory whose generated sources are compiled.

    Returns
    -------
    Path
        The cached library.

    Raises
    ------
    OSError
        If the cached or the freshly compiled library lacks an architecture
        this process needs (`_require_target_architectures`).
    """
    cache_root = (
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "quivers"
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    out = _shared_lib_path(grammar_dir, cache_root)

    if out.exists():
        _require_target_architectures(out)
        return out

    with tempfile.TemporaryDirectory(prefix="qvr-build-", dir=cache_root) as tmp:
        temporary = Path(tmp) / out.name
        _compile_shared_lib_to(grammar_dir, temporary)
        try:
            os.replace(temporary, out)
        except FileNotFoundError:
            # A concurrent process may have published this exact parser.
            if not out.is_file():
                raise
    return out
