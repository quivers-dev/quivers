"""Build the stable-ABI native incomplete-function library."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import cast

# Minimum Torch version exposed by the project's runtime dependency.
_TORCH_ABI = "0x020b000000000000"
_HERE = Path(__file__).resolve().parent
_SOURCES = (
    "_incomplete_native.cpp",
    "_incomplete_dispatch.cpp",
    "../ode/_scalar_rk4.cpp",
    "../ode/_pointwise_euler.cpp",
    "../qiec/kernels/_cluster_t.cpp",
    "../core/_segmented_fir.cpp",
    "../core/_squared_product.cpp",
    "../qiec/kernels/_slope_medians.cpp",
    "../qiec/kernels/_dense_finite.cpp",
    "../qiec/kernels/_window_indices.cpp",
)
_HEADERS = ("../ode/_pointwise_program.h",)


def _extension() -> str:
    """Choose the platform's shared library suffix.

    Returns
    -------
    str
        The filename extension, including its dot.
    """
    if sys.platform == "darwin":
        return ".dylib"
    if sys.platform == "win32":
        return ".dll"
    if sys.platform == "emscripten":
        # This side module registers Torch operators. A .so suffix makes
        # CPython discover it as an importable Python extension.
        return ".wasm"
    return ".so"


def _coefficients(
    path: Path, name: str
) -> tuple[float, ...] | tuple[tuple[float, ...], ...]:
    """Read a numeric constant without importing the tensor implementation.

    Parameters
    ----------
    path : Path
        Python module declaring the constant as a tuple literal.
    name : str
        Name of the declaration.

    Returns
    -------
    tuple[float, ...] | tuple[tuple[float, ...], ...]
        The tuple of coefficients.

    Raises
    ------
    ValueError
        If the module lacks the declaration.
    """
    for declaration in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(declaration, ast.AnnAssign):
            targets = [declaration.target]
        elif isinstance(declaration, ast.Assign):
            targets = declaration.targets
        else:
            continue
        if declaration.value is not None and any(
            isinstance(target, ast.Name) and target.id == name for target in targets
        ):
            return ast.literal_eval(declaration.value)
    raise ValueError(f"{name} is absent from {path}")


def _coefficient_header() -> str:
    """Form a C++ header from the coefficients shared with the tensor kernels.

    Returns
    -------
    str
        The header with the incomplete-function coefficient arrays.
    """
    temme = cast(
        tuple[tuple[float, ...], ...], _coefficients(_HERE / "_temme.py", "TEMME")
    )
    zeta = cast(tuple[float, ...], _coefficients(_HERE / "_elementary.py", "_ZETA"))
    gamma_one_plus = [-0.5772156649015329]
    gamma_one_plus.extend((-1) ** k * value / k for k, value in enumerate(zeta, 2))
    gamma_values = ", ".join(map(repr, gamma_one_plus))
    rows = ",\n".join(
        "    std::array{" + ", ".join(map(repr, row)) + "}" for row in temme
    )
    return (
        f"constexpr std::array log_gamma_coefficients = {{{gamma_values}}};\n"
        f"constexpr std::array temme = {{\n{rows}\n}};\n"
    )


def _compiler() -> list[str]:
    """Find the configured C++ compiler or the platform default.

    Returns
    -------
    list[str]
        The compiler command prefix.

    Raises
    ------
    FileNotFoundError
        If no C++ compiler can be found.
    """
    if command := os.environ.get("CXX"):
        return shlex.split(command, posix=sys.platform != "win32")
    candidates = ("cl", "clang++") if sys.platform == "win32" else ("c++", "clang++")
    for name in candidates:
        if path := shutil.which(name):
            return [path]
    raise FileNotFoundError(
        "no C++ compiler is available for the Quivers special functions"
    )


def _torch_path() -> Path:
    """Locate the installed Torch headers and libraries.

    Returns
    -------
    Path
        The Torch package directory.

    Raises
    ------
    ModuleNotFoundError
        If Torch is missing from the build environment.
    """
    torch = importlib.util.find_spec("torch")
    if torch is None or torch.origin is None:
        raise ModuleNotFoundError(
            "building the special-function library requires PyTorch"
        )
    return Path(torch.origin).parent


def _compile(output: Path) -> None:
    """Build the native library at a caller-selected location.

    Parameters
    ----------
    output : Path
        Target path for the shared library.

    Raises
    ------
    subprocess.CalledProcessError
        If the C++ compiler fails.
    """
    compiler = _compiler()
    torch = _torch_path()
    torch_include = torch / "include"
    torch_lib = torch / "lib"
    sources = [str(_HERE / source) for source in _SOURCES]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=".incomplete-"
    ) as scratch:
        build = Path(scratch)
        (build / "incomplete_coefficients.h").write_text(
            _coefficient_header(), encoding="utf-8"
        )
        artifact = build / output.name
        if sys.platform == "win32" and Path(compiler[-1]).stem.lower() in {
            "cl",
            "clang-cl",
        }:
            command = [
                *compiler,
                "/nologo",
                "/std:c++20",
                "/EHsc",
                "/MD",
                "/O2",
                "/LD",
                f"/DTORCH_TARGET_VERSION={_TORCH_ABI}",
                f"/I{torch_include}",
                f"/I{build}",
                *sources,
                "/link",
                f"/LIBPATH:{torch_lib}",
                "torch_cpu.lib",
                f"/OUT:{artifact}",
            ]
        else:
            command = [
                *compiler,
                "-std=c++20",
                "-O3",
                "-shared",
                "-fPIC",
                f"-DTORCH_TARGET_VERSION={_TORCH_ABI}",
                *shlex.split(os.environ.get("CXXFLAGS", "")),
                "-I",
                str(torch_include),
                "-I",
                str(build),
                *sources,
                *(
                    ["-Wl,-undefined,dynamic_lookup"]
                    if sys.platform == "darwin"
                    else ["-L", str(torch_lib), "-ltorch_cpu"]
                    if sys.platform == "win32"
                    else []
                ),
                *shlex.split(os.environ.get("LDFLAGS", "")),
                "-o",
                str(artifact),
            ]
        subprocess.run(command, cwd=build, check=True)
        artifact.replace(output)


def native_library() -> Path:
    """Locate the bundled library or build it in an editable checkout.

    Returns
    -------
    Path
        The stable-ABI library for the incomplete functions.

    Raises
    ------
    FileNotFoundError
        If an installed wheel is missing its native library.
    """
    filename = f"_incomplete_torch{_extension()}"
    bundled = _HERE / filename
    if bundled.is_file():
        return bundled
    if not (_HERE.parent.parent.parent / "pyproject.toml").is_file():
        raise FileNotFoundError(
            f"the installed Quivers wheel is missing {bundled.name}"
        )

    digest = hashlib.sha256()
    digest.update(platform.machine().encode())
    digest.update(_coefficient_header().encode())
    for path in (
        Path(__file__),
        *(_HERE / source for source in (*_SOURCES, *_HEADERS)),
    ):
        digest.update(path.read_bytes())
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    library = cache_root / "quivers" / "special" / digest.hexdigest() / filename
    if not library.is_file():
        _compile(library)
    return library
