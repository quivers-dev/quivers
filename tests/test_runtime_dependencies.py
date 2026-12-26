"""Every module a plain install can import imports only runtime dependencies.

A plain ``pip install quivers`` provides the distributions named in
``[project] dependencies`` and what they require in turn. The test imports
every module of the source tree in one fresh interpreter in which any other
top-level package cannot be imported, the way it cannot be on a plain
install; the standard library, including platform modules such as the
``_sysconfigdata`` one that ``sys.stdlib_module_names`` omits, stays
importable. A module may fail there only if it is listed below: an optional
integration with the extra that provides the package it needs, or a target
runtime source that runs inside a target's environment. Each listing is
exact, so a module that newly needs an optional package fails, and so does
a listed module that no longer needs one.
"""

from __future__ import annotations

import json
import re
import sys
import textwrap
import tomllib
from functools import cache
from pathlib import Path

from packaging.requirements import Requirement

import quivers
from tests._checkout import distribution_records
from tests._fresh_python import fresh_python

SRC = Path(quivers.__file__).resolve().parent

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

OPTIONAL_INTEGRATIONS: dict[str, str] = {
    "quivers.cli.repl_tui": "repl",
    "quivers.data.encoding": "data",
    "quivers.data.layers": "data",
    "quivers.data.schema": "data",
    "quivers.diagnostics._ppc_data": "diagnostics",
    "quivers.diagnostics.arviz_io": "diagnostics",
    "quivers.diagnostics.comparison": "diagnostics",
    "quivers.diagnostics.elpd": "diagnostics",
    "quivers.diagnostics.posterior_tables": "diagnostics",
    "quivers.diagnostics.predictive_checks": "diagnostics",
    "quivers.formulas": "formulas",
    "quivers.kernel.quivers_kernel": "repl",
    "quivers.lsp": "lsp",
    "quivers.packages._atproto_transport": "layers",
    "quivers.packages._grant_discovery": "layers",
}
"""The modules, or packages with every module below them, that need an extra."""

if sys.platform == "emscripten":
    # The worker publishes cell events via postMessage. Its kernel must
    # import in the plain runtime, with neither ipykernel nor ZeroMQ.
    del OPTIONAL_INTEGRATIONS["quivers.kernel.quivers_kernel"]

TARGET_RUNTIME_SOURCES = frozenset(
    {
        "quivers.transpile.runtime_factor_edward2",
        "quivers.transpile.runtime_numpyro",
        "quivers.transpile.runtime_pymc",
        "quivers.transpile.runtime_pyro",
        "quivers.transpile.runtime_qiec_edward2",
        "quivers.transpile.runtime_qiec_numpyro",
        "quivers.transpile.runtime_qiec_pymc",
        "quivers.transpile.runtime_qiec_pyro",
    }
)
"""Runtime sources the transpiler reads as text and runs in a target's image.

Each is completed from shared fragments and imports the target's own
library, so none is a module of the installed package.
"""

_IMPORT_ALL = textwrap.dedent(
    """
    import importlib
    import importlib.abc
    import importlib.machinery
    import json
    import sys
    import sysconfig
    from pathlib import Path

    allowed = set(json.loads(sys.argv[1]))
    modules = json.loads(sys.argv[2])
    paths = sysconfig.get_paths()
    standard = [Path(paths[key]).resolve() for key in ("stdlib", "platstdlib")]
    installed = [Path(paths[key]).resolve() for key in ("purelib", "platlib")]

    def in_standard_library(top):
        spec = importlib.machinery.PathFinder.find_spec(top)
        if spec is None:
            return False
        origin = spec.origin
        if spec.submodule_search_locations:
            origin = next(iter(spec.submodule_search_locations))
        if origin is None:
            return False
        location = Path(origin).resolve()
        return any(location.is_relative_to(root) for root in standard) and not any(
            location.is_relative_to(root) for root in installed
        )

    class Uninstalled(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            top = fullname.partition(".")[0]
            if top in allowed:
                return None
            if in_standard_library(top):
                allowed.add(top)
                return None
            raise ModuleNotFoundError(f"No module named {top!r}", name=top)

    sys.meta_path.insert(0, Uninstalled())
    failures = {}
    for name in modules:
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as error:
            failures[name] = ["missing", error.name or ""]
        except Exception as error:
            failures[name] = [type(error).__name__, str(error)]
    print(json.dumps(failures))
    """
)


def _key(name: str) -> str:
    """The normalized name of a distribution.

    Parameters
    ----------
    name : str
        A distribution name as written in a requirement.

    Returns
    -------
    str
        The name lower-cased, with runs of ``-``, ``_`` and ``.`` as ``-``.
    """
    return re.sub(r"[-_.]+", "-", name).lower()


@cache
def _inventory() -> dict[str, dict[str, list[str]]]:
    """Use the same native reference environment for both import probes."""
    if sys.platform == "emscripten":
        records = json.loads(PYPROJECT.with_name("distributions.json").read_bytes())
    else:
        records = distribution_records()
    return {_key(name): record for name, record in records.items()}


def _closure(requirements: list[str]) -> frozenset[str]:
    """The distributions that requirements install, transitively.

    Parameters
    ----------
    requirements : list of str
        Requirement strings, as in ``pyproject.toml``.

    Returns
    -------
    frozenset of str
        Normalized names of every distribution installed to satisfy them,
        following each installed distribution's own unconditional
        requirements.
    """
    seen: set[tuple[str, str]] = set()
    pending = [(Requirement(text), "") for text in requirements]
    while pending:
        requirement, extra = pending.pop()
        if requirement.marker is not None and not requirement.marker.evaluate(
            {"extra": extra}
        ):
            continue
        for wanted in ("", *sorted(requirement.extras)):
            key = (_key(requirement.name), wanted)
            if key in seen:
                continue
            seen.add(key)
            pending.extend(
                (Requirement(text), wanted) for text in _inventory()[key[0]]["requires"]
            )
    return frozenset(name for name, _ in seen)


def _top_level_names(distributions: frozenset[str]) -> frozenset[str]:
    """The top-level import names the installed distributions provide.

    Parameters
    ----------
    distributions : frozenset of str
        Normalized distribution names.

    Returns
    -------
    frozenset of str
        Every top-level package or module of those distributions.
    """
    names: set[str] = set()
    for distribution in distributions:
        for root in _inventory()[distribution]["roots"]:
            top = root.split(".")[0]
            if top.isidentifier():
                names.add(top)
    return frozenset(names)


def _project() -> dict[str, list[str] | dict[str, list[str]]]:
    """The ``[project]`` table of the repository's ``pyproject.toml``.

    Returns
    -------
    dict
        The dependencies and optional dependencies.
    """
    project = tomllib.loads(PYPROJECT.read_text())["project"]
    return {
        "dependencies": project["dependencies"],
        "optional": project["optional-dependencies"],
    }


def _module_names() -> list[str]:
    """Every module of the source tree, packages included.

    Returns
    -------
    list of str
        Dotted names, sorted.
    """
    names = []
    for path in SRC.rglob("*.py"):
        parts = path.relative_to(SRC.parent).with_suffix("").parts
        if parts[-1] == "__main__":
            continue
        if parts[-1] == "__init__":
            parts = parts[:-1]
        names.append(".".join(parts))
    return sorted(names)


def _listing(name: str) -> str | None:
    """The optional-integration entry that covers a module.

    Parameters
    ----------
    name : str
        A dotted module name.

    Returns
    -------
    str or None
        The listed module or package the module is, or is below.
    """
    for listed in OPTIONAL_INTEGRATIONS:
        if name == listed or name.startswith(listed + "."):
            return listed
    return None


def test_a_plain_install_imports_every_module_it_provides() -> None:
    project = _project()
    dependencies = project["dependencies"]
    optional = project["optional"]
    assert isinstance(dependencies, list) and isinstance(optional, dict)
    runtime = _top_level_names(_closure(dependencies))
    allowed = sorted(runtime | set(sys.stdlib_module_names) | {"quivers"})
    completed = fresh_python(
        _IMPORT_ALL, json.dumps(allowed), json.dumps(_module_names()), timeout=900
    )
    assert completed.returncode == 0, completed.stderr
    failures: dict[str, list[str]] = json.loads(completed.stdout)

    unlisted = {
        name: failure
        for name, failure in failures.items()
        if _listing(name) is None and name not in TARGET_RUNTIME_SOURCES
    }
    assert not unlisted, (
        "modules a plain install cannot import; import the optional package "
        "on first use (`quivers._lazy.lazy_module`) or list the module with "
        f"its extra: {unlisted}"
    )

    for name, failure in failures.items():
        listed = _listing(name)
        if listed is None:
            continue
        extra = OPTIONAL_INTEGRATIONS[listed]
        provided = _top_level_names(_closure(optional[extra]))
        assert failure[0] == "missing" and failure[1] in provided, (
            f"{name} fails without {failure}, which the {extra!r} extra "
            "does not provide"
        )

    stale = {listed for listed in OPTIONAL_INTEGRATIONS if listed not in failures} | (
        TARGET_RUNTIME_SOURCES - failures.keys()
    )
    assert not stale, f"listed modules a plain install imports: {sorted(stale)}"
