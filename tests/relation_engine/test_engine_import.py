"""Importing quivers loads neither numpy nor the relation engine.

A relation query reaches the engine, and with it numpy, only when it runs:
checking and lowering a module of relation queries read the queries'
contract alone. One script blocks numpy, imports quivers, and compiles a
module with a relation query; another, with numpy available, compiles
the same module and runs the query. PyTorch decides at its own import
whether numpy is available, so the two cannot share a process. A third
script checks the command line and relation queries with SciPy absent.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

_PREAMBLE = textwrap.dedent(
    '''
    import importlib.abc
    import sys


    class _BlockDependency(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.partition(".")[0] == sys.argv[1]:
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None


    if sys.argv[1] in {"numpy", "scipy"}:
        sys.meta_path.insert(0, _BlockDependency())
    import quivers
    from quivers.dsl import loads
    from quivers.qiec.entries import invoke_entry

    ENGINE = ("quivers.core.relations.engine", "quivers.qiec._text_relation")


    def loaded(roots):
        return sorted(
            name
            for name in sys.modules
            if any(name == root or name.startswith(root + ".") for root in roots)
        )


    SOURCE = """import std.strings as S

    object Sigma : {a, b}

    relation echo [algebra=markov, states=1]
        input Sigma
        output Sigma
        initial 0 [weight=one]
        arc 0 -> 0 [labels=(0, 0), weight=copy]
        arc 0 -> 0 [labels=(1, 1), weight=copy]
        final 0 [weight=stop]

    export define mass(c : Real) : Real !{} =
        let w = {one = 1.0, copy = c, stop = 0.25}
        let lim = {states = 64, work = 1024, closure = 4}
        echo.weight(echo.tape0("ab"), echo.tape1("ab"), w, lim)
    """
    '''
)

_BLOCKED = _PREAMBLE + textwrap.dedent(
    """
    assert loaded(("numpy", *ENGINE)) == [], loaded(("numpy", *ENGINE))
    module = loads(SOURCE).qiec
    assert module is not None
    assert loaded(("numpy", *ENGINE)) == [], loaded(("numpy", *ENGINE))
    print("compiled")
    """
)

_RUN = _PREAMBLE + textwrap.dedent(
    """
    assert loaded(ENGINE) == [], loaded(ENGINE)
    module = loads(SOURCE).qiec
    assert module is not None
    assert loaded(ENGINE) == [], loaded(ENGINE)
    print(float(invoke_entry(module, "mass", (0.5,)).value))
    print("quivers.core.relations.engine" in sys.modules)
    """
)


def _script(source: str, mode: str) -> list[str]:
    done = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", source, mode],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


def test_importing_and_compiling_relation_queries_needs_no_numpy():
    assert _script(_BLOCKED, "numpy") == ["compiled"]


def test_a_relation_query_loads_the_engine_only_when_it_runs():
    # the path writes ab on both tapes: one * copy * copy * stop
    assert _script(_RUN, "available") == ["0.0625", "True"]


def test_cli_and_relation_queries_run_without_scipy():
    checks = _PREAMBLE + textwrap.dedent(
        """
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import numpy as np
        from quivers.cli import main

        with TemporaryDirectory() as directory:
            source = Path(directory, "echo.qvr")
            source.write_text(SOURCE, encoding="utf-8")
            assert main(["check", str(source), "--root", directory]) == 0

        module = loads(SOURCE).qiec
        assert float(invoke_entry(module, "mass", (0.5,)).value) == 0.0625
        from quivers.core.relations.engine.reference import components_in_order

        labels, cyclic = components_in_order(
            5, np.array([0, 1, 1, 2, 2, 3]), np.array([1, 2, 2, 1, 3, 3])
        )
        assert labels[0] < labels[1] == labels[2] < labels[3]
        assert len(set(labels)) == 4
        assert cyclic[labels].tolist() == [False, True, True, True, False]
        assert not loaded(("scipy",))
        """
    )
    _script(checks, "scipy")
