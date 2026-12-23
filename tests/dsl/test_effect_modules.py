"""Effects as module boundaries.

A generic discourse module performs on ``World`` and ``Readout`` instances
it declares; two experiment modules supply handlers for them, and the
module that runs an experiment installs them. The results equal those of a
monolithic program that branches on flags. A downstream module adds a
readout without editing the generic module. The generic module's local
theory holds every installed world model to its law, a module cannot
handle an instance another module keeps private, and the compiled world
lookups capture no continuation.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl.modules import (
    ChainLoader,
    FileSystemLoader,
    MappingLoader,
    ModuleError,
    interpret_file,
    interpret_source,
)
from quivers.dsl._effect_law_declarations import _check_effect_laws
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import QiecModule, discharge_module, run_named
from quivers.qiec.evidence_passing import continuation_captures

_HERE = Path(__file__).resolve().parents[1] / "fixtures" / "effect_modules"
_ATOMS = range(0, 6)


def _compiled(source: Path | str, name: str) -> QiecModule:
    """A module graph's flat program, checked."""
    if isinstance(source, Path):
        flat = interpret_file(source, roots=(_HERE,))
    else:
        flat = interpret_source(source, loader=FileSystemLoader((_HERE,)))
    compiler = Compiler(flat.module, module_name=name)
    compiler.compile()
    assert compiler.qiec_module is not None
    return compiler.qiec_module


@pytest.fixture(scope="module")
def monolithic() -> QiecModule:
    """The single-file program that branches on flags."""
    compiler = Compiler(
        parse((_HERE / "monolithic.qvr").read_text()), module_name="monolithic"
    )
    compiler.compile()
    assert compiler.qiec_module is not None
    return compiler.qiec_module


@pytest.mark.parametrize(
    ("experiment", "flags"),
    [("experiment_parity", (0, 0, 0)), ("experiment_threshold", (1, 2, 1))],
)
def test_each_experiment_matches_the_monolithic_program(
    monolithic: QiecModule, experiment: str, flags: tuple[int, int, int]
) -> None:
    module = _compiled(_HERE / f"{experiment}.qvr", experiment)
    compared = 0
    for a, b in product(_ATOMS, repeat=2):
        linked = float(run_named(module, "rate", (a, b)).value)
        flat = float(run_named(monolithic, "rate", (*flags, a, b)).value)
        assert linked == flat
        compared += 1
    assert compared == len(_ATOMS) ** 2


def test_the_two_experiments_differ(monolithic: QiecModule) -> None:
    parity = _compiled(_HERE / "experiment_parity.qvr", "parity")
    threshold = _compiled(_HERE / "experiment_threshold.qvr", "threshold")
    assert any(
        float(run_named(parity, "rate", (a, b)).value)
        != float(run_named(threshold, "rate", (a, b)).value)
        for a, b in product(_ATOMS, repeat=2)
    )


_DOWNSTREAM = """
import discourse as D
import boolean_worlds as B
import likert as L

export define rate(a : Int, b : Int) : Real !{} =
    let s = D.And(D.Fact(a), D.Not(D.Fact(b)))
    handle D.readout with L.likert(5.0) in
        handle D.world with B.parity in
            D.judgment(s)
"""


def test_a_downstream_readout_needs_no_edit_to_the_generic_module() -> None:
    before = (_HERE / "discourse.qvr").read_bytes()
    module = _compiled(_DOWNSTREAM, "downstream")
    assert (_HERE / "discourse.qvr").read_bytes() == before
    assert float(run_named(module, "rate", (2, 3)).value) == 5.0
    assert float(run_named(module, "rate", (3, 3)).value) == 1.0


_FLAGS = """
export effect Flag
    read : Bool -> Bool

export instance flag : Flag

export define reread(b : Bool) : Bool !{flag} =
    let first <- perform flag.read(b)
    let second <- perform flag.read(b)
    if first then
        return second
    else
        if second then
            return false
        else
            return true

define agreed(b : Bool) : Bool !{} =
    return true

effect_law stable_flags [instance=flag, operations=[read], left=reread, right=agreed]
"""

_DRIFTING = """
import flags as F

handler drifting for F.Flag : Bool -> Bool with (seen : Bool) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    read(b : Bool) resumes 1 =>
        if seen then
            resume(b) with (seen)
        else
            resume(true) with (true)

export define run(b : Bool) : Bool !{} =
    handle F.flag with drifting(false) in
        F.reread(b)
"""


def test_a_generic_modules_local_theory_refuses_a_linked_handler() -> None:
    """The law is declared in the generic module and checked against a
    handler another module installs for its instance."""
    flat = interpret_source(_DRIFTING, loader=MappingLoader({"flags": _FLAGS}))
    with pytest.raises(QiecDiagnosticError) as error:
        Compiler(flat.module, module_name="drifting").compile()
    assert error.value.code == "qiec-effect-law"
    assert "stable_flags" in str(error.value) and "`drifting`" in str(error.value)
    # The same link with a stable handler compiles.
    stable = _DRIFTING.replace("resume(true) with (true)", "resume(b) with (true)")
    flat = interpret_source(stable, loader=MappingLoader({"flags": _FLAGS}))
    Compiler(flat.module, module_name="stable").compile()


def test_the_discourse_law_is_recorded_as_assumed_for_each_world_model() -> None:
    """The law is marked ``assumed``: a world model over integer facts is
    outside the finite fragment, so it is recorded as assumed, never as
    checked."""
    for experiment in ("experiment_parity", "experiment_threshold"):
        flat = interpret_file(_HERE / f"{experiment}.qvr", roots=(_HERE,))
        compiler = Compiler(flat.module, module_name=experiment)
        compiler.compile()
        assert compiler.qiec_module is not None
        (decision,) = _check_effect_laws(flat.module, compiler.qiec_module, experiment)
        assert decision.status == "assumed"
        assert "Int" in decision.reason


def test_the_discourse_law_without_its_marker_is_refused() -> None:
    """Without ``assumed`` the undecidable law is refused, naming the remedy."""
    marked = (_HERE / "discourse.qvr").read_text()
    unmarked = marked.replace(", assumed]", "]")
    assert unmarked != marked
    experiment = (_HERE / "experiment_parity.qvr").read_text()
    flat = interpret_source(
        experiment,
        loader=MappingLoader(
            {
                **{
                    path.stem: path.read_text()
                    for path in _HERE.glob("*.qvr")
                    if path.stem != "discourse"
                },
                "discourse": unmarked,
            }
        ),
    )
    with pytest.raises(QiecDiagnosticError) as error:
        Compiler(flat.module, module_name="experiment_parity").compile()
    assert error.value.code == "qiec-effect-law"
    message = str(error.value)
    assert "stable_facts" in message and "cannot be decided" in message
    assert "adding `assumed` to its options" in message


def test_a_module_cannot_handle_an_instance_it_was_not_given() -> None:
    generic = """
export effect World
    holds : Int -> Bool

instance hidden : World

export define judge(n : Int) : Bool !{hidden} =
    perform hidden.holds(n)
"""
    root = """
import generic as G

handler always for G.World : Bool -> Bool [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    holds(n : Int) resumes 1 =>
        resume(true)

define steal(n : Int) : Bool !{} =
    handle G.hidden with always in
        G.judge(n)
"""
    loader = ChainLoader((MappingLoader({"generic": generic}),))
    with pytest.raises(ModuleError) as error:
        interpret_source(root, loader=loader)
    assert "hidden" in str(error.value)


@pytest.mark.parametrize("experiment", ["experiment_parity", "experiment_threshold"])
def test_compiled_world_lookups_capture_no_continuation(experiment: str) -> None:
    module = _compiled(_HERE / f"{experiment}.qvr", experiment)
    discharged = discharge_module(module)
    assert discharged.obstacles == ()
    assert {row.method for row in discharged.rewrites} == {"evidence-passing"}
    assert continuation_captures(discharged.module) == ()
    for a, b in product(_ATOMS, repeat=2):
        assert float(run_named(discharged.module, "rate", (a, b)).value) == float(
            run_named(module, "rate", (a, b)).value
        )
