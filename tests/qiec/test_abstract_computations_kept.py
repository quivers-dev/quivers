"""A rewriting keeps a checking program's abstract computations its own.

A checking program states the members of its module parameters and holds no
definition of them. The translation to the first-order core copies a member
that takes a function once for each instantiation, and a target's scope
omits declarations, so each must say which of the computations it leaves
are abstract.
"""

from __future__ import annotations

from quivers.dsl import check_module_language, loads
from quivers.dsl.modules import interpret_source
from quivers.qiec.elimination import Strategy, eliminate, is_first_order
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.module import QiecModule
from quivers.transpile.qiec_ir import _omit_target_declarations

import pytest

FOLDS = """
signature Folds
    family T : Type
    define make(x : Int) : T !{}
    define both[A : Type](f : A -> T !{}, x : A) : T !{}
    define plain(f : Int -> T !{}, x : Int) : T !{}

module Use(M : Folds)
    export define go(n : Int) : M.T !{} =
        M.both[Int](M.make, n)
    export define again(n : Int) : M.T !{} =
        let first <- M.both[Int](M.make, n)
        M.plain(M.make, n)
"""

PROGRAM = """
object Row : FinSet 1
object Result : Real 1

define scale(x : Real) : Real !{} =
    return x * 2.0

program scaled : Row -> Result
    let s <- scale(1.5)
    return s

export scaled
"""


def _checking(source: str) -> QiecModule:
    """The checked core of a source's checking program."""
    module = check_module_language(interpret_source(source))
    assert module is not None
    assert module.checking
    return module


def _abstract_names(module: QiecModule) -> set[str]:
    """The flat names of a module's abstract computations, without copies' tags."""
    return {item.name for item in module.abstract_computations.values()}


def _own(name: str) -> str:
    """The member a flat name or a copy's name belongs to."""
    return name.rpartition(".")[2].rpartition(":")[2].partition("__")[0]


@pytest.mark.parametrize("strategy", ["specialize", "defunctionalize"])
def test_a_copy_of_an_abstract_computation_is_abstract(strategy: Strategy) -> None:
    module = _checking(FOLDS)
    assert {_own(name) for name in _abstract_names(module)} == {"make", "both", "plain"}
    result = eliminate(module, strategy=strategy)
    assert is_first_order(result.module)
    abstract = _abstract_names(result.module)
    assert {_own(name) for name in abstract} == {"make", "both", "plain"}
    copied = {
        name
        for name, source in result.sources
        if _own(source) in {"both", "plain"}
        and any(item.name == name for item in result.module.computations)
    }
    assert copied
    assert copied <= abstract
    defined = {item.name for item in result.module.computations} - abstract
    assert {_own(name) for name in defined} >= {"go", "again"}


def test_a_program_beside_a_functor_over_a_generic_member_compiles() -> None:
    program = loads(FOLDS + PROGRAM)
    assert float(program.run("scaled").value) == 3.0


def test_an_omitted_computation_is_no_longer_abstract() -> None:
    module = _checking(FOLDS)
    (omitted,) = (
        item.id
        for item in module.abstract_computations.values()
        if _own(item.name) == "plain"
    )
    callers = {item.id for item in module.computations if _own(item.name) == "again"}
    kept = _omit_target_declarations(module, frozenset({omitted, *callers}))
    assert {_own(name) for name in _abstract_names(kept)} == {"make", "both"}


def test_a_copy_of_a_copy_is_abstract_as_its_source_is() -> None:
    module = _checking(FOLDS)
    source = next(iter(module.abstract_computations.values()))
    first, second = (ComputationId.derive("copy", name) for name in ("one", "two"))
    copy = source.with_(id=second)
    assert module.abstract_among((copy,)) == ()
    assert module.abstract_among((copy,), {first: source.id, second: first}) == (
        second,
    )
