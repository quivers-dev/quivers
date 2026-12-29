"""What is remembered of a checked module is remembered of that object.

Equality of two modules compares every declaration in them, so a table keyed
by a module's value walks both modules in full at each lookup while an equal
one is alive. The tests build such a pair themselves, run every kind of entry
on both, and allow no comparison of two modules.
"""

from __future__ import annotations

import ast
import gc
import weakref
from pathlib import Path

import pytest
import torch

import quivers
from quivers._instances import InstanceReference, InstanceTable
from quivers._values import HeldValue, ValueModel
from quivers.dsl import loads
from quivers.experiments._cluster_t import fused_cluster_null
from quivers.lsp.holes import goals_of
from quivers.qiec import entries, execution
from quivers.qiec.checking import KernelRegistry
from quivers.qiec.entries import entry_points, invoke_entry
from quivers.qiec.execution import RuntimeConfiguration, RuntimeSelection, _registry_of
from quivers.program import Program
from quivers.qiec.module import QiecModule, reached_handlers
from quivers.structural.runtime import structural_runtime_configuration

_SOURCE = """\
object Sigma : {a, b}
object Item : FinSet 1
object Out : Real 1

relation edit [algebra=logprob, states=1]
    input Sigma
    output Sigma
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=copy]
    arc 0 -> 0 [labels=(1, 1), weight=copy]
    arc 0 -> 0 [labels=(0, eps), weight=del]
    arc 0 -> 0 [labels=(1, eps), weight=del]
    final 0 [weight=stop]

export define mass(x : String, copy : Real) : LogWeight !{} =
    let w = {one = weight(0.0), copy = weight(copy), del = weight(-3.0), stop = weight(-0.1)}
    edit.weight(edit.tape0(x), edit.any1, w, {states = 1000, work = 10000, closure = 64})

export define scaled(x : Real, y : Real) : Real !{} =
    let z = x * y
    return z * z + x

define ratio(x : Real[Fin 3], d : Real[Fin 3]) : Real[Fin 3] !{} =
    return for i : Fin 3. sqrt(x[i]) / d[i]

program centred(y : Real) : Item -> Out
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y <- Normal(loc=mu, scale=1.0)
    return mu
export centred
"""

_CORE = RuntimeConfiguration(selections=(RuntimeSelection(provider="core"),))

_ROOT_AND_HALF = (
    torch.full((3,), 4.0, dtype=torch.float64),
    torch.full((3,), 0.5, dtype=torch.float64),
)


def _module() -> QiecModule:
    module = loads(_SOURCE).qiec
    assert module is not None
    return module


def _real(value: float) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float64)


def _number(value: HeldValue) -> float:
    assert isinstance(value, torch.Tensor)
    return float(value)


def _answers(module: QiecModule) -> list[float]:
    """The value of each kind of entry, each run twice."""
    found = []
    for _ in range(2):
        found.append(_number(invoke_entry(module, "mass", ("ab", _real(-0.3))).value))
        found.append(
            _number(invoke_entry(module, "scaled", (_real(2.0), _real(3.0))).value)
        )
        ratio = invoke_entry(module, "ratio", _ROOT_AND_HALF, runtime=_CORE).value
        assert isinstance(ratio, torch.Tensor)
        found.append(float(ratio.sum()))
        drawn = invoke_entry(module, "centred", data={"y": _real(0.5)}, seed=3)
        found.append(_number(drawn.log_joint))
        scored = invoke_entry(
            module, "centred", data={"y": _real(0.5)}, sites={"mu": _real(0.25)}
        )
        found.append(_number(scored.log_joint))
    # the run of a whole tensor region is one the library remembers
    assert module in execution._TENSOR_ENTRIES and module in entries._PASSIVE_RUNS
    return found


def _read_every_table(program: Program) -> None:
    """Read what is remembered of a module outside its runs."""
    module = program.qiec
    assert module is not None
    entry_points(module)
    goals_of(module)
    fused_cluster_null(module, "scaled")
    for computation in module.computations:
        structural_runtime_configuration(module, program, computation.name)
        reached_handlers(module, computation.id)


@pytest.fixture
def comparisons(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The class of each pair of distinct modules compared."""
    seen: list[str] = []
    compare = ValueModel.__eq__

    def counted(left: ValueModel, right: ValueModel | HeldValue) -> bool:
        if left is not right and isinstance(left, QiecModule):
            seen.append(type(left).__name__)
        return compare(left, right)

    monkeypatch.setattr(ValueModel, "__eq__", counted)
    return seen


def test_a_run_never_compares_two_modules(comparisons: list[str]) -> None:
    programs = loads(_SOURCE), loads(_SOURCE)
    first, second = (program.qiec for program in programs)
    for program in (*programs, *programs):
        _answers(program.qiec)
        _read_every_table(program)
    assert comparisons == []
    # the pair is one that a table keyed by value would have compared
    assert first is not second and first == second
    assert comparisons == ["QiecModule"]


def test_an_equal_module_answers_as_the_first() -> None:
    first, second = _module(), _module()
    assert first is not second and first == second
    answers = _answers(first)
    # x = 2, y = 3: (2 * 3) ** 2 + 2, and three times sqrt(4) / 0.5
    assert answers[1:3] == [38.0, 12.0]
    # the normal joint at mu = 0.25, y = 0.5
    joint = -float(torch.log(_real(2 * torch.pi))) - (0.25**2 + 0.25**2) / 2
    assert answers[4] == pytest.approx(joint, rel=1e-12)
    # "ab": each symbol is copied or deleted, then the word stops
    weight = 2 * torch.logaddexp(_real(-0.3), _real(-3.0)) - 0.1
    assert answers[0] == pytest.approx(float(weight), rel=1e-12)
    assert answers[:5] == answers[5:]
    assert _answers(second) == answers
    assert _registry_of(first) is not _registry_of(second)


def test_a_module_is_collected_after_its_runs() -> None:
    """No entry of a table keeps the module it is stored under alive."""
    program = loads(_SOURCE)
    assert program.qiec is not None
    _answers(program.qiec)
    _read_every_table(program)
    gone = weakref.ref(program.qiec)
    del program
    gc.collect()
    assert gone() is None


def test_a_table_keyed_by_value_is_caught(
    comparisons: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The count sees a table that compares its keys."""

    class ByValue(dict[QiecModule, KernelRegistry]):
        """A table that compares modules by value."""

    monkeypatch.setattr(execution, "_REGISTRIES", ByValue())
    for module in (_module(), _module()):
        invoke_entry(module, "scaled", (_real(2.0), _real(3.0)))
    assert "QiecModule" in comparisons


class _Key:
    """A key equal to every other key."""

    def __eq__(self, other: HeldValue) -> bool:  # type: ignore[override]
        raise AssertionError("a table compared its keys")

    def __hash__(self) -> int:
        raise AssertionError("a table hashed its key")


def test_a_table_tells_keys_apart_by_object() -> None:
    table: InstanceTable[_Key, str] = InstanceTable()
    first, second = _Key(), _Key()
    table[first] = "first"
    assert first in table and second not in table
    assert table.get(second) is None and table.get(second, "none") == "none"
    assert table.setdefault(second, "second") == "second"
    assert table.setdefault(first, "other") == "first"
    table[first] = "again"
    assert (table[first], table[second], len(table)) == ("again", "second", 2)
    table.clear()
    assert len(table) == 0
    with pytest.raises(KeyError):
        table[first]


def test_a_table_forgets_a_collected_key() -> None:
    table: InstanceTable[_Key, str] = InstanceTable()
    kept, gone = _Key(), _Key()
    table[kept] = "kept"
    table[kept] = "kept again"
    table[gone] = "gone"
    table.setdefault(gone, "not stored")
    del gone
    gc.collect()
    assert len(table) == 1 and table[kept] == "kept again"


def test_a_dead_reference_equals_only_itself() -> None:
    key = _Key()
    first, second = InstanceReference(key), InstanceReference(key)
    assert first == second and not first != second
    assert hash(first) == hash(second)
    other = _Key()
    assert first != InstanceReference(other) and not first == InstanceReference(other)
    before = hash(first)
    del key
    gc.collect()
    assert first() is None
    assert first == first and first != second and not first == second
    assert hash(first) == before


_COMPARED = ("QiecModule", "QiecModel")


def _names(node: ast.expr | None) -> set[str]:
    """The names an annotation mentions."""
    if node is None:
        return set()
    return {
        item.id if isinstance(item, ast.Name) else item.attr
        for item in ast.walk(node)
        if isinstance(item, ast.Name | ast.Attribute)
    }


def _keyed_by_value(source: str) -> list[int]:
    """The lines of a file that key a cache by the value of a module."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Subscript) and _names(node.value) & {
            "WeakKeyDictionary"
        }:
            key = node.slice.elts[0] if isinstance(node.slice, ast.Tuple) else None
            if _names(key) & set(_COMPARED):
                found.append(node.lineno)
        if isinstance(node, ast.FunctionDef) and any(
            _names(item) & {"lru_cache", "cache"} for item in node.decorator_list
        ):
            arguments = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            for argument in arguments:
                names = _names(argument.annotation)
                if names & set(_COMPARED) and "InstanceReference" not in names:
                    found.append(node.lineno)
    return found


def test_no_cache_of_the_library_is_keyed_by_the_value_of_a_module() -> None:
    root = Path(quivers.__file__).parent
    found = {
        str(path.relative_to(root)): lines
        for path in sorted(root.rglob("*.py"))
        if (lines := _keyed_by_value(path.read_text()))
    }
    assert found == {}


@pytest.mark.parametrize(
    "source",
    [
        "_T: weakref.WeakKeyDictionary[QiecModule, int] = weakref.WeakKeyDictionary()",
        "_T: WeakKeyDictionary[QiecModel, int] = WeakKeyDictionary()",
        "@lru_cache(maxsize=2)\ndef f(module: QiecModule) -> int: ...",
        "@functools.cache\ndef f(m: weakref.ReferenceType[QiecModule]) -> int: ...",
    ],
)
def test_the_search_finds_a_cache_keyed_by_value(source: str) -> None:
    assert _keyed_by_value(source)
