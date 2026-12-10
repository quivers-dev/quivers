"""An abstract alphabet hides its symbols and size until specialization."""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import (
    QiecDiagnosticError,
    check_module_language,
    loads,
    module_to_source,
    parse,
)
from quivers.dsl.modules import HoleModule, MappingLoader, ModuleError, interpret_source
from quivers.qiec import dumps, invoke_entry, loads as load_qiec
from quivers.qiec.axes import named_extents
from quivers.qiec.types import AbstractAxisExtent, AxisExtent

_SIGNATURE = """\
export signature Study
    alphabet Sigma
"""
_TOTAL = """\
object Input : FinSet 1
object Out : Real 1
export program total(xs : Real[Fin StudyData.Sigma]) : Input -> Out
    let answer = sum(xs)
    return answer
"""
_FILLERS = {
    "small": "export object Sigma : {a, b}\n",
    "large": "object Symbols : {x, y, z}\nexport object Sigma : Symbols\n",
}


def test_abstract_alphabet_round_trips_and_its_keyword_is_contextual() -> None:
    source = _SIGNATURE + "\nobject alphabet : FinSet 1\n"
    emitted = module_to_source(parse(source))
    assert "    alphabet Sigma\n" in emitted
    assert "object alphabet : FinSet 1\n" in emitted
    assert module_to_source(parse(emitted)) == emitted


@pytest.mark.parametrize("actual", ["FinSet 2", "Real 2"])
def test_alphabet_requires_an_enumerated_object(actual: str) -> None:
    source = (
        _SIGNATURE
        + f"""
module Filler
    export object Sigma : {actual}

module Checked : Study = Filler
"""
    )
    with pytest.raises(ModuleError, match="object 'Sigma' must enumerate its symbols"):
        loads(source)


def test_alphabet_hole_specializes_to_each_filling() -> None:
    source = "import sigs\nimport StudyData\n" + _TOTAL
    modules = {"sigs": _SIGNATURE + "\nhole StudyData : Study\n", **_FILLERS}
    abstract = interpret_source(source, loader=MappingLoader(modules))
    assert abstract.unfilled == (HoleModule(path=("StudyData",)),)
    assert check_module_language(abstract) is not None

    for filler, values in (("small", (1.0, 2.0)), ("large", (1.0, 2.0, 4.0))):
        concrete = loads(source + f"\nlink StudyData = {filler}\n", modules=modules)
        assert concrete.qiec is not None
        result = invoke_entry(concrete.qiec, "total", data={"xs": torch.tensor(values)})
        assert isinstance(result.value, int | float | torch.Tensor)
        assert float(result.value) == sum(values)


def test_study_check_keeps_program_data_sizes_open() -> None:
    source = """\
import sigs
import StudyData
object Row : FinSet _
object Out : Real 1
export program total(xs : Real[Fin Row, StudyData.Sigma]) : Row -> Out
    let answer = sum(sum(xs))
    return answer
"""
    modules = {"sigs": _SIGNATURE + "\nhole StudyData : Study\n", **_FILLERS}
    abstract = interpret_source(source, loader=MappingLoader(modules))
    checked = check_module_language(abstract)
    assert checked is not None
    entry = next(entry for entry in checked.entries if entry.name == "total")
    assert [binder.name for binder in entry.telescope] == ["Row"]


def test_linked_caller_can_use_a_symbol_from_the_concrete_filler() -> None:
    generic = """\
import sigs
import StudyData
export define copy(x : StudyData.Sigma) : StudyData.Sigma !{} =
    return x
"""
    source = """\
import generic
import small
link StudyData = small
export define selected() : small.Sigma !{} =
    generic.copy(small.Sigma.a)
"""
    modules = {
        "sigs": _SIGNATURE + "\nhole StudyData : Study\n",
        "generic": generic,
        **_FILLERS,
    }
    abstract = interpret_source(source, loader=MappingLoader(modules))
    assert check_module_language(abstract) is not None


def test_generic_alphabet_cannot_assume_the_fillers_cardinality() -> None:
    source = (
        _SIGNATURE
        + """
module Filler
    export object Sigma : {a, b}

module Metric(StudyData : Study)
    object Input : FinSet 1
    object Out : Real 1
    export program total(xs : Real[Fin StudyData.Sigma]) : Input -> Out
        let answer = sum(xs + [0.0, 0.0])
        return answer

export module Specific = Metric(Filler)
"""
    )
    with pytest.raises(QiecDiagnosticError, match="tensors of differing shapes"):
        loads(source)

    # The expression is well typed at the concrete filler's actual size.
    concrete = "object Sigma : {a, b}\n" + _TOTAL.replace(
        "StudyData.Sigma", "Sigma"
    ).replace("sum(xs)", "sum(xs + [0.0, 0.0])")
    loads(concrete)


def test_manifest_alphabet_still_requires_the_written_symbols() -> None:
    source = """\
signature Study
    object Sigma : {a, b}

module Filler
    export object Sigma : {x, y}

module Checked : Study = Filler
"""
    with pytest.raises(ModuleError, match="differs from the signature"):
        loads(source)


def test_an_alphabet_hole_can_check_without_a_program() -> None:
    source = "import sigs\nimport StudyData\nobject Alias : StudyData.Sigma\n"
    modules = {"sigs": _SIGNATURE + "\nhole StudyData : Study\n"}
    abstract = interpret_source(source, loader=MappingLoader(modules))
    assert abstract.unfilled == (HoleModule(path=("StudyData",)),)
    check_module_language(abstract)


def test_an_abstract_alphabet_has_an_opaque_symbol_type() -> None:
    source = """\
import sigs
import StudyData

export define identity(symbol : StudyData.Sigma) : StudyData.Sigma !{} =
    return symbol
"""
    modules = {"sigs": _SIGNATURE + "\nhole StudyData : Study\n", **_FILLERS}
    abstract = interpret_source(source, loader=MappingLoader(modules))
    checked = check_module_language(abstract)
    assert checked is not None
    family = next(f for f in checked.families if f.name == "?StudyData:Sigma")
    assert not family.closed
    assert family.constructors == ()

    small = loads(source + "\nlink StudyData = small\n", modules=modules)
    assert small.qiec is not None
    concrete = next(f for f in small.qiec.families if f.name == "small:Sigma")
    assert concrete.closed
    assert len(concrete.constructors) == 2


def test_generic_alphabet_cannot_assume_one_of_the_fillers_symbols() -> None:
    source = """\
import sigs
import StudyData

export define selected() : StudyData.Sigma !{} =
    return StudyData.Sigma.a
"""
    modules = {"sigs": _SIGNATURE + "\nhole StudyData : Study\n", **_FILLERS}
    with pytest.raises(QiecDiagnosticError, match="abstract alphabet"):
        loads(source + "\nlink StudyData = small\n", modules=modules)


def test_abstract_alphabets_keep_distinct_symbol_types() -> None:
    source = """\
import sigs
import StudyData

export define confuse(symbol : StudyData.Sigma) : StudyData.Gamma !{} =
    return symbol
"""
    modules = {
        "sigs": _SIGNATURE + "    alphabet Gamma\n\nhole StudyData : Study\n",
        "small": _FILLERS["small"] + "export object Gamma : {a, b}\n",
    }
    with pytest.raises(QiecDiagnosticError, match="(expected|return).*Gamma"):
        loads(source + "\nlink StudyData = small\n", modules=modules)


def test_study_symbol_tables_have_a_nominal_axis_before_linking() -> None:
    source = """\
import sigs
import StudyData

export define table() : (Int * Int[StudyData.Sigma])[StudyData.Sigma] !{} =
    StudyData.symbols()

export define members(c : Int) : Real[StudyData.Sigma] !{} =
    let rows <- table()
    return map(rows, r -> select(r[0] == c, 1.0, 0.0))
"""
    signature = """\
export signature Study
    alphabet Sigma
    define symbols() : (Int * Int[Sigma])[Sigma] !{}

hole StudyData : Study
"""
    filler = """\
export object Sigma : {a, b}

export define symbols() : (Int * Int[Sigma])[Sigma] !{} =
    let classes : Int[Sigma] = [0, 1]
    let substitutions : Int[Sigma, Sigma] = [[-1, 0], [0, -1]]
    return for s : Sigma. (classes[s], substitutions[s])
"""
    modules = {"sigs": signature, "small": filler}
    abstract = interpret_source(source, loader=MappingLoader(modules))
    checked = check_module_language(abstract)
    assert checked is not None
    assert load_qiec(dumps(checked)) == checked
    generic_table = next(comp for comp in checked.computations if comp.name == "table")
    abstract_axes = tuple(
        axis
        for shape in named_extents(generic_table.type.result)
        for axis in shape.dimensions
    )
    assert len(abstract_axes) == 2
    assert all(isinstance(axis, AbstractAxisExtent) for axis in abstract_axes)

    linked = loads(source + "\nlink StudyData = small\n", modules=modules)
    assert linked.qiec is not None
    concrete_table = next(
        comp for comp in linked.qiec.computations if comp.name == "table"
    )
    concrete_axes = tuple(
        axis
        for shape in named_extents(concrete_table.type.result)
        for axis in shape.dimensions
    )
    assert len(concrete_axes) == 2
    assert all(
        isinstance(axis, AxisExtent) and axis.value == 2 for axis in concrete_axes
    )
    members = invoke_entry(linked.qiec, "members", (0,)).value
    assert torch.as_tensor(members).tolist() == [1.0, 0.0]


def test_a_symbol_axis_is_distinct_from_another_abstract_alphabet_axis() -> None:
    source = """\
import sigs
import StudyData

export define confuse(xs : Real[StudyData.Sigma]) : Real[StudyData.Gamma] !{} =
    return xs
"""
    modules = {
        "sigs": _SIGNATURE + "    alphabet Gamma\n\nhole StudyData : Study\n",
        "small": _FILLERS["small"] + "export object Gamma : {a, b}\n",
    }
    with pytest.raises(QiecDiagnosticError, match="(expected|return).*Gamma"):
        loads(source + "\nlink StudyData = small\n", modules=modules)


def test_a_symbol_axis_cannot_be_gathered_by_an_integer_position() -> None:
    source = """\
import sigs
import StudyData

export define pick_first(xs : Real[StudyData.Sigma]) : Real !{} =
    return xs[0]
"""
    modules = {"sigs": _SIGNATURE + "\nhole StudyData : Study\n", **_FILLERS}
    with pytest.raises(QiecDiagnosticError, match="Int selects a positional axis"):
        loads(source + "\nlink StudyData = small\n", modules=modules)
