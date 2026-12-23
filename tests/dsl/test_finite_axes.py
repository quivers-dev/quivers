"""Tensors indexed by finite types: elaboration, the reference machine, refusals."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.dsl import Compiler, loads, parse
from quivers.dsl.compiler import CompileError
from quivers.dsl.emit import module_to_source
from quivers.effects.checked_program import CheckedProgram
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import AxisExtent, render_static, run_named
from quivers.qiec.canonical import tensor_shape

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
EPSILON = torch.tensor(1e-6, dtype=torch.float64)
WORLD = "record World {linguist : Bool, knows : Bool}\n\n"


def _module(source: str):
    return Compiler(parse(source)).qiec_module


def _run(module, name: str, *arguments: torch.Tensor) -> torch.Tensor:
    return run_named(module, name, arguments).value


def _result(module, name: str):
    return next(item for item in module.computations if item.name == name).type.result


def test_the_written_order_of_axes_is_the_type() -> None:
    module = _module(
        WORLD
        + "define a(t : Real[World, Bool]) : Real[World, Bool] !{} =\n    return t\n"
    )
    result = _result(module, "a")
    assert render_static(result) == "Real[{knows : Bool, linguist : Bool}, Bool]"
    parameter = next(item for item in module.computations if item.name == "a")
    assert parameter.parameters[0].type == result


def test_a_permuted_tensor_type_is_another_type_and_names_the_transpose() -> None:
    with pytest.raises(
        QiecDiagnosticError,
        match=r"returns Real\[Bool, \{knows : Bool, linguist : Bool\}\], expected "
        r"Real\[\{knows : Bool, linguist : Bool\}, Bool\]; .*write the transpose, "
        r"as `for x0 : World, x1 : Bool\. t\[x1, x0\]`",
    ):
        _module(
            WORLD
            + "define a(t : Real[Bool, World]) : Real[World, Bool] !{} =\n"
            "    return t\n"
        )


def test_the_written_transpose_checks_and_moves_the_entries() -> None:
    module = _module(
        WORLD + "define a(t : Real[Bool, World]) : Real[World, Bool] !{} =\n"
        "    return for w : World, b : Bool. t[b, w]\n\n"
        "define same(t : Real[World, World]) : Real[World, World] !{} =\n"
        "    return t\n"
    )
    table = torch.arange(8.0, dtype=torch.float64).reshape(2, 4)
    assert _run(module, "a", table).tolist() == table.T.tolist()
    square = torch.arange(16.0, dtype=torch.float64).reshape(4, 4)
    assert _run(module, "same", square).tolist() == square.tolist()


def test_a_named_axis_is_not_a_positional_axis_of_its_size() -> None:
    with pytest.raises(QiecDiagnosticError, match="Real\\[Fin 4\\]"):
        _module(WORLD + "define a(t : Real[World]) : Real[Fin 4] !{} =\n    return t\n")


def test_tabulation_lays_entries_out_in_the_element_order() -> None:
    module = _module(
        WORLD + "define table() : Real[World] !{} =\n"
        "    return for w : World. select(w.knows, 1.0, 0.0) + select(w.linguist, 10.0, 0.0)\n"
    )
    assert _run(module, "table").tolist() == [0.0, 10.0, 1.0, 11.0]


def test_selection_by_value_and_by_binder() -> None:
    module = _module(
        WORLD + "define pick(t : Real[World]) : Real !{} =\n"
        "    return t[{knows = true, linguist = false}]\n\n"
        "define shifted(t : Real[World]) : Real[World] !{} =\n"
        "    return for w : World. t[w] + 1.0\n\n"
        "define column(t : Real[World, Bool], b : Bool) : Real[World] !{} =\n"
        "    return t[b]\n"
    )
    t = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
    assert _run(module, "pick", t).item() == 2.0
    assert _run(module, "shifted", t).tolist() == [1.0, 2.0, 3.0, 4.0]
    # the table is laid out world-major, as its type is written; `b` passes
    # the World axis, which no realization can make a Bool
    table = torch.arange(8.0, dtype=torch.float64).reshape(4, 2)
    true = torch.tensor(True)
    assert _run(module, "column", table, true).tolist() == [1.0, 3.0, 5.0, 7.0]


def test_a_tabulation_with_a_tensor_body_puts_its_binders_first() -> None:
    module = _module(
        WORLD + "define outer(t : Real[World]) : Real[World, Bool] !{} =\n"
        "    return for w : World. for b : Bool. select(b, t[w], 0.0 - t[w])\n"
    )
    t = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
    assert _run(module, "outer", t).tolist() == [
        [-0.0, 0.0],
        [-1.0, 1.0],
        [-2.0, 2.0],
        [-3.0, 3.0],
    ]
    with pytest.raises(QiecDiagnosticError, match="write the transpose"):
        _module(
            WORLD + "define outer(t : Real[World]) : Real[Bool, World] !{} =\n"
            "    return for w : World. for b : Bool. select(b, t[w], 0.0 - t[w])\n"
        )


def test_typed_reductions_reduce_their_binders_and_keep_other_axes() -> None:
    module = _module(
        WORLD + "define total(t : Real[World]) : Real !{} =\n"
        "    return logsumexp over w : World. t[w]\n\n"
        "define by_bool(t : Real[World, Bool]) : Real[Bool] !{} =\n"
        "    return for b : Bool. sum over w : World. t[b, w]\n\n"
        "define keep(t : Real[World, Bool]) : Real[Bool] !{} =\n"
        "    return max over w : World. t[w]\n"
    )
    t = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
    assert _run(module, "total", t).item() == pytest.approx(
        torch.logsumexp(t, 0).item(), rel=1e-15
    )
    table = torch.arange(8.0, dtype=torch.float64).reshape(4, 2)
    assert _run(module, "by_bool", table).tolist() == [12.0, 16.0]
    assert _run(module, "keep", table).tolist() == [6.0, 7.0]


def test_index_sorts_families_and_products_index_axes() -> None:
    module = _module(
        "index Evidence = Answered | Predict\n\n"
        "family Color : Type\n"
        "    constructor Red : Color\n"
        "    constructor Green : Color\n"
        "    constructor Blue : Color\n\n"
        "define grid() : Real[Evidence, Color * Bool] !{} =\n"
        "    return for e : Evidence, c : Color * Bool. select(e == Predict, 1.0, 0.0)\n\n"
        "define read(t : Real[Evidence, Color * Bool]) : Real !{} =\n"
        "    return t[Predict, (Blue, true)]\n"
    )
    grid = _run(module, "grid")
    # the axes are laid out as written: Evidence, then the product
    assert grid.shape == (2, 6)
    assert grid.tolist() == [[0.0] * 6, [1.0] * 6]
    table = torch.arange(12.0, dtype=torch.float64).reshape(2, 6)
    assert _run(module, "read", table).item() == 11.0
    dimensions = tensor_shape(_result(module, "grid"))[1]
    assert [item.value for item in dimensions] == [2, 6]
    assert all(isinstance(item, AxisExtent) for item in dimensions)


def test_family_values_decode_from_their_positions() -> None:
    module = _module(
        "family Shade : Type\n"
        "    constructor Light : Bool -> Shade\n"
        "    constructor Dark : Shade\n\n"
        "define lit() : Bool[Shade] !{} =\n"
        "    return for s : Shade. s == Light(true)\n"
    )
    assert _run(module, "lit").tolist() == [False, True, False]


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            "define f(t : Real[Real]) : Real !{} =\n    return 0.0\n",
            "Real cannot index a tensor axis: its values are not finitely many",
        ),
        (
            "index Nat = Z | S(Nat)\n\n"
            "define f(t : Real[Nat]) : Real !{} =\n    return 0.0\n",
            "recursive",
        ),
        (
            "define f(t : Real[3]) : Real !{} =\n    return 0.0\n",
            "written `Fin 3`",
        ),
        (
            "define f[n : Nat](t : Real[n]) : Real !{} =\n    return 0.0\n",
            "written `Fin n`",
        ),
        (
            "define f(x : Fin 3) : Real !{} =\n    return 0.0\n",
            "positional index set",
        ),
        (
            "define f(t : Tensor[Real]([3])) : Real !{} =\n    return 0.0\n",
            "A\\[Fin n, Fin m\\]",
        ),
        (
            WORLD + "define f(t : Real[World]) : Real !{} =\n    return t[0]\n",
            "an Int selects a positional axis",
        ),
        (
            WORLD
            + "define f(t : Real[World], b : Bool) : Real !{} =\n    return t[b]\n",
            "selects none of this tensor's axes",
        ),
        (
            WORLD + "define f(t : Real[World]) : Real !{} =\n"
            "    return median over w : World. t[w]\n",
            "'median' is not a reduction",
        ),
        (
            "family Color : Type\n"
            "    constructor Red : Color\n"
            "    constructor Green : Color\n\n"
            "define f(t : Real[Color], c : Color) : Real !{} =\n    return t[c]\n",
            "read by a case analysis",
        ),
    ],
)
def test_refusals_name_the_property_that_fails(source: str, message: str) -> None:
    with pytest.raises(QiecDiagnosticError, match=message):
        _module(source)


def test_positional_tensors_lower_exactly_as_before() -> None:
    module = _module(
        "define f(x : Real[Fin 3, Fin 2]) : Real !{} =\n    return x[2, 1]\n"
    )
    x = torch.arange(6.0, dtype=torch.float64).reshape(3, 2)
    assert _run(module, "f", x).item() == 5.0
    assert (
        render_static(module.computations[0].parameters[0].type) == "Real[Fin 3, Fin 2]"
    )


def test_the_finite_world_rsa_model_computes_what_the_positional_one_does() -> None:
    named = _module((FIXTURES / "axes" / "rsa_worlds.qvr").read_text())
    positional = _module((FIXTURES / "modules" / "rsa" / "single.qvr").read_text())
    for alpha in (0.25, 0.5, 1.0, 2.0, 4.0):
        rate = torch.tensor(alpha, dtype=torch.float64)
        speakers = _run(named, "lexical_speakers", rate, EPSILON)
        assert torch.equal(
            speakers, _run(positional, "lexical_speakers", rate, EPSILON)
        )
        listener = _run(named, "lexical_listener", rate, EPSILON)
        reference = _run(positional, "lexical_listener", rate, EPSILON)
        # The listener's sums run as one reduction rather than a left fold,
        # which may round the last bit differently.
        torch.testing.assert_close(listener, reference, rtol=4.5e-16, atol=0.0)
    source = (FIXTURES / "axes" / "rsa_worlds.qvr").read_text()
    assert "ordered as" not in source and "0 =" not in source


FROM_DATA = """composition product_fuzzy [level=algebra]
object Color : {red, green, blue}
object Size : FinSet 2

morphism h : Color -> Size [role=observed] ~ from_data("H")
export h
"""


def test_from_data_aligns_labeled_data_by_object_and_element() -> None:
    expected = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    permuted = {
        "dims": ["Size", "Color"],
        "coords": {"Color": ["blue", "red", "green"], "Size": [1, 0]},
        "data": [[0.6, 0.2, 0.4], [0.5, 0.1, 0.3]],
    }
    program = loads(FROM_DATA, data={"H": permuted})
    torch.testing.assert_close(
        program.morphism.tensor, expected, rtol=0.0, atol=0.0, check_dtype=False
    )


def test_from_data_refuses_a_missing_element() -> None:
    missing = {
        "dims": ["Color", "Size"],
        "coords": {"Color": ["red", "green"], "Size": [0, 1]},
        "data": [[0.1, 0.2], [0.3, 0.4]],
    }
    with pytest.raises(CompileError, match="axis Color is missing coordinate 'blue'"):
        loads(FROM_DATA, data={"H": missing})


ROUND_TRIP = """index Subject = Ann | Bo | Cy
record World {linguist : Bool, knows : Bool}

define forms(t : Real[World, Fin 3], u : (Real[Fin 2])[Subject], v : Real[Fin n]) : Real[Subject] !{} =
    let a = for w : World, i : Fin 3. t[w, i] * 2.0
    let b = logsumexp over w : World. t[w, 0]
    let c = (sum over s : Subject. select(s == Bo, 1.0, 0.0)) + b
    return for s : Subject. c + u[s, 1]
"""


def test_the_axis_forms_emit_to_a_fixed_point() -> None:
    emitted = module_to_source(parse(ROUND_TRIP))
    assert module_to_source(parse(emitted)) == emitted
    for fragment in (
        "Real[World, Fin 3]",
        "(Real[Fin 2])[Subject]",
        "Real[Fin n]",
        "for w : World, i : Fin 3. ",
        "logsumexp over w : World. ",
        "sum over s : Subject. ",
    ):
        assert fragment in emitted


PROGRAM = """index Subject = Ann | Bo | Cy
index Item = Easy | Hard

define predict(ability : Real[Subject], difficulty : Real[Item]) : Real[Subject, Item] !{} =
    return for s : Subject, i : Item. ability[s] - difficulty[i]

object Out : Real 1

program irt(y : Real[Subject, Item]) : Out -> Out
    let ability : Subject <- sample Normal(loc=0.0, scale=1.0)
    let difficulty : Item <- sample Normal(loc=0.0, scale=1.0)
    let eta <- predict(ability, difficulty)
    score fit = sum over s : Subject, i : Item. eta[s, i] * y[s, i]
    return ability

export irt
"""


def test_a_program_over_finite_axes_loads_as_its_checked_computation() -> None:
    program = loads(PROGRAM)
    assert isinstance(program.morphism, CheckedProgram)


_PLACE = (
    "family Place : Type\n"
    "    constructor Here : Place\n"
    "    constructor There : Place\n\n"
)


def test_a_list_literal_takes_the_finite_axes_it_is_checked_against() -> None:
    module = _module(
        _PLACE + WORLD + "define there() : Real !{} =\n"
        "    let t : Real[Place] = [1.0, 2.0]\n"
        "    return t[There]\n\n"
        "define corner() : Real !{} =\n"
        "    let t : Real[Place, Fin 3] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\n"
        "    return t[There, 2]\n\n"
        "define world() : Real[World] !{} =\n"
        "    return [0.0, 10.0, 1.0, 11.0]\n"
    )
    assert _run(module, "there").item() == 2.0
    assert _run(module, "corner").item() == 6.0
    tabulated = _module(
        WORLD + "define table() : Real[World] !{} =\n"
        "    return for w : World. select(w.knows, 1.0, 0.0) + select(w.linguist, 10.0, 0.0)\n"
    )
    # the literal lists the entries in the type's element order, as a
    # tabulation lays them out
    assert _run(module, "world").tolist() == _run(tabulated, "table").tolist()
    world = _result(module, "world")
    shape = tensor_shape(world)
    assert shape is not None and isinstance(shape[1][0], AxisExtent)


@pytest.mark.parametrize("entries", ["[1.0]", "[1.0, 2.0, 3.0]"])
def test_a_list_literal_of_another_length_is_refused_with_the_type(entries) -> None:
    with pytest.raises(
        QiecDiagnosticError,
        match=r"list literal has \d entries where Real\[Place\] is expected",
    ):
        _module(
            _PLACE + "define there() : Real !{} =\n"
            f"    let t : Real[Place] = {entries}\n"
            "    return t[There]\n"
        )


def test_an_unannotated_list_literal_stays_positional() -> None:
    with pytest.raises(
        QiecDiagnosticError,
        match=r"argument 0: expected Real\[Place\], got Real\[Fin 2\]",
    ):
        _module(
            _PLACE + "define pick(t : Real[Place]) : Real !{} =\n"
            "    return t[There]\n\n"
            "define there() : Real !{} =\n"
            "    let t = [1.0, 2.0]\n"
            "    let x <- pick(t)\n"
            "    return x\n"
        )
