"""Values of ``Fin n``: the type at every value position, binders as elements.

``Fin n`` is the finite type of the positions ``0`` to ``n - 1``. Its
values are parameters, ``let`` bindings, record fields and results; a
binder over a positional axis is one of them. ``int`` gives an element's
position and ``from_int[T]`` the element of a finite type at a position,
checked. Equality compares positions, a ``case`` takes the literals of
``Fin n`` as its alternatives, and an element of ``Fin e`` selects the
first free axis of dimension ``e`` of a tensor, as an element of a named
type selects the axis over its type. Arithmetic is not defined on
``Fin e``.
"""

from __future__ import annotations

import pytest
import torch

from quivers._values import HeldValue
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import Compiler, loads, parse
from quivers.dsl._axis_elaboration import (
    AXIS_OBSERVER,
    AxisObservation,
    SelectedIndex,
    SelectionObservation,
)
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.entries import HostValue
from quivers.qiec.evaluator import EvaluationError
from quivers.qiec.execution import ExecutionFailure

GRID = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64)

VOCABULARY = """\
object Word : {w0, w1, w2}

signature Vocabulary
    family Words : FinSet

module Small : Vocabulary
    export family Words : Type = Word

module Pick(S : Vocabulary)
    export define pick(k : Int) : S.Words !{} =
        return from_int[S.Words](k)

module Run = Pick(Small)

define main(k : Int) : Word !{} =
    Run.pick(k)
"""


def _run(source: str, entry: str, *arguments: HostValue) -> HeldValue:
    return loads(source).run(entry, *arguments).value


def _tensor(value: HeldValue) -> torch.Tensor:
    assert isinstance(value, torch.Tensor)
    return value


def _refused(source: str, match: str) -> None:
    with pytest.raises(QiecDiagnosticError, match=match):
        Compiler(parse(source)).qiec_module


# --- values at every position --------------------------------------------


def test_a_parameter_of_fin_is_its_position() -> None:
    source = "define f(x : Fin 3) : Int !{} =\n    return int(x)\n"
    assert _tensor(_run(source, "f", 2)).item() == 2


def test_an_argument_outside_fin_is_refused_at_the_run() -> None:
    source = "define f(x : Fin 3) : Int !{} =\n    return int(x)\n"
    with pytest.raises(ExecutionFailure, match="does not inhabit Fin"):
        _run(source, "f", 3)


def test_a_let_binds_an_element_of_fin() -> None:
    source = (
        "define f(k : Int) : Int !{} =\n"
        "    let y = from_int[Fin 3](k)\n"
        "    return int(y)\n"
    )
    assert _tensor(_run(source, "f", 1)).item() == 1


def test_a_record_field_holds_an_element_of_fin() -> None:
    source = "define f(r : {at : Fin 4, w : Real}) : Int !{} =\n    return int(r.at)\n"
    assert _tensor(_run(source, "f", {"at": 3, "w": 0.5})).item() == 3


def test_a_result_of_fin_is_a_literal_below_its_extent() -> None:
    source = "define f() : Fin 3 !{} =\n    return 2\n"
    assert _tensor(_run(source, "f")).item() == 2
    _refused("define f() : Fin 3 !{} =\n    return 3\n", "3 is not an element of Fin 3")


def test_a_literal_at_a_symbolic_extent_is_below_every_size() -> None:
    accepted = (
        "define g[d : Nat]() : Fin nat_add(d, 1) !{} =\n    return 0\n\n"
        "define f() : Fin 3 !{} =\n    let x <- g[2]()\n    return x\n"
    )
    assert _tensor(_run(accepted, "f")).item() == 0
    _refused(
        "define g[d : Nat]() : Fin nat_add(d, 1) !{} =\n    return 1\n",
        r"1 is not an element of Fin nat_add\(d, 1\) under every value",
    )


def test_a_tuple_component_and_a_variant_payload_hold_elements_of_fin() -> None:
    pair = "define f(x : Fin 3) : Fin 3 * Bool !{} =\n    return (x, true)\n"
    value = _run(pair, "f", 2)
    assert isinstance(value, tuple)
    assert _tensor(value[0]).item() == 2
    tagged = (
        "define f(k : Int) : <a : Fin 3, b : Bool> !{} =\n"
        "    let y = from_int[Fin 3](k)\n"
        "    return <a = y>\n"
    )
    variant = _run(tagged, "f", 1)
    assert getattr(variant, "label", None) == "a"
    assert _tensor(getattr(variant, "payload")).item() == 1


def test_a_tensor_of_elements_of_fin_gives_its_positions() -> None:
    source = "define f(xs : (Fin 3)[Fin 2]) : Int[Fin 2] !{} =\n    return int(xs)\n"
    assert _tensor(_run(source, "f", torch.tensor([2, 0]))).tolist() == [2, 0]
    with pytest.raises(ExecutionFailure, match="does not inhabit"):
        _run(source, "f", torch.tensor([3, 0]))


# --- int and from_int ----------------------------------------------------


def test_from_int_is_checked_at_the_run() -> None:
    source = "define f(k : Int) : Fin 3 !{} =\n    return from_int[Fin 3](k)\n"
    assert _tensor(_run(source, "f", 2)).item() == 2
    with pytest.raises(ExecutionFailure, match="a position is outside Fin 3"):
        _run(source, "f", 3)


def test_int_and_from_int_at_a_static_extent_follow_its_instance() -> None:
    """The static argument reaches the type an ordinal is taken at and projected onto."""
    ordinal = (
        "define g[n : Nat](x : Fin n) : Int !{} =\n    return int(x)\n\n"
        "define f(x : Fin 4) : Int !{} =\n    g[4](x)\n"
    )
    assert _tensor(_run(ordinal, "f", 3)).item() == 3
    projection = (
        "define h[n : Nat](k : Int) : Fin n !{} =\n"
        "    return from_int[Fin n](k)\n\n"
        "define f(k : Int) : Int !{} =\n    let x <- h[4](k)\n    return int(x)\n"
    )
    assert _tensor(_run(projection, "f", 3)).item() == 3
    with pytest.raises(ExecutionFailure, match="a position is outside Fin 4"):
        _run(projection, "f", 4)


def test_from_int_decodes_a_closed_finite_type() -> None:
    source = "define f(k : Int) : Bool !{} =\n    return from_int[Bool](k)\n"
    assert bool(_tensor(_run(source, "f", 1)).item()) is True
    assert bool(_tensor(_run(source, "f", 0)).item()) is False
    with pytest.raises(ExecutionFailure, match="a position is outside Bool"):
        _run(source, "f", 2)


def test_from_int_onto_an_abstract_type_is_checked_at_each_instance() -> None:
    """The functor body types the projection; its instance decodes and checks it."""
    first = _run(VOCABULARY, "main", 2)
    assert getattr(first, "constructor", None) is not None
    with pytest.raises(ExecutionFailure, match="a position is outside Word"):
        _run(VOCABULARY, "main", 3)


def test_a_declared_from_int_is_called_as_declared() -> None:
    source = (
        "define from_int(k : Int) : Int !{} =\n    return k + 1\n\n"
        "define f(k : Int) : Int !{} =\n    from_int(k)\n"
    )
    assert _tensor(_run(source, "f", 1)).item() == 2


def test_from_int_takes_a_finite_type() -> None:
    _refused(
        "define f(k : Int) : Int !{} =\n    let x = from_int[3](k)\n    return 0\n",
        "write `Fin 3`",
    )


# --- equality ------------------------------------------------------------


def test_equality_compares_positions() -> None:
    source = (
        "define f(i : Fin 3, j : Fin 3) : Bool[Fin 2] !{} =\n"
        "    return [i == j, i != j]\n"
    )
    assert _tensor(_run(source, "f", 1, 1)).tolist() == [True, False]
    assert _tensor(_run(source, "f", 1, 2)).tolist() == [False, True]


def test_a_literal_compared_with_an_element_is_read_at_its_type() -> None:
    source = "define f() : Bool[Fin 3] !{} =\n    return for i : Fin 3. i == 1\n"
    assert _tensor(_run(source, "f")).tolist() == [False, True, False]
    _refused(
        "define f() : Bool[Fin 3] !{} =\n    return for i : Fin 3. i == 3\n",
        "3 is not an element of Fin 3",
    )


def test_elements_of_two_extents_do_not_compare() -> None:
    _refused(
        "define f(i : Fin 3, j : Fin 2) : Bool !{} =\n    return i == j\n",
        r"positions compare as `int\(i\) == int\(j\)`",
    )


# --- case ----------------------------------------------------------------


CASE = (
    "define f(x : Fin 3) : Real !{} =\n"
    "    case x\n"
    "        0 =>\n"
    "            return 1.0\n"
    "        1 =>\n"
    "            return 2.0\n"
    "        2 =>\n"
    "            return 3.0\n"
)


def test_a_case_on_fin_n_takes_its_positions_and_needs_no_wildcard() -> None:
    assert [_tensor(_run(CASE, "f", k)).item() for k in range(3)] == [1.0, 2.0, 3.0]


def test_a_wildcard_after_every_position_is_redundant() -> None:
    _refused(
        CASE.replace(
            "            return 3.0\n",
            "            return 3.0\n        _ =>\n            return 4.0\n",
        ),
        "is redundant",
    )


def test_a_case_missing_a_position_is_refused() -> None:
    _refused(
        CASE.replace("        2 =>\n            return 3.0\n", ""),
        "case is not exhaustive: no branch matches 2",
    )


def test_a_case_literal_outside_fin_is_refused() -> None:
    _refused(
        CASE.replace("        2 =>", "        3 =>"),
        "3 is not an element of Fin 3",
    )


def test_a_case_on_a_symbolic_fin_needs_a_wildcard() -> None:
    source = (
        "define f[d : Nat](x : Fin nat_add(d, 1)) : Real !{} =\n"
        "    case x\n"
        "        0 =>\n"
        "            return 1.0\n"
        "        _ =>\n"
        "            return 2.0\n\n"
        "define g(x : Fin 3) : Real !{} =\n"
        "    f[2](x)\n"
    )
    assert _tensor(_run(source, "g", 0)).item() == 1.0
    assert _tensor(_run(source, "g", 2)).item() == 2.0
    _refused(
        source.replace("        _ =>\n            return 2.0\n", ""),
        r"case is not exhaustive: no branch matches _ \(not 0\)",
    )


# --- binders are elements ------------------------------------------------


def test_a_binder_over_fin_is_an_element() -> None:
    source = "define f() : Int[Fin 3] !{} =\n    return for i : Fin 3. int(i) + 1\n"
    assert _tensor(_run(source, "f")).tolist() == [1, 2, 3]


def test_a_reduction_binder_over_fin_is_an_element() -> None:
    source = "define f() : Int !{} =\n    return sum over i : Fin 4. int(i)\n"
    assert _tensor(_run(source, "f")).item() == 6


def test_arithmetic_on_fin_is_refused_naming_int() -> None:
    _refused(
        "define f() : Int[Fin 3] !{} =\n    return for i : Fin 3. i + 1\n",
        r"write `int\(i\)` for its position, and `from_int\[Fin 3\]\(\.\.\.\)`",
    )
    _refused(
        "define f(i : Fin 3) : Fin 3 !{} =\n    return i + i\n",
        r"`\+` is not defined at Fin 3",
    )


# --- selection by a value of Fin -----------------------------------------


def test_an_element_of_fin_selects_the_axis_of_its_extent() -> None:
    source = (
        "define f(m : Real[Fin 3, Fin 2], j : Fin 2) : Real[Fin 3] !{} =\n"
        "    return m[j]\n"
    )
    assert _tensor(_run(source, "f", GRID, 1)).tolist() == [2.0, 4.0, 6.0]


def test_a_binder_selects_its_column() -> None:
    source = (
        "define f(m : Real[Fin 3, Fin 2]) : Real[Fin 2] !{} =\n"
        "    return for j : Fin 2. sum over i : Fin 3. m[j, i]\n"
    )
    assert _tensor(_run(source, "f", GRID)).tolist() == [9.0, 12.0]


def test_indices_on_their_own_axes_read_as_positions() -> None:
    source = (
        "define f(m : Real[Fin 3, Fin 2]) : Real[Fin 3] !{} =\n"
        "    return for i : Fin 3. m[i, 1]\n"
    )
    assert _tensor(_run(source, "f", GRID)).tolist() == [2.0, 4.0, 6.0]


def test_an_element_of_fin_selects_no_axis_of_another_extent() -> None:
    _refused(
        "define f(m : Real[Fin 5]) : Real[Fin 3] !{} =\n"
        "    return for i : Fin 3. m[i]\n",
        r"an index of type Fin 3 selects none of this tensor's axes \[Fin 5\]; "
        r"an Int position on a positional axis is written `int\(i\)`",
    )


def test_two_symbolic_extents_are_not_apart() -> None:
    _refused(
        "define f[k : Nat, d : Nat](m : Real[Fin k, Fin d], i : Fin d) : Real[Fin k] !{} =\n"
        "    return m[i]\n",
        "after passing Fin k",
    )


def test_a_tensor_of_elements_gathers_entrywise() -> None:
    source = (
        "define f(m : Real[Fin 3], ks : (Fin 3)[Fin 2]) : Real[Fin 2] !{} =\n"
        "    return m[ks]\n"
        "define g() : Real[Fin 2] !{} =\n"
        "    f([0.5, -1.0, 2.0], [2, 0])\n"
    )
    assert _tensor(_run(source, "g")).tolist() == [2.0, 0.5]


@pytest.mark.parametrize(
    ("parameters", "selection"),
    [
        ("m : Real[Fin 2, Bool], ks : Bool[Fin 4], i : Fin 2", "m[ks, i]"),
        ("m : Real[Fin 2, Bool], ks : Bool[Fin 4]", "m[ks]"),
        ("m : Real[Fin 2, Fin 3], ks : (Fin 3)[Fin 4], i : Fin 2", "m[ks, i]"),
        ("m : Real[Fin 2, Fin 3], ks : (Fin 3)[Fin 4]", "m[ks]"),
    ],
)
def test_a_tensor_of_elements_keeps_the_order_of_the_axes(
    parameters: str, selection: str
) -> None:
    source = f"define f({parameters}) : Real[Fin 4] !{{}} =\n    return {selection}\n"
    _refused(source, "gathers entrywise along the axes in their order")


def test_a_tensor_of_elements_gathers_after_a_selected_axis() -> None:
    """Row one is (3, 5), and the positions take its entries in their order."""
    source = (
        "define f(m : Real[Fin 2, Bool], ks : Bool[Fin 4], i : Fin 2) "
        ": Real[Fin 4] !{} =\n"
        "    return m[i, ks]\n"
        "define g() : Real[Fin 4] !{} =\n"
        "    f([[-1.0, 2.0], [3.0, 5.0]], [true, false, false, true], 1)\n"
    )
    assert _tensor(_run(source, "g")).tolist() == [5.0, 3.0, 3.0, 5.0]


def test_a_refused_selection_is_observed_without_positions() -> None:
    seen: list[AxisObservation] = []
    token = AXIS_OBSERVER.set(seen.append)
    try:
        with pytest.raises(QiecDiagnosticError):
            Compiler(
                parse(
                    "define f(m : Real[Fin 5]) : Real[Fin 3] !{} =\n"
                    "    return for i : Fin 3. m[i]\n"
                )
            ).qiec_module
    finally:
        AXIS_OBSERVER.reset(token)
    (selection,) = [item for item in seen if isinstance(item, SelectionObservation)]
    (index,) = selection.indices
    assert isinstance(index, SelectedIndex)
    assert index.position is None
    assert index.binder_axis is not None
    assert (selection.line, selection.col) == (2, 26)


# --- an element selects its axis in a compiled program -------------------


OUT_OF_ORDER = """\
object Row : Real 1
object Three : FinSet 3
object Four : FinSet 4
program p(w : Real[Fin Three, Fin Four], x : Fin 4) : Row -> Four
    {read}
    return x

export p
"""

OBSERVED = "observe y : Three <- Normal(loc={loc}, scale=1.0)"


@pytest.mark.parametrize(
    "read",
    [
        "let m = w[x]\n    " + OBSERVED.format(loc="m"),
        OBSERVED.format(loc="w[x]"),
        "let m = w[x]\n    let r = m[2]\n    let c = [m[0], m[1], r]\n    "
        + OBSERVED.format(loc="c"),
    ],
    ids=["let", "draw-argument", "entries"],
)
def test_an_element_selects_the_axis_of_its_type_on_both_runtimes(read: str) -> None:
    source = OUT_OF_ORDER.replace("{read}", read)
    w = torch.arange(12, dtype=torch.float64).reshape(3, 4) / 10
    y = torch.tensor([0.4, 0.1, 1.3], dtype=torch.float64)
    expected = float(torch.distributions.Normal(w[:, 2], 1.0).log_prob(y).sum())
    by_row = float(torch.distributions.Normal(w[2, :3], 1.0).log_prob(y).sum())
    assert abs(expected - by_row) > 1e-2
    data = {"w": w, "x": torch.tensor(2), "y": y}
    module = loads(source)
    model = module.morphism
    assert isinstance(model, MonadicProgram)
    compiled = model.log_joint(torch.zeros(1, 1, dtype=torch.float64), data)
    assert float(compiled.sum()) == pytest.approx(expected, abs=1e-12)
    run = module.run("p", data={**data, "row": torch.zeros(1)}, seed=0)
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(expected, abs=1e-12)


# --- the elements at a tensor of positions -------------------------------


@pytest.mark.parametrize("element", ["Fin 4", "Color", "Bool * Side"])
def test_from_int_takes_a_tensor_of_positions_entry_by_entry(element: str) -> None:
    source = (
        "object Color : {r, g, b, k}\nobject Side : {left, right}\n"
        "define f(ks : Int[Fin 3]) : Int[Fin 3] !{} =\n"
        f"    return int(from_int[{element}](ks))\n"
    )
    assert _tensor(_run(source, "f", torch.tensor([3, 0, 2]))).tolist() == [3, 0, 2]
    with pytest.raises(ExecutionFailure, match=r"a position is outside .*0 to 3"):
        _run(source, "f", torch.tensor([3, 4, 2]))


def test_from_int_of_a_tensor_that_holds_no_positions_is_refused() -> None:
    _refused(
        "define f(ks : Real[Fin 2]) : (Fin 3)[Fin 2] !{} =\n"
        "    return from_int[Fin 3](ks)\n",
        r"from_int takes an Int position or a tensor of them, not Real\[Fin 2\]",
    )


READ_AT_ENTRY = """\
object Out : Real 1
object Trial : FinSet 2
program p(w : Real[Fin 3], k : {declared}) : Out -> Out
    let c = from_int[Fin 3](k)
    let m = w[c]
    observe y{plate} <- Normal(loc=m, scale=1.0)
    return m
export p
"""


@pytest.mark.parametrize(
    ("declared", "plate", "position", "outside"),
    [("Int", "", 2, 3), ("Int[Fin 2]", " : Trial", [2, 0], [2, 3])],
    ids=["scalar", "tensor"],
)
def test_a_program_reads_a_position_as_an_element_on_both_runtimes(
    declared: str, plate: str, position: int | list[int], outside: int | list[int]
) -> None:
    source = READ_AT_ENTRY.replace("{declared}", declared).replace("{plate}", plate)
    if plate:
        # An entry per trial, each read at its own element.
        source = source.replace("let m = w[c]", "let m = for t : Fin 2. w[c[t]]")
    w = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
    k = torch.tensor(position)
    y = torch.zeros(k.shape, dtype=torch.float64)
    expected = float(torch.distributions.Normal(w[k], 1.0).log_prob(y).sum())
    module = loads(source)
    model = module.morphism
    assert isinstance(model, MonadicProgram)
    data = {"w": w, "k": k, "y": y}
    start = torch.zeros(1, 1, dtype=torch.float64)
    compiled = model.log_joint(start, data)
    assert float(compiled.sum()) == pytest.approx(expected, abs=1e-12)
    run = module.run("p", data={**data, "out": start[0]}, seed=0)
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(expected, abs=1e-12)
    data["k"] = torch.tensor(outside)
    with pytest.raises(EvaluationError, match="a position is outside Fin 3"):
        model.log_joint(start, data)
    with pytest.raises(ExecutionFailure, match="a position is outside Fin 3"):
        module.run("p", data={**data, "out": start[0]}, seed=0)
