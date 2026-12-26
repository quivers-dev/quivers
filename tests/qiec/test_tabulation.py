"""Comprehensions are tabulated on whole tensors, with no entry-by-entry loop.

Each table is held to a torch oracle and, over exact numbers, to the
reference machine's index-at-a-time evaluation. A conditional whose
condition varies with the index takes each arm only where it is selected,
so an arm that would read outside a tensor at an index that does not take
it neither raises nor poisons a gradient. A comprehension in the body is
hoisted into a table of its own; entries that are tuples are held field
by field; an entry with no tensor form is refused with a code. A table of
selections such as ``x[c, n] * tapers[k, n]`` allocates its entries and
nothing else.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import gc
import weakref

import pytest
import torch
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

import quivers.qiec.evaluator as evaluator_module
from quivers._traced import TracedGraph, trace
from quivers.continuous.programs import MonadicProgram
from quivers.core import signal
from quivers.core.exact import RationalTensor
from quivers.dsl import loads
from tests.dsl._checked_runtime import checked_program
from quivers.effects.checked_program import CheckedProgram
from quivers.qiec import BOOL, INT, REAL, Evaluator, LiteralValue, Return
from quivers.qiec.canonical import tensor_type
from quivers.qiec.evaluator import (
    EvaluationError,
    KernelFailure,
    RuntimeAttachments,
    RuntimeRecord,
)
from quivers.qiec.identifiers import SourceOrigin
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.primitives import primitive
from quivers.qiec.terms import (
    Comprehension,
    ConditionalValue,
    FieldProjection,
    Gather,
    LetBinding,
    LetValue,
    Local,
    PrimitiveApplication,
    RecordFieldValue,
    RecordValue,
    Reduction,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import (
    NAT,
    IndexLiteral,
    RecordType,
    RowField,
    TypeExpr,
    TypeRow,
)

_ORIGIN = SourceOrigin(
    module="tabulation", structural_path=("test",), role="test", source_protocol="test"
)


def _extent(value: int) -> IndexLiteral:
    return IndexLiteral(value=value, sort=NAT)


def _tensor(*shape: int, element: TypeExpr = REAL) -> TypeExpr:
    return tensor_type(element, tuple(_extent(size) for size in shape))


def _apply(name: str, *arguments: Value, result: TypeExpr) -> PrimitiveApplication:
    signature = primitive(name)
    return PrimitiveApplication(
        primitive=signature.id,
        name=signature.name,
        arguments=arguments,
        result_type=result,
        origin=_ORIGIN,
    )


def _index(name: str) -> Local:
    return Local(name=name, type=INT)


def _select(source: Var, *indices: Value, result: TypeExpr = REAL) -> Value:
    selected: Value = source
    for index in indices:
        selected = Gather(value=selected, index=index, result_type=result)
    return selected


def _for(index: Local, extent: int, body: Value, result: TypeExpr) -> Comprehension:
    return Comprehension(
        binder=index, extent=_extent(extent), body=body, result_type=result
    )


_X = Local(name="x", type=_tensor(4, 5))
_TAPERS = Local(name="tapers", type=_tensor(3, 5))
_C, _N, _K = _index("c"), _index("n"), _index("k")


def _run(term: Value, numbers: NumberDomain | None = None, **values: object) -> object:
    machine = Evaluator(
        RuntimeAttachments(numbers=numbers or NumberDomain(real="float64"))
    )
    environment = {
        local: values[local.name] for local in (_X, _TAPERS) if local.name in values
    }
    return machine.evaluate(Return(value=term), environment)


def _lower_triangle() -> Comprehension:
    """``for c, n. if n < c then x[c, n] else 0.0``."""
    entry = ConditionalValue(
        condition=_apply("lt_int", Var(local=_N), Var(local=_C), result=BOOL),
        then=_select(Var(local=_X), Var(local=_C), Var(local=_N)),
        otherwise=LiteralValue(value=0.0, type=REAL),
        result_type=REAL,
    )
    return _for(_C, 4, _for(_N, 5, entry, _tensor(5)), _tensor(4, 5))


def _guarded() -> Comprehension:
    """``for c, n. if n < c then log(x[c - 1, n]) else 0.0``.

    At ``c = 0`` the selected arm would read ``x[-1]``, outside ``x``.
    """
    previous = _apply(
        "sub_int", Var(local=_C), LiteralValue(value=1, type=INT), result=INT
    )
    entry = ConditionalValue(
        condition=_apply("lt_int", Var(local=_N), Var(local=_C), result=BOOL),
        then=_apply(
            "log", _select(Var(local=_X), previous, Var(local=_N)), result=REAL
        ),
        otherwise=LiteralValue(value=0.0, type=REAL),
        result_type=REAL,
    )
    return _for(_C, 4, _for(_N, 5, entry, _tensor(5)), _tensor(4, 5))


def _guarded_oracle(x: torch.Tensor) -> torch.Tensor:
    rows = torch.zeros_like(x)
    for c in range(1, 4):
        for n in range(c):
            rows[c, n] = x[c - 1, n].log()
    return rows


_DATA = torch.linspace(0.3, 2.2, 20, dtype=torch.float64).reshape(4, 5)


def test_a_conditional_on_the_index_takes_each_arm_where_selected() -> None:
    table = _run(_lower_triangle(), x=_DATA)
    torch.testing.assert_close(table, torch.tril(_DATA, -1), rtol=0.0, atol=0.0)


def test_pointwise_comparisons_replay_record_fields_and_indices() -> None:
    """A native table reads current data, its indices, and a record bound."""
    bound = Local(
        name="bound",
        type=RecordType(row=TypeRow(fields=(RowField(label="low", type=REAL),))),
    )
    low = FieldProjection(record=Var(local=bound), label="low", result_type=REAL)
    above = _apply(
        "ge_real",
        _select(Var(local=_X), Var(local=_C), Var(local=_N)),
        low,
        result=BOOL,
    )
    diagonal = _apply("ge_int", Var(local=_N), Var(local=_C), result=BOOL)
    accepted = _apply("and", above, diagonal, result=BOOL)
    selected = _apply(
        "select_int",
        accepted,
        Var(local=_N),
        LiteralValue(value=5, type=INT),
        result=INT,
    )
    rows = _for(
        _C,
        4,
        _for(_N, 5, selected, _tensor(5, element=INT)),
        _tensor(4, 5, element=INT),
    )

    def run(data: torch.Tensor, minimum: torch.Tensor) -> torch.Tensor:
        """Build the selected index table from the inputs.

        Parameters
        ----------
        data : torch.Tensor
            The values, on the row and column axes.
        minimum : torch.Tensor
            The lower bound, held in the record.

        Returns
        -------
        torch.Tensor
            The column index, or five where the row is outside the bounds.
        """
        machine = Evaluator(RuntimeAttachments(numbers=NumberDomain(real="float64")))
        record = RuntimeRecord(labels=("low",), values=(minimum,))
        value = machine.evaluate(Return(value=rows), {_X: data, bound: record})
        assert isinstance(value, torch.Tensor)
        return value

    data = _DATA.clone()
    minimum = torch.tensor(0.6, dtype=data.dtype)
    _, graph = trace(run, (data, minimum))
    assert isinstance(graph, TracedGraph), graph
    data[1, 2] = torch.nan
    data[3, 4] = torch.inf
    fresh = torch.tensor(1.1, dtype=data.dtype)
    columns = torch.arange(5)
    valid = (data >= fresh) & (columns >= torch.arange(4).unsqueeze(1))
    expected = torch.where(valid, columns, 5)
    torch.testing.assert_close(graph.replay((data, fresh)), expected)


def test_an_unselected_arm_neither_raises_nor_poisons_the_gradient() -> None:
    x = _DATA.clone().requires_grad_(True)
    table = _run(_guarded(), x=x)
    assert isinstance(table, torch.Tensor)
    torch.testing.assert_close(table, _guarded_oracle(_DATA), rtol=1e-15, atol=0.0)
    (gradient,) = torch.autograd.grad(table.sum(), x)
    assert torch.isfinite(gradient).all()
    expected = torch.zeros_like(_DATA)
    expected[:3, :3] = torch.tril(torch.ones(3, 3, dtype=torch.float64)) / _DATA[:3, :3]
    torch.testing.assert_close(gradient, expected, rtol=1e-15, atol=0.0)


def test_the_conditional_table_passes_gradcheck() -> None:
    def table(x: torch.Tensor) -> torch.Tensor:
        value = _run(_guarded(), x=x)
        assert isinstance(value, torch.Tensor)
        return value

    assert torch.autograd.gradcheck(table, (_DATA.clone().requires_grad_(True),))


def test_exact_numbers_are_tabulated_an_index_at_a_time_and_agree() -> None:
    exact = _run(_lower_triangle(), NumberDomain.exact(), x=_DATA)
    assert isinstance(exact, RationalTensor)
    floating = _run(_lower_triangle(), x=_DATA)
    torch.testing.assert_close(
        torch.tensor(exact.entries.astype(float), dtype=torch.float64),
        floating,
        rtol=0.0,
        atol=0.0,
    )


def _row_sums_of_triangle() -> Comprehension:
    """``for c. sum(for n. if n < c then x[c, n] else 0.0)``."""
    inner = _lower_triangle().body
    assert isinstance(inner, Comprehension)
    total = Reduction(operator="sum", value=inner, result_type=REAL)
    return _for(_C, 4, total, _tensor(4))


def test_a_comprehension_in_the_body_is_hoisted_into_a_table() -> None:
    calls: list[int] = []
    original = evaluator_module.Evaluator._table

    def counted(self: Evaluator, *arguments: object) -> object:
        calls.append(len(arguments[0]))  # type: ignore[arg-type]
        return original(self, *arguments)  # type: ignore[arg-type]

    with _patched(evaluator_module.Evaluator, "_table", counted):
        table = _run(_row_sums_of_triangle(), x=_DATA)
    torch.testing.assert_close(
        table, torch.tril(_DATA, -1).sum(-1), rtol=1e-15, atol=0.0
    )
    # The outer table over c, and the hoisted one over (c, n), once each.
    assert sorted(calls) == [1, 2]


def test_a_let_the_inner_comprehension_reads_is_substituted_before_hoisting() -> None:
    row = Local(name="row", type=_tensor(5))
    inner = _for(
        _N,
        5,
        _apply(
            "mul_real",
            _select(Var(local=row), Var(local=_N)),
            _select(Var(local=row), Var(local=_N)),
            result=REAL,
        ),
        _tensor(5),
    )
    body = LetValue(
        bindings=(
            LetBinding(
                binder=row,
                value=_select(Var(local=_X), Var(local=_C), result=_tensor(5)),
            ),
        ),
        body=Reduction(operator="sum", value=inner, result_type=REAL),
        result_type=REAL,
    )
    table = _run(_for(_C, 4, body, _tensor(4)), x=_DATA)
    torch.testing.assert_close(table, (_DATA * _DATA).sum(-1), rtol=1e-15, atol=0.0)


def test_tuple_entries_are_held_field_by_field() -> None:
    pair = TupleValue(
        items=(
            _select(Var(local=_X), Var(local=_C), Var(local=_N)),
            Var(local=_N),
        ),
        result_type=REAL,
    )
    table = _run(_for(_C, 4, _for(_N, 5, pair, _tensor(5)), _tensor(4, 5)), x=_DATA)
    assert isinstance(table, tuple) and len(table) == 4
    for c, row in enumerate(table):
        assert isinstance(row, tuple) and len(row) == 5
        for n, (value, index) in enumerate(row):
            assert float(value) == float(_DATA[c, n])
            assert int(index) == n


def test_record_entries_are_held_field_by_field() -> None:
    # A record of a number and a nested record of a number and an index.
    inner = RecordType(
        row=TypeRow(
            fields=(RowField(label="at", type=INT), RowField(label="value", type=REAL))
        )
    )
    outer = RecordType(
        row=TypeRow(
            fields=(
                RowField(label="entry", type=inner),
                RowField(label="scale", type=REAL),
            )
        )
    )
    entry = RecordValue(
        fields=(
            RecordFieldValue(
                label="entry",
                value=RecordValue(
                    fields=(
                        RecordFieldValue(label="at", value=Var(local=_N)),
                        RecordFieldValue(
                            label="value",
                            value=_select(Var(local=_X), Var(local=_C), Var(local=_N)),
                        ),
                    ),
                    result_type=inner,
                ),
            ),
            RecordFieldValue(label="scale", value=LiteralValue(value=2.0, type=REAL)),
        ),
        result_type=outer,
    )
    table = _run(
        _for(
            _C,
            4,
            _for(_N, 5, entry, _tensor(5, element=outer)),
            _tensor(4, 5, element=outer),
        ),
        x=_DATA,
    )
    assert isinstance(table, tuple) and len(table) == 4
    for c, row in enumerate(table):
        assert isinstance(row, tuple) and len(row) == 5
        for n, record in enumerate(row):
            assert isinstance(record, RuntimeRecord)
            nested = record.field("entry")
            assert isinstance(nested, RuntimeRecord)
            assert int(nested.field("at")) == n
            assert float(nested.field("value")) == float(_DATA[c, n])
            assert float(record.field("scale")) == 2.0


def test_an_entry_with_no_tensor_form_is_refused_with_a_code() -> None:
    # A host value no table of tensors holds, such as a closure.
    with pytest.raises(KernelFailure) as raised:
        evaluator_module._packed_entry(_run)
    assert raised.value.code == "tabulation:host-entry"


def test_an_index_outside_the_tensor_is_refused_before_any_entry_is_read() -> None:
    term = _for(
        _C, 6, _select(Var(local=_X), Var(local=_C), result=_tensor(5)), _tensor(6, 5)
    )
    with pytest.raises(EvaluationError, match="outside 4 slices"):
        _run(term, x=_DATA)


@contextmanager
def _patched(
    owner: type, name: str, replacement: Callable[..., object]
) -> Iterator[None]:
    original = owner.__dict__[name]
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        setattr(owner, name, original)


class _Allocations(TorchDispatchMode):
    """The bytes of every tensor an operation returns that owns new storage."""

    def __init__(self) -> None:
        super().__init__()
        self.total = 0
        self._seen: set[int] = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        result = func(*args, **(kwargs or {}))
        inputs = {
            item.untyped_storage().data_ptr()
            for item in pytree.tree_leaves((args, kwargs))
            if isinstance(item, torch.Tensor)
        }
        for item in pytree.tree_leaves(result):
            if not isinstance(item, torch.Tensor):
                continue
            storage = item.untyped_storage()
            if storage.data_ptr() in inputs or storage.data_ptr() in self._seen:
                continue
            self._seen.add(storage.data_ptr())
            self.total += storage.nbytes()
        return result


def _taper_table() -> Comprehension:
    """``for k, c, n. x[c, n] * tapers[k, n]``."""
    entry = _apply(
        "mul_real",
        _select(Var(local=_X), Var(local=_C), Var(local=_N)),
        _select(Var(local=_TAPERS), Var(local=_K), Var(local=_N)),
        result=REAL,
    )
    return _for(
        _K,
        3,
        _for(_C, 4, _for(_N, 5, entry, _tensor(5)), _tensor(4, 5)),
        _tensor(3, 4, 5),
    )


def test_a_table_releases_its_input_scope_before_cyclic_collection() -> None:
    x = _DATA.clone()
    reference = weakref.ref(x)
    tapers = torch.ones(3, 5, dtype=torch.float64)
    collection_was_enabled = gc.isenabled()
    gc.disable()
    try:
        table = _run(_taper_table(), x=x, tapers=tapers)
        del x
        assert reference() is None
    finally:
        if collection_was_enabled:
            gc.enable()

    expected = _DATA.unsqueeze(0).expand(3, 4, 5)
    torch.testing.assert_close(table, expected, rtol=0.0, atol=0.0)


def test_a_table_of_selections_allocates_only_its_entries() -> None:
    x = torch.randn(4, 5, dtype=torch.float64)
    tapers = torch.randn(3, 5, dtype=torch.float64)
    reference = _Allocations()
    with reference:
        expected = x[None, :, :] * tapers[:, None, :]
    tabulated = _Allocations()
    with tabulated:
        table = _run(_taper_table(), x=x, tapers=tapers)
    torch.testing.assert_close(table, expected, rtol=0.0, atol=0.0)
    # Besides its entries it allocates only bookkeeping that grows with the
    # extents, never with the entries: each index range (8 bytes an index)
    # and each level's acceptance flags (1 byte an index), and a few scalars.
    assert tabulated.total <= reference.total + 9 * (3 + 4 + 5) + 16


@pytest.mark.parametrize("checked", [False, True], ids=["native", "checked"])
def test_squared_table_mean_preserves_warm_scores_and_derivatives(
    monkeypatch, checked: bool
) -> None:
    source = """
object Taper : FinSet 3
object Channel : FinSet 11
object Sample : FinSet 4000
object One : FinSet 1
object Values : Real 1

program density(x : Real[Fin Channel, Fin Sample], h : Real[Fin Taper, Fin Sample]) : One -> Values
    let t = for k : Fin Taper, c : Fin Channel, n : Fin Sample. x[c, n] * h[k, n]
    let power = mean(mean(mean(t * t)))
    observe y : One <- Normal(loc=power, scale=1.0)
    return y
export density
"""
    program = checked_program(source) if checked else loads(source).morphism
    assert isinstance(program, MonadicProgram)
    assert isinstance(program, CheckedProgram) is checked
    generator = torch.Generator().manual_seed(33)
    x = torch.randn(11, 4000, dtype=torch.float64, generator=generator)
    h = torch.randn(3, 4000, dtype=torch.float64, generator=generator)
    y = torch.tensor([0.5], dtype=torch.float64)
    run = torch.zeros(1, 1, dtype=torch.long)
    observed = []
    tiles = signal._squared_product_mean_planes

    def recording(rows, weights):
        observed.append((tuple(rows.shape), tuple(weights.shape)))
        return tiles(rows, weights)

    monkeypatch.setattr(signal, "_squared_product_mean_planes", recording)
    monkeypatch.setattr(signal, "_native_squared_product_operator", lambda: None)

    def score(samples, tapers):
        return program.log_joint(run, {"x": samples, "h": tapers, "y": y})

    def reference(samples, tapers):
        table = samples[None] * tapers[:, None]
        power = (table * table).mean(-1).mean(-1).mean(-1)
        return torch.distributions.Normal(power, 1.0).log_prob(y)

    with torch.no_grad():
        for tapers in (h, h.clone(), h * 0.5):
            torch.testing.assert_close(
                score(x, tapers), reference(x, tapers), rtol=1e-14, atol=0
            )
    shape = ((1, 11, 4000), (3, 1, 4000))
    assert observed == [shape] * 2

    parameters = (x.requires_grad_(), h.requires_grad_())
    score(*parameters)
    actual = torch.autograd.grad(
        score(*parameters).sum(), parameters, create_graph=True
    )
    expected = torch.autograd.grad(
        reference(*parameters).sum(), parameters, create_graph=True
    )
    torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-14)
    dx, dh = actual
    reference_dx, reference_dh = expected
    curvature = torch.autograd.grad(dx.sum() + dh.sum(), parameters)
    expected_curvature = torch.autograd.grad(
        reference_dx.sum() + reference_dh.sum(), parameters
    )
    torch.testing.assert_close(curvature, expected_curvature, rtol=1e-14, atol=1e-14)
    assert observed == [shape] * 3


def test_squared_table_score_replay_checks_live_layout_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = """
object Taper : FinSet 2
object Channel : FinSet 5
object Sample : FinSet 31
object One : FinSet 1
object Values : Real 1

program density(x : Real[Fin Channel, Fin Sample], h : Real[Fin Taper, Fin Sample]) : One -> Values
    let s <- sample HalfNormal(scale=1.0)
    let table = for k : Fin Taper, c : Fin Channel, n : Fin Sample. x[c, n] * h[k, n]
    let power = mean(mean(mean(table * table)))
    observe y : One <- Normal(loc=power, scale=1.0)
    return y
export density
"""
    program = checked_program(source)
    assert isinstance(program, CheckedProgram)
    eager = checked_program(source)
    assert isinstance(eager, CheckedProgram)
    generator = torch.Generator().manual_seed(549)
    x = torch.randn(5, 31, dtype=torch.float64, generator=generator)
    h = torch.randn(2, 31, dtype=torch.float64, generator=generator)
    y = torch.tensor([0.5], dtype=torch.float64)
    s = torch.tensor(0.8, dtype=torch.float64)
    unit = s.new_ones(())
    run = torch.zeros(1, 1, dtype=torch.long)
    distribution = torch.distributions.Distribution
    monkeypatch.setattr(distribution, "_validate_args", True)

    def score(rows, tapers, scale, point):
        return program.log_joint(run, {"x": rows, "h": tapers, "s": scale, "y": point})

    def reference(rows, tapers, scale, point):
        table = rows[None] * tapers[:, None]
        power = (table * table).mean(-1).mean(-1).mean(-1)
        prior = torch.distributions.HalfNormal(unit).log_prob(scale)
        observed = torch.distributions.Normal(power, unit).log_prob(point).sum()
        return (prior + observed).reshape(1)

    with torch.no_grad():
        assert torch.equal(score(x, h, s, y), reference(x, h, s, y))
        assert torch.equal(score(x, h, s, y), reference(x, h, s, y))
        h[0, 0] -= 1.0
        assert torch.equal(score(x, h, s, y), reference(x, h, s, y))

        s.neg_()
        with pytest.raises(ValueError, match="within the support"):
            score(x, h, s, y)
        distribution.set_default_validate_args(False)
        assert torch.equal(score(x, h, s, y), reference(x, h, s, y))
        assert score(x, h, s, y).isneginf().all()
        distribution.set_default_validate_args(True)
        with pytest.raises(ValueError, match="within the support"):
            score(x, h, s, y)

        s.neg_()
        transposed = x.mT.contiguous().mT
        assert torch.equal(score(transposed, h, s, y), reference(transposed, h, s, y))
        assert torch.equal(score(x.float(), h, s, y), reference(x.float(), h, s, y))

        for rows in (x.flatten(), x.to("meta")):
            metadata = {"x": rows, "h": h, "s": s, "y": y}
            with pytest.raises((ValueError, RuntimeError, ArithmeticError)) as expected:
                eager.log_joint(run, metadata)
            with pytest.raises(type(expected.value)) as failure:
                program.log_joint(run, metadata)
            assert str(failure.value) == str(expected.value)

        eager_calls = []
        original_score = program._score_given

        def scoring(*args, **kwargs):
            eager_calls.append(True)
            return original_score(*args, **kwargs)

        monkeypatch.setattr(program, "_score_given", scoring)
        program.weights["unused"] = torch.nn.Parameter(unit)
        assert torch.equal(score(x, h, s, y), reference(x, h, s, y))
        assert eager_calls
        del program.weights["unused"]

    point = tuple(value.requires_grad_() for value in (x, h, s, y))
    score(*point)
    actual = torch.autograd.grad(score(*point).sum(), point)
    expected_gradient = torch.autograd.grad(reference(*point).sum(), point)
    torch.testing.assert_close(actual, expected_gradient, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("native", [True, False])
def test_tiled_squared_product_keeps_ieee_edges_and_forward_ad(
    monkeypatch, native
) -> None:
    if not native:
        monkeypatch.setattr(signal, "_native_squared_product_operator", lambda: None)
    rows = torch.linspace(-1, 2, 11 * 4000, dtype=torch.float64).reshape(1, 11, -1)
    weights = torch.linspace(0.5, 1.5, 3 * 4000, dtype=torch.float64).reshape(3, 1, -1)
    rows[0, 0] = -0.0
    rows[0, 1] *= torch.finfo(rows.dtype).tiny ** 0.5
    rows[0, 2] *= (torch.finfo(rows.dtype).max / rows.shape[-1]) ** 0.5
    rows[0, 3, 0] = float("nan")
    rows[0, 4, 0] = float("inf")

    def reference(a, b):
        product = a * b
        return (product * product).mean(-1)

    with torch.no_grad():
        actual = signal._mean_squared_product(rows, weights, torch.mul, torch.mean)
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(rows, torch.ones_like(rows))
            folded = signal._mean_squared_product(dual, weights, torch.mul, torch.mean)
            primal, tangent = torch.autograd.forward_ad.unpack_dual(folded)
            expected_primal, expected_tangent = torch.autograd.forward_ad.unpack_dual(
                reference(dual, weights)
            )
    torch.testing.assert_close(
        actual, reference(rows, weights), rtol=0.0, atol=0.0, equal_nan=True
    )
    torch.testing.assert_close(
        primal, expected_primal, rtol=0.0, atol=0.0, equal_nan=True
    )
    torch.testing.assert_close(
        tangent, expected_tangent, rtol=0.0, atol=0.0, equal_nan=True
    )


@pytest.mark.parametrize("width", [1, 7, 8, 9, 1000])
def test_native_squared_product_preserves_partial_rows_and_tiles(width: int) -> None:
    native = signal._native_squared_product_operator()
    if native is None:
        pytest.skip("the installed native library lacks the squared-product kernel")
    rows = torch.linspace(-2.0, 3.0, 5 * width, dtype=torch.float64).reshape(1, 5, -1)
    weights = torch.linspace(0.3, 1.1, 3 * width, dtype=torch.float64).reshape(3, 1, -1)
    rows[0, 0] = -0.0
    rows[0, 1] *= torch.finfo(rows.dtype).tiny ** 0.5
    rows[0, 2, -1] = float("inf")
    rows[0, 3, -1] = float("nan")
    # A nominal seven-row tile leaves one row in a third tile, which
    # the kernel appends to the second. The last row is always finite.
    actual = native(rows, weights, 7 * width)
    product = rows * weights
    expected = (product * product).mean(-1)
    finite = torch.isfinite(expected)
    assert torch.equal(
        actual[finite].view(torch.int64), expected[finite].view(torch.int64)
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("width", [1, 7, 16, 1000])
def test_paired_product_tiles_can_start_between_channels(width: int) -> None:
    native = signal._native_squared_product_operator()
    assert native is not None
    samples = torch.linspace(-2.0, 3.0, 7 * width, dtype=torch.float64).view(7, width)
    # Two complete planes plus one row per tile. Both inputs alias.
    rows, weights = samples[None, :5, :], samples[:, None, :]
    actual = native(rows, weights, 11 * width)
    product = rows * weights
    expected = (product * product).mean(-1)
    assert torch.equal(actual.view(torch.int64), expected.view(torch.int64))


def test_squared_product_can_read_two_views_of_the_same_storage() -> None:
    samples = torch.linspace(-2.0, 3.0, 7 * 101, dtype=torch.float64).view(7, 101)
    rows, weights = samples[None, :, :], samples[:, None, :]
    product = rows * weights
    expected = (product * product).mean(-1)
    with torch.no_grad():
        actual = signal._mean_squared_product(rows, weights, torch.mul, torch.mean)
    assert torch.equal(actual, expected)


def test_native_squared_product_uses_the_torch_mean_and_skips_strided_inputs(
    monkeypatch,
) -> None:
    native = signal._native_squared_product_operator()
    if native is None:
        pytest.skip("the installed native library lacks the squared-product kernel")
    calls = []

    def recording(rows, weights, tile_entries):
        calls.append(tile_entries)
        return native(rows, weights, tile_entries)

    monkeypatch.setattr(signal, "_native_squared_product_operator", lambda: recording)
    rows = torch.arange(3 * 9, dtype=torch.float64).reshape(1, 3, 9)
    weights = torch.linspace(0.1, 1.5, 4 * 9, dtype=torch.float64).reshape(4, 1, 9)
    with torch.no_grad():
        for x, b in ((rows, weights), (rows[..., ::2], weights[..., ::2])):
            actual = signal._mean_squared_product(x, b, torch.mul, torch.mean)
            product = x * b
            expected = (product * product).mean(-1)
            torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    assert calls == [signal._PRODUCT_MEAN_TILE_ENTRIES]

    # A full plane can fit without another row fitting. At that boundary
    # two planes share one reduction, with the final plane left over.
    width = 1003
    channels = signal._SQUARE_SUM_TILE_ENTRIES // width
    x = torch.linspace(-3.0, 2.0, (channels + 1) * width, dtype=torch.float64)
    x = x.reshape(1, channels + 1, width)
    b = torch.linspace(-0.7, 0.8, 5 * width, dtype=torch.float64).reshape(5, 1, width)
    calls.clear()
    with torch.no_grad():
        for data in (x[:, :channels], x):
            actual = signal._mean_squared_product(data, b, torch.mul, torch.mean)
            product = data * b
            assert torch.equal(actual, (product * product).mean(-1))
    assert calls == [2 * signal._SQUARE_SUM_TILE_ENTRIES]
