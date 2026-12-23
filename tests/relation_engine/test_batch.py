"""A batched relation query equals the single queries on its items.

Every batchable member (`weight`, `log_prob`, `expected_counts`,
`expected_arc_counts`, `entropy`) of every relation of the fixed-word query
grid (a cyclic edit transducer, an acyclic machine, and every recipe
kind) is evaluated over a batch that mixes fully observed items with
items whose tapes are unobserved, in both algebras, and compared with the
single query on each item: values, and gradients of a weighted sum of the
answers with respect to the weights fields. The batch is also permuted
and given duplicate items. Each comparison is run with the default
kernels (ArcWeight's when it is installed), with the PyTorch kernels
only, and with each form of ArcWeight's observed kernel forced (the
shared expansion, each observation pushed into the recipe, and neither),
and the fault that permutes the gradient rows of a batch is caught.
"""

from __future__ import annotations

from random import Random

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from quivers.core.relations.engine._faults import injected
from quivers.core.relations.engine.arcweight_backend import arcweight_module
from quivers.core.relations.engine import batch as batch_module
from quivers.core.relations.engine.batch import ObservedKernel
from quivers.core.relations.engine.lattice import LatticeMachine
from quivers.core.relations.switches import engine_options
from quivers.qiec._text_relation import _query_for
from quivers.qiec.effects import HandlerDef
from quivers.qiec.evaluator import RuntimeConstructor, RuntimeRecord
from quivers.qiec.types import STRING
from quivers.qiec.foreign import TextRelationQuery
from tests.qiec.test_text_relation_queries import _VALUES, _module

RELATIVE = 1e-9
"""Agreement of a batch with its single queries."""

BATCHED = ("weight", "log_prob", "expected_counts", "expected_arc_counts", "entropy")

# observations per relation: fully observed and free-tape items mixed
ITEMS = {
    "edit": [
        ("ab", "ab"),
        ("ab", None),
        ("a", "b"),
        (None, "b"),
        ("", None),
        ("ba", "ab"),
    ],
    "step": [("a", "b"), ("b", None), (None, "a"), ("a", "a"), (None, None)],
    "twice": [("a", "ab"), ("b", None), (None, "a"), ("b", "b")],
    "chain": [("a", "b"), (None, "ab"), ("b", "a")],
    "either": [("a", "a"), (None, None), ("b", "a")],
    "then": [("ba", "a"), ("ab", "b"), (None, None)],
    "back": [("a", None), ("b", "a"), (None, None)],
    "outs": [("a",), (None,), ("b",)],
    "pairs": [("ab",), (None,), ("a",)],
    "both": [("a",), (None,)],
    "visible": [("ab",), ("a",)],
    "fixed": [("ab",), (None,), ("b",)],
    "trimmed": [(None, None), ("a", "b")],
    "star": [("ab", "a"), ("", ""), ("a", "a")],
    "linked": [("a", "a", "ab"), ("a", None, None), (None, None, "a")],
}

SETTINGS = ({}, {"backend": "numpy", "kernel": "torch"}) + (
    (
        {"backend": "arcweight"},
        {"observed": "shared"},
        {"observed": "pushed"},
        {"observed": "plan"},
        {"evaluations": "once"},
        {"evaluations": "repeated"},
    )
    if arcweight_module()
    else ()
)

needs_arcweight = pytest.mark.skipif(
    arcweight_module() is None, reason="the optional arcweight package is not installed"
)


def _handlers(algebra: str) -> dict[tuple[str, str], HandlerDef]:
    module, _ = _module(algebra)
    found = {}
    for handler in module.handlers:
        foreign = handler.foreign
        if isinstance(foreign, TextRelationQuery) and foreign.operation in BATCHED:
            relation = handler.name.split(".", 1)[0]
            found[relation, foreign.operation] = handler
    return found


def _word(
    adapter: TextRelationQuery, tape: int, text: str | None
) -> RuntimeConstructor:
    text_id, _, any_id = adapter.words[tape]
    # the query reads only the constructor and its field
    if text is None:
        return RuntimeConstructor(
            constructor=any_id, static_arguments=(), result_type=STRING, fields=()
        )
    return RuntimeConstructor(
        constructor=text_id, static_arguments=(), result_type=STRING, fields=(text,)
    )


def _record(adapter: TextRelationQuery, algebra: str, grad: bool):
    values = []
    for label in adapter.fields:
        value = torch.tensor(_VALUES[label], dtype=torch.float64)
        if algebra == "logprob":
            value = value.log()
        values.append(value.detach().requires_grad_(grad))
    labels = tuple(sorted(adapter.fields))
    order = [adapter.fields.index(label) for label in labels]
    record = RuntimeRecord(labels=labels, values=tuple(values[i] for i in order))
    return record, values


LIMITS = RuntimeRecord(
    labels=("closure", "states", "work"),
    values=(torch.tensor(64), torch.tensor(4096), torch.tensor(65536)),
)


def _flat(value: object, fields: tuple[str, ...]) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.reshape(-1)
    if isinstance(value, RuntimeRecord):
        parts = [torch.as_tensor(value.field(label)) for label in sorted(fields)]
        return torch.stack(parts).reshape(-1)
    if isinstance(value, tuple):
        return torch.stack([torch.as_tensor(part) for part in value]).reshape(-1)
    return torch.as_tensor(value).reshape(-1)


def _outcome(function):
    try:
        return function()
    except Exception as error:  # the same refusal on both paths
        return type(error).__name__


def _compare(
    algebra: str,
    relation: str,
    member: str,
    order: list[int],
    limits: RuntimeRecord | None = None,
) -> None:
    limits = LIMITS if limits is None else limits
    handler = _handlers(algebra).get((relation, member))
    if handler is None:
        pytest.skip(f"{relation} has no {member} member")
    adapter = handler.foreign
    assert isinstance(adapter, TextRelationQuery)
    query = _query_for(adapter, relation)
    texts = [ITEMS[relation][i] for i in order]
    observations = tuple(
        tuple(_word(adapter, tape, text) for tape, text in enumerate(item))
        for item in texts
    )
    tracked = member in ("weight", "log_prob")

    singles = []
    record, values = _record(adapter, algebra, tracked)
    for observation in observations:
        singles.append(
            _outcome(
                lambda observation=observation: query.evaluate(
                    (*observation, record, limits), handler.output_type
                )
            )
        )
    refused = [isinstance(single, str) for single in singles]
    if any(refused):
        # a batch with a refused item is refused, naming an item
        batch = _outcome(
            lambda: query.evaluate_batch(
                (observations, record, limits), handler.output_type
            )
        )
        assert isinstance(batch, str), (relation, member, singles)
        return
    expected = torch.stack(
        [_flat(single, adapter.fields) for single in singles]
    )  # (n, k)
    batch_record, batch_values = _record(adapter, algebra, tracked)
    answer = query.evaluate_batch(
        (observations, batch_record, limits), handler.output_type
    )
    if member == "expected_counts":
        fields = sorted(adapter.fields)
        actual = torch.stack([answer.field(label) for label in fields], dim=1)  # type: ignore[attr-defined]
    else:
        assert isinstance(answer, torch.Tensor)
        actual = answer.reshape(len(observations), -1)
    assert actual.detach().reshape(-1).tolist() == pytest.approx(
        expected.detach().reshape(-1).tolist(), rel=RELATIVE, abs=1e-12
    ), (relation, member)
    if not tracked or not values:
        return
    # gradients of a weighted sum of the answers
    weights = torch.arange(1, len(observations) + 1, dtype=torch.float64)
    finite = torch.isfinite(expected.detach().reshape(-1))
    if not bool(finite.all()):
        return
    single_grad = torch.autograd.grad(
        (expected.reshape(-1) * weights).sum(), values, allow_unused=True
    )
    batch_grad = torch.autograd.grad(
        (actual.reshape(-1) * weights).sum(), batch_values, allow_unused=True
    )
    for left, right in zip(single_grad, batch_grad, strict=True):
        left = torch.zeros(()) if left is None else left
        right = torch.zeros(()) if right is None else right
        assert float(right) == pytest.approx(float(left), rel=RELATIVE, abs=1e-12), (
            relation,
            member,
        )


def _cases():
    for algebra in ("markov", "logprob"):
        for relation in ITEMS:
            for member in BATCHED:
                if member == "expected_arc_counts" and relation not in ("edit", "step"):
                    continue
                yield algebra, relation, member


@pytest.mark.parametrize("setting", range(len(SETTINGS)))
@pytest.mark.parametrize("algebra,relation,member", list(_cases()))
def test_a_batch_equals_its_single_queries(algebra, relation, member, setting):
    count = len(ITEMS[relation])
    with engine_options(**SETTINGS[setting]):
        _compare(algebra, relation, member, list(range(count)))
        # permuted, with a duplicate item
        _compare(algebra, relation, member, [*reversed(range(count)), 0])


@pytest.mark.parametrize("algebra", ["markov", "logprob"])
def test_batch_off_takes_the_single_path(algebra):
    with engine_options(batch=False):
        _compare(algebra, "twice", "log_prob", [0, 1, 2, 3])


def test_an_empty_batch_has_no_answers():
    handler = _handlers("logprob")["twice", "weight"]
    adapter = handler.foreign
    assert isinstance(adapter, TextRelationQuery)
    query = _query_for(adapter, "twice")
    record, _ = _record(adapter, "logprob", False)
    answer = query.evaluate_batch(((), record, LIMITS), handler.output_type)
    assert isinstance(answer, torch.Tensor) and answer.shape == (0,)


def test_a_failing_item_is_named():
    handler = _handlers("logprob")["edit", "weight"]
    adapter = handler.foreign
    assert isinstance(adapter, TextRelationQuery)
    query = _query_for(adapter, "edit")
    record, _ = _record(adapter, "logprob", False)
    good = (_word(adapter, 0, "ab"), _word(adapter, 1, "a"))
    bad = (_word(adapter, 0, "ac"), _word(adapter, 1, "a"))
    with pytest.raises(ValueError, match="item 1 of a batched query of 'edit'"):
        query.evaluate_batch(((good, bad), record, LIMITS), handler.output_type)


def test_item_gradients_keep_the_observation_order():
    """Each one-arc path reads one slot, with one slot used twice."""
    slots = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
    labels = [2, 1, 2, 0]
    items = [batch_module.BatchItem(query=None, words=((label,),)) for label in labels]
    # Exercise the batch adjoint even if a particular backend refuses
    # an observation and the high-level query falls back to singles.
    values, rows = batch_module.batch_totals(
        items, slots, "log", single=lambda i: lambda x: x[labels[i]]
    )
    expected = torch.eye(3, dtype=slots.dtype)[labels]
    torch.testing.assert_close(values, slots[labels])
    torch.testing.assert_close(rows, expected)
    upstream = torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=slots.dtype)
    (gradient,) = torch.autograd.grad(values, slots, upstream)
    torch.testing.assert_close(gradient, upstream @ expected)


def test_the_permuted_rows_fault_is_caught():
    caught = 0
    with injected("batch_rows"):
        for algebra in ("markov", "logprob"):
            for relation in ("edit", "twice"):
                try:
                    _compare(algebra, relation, "expected_counts", [0, 2, 3])
                    _compare(algebra, relation, "weight", [0, 2, 3])
                except AssertionError:
                    caught += 1
    assert caught > 0


def _limits(closure: int, states: int, work: int) -> RuntimeRecord:
    return RuntimeRecord(
        labels=("closure", "states", "work"),
        values=(torch.tensor(closure), torch.tensor(states), torch.tensor(work)),
    )


class _Forms:
    """The forms the observed kernel evaluated, recorded around its method."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.forms: list[str] = []
        self.refused = 0
        original = ObservedKernel.evaluate

        def evaluate(kernel, words, slots, semiring, pushed=None):
            self.forms.append("shared" if pushed is None else "pushed")
            result = original(kernel, words, slots, semiring, pushed)
            self.refused += result is None
            return result

        monkeypatch.setattr(ObservedKernel, "evaluate", evaluate)


# words long enough that the shared form's bound on the observed plan,
# 4 * cells * (U_s + 1) <= states, fails at 4096 states for the edit machine
LONG = [("ab" * 12, "ba" * 12), ("a" * 20, "b" * 21), ("ab", "ba")]


def _routes(algebra: str, monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """The observed forms the long edit words were evaluated by.

    The words are evaluated one at a time (each a batch of one) and as one
    batch, as `_compare` does.

    Parameters
    ----------
    algebra : str
        The handlers' algebra.
    monkeypatch : pytest.MonkeyPatch
        The fixture the spy and the items are set through.

    Returns
    -------
    set of str
        The forms, ``"shared"`` or ``"pushed"``, of the observed kernel's
        calls; an item that took its own plan adds none.
    """
    monkeypatch.setitem(ITEMS, "edit", LONG)
    forms = _Forms(monkeypatch)
    _compare(algebra, "edit", "log_prob", [0, 1, 2])
    assert forms.refused == 0
    return set(forms.forms)


def _check_evaluations_routes(algebra: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the rule's route beyond the shared bound under each declaration.

    The short word shares the expansion under every declaration; the two
    long words are pushed when the queries are evaluated once and take
    their own plans when they are evaluated repeatedly or undeclared.

    Parameters
    ----------
    algebra : str
        The handlers' algebra.
    monkeypatch : pytest.MonkeyPatch
        The fixture the spy and the items are set through.

    Raises
    ------
    AssertionError
        If a declaration routes an item otherwise.
    """
    with engine_options(evaluations="once"):
        assert _routes(algebra, monkeypatch) == {"pushed", "shared"}
    for declared in ("repeated", None):
        with engine_options(evaluations=declared):
            assert _routes(algebra, monkeypatch) == {"shared"}, declared


@needs_arcweight
@pytest.mark.parametrize("algebra", ["markov", "logprob"])
def test_the_rule_serves_words_beyond_the_shared_bound_by_the_declared_evaluations(
    algebra, monkeypatch
):
    _check_evaluations_routes(algebra, monkeypatch)
    forms = _Forms(monkeypatch)
    with engine_options(observed="shared"):
        _compare(algebra, "edit", "log_prob", [0, 1, 2])
    assert set(forms.forms) == {"shared"}
    forms.forms.clear()
    with engine_options(observed="plan"):
        _compare(algebra, "edit", "log_prob", [0, 1, 2])
    assert forms.forms == []


@needs_arcweight
@pytest.mark.parametrize("algebra", ["markov", "logprob"])
def test_an_item_the_pushed_form_refuses_takes_the_single_path(algebra, monkeypatch):
    # the expansion fits these limits, so a query evaluated once is
    # assigned the pushed form, but the long word's plan does not: ArcWeight
    # refuses it, and the batch is refused by the single query of that
    # item, as each single query is
    monkeypatch.setitem(ITEMS, "edit", LONG)
    forms = _Forms(monkeypatch)
    tight = _limits(64, 256, 65536)
    with engine_options(evaluations="once"):
        _compare(algebra, "edit", "log_prob", [2, 0], tight)
    assert "pushed" in forms.forms and forms.refused > 0
    # evaluated repeatedly, the item takes its own plan, whose compilation
    # the same limits refuse, so the batch is refused the same way
    forms.forms.clear()
    with engine_options(evaluations="repeated"):
        _compare(algebra, "edit", "log_prob", [2, 0], tight)
    assert "pushed" not in forms.forms


@needs_arcweight
@pytest.mark.parametrize("algebra", ["markov", "logprob"])
def test_a_rule_ignoring_the_declared_evaluations_is_caught(algebra, monkeypatch):
    # the rule as it would be without the switch: beyond the bound, every
    # item is pushed whatever the caller declared
    original = ObservedKernel.form

    def undeclared(kernel, observation, states, work, closure, options, slots):
        return original(
            kernel,
            observation,
            states,
            work,
            closure,
            options.with_(evaluations="once"),
            slots,
        )

    monkeypatch.setattr(ObservedKernel, "form", undeclared)
    with pytest.raises(AssertionError):
        _check_evaluations_routes(algebra, monkeypatch)


@needs_arcweight
@pytest.mark.parametrize("algebra", ["markov", "logprob"])
@pytest.mark.parametrize("member", ["log_prob", "weight", "expected_counts"])
def test_the_two_routes_beyond_the_bound_agree_bit_for_bit(algebra, member):
    # the pushed evaluator compiles each observation into the recipe as an
    # item's own plan is compiled, and ArcWeight evaluates both plans by the
    # same steps in the same order, so values and slot gradients are the
    # same floating-point numbers, not merely close
    handler = _handlers(algebra)["edit", member]
    adapter = handler.foreign
    assert isinstance(adapter, TextRelationQuery)
    query = _query_for(adapter, "edit")
    observations = tuple(
        tuple(_word(adapter, tape, text) for tape, text in enumerate(item))
        for item in LONG
    )
    answers = []
    for declared in ("once", "repeated"):
        with engine_options(evaluations=declared):
            record, values = _record(adapter, algebra, True)
            answer = query.evaluate_batch(
                (observations, record, LIMITS), handler.output_type
            )
            flat = (
                torch.stack([answer.field(f) for f in sorted(adapter.fields)])  # type: ignore[attr-defined]
                if member == "expected_counts"
                else answer
            )
            assert isinstance(flat, torch.Tensor)
            weights = torch.arange(1, flat.numel() + 1, dtype=flat.dtype)
            gradient = torch.autograd.grad(
                (flat.reshape(-1) * weights).sum(), values, allow_unused=True
            )
            answers.append((flat.detach(), gradient))
    (once, once_gradient), (repeated, repeated_gradient) = answers
    assert torch.equal(once, repeated), member
    for left, right in zip(once_gradient, repeated_gradient, strict=True):
        assert (left is None) == (right is None)
        assert left is None or torch.equal(left, right), member


class _Allocated(TorchDispatchMode):
    """The bytes of every tensor an operation returns, summed over a block.

    Deterministic, unlike the resident size of the process: it counts what
    the computation allocates, whatever else the machine is doing.
    """

    def __init__(self) -> None:
        super().__init__()
        self.total = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for leaf in tree_leaves(out):
            if isinstance(leaf, torch.Tensor):
                self.total += leaf.numel() * leaf.element_size()
        return out


def _allocated(count: int) -> int:
    """The bytes a batch of `count` edit items allocates, with its gradient."""
    handler = _handlers("logprob")["edit", "log_prob"]
    adapter = handler.foreign
    assert isinstance(adapter, TextRelationQuery)
    query = _query_for(adapter, "edit")
    random = Random(7)
    observations = tuple(
        tuple(
            _word(adapter, tape, "".join(random.choice("ab") for _ in range(12)))
            for tape in range(2)
        )
        for _ in range(count)
    )
    record, values = _record(adapter, "logprob", True)
    with engine_options(backend="numpy", kernel="torch"), _Allocated() as counted:
        answer = query.evaluate_batch(
            (observations, record, LIMITS), handler.output_type
        )
        assert isinstance(answer, torch.Tensor)
        torch.autograd.grad(answer.sum(), values, allow_unused=True)
    return counted.total


def test_the_torch_batch_rows_take_memory_linear_in_the_batch():
    # the PyTorch batch path's per-item gradient rows: four times the items
    # allocate at most five times the bytes (linear growth is four times
    # the per-item part plus a fixed part); rows from one backward pass
    # vmapped over the identity, through one graph of every item, grow as
    # the square of the batch, sixteen times
    small, large = _allocated(16), _allocated(64)
    assert large <= 5 * small, (small, large)


@pytest.mark.parametrize("algebra", ["markov", "logprob"])
def test_a_wavefront_group_split_by_the_table_budget_equals_its_singles(
    algebra, monkeypatch
):
    # each item builds its own tables, so a group is evaluated in calls of
    # at most `items_per_call` items; a budget of two splits the edit
    # items into three calls, which still equal the single queries
    sizes: list[int] = []
    original = batch_module.wavefront

    def wavefront(lattice, slots, words):
        sizes.append(len(words))
        return original(lattice, slots, words)

    monkeypatch.setattr(LatticeMachine, "items_per_call", lambda self: 2)
    monkeypatch.setattr(batch_module, "wavefront", wavefront)
    with engine_options(backend="numpy", kernel="torch"):
        _compare(algebra, "edit", "log_prob", list(range(len(ITEMS["edit"]))))
    assert sizes and max(sizes) <= 2 and sum(sizes) >= 4
