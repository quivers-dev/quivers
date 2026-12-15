"""Collection forms over an extent that is an index term.

``traverse``, ``fold``, ``map``, ``logsumexp_over``, and ``length`` take a
tensor whose leading extent is a static binder (``[n : Nat]``) or comes
from an open finite object (``object Row : FinSet _``). The body is checked
once at a symbolic index and the reference machine runs a loop, so the
checked term does not grow with the data: the tests compare the answers
with the literal forms, count the calls in the checked term, bind 10 and
10,000 rows to one module, and check what is refused.
"""

from __future__ import annotations

import pytest
import torch

from quivers.cli import main
from quivers.dsl import check_module_language, loads
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.qiec.content_hash import module_hashes
from quivers._values import HeldValue
from quivers.modeling import Model, VariationalMethod
from quivers.qiec.entries import HostValue, invoke_entry, json_value
from quivers.qiec.host_values import ExactJson
from quivers.qiec.evaluator import RuntimeRecord
from quivers.qiec.module import NamedComputation, QiecModule, _children
from quivers.qiec.serialization import dumps
from quivers.qiec.terms import Call, IndexFold, Traverse
from quivers.qiec.types import AbstractAxisExtent
from quivers.transpile.qiec_ir import outcome_capability_diagnostics

GENERIC = """define double(x : Real) : Real !{} =
    return x + x

export define doubled[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    let ys <- traverse(xs, x -> double(x))
    return ys

export define total[n : Nat](xs : Real[Fin n]) : Real !{} =
    let ys <- traverse(xs, x -> double(x))
    return fold(ys, 0.0, acc -> y -> acc + y * acc + y)

export define count[n : Nat](xs : Real[Fin n]) : Int !{} =
    return length(xs)

export define soft[n : Nat](xs : Real[Fin n]) : Real !{} =
    return logsumexp_over(xs, x -> 2.0 * x)

export define squares[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    return map(xs, x -> x * x)

export define rows[n : Nat](xs : Real[Fin n, Fin 2]) : Real[Fin n, Fin 2] !{} =
    let ys <- traverse(xs, row -> pair(row))
    return ys

define pair(row : Real[Fin 2]) : Real[Fin 2] !{} =
    return [row[1], row[0]]

export define three() : Real * Int * Real !{} =
    let t <- total[3]([1.0, 2.0, 3.0])
    let c <- count[3]([1.0, 2.0, 3.0])
    let s <- soft[3]([1.0, 2.0, 3.0])
    return (t, c, s)

export define none(xs : Real[Fin 0]) : Real[Fin 0] !{} =
    let ys <- doubled[0](xs)
    return ys

export define literal() : Real * Int * Real !{} =
    let ys <- traverse([1.0, 2.0, 3.0], x -> double(x))
    let t = fold(ys, 0.0, acc -> y -> acc + y * acc + y)
    let s = logsumexp_over([1.0, 2.0, 3.0], x -> 2.0 * x)
    return (t, length([1.0, 2.0, 3.0]), s)
"""


def _nodes(term: object, kind: type) -> int:
    pending = [term]
    found = 0
    while pending:
        node = pending.pop()
        if isinstance(node, kind):
            found += 1
        pending.extend(_children(node))
    return found


def _computation(module: QiecModule, name: str) -> NamedComputation:
    return next(item for item in module.computations if item.name == name)


def test_a_generic_call_infers_an_abstract_alphabet_extent() -> None:
    source = """\
import sigs
import StudyData

define axis_count[n : Nat](xs : Real[Fin n]) : Int !{} =
    return length(xs)

export define cardinality(xs : Real[StudyData.Sigma]) : Int !{} =
    axis_count(xs)
"""
    modules = {
        "sigs": "export signature Study\n    alphabet Sigma\n\nhole StudyData : Study\n",
        "fill": "export object Sigma : {x, y, z}\n",
    }
    abstract = interpret_source(source, loader=MappingLoader(modules))
    checked = check_module_language(abstract)
    assert checked is not None
    call = next(
        comp.body for comp in checked.computations if comp.name == "cardinality"
    )
    assert isinstance(call, Call)
    (extent,) = call.static_arguments
    assert isinstance(extent, AbstractAxisExtent)

    linked = loads(source + "\nlink StudyData = fill\n", modules=modules)
    assert linked.qiec is not None
    values: ExactJson = {
        "dims": ["fill:Sigma"],
        "coords": {"fill:Sigma": ["fill:Sigma.x", "fill:Sigma.y", "fill:Sigma.z"]},
        "data": [1.0, 1.0, 1.0],
    }
    assert invoke_entry(linked.qiec, "cardinality", (values,)).value == 3


def _checked(source: str, data: dict[str, torch.Tensor] | None = None) -> QiecModule:
    module = loads(source, data=data).qiec
    assert module is not None
    return module


def _value(
    module: QiecModule,
    name: str,
    arguments: tuple[HostValue, ...] = (),
    static: tuple[str, ...] = (),
) -> HeldValue:
    return invoke_entry(module, name, arguments, static_arguments=static).value


def _tensor(
    module: QiecModule,
    name: str,
    arguments: tuple[HostValue, ...] = (),
    static: tuple[str, ...] = (),
) -> torch.Tensor:
    value = _value(module, name, arguments, static)
    assert isinstance(value, torch.Tensor)
    return value


def _tuple(
    module: QiecModule,
    name: str,
    arguments: tuple[HostValue, ...] = (),
    static: tuple[str, ...] = (),
) -> tuple[torch.Tensor, ...]:
    value = _value(module, name, arguments, static)
    assert isinstance(value, tuple)
    assert all(isinstance(item, torch.Tensor) for item in value)
    return tuple(item for item in value if isinstance(item, torch.Tensor))


@pytest.fixture(scope="module")
def generic() -> QiecModule:
    return _checked(GENERIC)


def test_the_symbolic_forms_answer_as_the_literal_forms(generic):
    symbolic = _tuple(generic, "three")
    literal = _tuple(generic, "literal")
    assert len(symbolic) == len(literal) == 3
    for found, expected in zip(symbolic, literal, strict=True):
        assert float(found) == pytest.approx(float(expected), rel=1e-12)
    assert int(symbolic[1]) == 3
    empty = torch.zeros(0, dtype=torch.float64)
    assert _tensor(generic, "none", (empty,)).shape == (0,)


@pytest.mark.parametrize("count", [1, 4, 25])
def test_a_traversal_runs_its_body_at_every_index_in_order(generic, count):
    values = torch.arange(count, dtype=torch.float64) - 3.5
    doubled = _tensor(generic, "doubled", (values,), (f"n={count}",))
    assert torch.equal(doubled, 2.0 * values)
    squares = _tensor(generic, "squares", (values,), (f"n={count}",))
    assert torch.equal(squares, values * values)
    matrix = torch.stack([values, -values], dim=1)
    swapped = _tensor(generic, "rows", (matrix,), (f"n={count}",))
    assert torch.equal(swapped, torch.stack([-values, values], dim=1))
    total = _tensor(generic, "total", (values,), (f"n={count}",))
    expected = 0.0
    for value in (2.0 * values).tolist():
        expected = expected + value * expected + value
    assert float(total) == pytest.approx(expected, rel=1e-12)


def test_the_checked_body_is_one_call_whatever_the_extent(generic):
    doubled = _computation(generic, "doubled")
    assert _nodes(doubled.body, Traverse) == 1
    assert _nodes(doubled.body, Call) == 1
    total = _computation(generic, "total")
    assert _nodes(total.body, IndexFold) == 1
    # a literal traversal keeps its unrolled form, one call per item, and
    # a fold is one loop at any extent
    literal = _computation(generic, "literal")
    assert _nodes(literal.body, Traverse) == 0
    assert _nodes(literal.body, IndexFold) == 1
    assert _nodes(literal.body, Call) == 3


_PROGRAM = """object Row : FinSet ROWS
object Out : Real 1

define double(x : Real) : Real !{} =
    return x + x

define doubled[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    let ys <- traverse(xs, x -> double(x))
    return ys

export program fit(x : Real[Fin Row], y : Real[Fin Row]) : Row -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let d <- doubled(x)
    let mu = b * d
    observe y : Row <- Normal(loc=mu, scale=1.0)
    return b
"""


def test_a_module_bound_to_10_or_10000_rows_has_one_checked_traversal():
    modules = {
        rows: _checked(_PROGRAM.replace("ROWS", str(rows))) for rows in (10, 10_000)
    }
    hashes = {
        rows: module_hashes(module).declaration("computation", "doubled").hash
        for rows, module in modules.items()
    }
    # the data-generic computation is the same term at both sizes
    assert hashes[10] == hashes[10_000]
    sizes = {rows: len(dumps(module)) for rows, module in modules.items()}
    # the bound modules differ only in the digits of the extent they record
    assert abs(sizes[10_000] - sizes[10]) < 200


def test_qvr_runs_a_data_generic_program_on_its_data(tmp_path, capsys):
    module = tmp_path / "rows.qvr"
    module.write_text(_PROGRAM.replace("ROWS", "_"), encoding="utf-8")
    assert main(["check", str(module)]) == 0
    data = ["--data", "x=[1.0, 2.0, 3.0]", "--data", "y=[2.0, 4.1, 6.0]"]
    assert main(["run", str(module), "fit", *data, "--seed", "1"]) == 0
    assert "fit = " in capsys.readouterr().out
    generic = tmp_path / "generic.qvr"
    generic.write_text(GENERIC, encoding="utf-8")
    capsys.readouterr()
    arguments = ["run", "--static", "n=3", str(generic), "doubled", "[1.0, 2.0, 3.0]"]
    assert main(arguments) == 0
    assert "doubled = [2.0, 4.0, 6.0]" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            "    let ys <- traverse(xs, x -> double(x))\n"
            "    return fold(ys, 0, acc -> y -> y)\n",
            "fold over a symbolic extent keeps one accumulator type; the initial "
            "value is Int and a step gives Real",
        ),
    ],
)
def test_a_symbolic_form_that_cannot_be_checked_once_is_refused(body, message):
    source = (
        "define double(x : Real) : Real !{} =\n    return x + x\n\n"
        "export define f[n : Nat](xs : Real[Fin n]) : Real !{} =\n" + body
    )
    with pytest.raises(Exception) as error:
        _ = loads(source).qiec
    assert message in str(error.value)
    assert "qiec-primitive" in str(error.value)


@pytest.mark.parametrize("target", ["stan", "pyro", "numpyro", "pymc", "turing"])
def test_targets_refuse_a_symbolic_traversal_by_capability(generic, target):
    refused = {
        item.computation
        for item in outcome_capability_diagnostics(generic, target)
        if item.feature == "symbolic-traverse"
    }
    assert {"doubled", "total", "rows", "three", "none"} <= refused
    assert "literal" not in refused


def test_qvr_transpile_names_the_capability(tmp_path, capsys):
    module = tmp_path / "generic.qvr"
    module.write_text(GENERIC, encoding="utf-8")
    assert main(["transpile", str(module), "--to", "stan"]) != 0
    captured = capsys.readouterr()
    assert "requires the `symbolic-traverse` QIEC capability" in (
        captured.out + captured.err
    )


_BODY_TRAVERSAL = """object Row : FinSet ROWS
object Out : Real 1

define double(x : Real) : Real !{} =
    return x + x

export program fit(x : Real[Fin Row], y : Real[Fin Row]) : Row -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let d <- traverse(x, v -> double(v))
    let mu = b * d
    observe y : Row <- Normal(loc=mu, scale=1.0)
    return b
"""


def _rows(count: int) -> dict[str, torch.Tensor]:
    x = torch.linspace(0.0, 1.0, count, dtype=torch.float64)
    return {"x": x, "y": 2.0 * x + 0.1}


def test_binding_data_specializes_the_checked_program_without_unrolling():
    # a traversal written in the program body over an open object stays
    # one loop when data fix the object's size: the checked module is
    # specialized by substitution, not elaborated again at the size
    source = _BODY_TRAVERSAL.replace("ROWS", "_")
    sizes = {}
    for count in (10, 300):
        module = _checked(source, data=_rows(count))
        fit = _computation(module, "fit")
        assert _nodes(fit.body, Traverse) == 1
        assert fit.telescope == ()
        sizes[count] = len(dumps(module))
    assert abs(sizes[300] - sizes[10]) < 200
    # the literal size elaborates the traversal item by item
    literal = _checked(_BODY_TRAVERSAL.replace("ROWS", "10"))
    assert _nodes(_computation(literal, "fit").body, Traverse) == 0


def test_a_fit_of_an_open_program_answers_as_its_literal_form():
    draws = []
    for rows in ("_", "10"):
        fitted = Model(_BODY_TRAVERSAL.replace("ROWS", rows)).fit(
            _rows(10), method=VariationalMethod(num_steps=10, seed=3)
        )
        torch.manual_seed(0)
        draws.append(dict(fitted.draws(num_samples=4))["b"])
    assert torch.equal(draws[0], draws[1])


_STRUCTURED = """record Ref {who : String, text : String}
record Tag {name : String, n : Int}

define tag(r : Ref) : Tag !{} =
    return {name = r.who, n = 1}

export define tagged[n : Nat](rs : Ref[Fin n]) : Tag[Fin n] !{} =
    let ts <- traverse(rs, r -> tag(r))
    return ts

export define tagged3(rs : Ref[Fin 3]) : Tag[Fin 3] !{} =
    let ts <- traverse(rs, r -> tag(r))
    return ts

export define joined[n : Nat](rs : Ref[Fin n]) : String !{} =
    return fold(rs, "", acc -> r -> acc + r.who)

export define count[n : Nat](rs : Ref[Fin n]) : Int !{} =
    return length(rs)

export define whos[n : Nat](rs : Ref[Fin n]) : String[Fin n] !{} =
    return map(rs, r -> r.who)

export define second(rs : Ref[Fin 3]) : String !{} =
    return rs[1].text

export define seconds[n : Nat](ps : (Int * String)[Fin n]) : String[Fin n] !{} =
    return map(ps, p -> p[1])

define side(v : <left : Int, right : String>) : String !{} =
    case v
        left(k) =>
            return string(k)
        right(s) =>
            return s

export define sides[n : Nat](vs : (<left : Int, right : String>)[Fin n]) : String[Fin n] !{} =
    let ss <- traverse(vs, v -> side(v))
    return ss
"""

_REFS: list[ExactJson] = [
    {"who": "a", "text": "x"},
    {"who": "b", "text": "y"},
    {"who": "c", "text": "z"},
]


def _structured(
    name: str, argument: ExactJson, static: tuple[str, ...] = ()
) -> HeldValue:
    return _value(_checked(_STRUCTURED), name, (json_value(argument),), static)


def _plain(value: HeldValue) -> HeldValue:
    if isinstance(value, RuntimeRecord):
        return {
            label: _plain(item)
            for label, item in zip(value.labels, value.values, strict=True)
        }
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, torch.Tensor):
        return value.tolist()
    return value


def test_collections_of_records_tuples_and_variants():
    tags = [{"name": who, "n": 1} for who in "abc"]
    assert _plain(_structured("tagged", _REFS, ("n=3",))) == tags
    assert _plain(_structured("tagged3", _REFS)) == tags
    assert _structured("joined", _REFS, ("n=3",)) == "abc"
    count = _structured("count", _REFS, ("n=3",))
    assert isinstance(count, torch.Tensor)
    assert int(count) == 3
    assert _plain(_structured("whos", _REFS, ("n=3",))) == ["a", "b", "c"]
    assert _structured("second", _REFS) == "y"
    assert _plain(_structured("seconds", [[1, "p"], [2, "q"]], ("n=2",))) == [
        "p",
        "q",
    ]
    variants = [{"left": 3}, {"right": "q"}]
    assert _plain(_structured("sides", variants, ("n=2",))) == ["3", "q"]


_EFFECTS = """effect Writer
    tell : Int -> Unit

effect Flip
    flip : Unit -> Int

instance w : Writer
instance f : Flip

handler digits[A : Type] for Writer : A -> A * Int with (written : Int) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return (x, written)
    tell(v : Int) resumes 1 =>
        resume() with (written * 10 + v)

handler both for Flip : Int -> Int [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    flip resumes omega =>
        let a <- resume(0)
        let b <- resume(1)
        return a + b * 1000

define note(v : Int) : Int !{w} =
    perform w.tell(v)
    return v

define choose(x : Int) : Int !{f} =
    let bit <- perform f.flip()
    return x * bit

define total[n : Nat](ys : Int[Fin n]) : Int !{} =
    return fold(ys, 0, acc -> y -> acc * 10 + y)

export define order[n : Nat](xs : Int[Fin n]) : Int[Fin n] * Int !{} =
    handle w with digits[Int[Fin n]](0) in
        let ys <- traverse(xs, x -> note(x))
        return ys

export define order3(xs : Int[Fin 3]) : Int[Fin 3] * Int !{} =
    handle w with digits[Int[Fin 3]](0) in
        let ys <- traverse(xs, x -> note(x))
        return ys

export define every[n : Nat](xs : Int[Fin n]) : Int !{} =
    handle f with both in
        let ys <- traverse(xs, x -> choose(x))
        let t <- total(ys)
        return t

export define every3(xs : Int[Fin 3]) : Int !{} =
    handle f with both in
        let ys <- traverse(xs, x -> choose(x))
        let t <- total[3](ys)
        return t
"""


def test_a_traversal_makes_its_requests_in_index_order():
    module = _checked(_EFFECTS)
    xs = torch.tensor([3, 1, 2])
    symbolic = _tuple(module, "order", (xs,), ("n=3",))
    literal = _tuple(module, "order3", (xs,))
    # the writer sees 3, then 1, then 2
    assert int(symbolic[1]) == int(literal[1]) == 312
    assert torch.equal(symbolic[0], literal[0])


def test_a_continuation_captured_in_a_traversal_resumes_the_rest_of_it():
    # every one of the 2^3 runs resumes the remaining items from the
    # results before its request; the sums are weighted by branch
    module = _checked(_EFFECTS)
    xs = torch.tensor([1, 2, 4])
    symbolic = _tensor(module, "every", (xs,), ("n=3",))
    literal = _tensor(module, "every3", (xs,))
    assert int(symbolic) == int(literal)
    expected = 0
    for bits in range(8):
        chosen = [(bits >> k) & 1 for k in (2, 1, 0)]
        value = 0
        for x, bit in zip([1, 2, 4], chosen, strict=True):
            value = value * 10 + x * bit
        expected += value * 1000 ** sum(chosen)
    assert int(symbolic) == expected


_RESUMING = """effect Pick
    pick : Unit -> Real

handler each[n : Nat] for Pick : Real -> Real with (options : Real[Fin n]) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    pick resumes omega =>
        let answers <- traverse(options, o -> resume(o))
        return sum(answers)

export define squares[n : Nat](options : Real[Fin n]) : Real !{} =
    with instance p : Pick in
        handle p with each[n](options) in
            let x <- perform p.pick()
            return x * x
"""


@pytest.mark.parametrize(
    ("options", "expected"),
    [([1.0, 2.0, 4.0], 21.0), ([1.0, 2.0, 3.0, 4.0], 30.0), ([5.0], 25.0)],
)
def test_an_omega_clause_resumes_once_per_item_of_a_symbolic_traversal(
    options: list[float], expected: float
) -> None:
    module = _checked(_RESUMING)
    handler = next(item for item in module.handlers if item.name == "each")
    # one traversal, whatever the number of options it resumes for
    assert _nodes(handler, Traverse) == 1
    value = _tensor(module, "squares", (torch.tensor(options),), (f"n={len(options)}",))
    assert float(value) == expected


@pytest.mark.parametrize("grade", ["1", "aff", "0", "[2, 3]"])
def test_a_symbolic_traversal_names_the_clause_that_cannot_resume_in_it(
    grade: str,
) -> None:
    with pytest.raises(Exception) as error:
        _ = loads(_RESUMING.replace("resumes omega", f"resumes {grade}")).qiec
    message = str(error.value)
    assert "qiec-resumption" in message
    assert (
        "traverse over a symbolic extent resumes once per item, a number the "
        f"data fixes, and the clause 'each.pick resumes {grade}' does not "
        "allow it; declare the clause 'resumes omega'"
    ) in message
