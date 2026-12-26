"""A program drawn over a plate runs independently at each of its positions.

The oracle of every density is the sum, over the plate's positions, of the
log joint of one run, computed here from the densities themselves. The
compiled program and the reference machine are each held to it.
"""

from __future__ import annotations

import math
import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.compiler import CompileError
from tests.dsl.test_declared_families import FAMILY as SHIFTED

type Nested = float | list["Nested"]

HEAD = """object Once : FinSet 1
object Draws : FinSet 3
object Two : FinSet 2
object Side : {low, middle, high}

"""

U = [0.3, -0.8, 1.1]
Y = [1.0, 0.2, 0.9]
V = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
M = 0.2


def _normal(value: float, loc: float, scale: float = 1.0) -> float:
    """The log density of a normal."""
    return (
        -0.5 * ((value - loc) / scale) ** 2
        - math.log(scale)
        - 0.5 * math.log(2 * math.pi)
    )


def _tuples(value: Nested) -> float | tuple[object, ...]:
    """A nested list as nested tuples, the machine's host value."""
    if isinstance(value, list):
        return tuple(_tuples(item) for item in value)
    return value


def _agree(
    source: str,
    sites: dict[str, Nested],
    expected: float,
    data: dict[str, Nested] | None = None,
    native: bool = True,
) -> None:
    """Hold both paths to a log joint."""
    program = loads(HEAD + source)
    morphism = program.morphism
    if native:
        assert type(morphism) is MonadicProgram
    inputs = {"m": M, **(data or {})}
    values = {
        name: torch.tensor(value, dtype=torch.float64)
        for name, value in {**inputs, **sites}.items()
    }
    compiled = morphism.log_joint(torch.zeros(1, 1, dtype=torch.float64), values)
    assert compiled.reshape(-1).tolist() == pytest.approx([expected], abs=1e-6)
    machine = program.run(
        "many",
        data={name: _tuples(value) for name, value in inputs.items()},
        sites={name: _tuples(value) for name, value in sites.items()},
        seed=0,
    )
    assert machine.log_joint is not None
    assert float(machine.log_joint) == pytest.approx(expected, abs=1e-9)


def _caller(call: str, codomain: str = "Draws", plate: str = "Draws") -> str:
    """The program that draws ``one`` over a plate."""
    return (
        f"\nexport program many(m : Real) : Draws -> {codomain}\n"
        f"    let r : {plate} <- program {call}\n    return r\n"
    )


ONE = """program one(k : Real) : Once -> Once
    let u <- sample Normal(loc=k, scale=1.0)
"""


def test_each_run_draws_its_own_site() -> None:
    source = (
        "program one() : Once -> Once\n"
        "    let u <- sample Uniform(low=0.0, high=1.0)\n    return u\n\n"
        "export program many() : Draws -> Draws\n"
        "    let us : Draws <- program one()\n    return us\n"
    )
    program = loads(HEAD + source)
    drawn = [program.run("many", seed=seed).value for seed in range(200)]
    values = torch.stack(drawn).to(torch.float64)
    assert values.shape == (200, 3)
    assert all(len(set(row)) == 3 for row in values.tolist())
    assert bool(((values >= 0.0) & (values <= 1.0)).all())
    # The mean of 200 uniforms has standard deviation 0.0204, and the
    # correlation of two independent columns 0.0707.
    assert bool(((values.mean(0) - 0.5).abs() < 0.1).all())
    assert bool((torch.corrcoef(values.T) - torch.eye(3)).abs().max() < 0.3)
    torch.manual_seed(0)
    compiled = program.morphism.rsample(torch.zeros(400, 1))
    assert compiled.reshape(400, -1).shape == (400, 3)
    assert bool(((compiled.reshape(400, 3).mean(0) - 0.5).abs() < 0.08).all())
    correlation = torch.corrcoef(compiled.reshape(400, 3).T)
    assert bool((correlation - torch.eye(3)).abs().max() < 0.25)


def test_a_shared_parameter_is_one_value_for_every_run() -> None:
    _agree(
        ONE + "    return u\n" + _caller("one(m)"),
        {"r": U},
        sum(_normal(u, M) for u in U),
    )


def test_a_let_is_computed_at_each_run() -> None:
    _agree(
        ONE
        + "    let c = u * 2.0 + k\n    let v <- sample Normal(loc=c, scale=0.5)\n"
        + "    return v\n"
        + _caller("one(m)"),
        {"r$u": U, "r": Y},
        sum(_normal(u, M) + _normal(y, 2 * u + M, 0.5) for u, y in zip(U, Y)),
    )


@pytest.mark.parametrize(("static", "plate"), [("", "Draws"), ("[n]", "Side")])
def test_a_call_reads_the_inner_vector_of_each_run(static: str, plate: str) -> None:
    source = (
        "define total[n : Nat](v : Real[Fin n], k : Real) : Real !{} =\n"
        "    return sum(v) + k\n\n"
        "program one[n : Nat](k : Real) : Once -> Once\n"
        "    let v : n <- sample Normal(loc=k, scale=1.0)\n"
        f"    let c <- total{static}(v, k)\n"
        "    let y <- sample Normal(loc=c, scale=0.5)\n    return y\n"
        + _caller("one[2](m)", plate, plate)
    )
    _agree(
        source,
        {"r$v": V, "r": Y},
        sum(
            sum(_normal(x, M) for x in row) + _normal(y, sum(row) + M, 0.5)
            for row, y in zip(V, Y, strict=True)
        ),
        native=False,
    )


def test_a_call_over_two_run_axes_is_refused_at_the_call() -> None:
    source = (
        "define twice(x : Real) : Real !{} =\n    return 2.0 * x\n\n"
        + ONE
        + "    let y <- twice(u)\n    return y\n"
        + _caller("one(m)", "Draws * Two", "Draws * Two")
    )
    text = HEAD + source
    with pytest.raises(CompileError, match="takes one run axis") as error:
        loads(text)
    expected = text.splitlines().index("    let y <- twice(u)") + 1
    assert (error.value.line, error.value.col) == (expected, 4)


def test_the_plate_indexes_returned_records() -> None:
    source = (
        "record Finish {time : Real, event : Int}\n"
        "define first[n : Nat](times : Real[Fin n]) : Finish !{} =\n"
        "    let result : Finish = {time = min(times), event = int(argmin(times))}\n"
        "    return result\n\n"
        "program one[n : Nat]() : Once -> Finish\n"
        "    let v : n <- sample Exponential(rate=1.0)\n"
        "    let w <- first(v)\n    return w\n" + _caller("one[2]()", "Finish")
    )
    draws = ((0.1, 0.5), (0.3, 0.2), (0.9, 1.2))
    result = loads(HEAD + source).run(
        "many", data={"m": M}, sites={"r$v": draws}, seed=0
    )
    assert all(record.labels == ("event", "time") for record in result.value)
    assert [int(record.values[0]) for record in result.value] == [0, 1, 0]
    assert [float(record.values[1]) for record in result.value] == pytest.approx(
        [0.1, 0.2, 0.9]
    )


def test_a_shared_pure_call_has_one_value_for_all_runs() -> None:
    _agree(
        "define twice(x : Real) : Real !{} =\n    return 2.0 * x\n\n"
        "program one(k : Real) : Once -> Once\n"
        "    let c <- twice(k)\n"
        "    let u <- sample Normal(loc=c, scale=1.0)\n    return u\n"
        + _caller("one(m)"),
        {"r": U},
        sum(_normal(u, 2 * M) for u in U),
        native=False,
    )


def test_an_observation_is_scored_once_for_each_run() -> None:
    source = (
        ONE
        + "    observe y <- Normal(loc=u, scale=0.5)\n    return u\n"
        + "\nexport program many(m : Real) : Draws -> Draws\n"
        + "    let r : Draws <- program one(m)\n    return r\n"
    )
    _agree(
        source,
        {"r": U},
        sum(_normal(u, M) + _normal(y, u, 0.5) for u, y in zip(U, Y)),
        data={"r$y": Y},
    )


def test_a_score_is_added_once_for_each_run() -> None:
    _agree(
        ONE + "    score w = 0.0 - u * u\n    return u\n" + _caller("one(m)"),
        {"r": U},
        sum(_normal(u, M) - u * u for u in U),
    )


def test_a_shared_score_is_added_once_for_each_run() -> None:
    _agree(
        ONE + "    score w = k * 2.0\n    return u\n" + _caller("one(m)"),
        {"r": U},
        sum(_normal(u, M) + 2 * M for u in U),
        native=False,
    )


def test_a_plated_site_takes_the_plate_in_front_of_its_own() -> None:
    _agree(
        ONE
        + "    let v : Two <- sample Normal(loc=u, scale=1.0)\n    return v\n"
        + _caller("one(m)", "Draws * Two"),
        {"r$u": U, "r": V},
        sum(_normal(u, M) + sum(_normal(v, u) for v in row) for u, row in zip(U, V)),
        native=False,
    )


@pytest.mark.parametrize("size", [2, 3])
def test_a_declared_sampler_keeps_its_clock_parameters(size: int) -> None:
    plate = "Two" if size == 2 else "Draws"
    source = (
        SHIFTED
        + "\nprogram one(loc : Real[Fin 2]) : Once -> Two\n"
        + "    let v : Two <- sample Shifted(loc=loc, scale=0.5)\n    return v\n"
        + _caller("one([0.1, 0.4])", f"{plate} * Two", plate)
    )
    sampled = loads(HEAD + source).run("many", data={"m": M}, seed=0)
    assert sampled.value.shape == (size, 2)
    assert torch.unique(sampled.value).numel() == size * 2
    rows = V[:size]
    _agree(
        source,
        {"r": rows},
        sum(
            _normal(value, loc, 0.5)
            for row in rows
            for value, loc in zip(row, (0.1, 0.4), strict=True)
        ),
        native=False,
    )


def test_a_declared_sampler_reads_a_separate_location_per_run() -> None:
    source = (
        SHIFTED
        + "\n"
        + ONE
        + "    let v : Two <- sample Shifted(loc=u, scale=0.5)\n    return v\n"
        + _caller("one(m)", "Draws * Two")
    )
    _agree(
        source,
        {"r$u": U, "r": V},
        sum(
            _normal(u, M) + sum(_normal(x, u, 0.5) for x in row)
            for u, row in zip(U, V, strict=True)
        ),
        native=False,
    )


def test_a_plated_argument_keeps_its_own_axis() -> None:
    _agree(
        ONE.replace("let u <-", "let u : Two <-")
        + "    let v : Two <- sample Normal(loc=u, scale=0.5)\n    return v\n"
        + _caller("one(m)", "Draws * Two"),
        {"r$u": V, "r": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]},
        sum(
            _normal(u, M) + _normal(v, u, 0.5)
            for u, v in zip(sum(V, []), (1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
        ),
    )


def test_an_index_reads_one_runs_value() -> None:
    _agree(
        ONE.replace("let u <-", "let u : Two <-")
        + "    let last = u[1]\n"
        + "    let v <- sample Normal(loc=last, scale=0.5)\n    return v\n"
        + _caller("one(m)"),
        {"r$u": V, "r": Y},
        sum(
            _normal(row[0], M) + _normal(row[1], M) + _normal(y, row[1], 0.5)
            for row, y in zip(V, Y)
        ),
        native=False,
    )


def test_a_simplex_draw_keeps_its_event_axis() -> None:
    weights = [[0.1, 0.9], [0.3, 0.7], [0.5, 0.5]]
    _agree(
        "program one(k : Real) : Once -> Two\n"
        "    let w <- sample Dirichlet(concentration=[1.0, 2.0]) [over=Two]\n"
        "    return w\n" + _caller("one(m)", "Draws * Two"),
        {"r": weights},
        sum(math.log(2 * row[1]) for row in weights),
    )


NESTED = """program leaf(c : Real) : Once -> Once
    let w <- sample Normal(loc=c, scale=2.0)
    return w

"""


def test_a_nested_program_runs_at_each_run() -> None:
    _agree(
        NESTED
        + ONE
        + "    let v <- program leaf(u)\n    return v\n"
        + _caller("one(m)"),
        {"r$u": U, "r": Y},
        sum(_normal(u, M) + _normal(y, u, 2.0) for u, y in zip(U, Y)),
    )


def test_a_nested_plate_goes_inside_the_outer_one() -> None:
    _agree(
        NESTED
        + ONE
        + "    let v : Two <- program leaf(u)\n    return v\n"
        + _caller("one(m)", "Draws * Two"),
        {"r$u": U, "r": V},
        sum(
            _normal(u, M) + sum(_normal(v, u, 2.0) for v in row) for u, row in zip(U, V)
        ),
        native=False,
    )


def test_a_static_size_is_the_drawn_programs_own() -> None:
    _agree(
        "program one[n : Nat](k : Real) : Once -> n\n"
        "    let v : n <- sample Normal(loc=k, scale=1.0)\n    return v\n"
        + _caller("one[2](m)", "Draws * Two"),
        {"r": V},
        sum(_normal(v, M) for row in V for v in row),
    )


def test_a_plate_over_a_static_size_of_the_drawing_program() -> None:
    _agree(
        ONE
        + "    return u\n\n"
        + "program group[n : Nat](k : Real) : Once -> n\n"
        + "    let g : n <- program one(k)\n    return g\n"
        + "\nexport program many(m : Real) : Draws -> Draws\n"
        + "    let r <- program group[3](m)\n    return r\n",
        {"r": U},
        sum(_normal(u, M) for u in U),
    )


def test_a_nested_traversal_reads_the_static_run_count() -> None:
    source = (
        "define twice(x : Real) : Real !{} =\n    return 2.0 * x\n\n"
        + ONE
        + "    let c <- twice(u)\n    return c\n\n"
        + "program group[n : Nat](k : Real) : Once -> n\n"
        + "    let g : n <- program one(k)\n    return g\n\n"
        + "export program many(m : Real) : Draws -> Draws\n"
        + "    let r <- program group[3](m)\n    return r\n"
    )
    result = loads(HEAD + source).run(
        "many", data={"m": M}, sites={"r$u": tuple(U)}, seed=0
    )
    assert result.value.tolist() == pytest.approx([2 * u for u in U])


def test_a_plate_over_named_values() -> None:
    _agree(
        ONE + "    return u\n" + _caller("one(m)", "Side", "Side"),
        {"r": U},
        sum(_normal(u, M) for u in U),
        native=False,
    )


def test_two_draws_of_one_plate_are_separate_sites() -> None:
    source = (
        ONE
        + "    return u\n"
        + "\nexport program many(m : Real) : Draws -> Draws\n"
        + "    let r : Draws <- program one(m)\n"
        + "    let s : Draws <- program one(m)\n    return s\n"
    )
    _agree(source, {"r": U, "s": Y}, sum(_normal(x, M) for x in (*U, *Y)))


MARGINAL = (
    ONE
    + "    marginalize z : Two <- Categorical(probs=[0.5, 0.5])\n"
    + "        observe y <- Normal(loc=u, scale=1.0)\n    return u\n"
)
COMPONENT = (
    "program one(k : Real) : Once -> Two\n"
    "    let w <- sample Dirichlet(concentration=[1.0, 2.0])\n    return w\n"
)


EFFECTFUL = (
    "instance random : Random\n"
    "define noisy(x : Real) : Real !{random} =\n"
    '    let y <- perform random.sample[Real](site("noise"), Normal(loc=x, scale=1.0))\n'
    "    return y\n\n" + ONE + "    let z <- noisy(u)\n    return z\n"
)


@pytest.mark.parametrize(
    ("source", "site", "line"),
    [
        (MARGINAL, "z", "marginalize z"),
        (COMPONENT, "w", "let w"),
        (EFFECTFUL, "z", "let z"),
    ],
    ids=["marginalized", "unnamed-event", "effectful-call"],
)
def test_a_site_that_takes_no_axis_is_refused_where_it_is_written(
    source: str, site: str, line: str
) -> None:
    text = HEAD + source + _caller("one(m)")
    with pytest.raises(CompileError, match=f"{site!r} cannot take one") as error:
        loads(text)
    lines = text.splitlines()
    (expected,) = (n for n, row in enumerate(lines, 1) if row.strip().startswith(line))
    assert (error.value.line, error.value.col) == (expected, 4)


@pytest.mark.parametrize("over", ["Two", "[Two]"])
def test_a_family_over_one_axis_under_a_plate_is_compiled(over: str) -> None:
    _agree(
        "export program many(m : Real) : Draws -> Draws * Two\n"
        f"    let r : Draws <- sample Normal(loc=m, scale=1.0) [over={over}]\n"
        "    return r\n",
        {"r": V},
        sum(_normal(v, M) for row in V for v in row),
    )
