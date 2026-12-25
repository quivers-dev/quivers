"""Nested ``marginalize`` blocks under an enclosing block without ``over``.

An inner block nested in an ungrouped block adds its marginal, one log
weight, to the enclosing block's weight, whether the inner block is itself
ungrouped or grouped over a plate. Each run is checked against the
closed-form sum over both latents, on the reference machine and in compiled
steps.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

import pytest
import torch

from quivers.continuous.program_steps import Observe, Score, reads_of
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.inference import trace

_HANDLER = """\
handler weigh[A : Type] for Score : A -> A * Real with (total : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return (x, total)
    add(w : LogWeight) resumes 1 =>
        resume() with (total + weight_value(w))
"""

_UNGROUPED = f"""\
object Trial : FinSet 1
object Pair : FinSet 4

{_HANDLER}
object Flags : Bool

program joint(first : Real[Fin 4], second : Real[Fin 4], value : Real[Fin 4], outcome : Bool) : Trial -> Flags
    marginalize a : Pair <- Categorical(probs=first)
        marginalize b : Pair <- Categorical(probs=second)
            let above = select(value[a] + value[b] > 1.0, 1.0, 0.0)
            observe outcome <- Bernoulli(probs=above)
    return outcome

define weighed() : Bool * Real !{{}} =
    handle score with weigh[Bool](0.0) in
        joint([0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25], [0.0, 0.4, 0.6, 1.2], true)

define total() : Real !{{}} =
    let run <- weighed()
    return run[1]
"""

_GROUPED = f"""\
object Row : FinSet 5
object G : FinSet 2
object K1 : FinSet 2
object K2 : FinSet 3

{_HANDLER}
object Values : Real 1

program joint(first : Real[Fin 2], second : Real[Fin 3], shift : Real[Fin 2], level : Real[Fin 3], ys : Real[Fin 5], group_idx : Int[Fin 5]) : Row -> Values
    marginalize a : K1 <- Categorical(probs=first)
        marginalize b : K2 <- Categorical(probs=second)INNER
            let m = shift[a] + level[b]
            observe ys : Row <- Normal(loc=m, scale=1.0) [via=group_idx]
    return ys

define weighed() : Real[Fin 5] * Real !{{}} =
    handle score with weigh[Real[Fin 5]](0.0) in
        joint([0.3, 0.7], [0.2, 0.3, 0.5], [-0.5, 0.75], [0.0, 0.3, -1.1], [0.4, -0.2, 1.3, 0.9, -0.7], [0, 1, 1, 0, 1])

define total() : Real !{{}} =
    let run <- weighed()
    return run[1]
"""

_FIRST = (0.3, 0.7)
_SECOND = (0.2, 0.3, 0.5)
_SHIFT = (-0.5, 0.75)
_LEVEL = (0.0, 0.3, -1.1)
_YS = (0.4, -0.2, 1.3, 0.9, -0.7)
_GROUPS = (0, 1, 1, 0, 1)


def _total(source: str) -> float:
    """Run a module's ``total`` and return its value.

    Parameters
    ----------
    source : str
        The module's source.

    Returns
    -------
    float
        The accumulated log weight.
    """
    value = loads(source).run("total").value
    assert isinstance(value, torch.Tensor) and value.dtype == torch.float64
    return value.item()


def _normal(y: float, mean: float) -> float:
    """Return the unit-scale normal log density.

    Parameters
    ----------
    y : float
        The observation.
    mean : float
        The location.

    Returns
    -------
    float
        ``log N(y; mean, 1)``.
    """
    return -0.5 * (y - mean) ** 2 - 0.5 * math.log(2.0 * math.pi)


def test_an_ungrouped_block_nested_in_an_ungrouped_block_sums_both_latents() -> None:
    """The inner marginal joins the outer block's weight as one log weight."""
    first = (0.1, 0.2, 0.3, 0.4)
    value = (0.0, 0.4, 0.6, 1.2)
    mass = sum(
        first[a] * 0.25 for a in range(4) for b in range(4) if value[a] + value[b] > 1.0
    )
    assert mass == pytest.approx(0.625, abs=1e-15)
    assert _total(_UNGROUPED) == pytest.approx(math.log(mass), abs=1e-12)


def test_a_grouped_block_nested_in_an_ungrouped_block_sums_its_groups() -> None:
    """The inner block's per-group marginals sum into the outer log weight."""
    per_outer = []
    for a, weight in enumerate(_FIRST):
        groups = 0.0
        for group in (0, 1):
            rows = [y for y, g in zip(_YS, _GROUPS, strict=True) if g == group]
            groups += torch.logsumexp(
                torch.tensor(
                    [
                        math.log(_SECOND[b])
                        + sum(_normal(y, _SHIFT[a] + _LEVEL[b]) for y in rows)
                        for b in range(3)
                    ],
                    dtype=torch.float64,
                ),
                0,
            ).item()
        per_outer.append(math.log(weight) + groups)
    expected = torch.logsumexp(torch.tensor(per_outer, dtype=torch.float64), 0)
    observed = _total(_GROUPED.replace("INNER", " [over=G]"))
    assert observed == pytest.approx(expected.item(), abs=1e-12)


def test_an_ungrouped_block_nested_in_a_grouped_block_is_refused() -> None:
    """A block grouped over a plate takes only grouped inner blocks."""
    source = _GROUPED.replace(
        "Categorical(probs=first)", "Categorical(probs=first) [over=G]"
    ).replace("INNER", "")
    with pytest.raises(QiecDiagnosticError, match="must be grouped itself"):
        loads(source)


# ---------------------------------------------------------------------------
# Compiled steps

_DATA = {
    "u": torch.tensor([0.3, 0.7], dtype=torch.float64),
    "v": torch.tensor([0.2, 0.8], dtype=torch.float64),
    "m": torch.tensor([1.0, 2.0], dtype=torch.float64),
    "n": torch.tensor([0.5, -1.0], dtype=torch.float64),
    "rows": torch.tensor([[0.1, 0.9], [0.6, 0.4]], dtype=torch.float64),
}
_Y = torch.tensor([3.0], dtype=torch.float64)


def _nested(body: str, plate: str = "") -> MonadicProgram:
    """Compile a program whose body is one marginalize block.

    Parameters
    ----------
    body : str
        The block, indented as a program's steps.
    plate : str
        A declaration the body needs besides the latents' object.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    program = loads(
        "object R : Real 1\nobject K : FinSet 2\n"
        f"{plate}\n"
        "program p(u : Real[Fin 2], v : Real[Fin 2], m : Real[Fin 2], "
        "n : Real[Fin 2], rows : Real[Fin 2, Fin 2]) : R -> R\n"
        f"{body}    return y\n\nexport p\n"
    ).morphism
    assert isinstance(program, MonadicProgram)
    return program


def _two_blocks(lets: str, prior: str, mean: str, reduction: str = "") -> str:
    """Write one ungrouped block nested in another.

    Parameters
    ----------
    lets : str
        The outer body's lets, one per line.
    prior : str
        The inner prior's argument.
    mean : str
        The observation's location.
    reduction : str
        The outer block's option block.

    Returns
    -------
    str
        The block.
    """
    written = "".join(f"        {line}\n" for line in lets.splitlines())
    return (
        f"    marginalize a : K <- Categorical(probs=u){reduction}\n{written}"
        f"        marginalize z : K <- Categorical({prior})\n"
        f"            let mean = {mean}\n"
        "            observe y <- Normal(loc=mean, scale=1.0)\n"
    )


def _joint(program: MonadicProgram, data: dict[str, torch.Tensor]) -> torch.Tensor:
    """Score the observation under the data.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    data : dict[str, torch.Tensor]
        Its parameters.

    Returns
    -------
    torch.Tensor
        The log joint.
    """
    return program.log_joint(
        torch.zeros(1, 1, dtype=torch.float64), {**data, "y": _Y}
    ).sum()


type _Of = Callable[[int], torch.Tensor]
type _Mean = Callable[[int, int], torch.Tensor]


@pytest.mark.parametrize(
    ("lets", "prior", "mean", "inner", "location"),
    [
        (
            "",
            "probs=v",
            "m[a] + n[z]",
            lambda a: _DATA["v"],
            lambda a, z: _DATA["m"][a] + _DATA["n"][z],
        ),
        (
            "let shift = m[a]",
            "probs=v",
            "shift + n[z]",
            lambda a: _DATA["v"],
            lambda a, z: _DATA["m"][a] + _DATA["n"][z],
        ),
        (
            "let row = rows[a]",
            "probs=row",
            "n[z]",
            lambda a: _DATA["rows"][a],
            lambda a, z: _DATA["n"][z],
        ),
        (
            "",
            "probs=rows[a]",
            "m[a] * n[z]",
            lambda a: _DATA["rows"][a],
            lambda a, z: _DATA["m"][a] * _DATA["n"][z],
        ),
        (
            "",
            "probs=v",
            "n[z]",
            lambda a: _DATA["v"],
            lambda a, z: _DATA["n"][z],
        ),
    ],
    ids=["body", "let", "prior-let", "prior-index", "independent"],
)
def test_compiled_nested_blocks_sum_every_pair_of_latents(
    lets: str, prior: str, mean: str, inner: _Of, location: _Mean
) -> None:
    """The inner block runs at each value the outer latent takes.

    Parameters
    ----------
    lets : str
        The outer body's lets.
    prior : str
        The inner prior's argument.
    mean : str
        The observation's location.
    inner : Callable[[int], torch.Tensor]
        The inner prior at an outer value.
    location : Callable[[int, int], torch.Tensor]
        The location at a pair of values.
    """
    program = _nested(_two_blocks(lets, prior, mean))
    mass = sum(
        float(_DATA["u"][a] * inner(a)[z])
        * math.exp(_normal(float(_Y), float(location(a, z))))
        for a, z in itertools.product(range(2), range(2))
    )
    assert _joint(program, _DATA).item() == pytest.approx(math.log(mass), abs=1e-6)


def test_compiled_nested_blocks_differentiate_both_priors() -> None:
    """Each prior's gradient is the finite difference of the enumerated sum."""
    program = _nested(_two_blocks("let row = rows[a]", "probs=row", "m[a] + n[z]"))
    leaves = {name: value.clone().requires_grad_() for name, value in _DATA.items()}
    found = torch.autograd.grad(_joint(program, leaves), (leaves["m"], leaves["n"]))
    pairs = [(a, z) for a in range(2) for z in range(2)]
    masses = [
        float(_DATA["u"][a] * _DATA["rows"][a, z])
        * math.exp(_normal(3.0, float(_DATA["m"][a] + _DATA["n"][z])))
        for a, z in pairs
    ]
    for position, gradient in enumerate(found):
        for value in range(2):
            expected = sum(
                mass * (3.0 - float(_DATA["m"][pair[0]] + _DATA["n"][pair[1]]))
                for mass, pair in zip(masses, pairs, strict=True)
                if pair[position] == value
            ) / sum(masses)
            assert gradient[value].item() == pytest.approx(expected, abs=1e-6)


def test_three_compiled_blocks_nest() -> None:
    """The innermost body reads the latents of both blocks around it."""
    program = _nested(
        "    marginalize a : K <- Categorical(probs=u)\n"
        "        marginalize b : K <- Categorical(probs=rows[a])\n"
        "            let row = rows[b]\n"
        "            marginalize c : K <- Categorical(probs=row)\n"
        "                let mean = m[a] + n[b] * m[c]\n"
        "                observe y <- Normal(loc=mean, scale=1.0)\n"
    )
    u, m, n, rows = (_DATA[name] for name in ("u", "m", "n", "rows"))
    mass = sum(
        float(u[a] * rows[a, b] * rows[b, c])
        * math.exp(_normal(3.0, float(m[a] + n[b] * m[c])))
        for a, b, c in itertools.product(range(2), repeat=3)
    )
    assert _joint(program, _DATA).item() == pytest.approx(math.log(mass), abs=1e-6)


def test_a_block_that_adds_its_atoms_counts_an_independent_block_at_each() -> None:
    """Only a sum of densities has an independent inner block as a factor."""
    program = _nested(_two_blocks("", "probs=v", "n[z]", " [reduction=sum]"))
    v, n = _DATA["v"], _DATA["n"]
    inner = math.log(
        sum(float(v[z]) * math.exp(_normal(3.0, float(n[z]))) for z in range(2))
    )
    expected = math.log(0.3) + math.log(0.7) + 2 * inner
    assert _joint(program, _DATA).item() == pytest.approx(expected, abs=1e-6)


def test_the_score_of_nested_blocks_declares_what_it_reads_and_covers() -> None:
    """One score reads the data alone and holds the nested response's rows."""
    program = _nested(_two_blocks("let row = rows[a]", "probs=row", "m[a] + n[z]"))
    (score,) = (step for step in program.steps if isinstance(step, Score))
    reads = reads_of(score.score)
    assert reads is not None
    assert reads - {"_x_input"} == {"u", "rows", "m", "n", "y"}
    assert score.units is not None
    (rows,) = score.units.rows
    assert rows.response == "y"
    assert rows.units({"y": _Y}).tolist() == [0]


def _response(program: MonadicProgram) -> Observe:
    """Find the observation of `y`.

    Parameters
    ----------
    program : MonadicProgram
        The program.

    Returns
    -------
    Observe
        The step, which holds the response's law.
    """
    (step,) = (
        item
        for item in program.steps
        if isinstance(item, Observe) and item.names == ("y",)
    )
    assert step.law is not None
    return step


def test_the_response_of_nested_blocks_has_the_mixture_over_every_pair() -> None:
    """The response's law sums out the latents of both blocks."""
    program = _nested(_two_blocks("let row = rows[a]", "probs=row", "m[a] + n[z]"))
    law = _response(program).law
    assert law is not None
    density = law.marginal(dict(_DATA)).log_prob(_Y)
    assert density.sum().item() == pytest.approx(
        _joint(program, _DATA).item(), abs=1e-6
    )


def _drawn(program: MonadicProgram) -> float:
    """Run the program without the observation.

    Parameters
    ----------
    program : MonadicProgram
        The program.

    Returns
    -------
    float
        The response the run drew.
    """
    recorded = trace(
        program,
        torch.zeros(1, 1, dtype=torch.float64),
        observations=dict(_DATA),
    )
    value = recorded.sites["y"].value
    assert isinstance(value, torch.Tensor)
    return value.item()


def test_a_run_draws_the_inner_latent_at_the_outer_value_it_drew() -> None:
    """A drawn response falls near the location of one pair, at its mass."""
    program = _nested(
        _two_blocks(
            "let row = rows[a]",
            "probs=row",
            "10.0 * real(int(a)) + 100.0 * real(int(z))",
        ).replace("scale=1.0", "scale=0.001")
    )
    torch.manual_seed(20)
    runs = 2000
    counts: dict[int, int] = {}
    for _ in range(runs):
        drawn = _drawn(program)
        counts[round(drawn)] = counts.get(round(drawn), 0) + 1
    assert set(counts) <= {0, 10, 100, 110}
    for a, z in itertools.product(range(2), range(2)):
        mass = float(_DATA["u"][a] * _DATA["rows"][a, z])
        error = math.sqrt(mass * (1 - mass) / runs)
        frequency = counts.get(10 * a + 100 * z, 0) / runs
        assert abs(frequency - mass) <= 5 * error


def test_an_indexed_block_around_a_block_that_reads_it_is_refused() -> None:
    """One latent per element cannot share an inner block with one latent."""
    with pytest.raises(QiecDiagnosticError, match="must be grouped itself"):
        _nested(
            "    marginalize a : Item <- Bernoulli(probs=0.3)\n"
            "        marginalize z : K <- Categorical(probs=v)\n"
            "            let mean = real(a) + n[z]\n"
            "            observe y <- Normal(loc=mean, scale=1.0)\n",
            "object Item : FinSet 3\n",
        )
