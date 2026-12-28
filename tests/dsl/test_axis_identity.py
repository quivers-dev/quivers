"""A parameter of a draw is read along the draw's axes of its own objects.

Every expected density is computed here from torch's distributions, by placing
each axis of the parameter at the draw's axis over the same object.
"""

from __future__ import annotations

import itertools
import math

import pytest
import torch
from torch.distributions import MultivariateNormal, Normal

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.program import Program
from quivers.qiec._axis_alignment import lay_out, axis_alignment
from quivers.qiec.canonical import tensor_type
from quivers.qiec.terms import Local, TensorValue, Var
from quivers.qiec.types import NAT, REAL, IndexLiteral

_DTYPE = torch.float64
type _Nested = float | tuple["_Nested", ...]

_TIED = {"N": 2, "B": 3, "C": 2}
_APART = {"N": 2, "B": 3, "C": 4}

_SITES = (
    ("y : N", "[over=[B, C]]", "NBC"),
    ("y : N", "[over=C]", "NC"),
    ("y", "[over=[N, C]]", "NC"),
    ("y", "[over=[N, B, C]]", "NBC"),
    ("y : N", "[over=C, iid_over=B]", "NBC"),
    ("y : N", "", "N"),
)
"""Each form of a draw over several axes, with the axes of its value."""

_SOURCES = ("input", "let", "draw")


def _nested(value: torch.Tensor) -> _Nested:
    """A tensor as the nested tuples a run takes.

    Parameters
    ----------
    value : torch.Tensor
        The tensor.

    Returns
    -------
    _Nested
        Its entries.
    """
    if value.ndim == 0:
        return float(value)
    return tuple(_nested(item) for item in value)


def _header(sizes: dict[str, int]) -> str:
    """The object declarations every program here shares.

    Parameters
    ----------
    sizes : dict[str, int]
        The size of each object.

    Returns
    -------
    str
        The declarations.
    """
    objects = "".join(f"object {name} : FinSet {n}\n" for name, n in sizes.items())
    return f"{objects}object T : FinSet 1\nobject R : Real 1\n"


def _type(axes: str) -> str:
    """A tensor type over some objects.

    Parameters
    ----------
    axes : str
        The objects, one letter each.

    Returns
    -------
    str
        The type.
    """
    return f"Real[{', '.join(f'Fin {axis}' for axis in axes)}]"


def _placed(value: torch.Tensor, own: str, site: str) -> torch.Tensor:
    """A parameter broadcast to a draw's axes by the objects of both.

    Parameters
    ----------
    value : torch.Tensor
        The parameter.
    own : str
        The object of each of its axes.
    site : str
        The object of each of the draw's.

    Returns
    -------
    torch.Tensor
        The parameter with one axis per axis of the draw.
    """
    order = [own.index(axis) for axis in site if axis in own]
    shape = [value.shape[own.index(axis)] if axis in own else 1 for axis in site]
    return value.permute(order).reshape(shape)


def _scores(
    program: Program,
    data: dict[str, torch.Tensor],
    sites: dict[str, torch.Tensor],
) -> tuple[float, float]:
    """The log joint density of both executors.

    Parameters
    ----------
    program : Program
        The program, named ``p``.
    data : dict[str, torch.Tensor]
        Its inputs and observations.
    sites : dict[str, torch.Tensor]
        The values its draws take.

    Returns
    -------
    tuple[float, float]
        The compiled program's and the reference machine's.
    """
    compiled = program.morphism.log_joint(
        torch.zeros(1, 1, dtype=_DTYPE), {**data, **sites}
    )
    machine = program.run(
        "p",
        data={name: _nested(value) for name, value in data.items()},
        sites={name: _nested(value) for name, value in sites.items()},
        seed=0,
    )
    return float(compiled.sum()), float(machine.log_joint)


def _site_cases() -> list[tuple[str, str, str, str]]:
    """Each draw with each choice and order of at most two of its axes.

    Returns
    -------
    list[tuple[str, str, str, str]]
        The binding, the clause, the draw's axes and the parameter's.
    """
    return [
        (binding, clause, site, own)
        for binding, clause, site in _SITES
        for own in ("N", "C", "NC", "CN")
        if set(own) <= set(site)
    ]


@pytest.mark.parametrize("sizes", [_TIED, _APART], ids=["tied", "apart"])
@pytest.mark.parametrize("source", _SOURCES)
@pytest.mark.parametrize("observed", [True, False], ids=["observe", "sample"])
@pytest.mark.parametrize(("binding", "clause", "site", "own"), _site_cases())
def test_a_parameter_is_read_along_the_axes_of_its_objects(
    binding: str,
    clause: str,
    site: str,
    own: str,
    observed: bool,
    source: str,
    sizes: dict[str, int],
) -> None:
    """Both executors agree with the density written out, at any sizes."""
    generator = torch.Generator().manual_seed(1)
    u, y = (
        torch.randn([sizes[a] for a in axes], dtype=_DTYPE, generator=generator)
        for axes in (own, site)
    )
    header, steps, name = f"export program p(u : {_type(own)}) : T -> R\n", "", "u"
    if source == "let":
        steps, name = "    let m = u * 1.0\n", "m"
    elif source == "draw":
        header = "export program p : T -> R\n"
        where = f" : {own}" if len(own) == 1 else ""
        over = "" if len(own) == 1 else f" [over=[{', '.join(own)}]]"
        steps = f"    let u{where} <- sample Normal(loc=0.0, scale=1.0){over}\n"
    draw = f"observe {binding} <-" if observed else f"let {binding} <- sample"
    program = loads(
        f"{_header(sizes)}{header}{steps}"
        f"    {f'{draw} Normal(loc={name}, scale=0.5) {clause}'.rstrip()}\n"
        "    let r = sum(y)\n    return r\n"
    )
    expected = Normal(_placed(u, own, site), 0.5).log_prob(y).sum()
    if source == "draw":
        expected = expected + Normal(0.0, 1.0).log_prob(u).sum()
    data: dict[str, torch.Tensor] = {}
    sites: dict[str, torch.Tensor] = {}
    (sites if source == "draw" else data)["u"] = u
    (data if observed else sites)["y"] = y
    assert _scores(program, data, sites) == pytest.approx(
        (float(expected), float(expected)), abs=1e-9
    )


@pytest.mark.parametrize("sizes", [_TIED, _APART], ids=["tied", "apart"])
@pytest.mark.parametrize(
    ("loc", "scale"), [("N", "C"), ("C", "N"), ("CN", "B"), ("BN", "C"), ("CB", "NC")]
)
def test_each_parameter_has_its_own_axes(
    loc: str, scale: str, sizes: dict[str, int]
) -> None:
    """Two parameters of one draw are placed each by its own objects."""
    generator = torch.Generator().manual_seed(2)
    u, s, y = (
        torch.randn([sizes[a] for a in axes], dtype=_DTYPE, generator=generator)
        for axes in (loc, scale, "NBC")
    )
    program = loads(
        f"{_header(sizes)}export program p(u : {_type(loc)}, s : {_type(scale)}) "
        ": T -> R\n"
        "    observe y : N <- Normal(loc=u, scale=exp(s)) [over=[B, C]]\n"
        "    let r = sum(y)\n    return r\n"
    )
    law = Normal(_placed(u, loc, "NBC"), _placed(s, scale, "NBC").exp())
    expected = float(law.log_prob(y).sum())
    assert _scores(program, {"u": u, "s": s, "y": y}, {}) == pytest.approx(
        (expected, expected), abs=1e-9
    )


@pytest.mark.parametrize("sizes", [_TIED, _APART], ids=["tied", "apart"])
@pytest.mark.parametrize("own", ["N", "B", "NB", "BN"])
def test_a_vector_law_reads_each_vector_by_the_objects_of_its_rows(
    own: str, sizes: dict[str, int]
) -> None:
    """The axes before a parameter's own are placed, and its own kept."""
    generator = torch.Generator().manual_seed(4)
    u, y = (
        torch.randn([sizes[a] for a in axes], dtype=_DTYPE, generator=generator)
        for axes in (f"{own}C", "NBC")
    )
    covariance = torch.eye(sizes["C"], dtype=_DTYPE) * 0.5
    program = loads(
        f"{_header(sizes)}export program p(u : {_type(own + 'C')}, "
        f"k : {_type('CC')}) : T -> R\n"
        "    observe y : N <- MultivariateNormal(loc=u, covariance_matrix=k) "
        "[over=[B, C]]\n"
        "    let r = sum(y)\n    return r\n"
    )
    law = MultivariateNormal(_placed(u, f"{own}C", "NBC"), covariance)
    expected = float(law.log_prob(y).sum())
    assert _scores(program, {"u": u, "k": covariance, "y": y}, {}) == pytest.approx(
        (expected, expected), abs=1e-9
    )


@pytest.mark.parametrize("sizes", [_TIED, _APART], ids=["tied", "apart"])
@pytest.mark.parametrize("own", ["B", "NB"])
def test_independent_takes_the_axes_its_clause_names(
    own: str, sizes: dict[str, int]
) -> None:
    """The base's reinterpreted axis is the clause's, and the other the plate's."""
    generator = torch.Generator().manual_seed(5)
    u, y = (
        torch.randn([sizes[a] for a in axes], dtype=_DTYPE, generator=generator)
        for axes in (own, "NB")
    )
    program = loads(
        f"{_header(sizes)}export program p(u : {_type(own)}) : T -> R\n"
        "    observe y : N <- Independent(base=Normal(loc=u, scale=0.5), "
        "reinterpreted_batch_ndims=1) [over=B]\n"
        "    let r = sum(y)\n    return r\n"
    )
    expected = float(Normal(_placed(u, own, "NB"), 0.5).log_prob(y).sum())
    assert _scores(program, {"u": u, "y": y}, {}) == pytest.approx(
        (expected, expected), abs=1e-9
    )


@pytest.mark.parametrize("sizes", [_TIED, _APART], ids=["tied", "apart"])
@pytest.mark.parametrize("written", ["s", "s * 1.0"], ids=["name", "computed"])
@pytest.mark.parametrize(
    ("count", "own"),
    [(1, "B"), (1, "C"), (1, "NB"), (1, "NC"), (1, "NBC"), (2, "B"), (2, "C")],
)
def test_a_nested_law_reads_each_parameter_by_the_objects_of_its_base(
    count: int, own: str, written: str, sizes: dict[str, int]
) -> None:
    """The base's axes are those of its widest parameter, and others are placed."""
    generator = torch.Generator().manual_seed(7)
    u, s, y = (
        torch.randn([sizes[a] for a in axes], dtype=_DTYPE, generator=generator)
        for axes in ("NBC", own, "NBC")
    )
    program = loads(
        f"{_header(sizes)}export program p(u : {_type('NBC')}, s : {_type(own)}) "
        ": T -> R\n"
        f"    observe y : N <- Independent(base=Normal(loc=u, scale={written}), "
        f"reinterpreted_batch_ndims={count})\n"
        "    let r = sum(y)\n    return r\n"
    )
    law = Normal(u, _placed(s.exp(), own, "NBC"))
    expected = float(law.log_prob(y).sum())
    assert _scores(program, {"u": u, "s": s.exp(), "y": y}, {}) == pytest.approx(
        (expected, expected), abs=1e-9
    )


def test_a_written_normalize_reads_a_computed_parameter_as_an_unwritten_one() -> None:
    """The measure a draw normalizes is the same one with ``Normalize`` written."""
    generator = torch.Generator().manual_seed(8)
    u, s, y = (
        torch.randn([_APART[a] for a in axes], dtype=_DTYPE, generator=generator)
        for axes in ("BC", "B", "BC")
    )
    program = loads(
        f"{_header(_APART)}export program p(u : {_type('BC')}, s : {_type('B')}) "
        ": T -> R\n"
        "    observe y <- Normalize(base=Independent(base=Normal(loc=u, "
        "scale=exp(s)), reinterpreted_batch_ndims=2))\n"
        "    let r = sum(y)\n    return r\n"
    )
    expected = float(Normal(u, _placed(s.exp(), "B", "BC")).log_prob(y).sum())
    assert _scores(program, {"u": u, "s": s, "y": y}, {}) == pytest.approx(
        (expected, expected), abs=1e-9
    )


@pytest.mark.parametrize("sizes", [_TIED, _APART], ids=["tied", "apart"])
@pytest.mark.parametrize("own", ["N", "CB"])
def test_a_nested_law_refuses_axes_its_base_does_not_have(
    own: str, sizes: dict[str, int]
) -> None:
    """A parameter over no axis of the base, or over them reversed, is refused."""
    message = _refusal(
        f"u : {_type('NBC')}, s : {_type(own)}",
        "observe y : N <- Independent(base=Normal(loc=u, scale=s), "
        "reinterpreted_batch_ndims=2)",
        sizes=sizes,
    )
    assert "[qiec-" in message


@pytest.mark.parametrize(
    ("universe", "arguments"),
    [("FinSet", "N, C"), ("Nat", "N, C"), ("Nat", "2, 2"), ("Nat", "2, 3")],
)
@pytest.mark.parametrize("written", ["u", "u * 1.0"], ids=["name", "computed"])
@pytest.mark.parametrize("caller", ["own", "T2"])
@pytest.mark.parametrize("own", ["P", "Q"])
def test_a_drawn_programs_parameter_is_over_the_object_the_draw_gives_it(
    own: str, caller: str, written: str, arguments: str, universe: str
) -> None:
    """The argument for a parameter is over the parameter's object in the body."""
    given = dict(zip("PQ", arguments.split(", "), strict=True))
    rows, columns = (int(item) if item.isdigit() else 2 for item in given.values())
    size = rows if own == "P" else columns
    generator = torch.Generator().manual_seed(9)
    u = torch.randn(size, dtype=_DTYPE, generator=generator)
    y = torch.randn((rows, columns), dtype=_DTYPE, generator=generator)
    program = loads(
        f"{_header(_TIED)}object T2 : FinSet {size}\n\n"
        f"program inner[P : {universe}, Q : {universe}]"
        f"(u : Real[Fin {own}], y : Real[Fin P, Fin Q]) : T -> R\n"
        "    observe y : P <- Normal(loc=u, scale=0.5) [over=Q]\n"
        "    let r = sum(y)\n    return r\n\n"
        f"export program p(u : Real[Fin {given[own] if caller == 'own' else caller}], "
        f"y : Real[Fin {given['P']}, Fin {given['Q']}]) : T -> R\n"
        f"    let r <- program inner[{arguments}]({written}, y)\n    return r\n"
    )
    placed = u[:, None] if own == "P" else u
    expected = float(Normal(placed, 0.5).log_prob(y).sum())
    assert _scores(program, {"u": u, "y": y}, {}) == pytest.approx(
        (expected, expected), abs=1e-9
    )


def _refusal(signature: str, *steps: str, sizes: dict[str, int] | None = None) -> str:
    """The message a program is refused with.

    Parameters
    ----------
    signature : str
        The program's inputs.
    *steps : str
        Its steps.
    sizes : dict[str, int] or None
        The size of each object; two of them equal when absent.

    Returns
    -------
    str
        The diagnostic.
    """
    body = "".join(f"    {step}\n" for step in steps)
    with pytest.raises(QiecDiagnosticError) as failure:
        loads(
            f"{_header(sizes or _TIED)}export program p({signature}) : T -> R\n"
            f"{body}    let r = sum(y)\n    return r\n"
        )
    return str(failure.value)


_JOIN = "u : Real[Fin N], e : Real[Fin C]"


@pytest.mark.parametrize(
    "steps",
    [
        ("observe y : N <- Normal(loc=u + e, scale=0.5)",),
        ("let m = u * e", "observe y : N <- Normal(loc=m, scale=0.5)"),
        ("let m = exp(u - e)", "observe y : N <- Normal(loc=m, scale=0.5)"),
        ("observe y : N <- Normal(loc=u, scale=exp(u) / exp(e))",),
    ],
    ids=["argument", "let", "inside a call", "second argument"],
)
def test_joining_two_objects_is_refused(steps: tuple[str, ...]) -> None:
    """Two objects of one size are two objects, and the refusal names both."""
    message = _refusal(_JOIN, *steps)
    assert "[qiec-axis]" in message
    assert "'N'" in message and "'C'" in message
    assert "reindex_axis[Fin N](...)" in message


def test_the_refusal_names_a_route_that_loads() -> None:
    """``reindex_axis`` reads one object's axis over the other's."""
    generator = torch.Generator().manual_seed(6)
    u, e, y = (torch.randn(2, dtype=_DTYPE, generator=generator) for _ in range(3))
    program = loads(
        f"{_header(_TIED)}export program p({_JOIN}) : T -> R\n"
        "    let f = reindex_axis[Fin N](e)\n"
        "    observe y : N <- Normal(loc=u + f, scale=0.5) [over=C]\n"
        "    let r = sum(y)\n    return r\n"
    )
    table = torch.stack((y, y + 1.0), dim=1)
    expected = float(Normal((u + e)[:, None], 0.5).log_prob(table).sum())
    assert _scores(program, {"u": u, "e": e, "y": table}, {}) == pytest.approx(
        (expected, expected), abs=1e-9
    )


@pytest.mark.parametrize("sizes", [_TIED, _APART], ids=["tied", "apart"])
@pytest.mark.parametrize(
    ("signature", "step"),
    [
        ("u : Real[Fin C]", "observe y : N <- Normal(loc=u, scale=0.5)"),
        ("u : Real[Fin C]", "observe y : N <- Normal(loc=u, scale=0.5) [over=B]"),
        (
            "u : Real[Fin C]",
            "observe y : N <- Independent(base=Normal(loc=u, scale=0.5), "
            "reinterpreted_batch_ndims=1) [over=B]",
        ),
        (
            "u : Real[Fin N], s : Real[Fin C]",
            "observe y <- Normal(loc=u, scale=exp(s))",
        ),
        (
            "u : Real[Fin C], k : Real[Fin N, Fin N]",
            "observe y <- MultivariateNormal(loc=u, covariance_matrix=k) [over=N]",
        ),
    ],
    ids=["annotation", "clause", "independent", "no clause", "own axis"],
)
def test_an_axis_the_draw_does_not_name_is_refused(
    signature: str, step: str, sizes: dict[str, int]
) -> None:
    """The refusal is the same reading at equal sizes and at others."""
    assert "[qiec-" in _refusal(signature, step, sizes=sizes)


_LAWS = {
    "table": (
        "",
        "    let law = for i : Fin {own}. Normal(loc=u[i], scale=0.5)\n",
        "law",
    ),
    "call": (
        "define unit(m : Real) : Sampleable[Real] !{} =\n"
        "    return Normal(loc=m, scale=0.5)\n",
        "",
        "unit(u)",
    ),
}
"""A step's law as a tensor of laws, and as a call at each batch coordinate."""


def _law_program(form: str, own: str) -> str:
    """A step over ``N`` whose law is one per element of an object.

    Parameters
    ----------
    form : str
        The form of the law, a key of ``_LAWS``.
    own : str
        The object.

    Returns
    -------
    str
        The program's source.
    """
    computation, binding, law = _LAWS[form]
    return (
        f"{_header(_TIED)}{computation}"
        f"export program p(u : Real[Fin {own}]) : T -> R\n"
        f"{binding.format(own=own)}"
        f"    observe y : N <- {law}\n"
        "    let r = sum(y)\n    return r\n"
    )


@pytest.mark.parametrize("form", _LAWS)
def test_a_law_for_each_element_is_read_over_its_object(form: str) -> None:
    """One law per element of the step's object is the step's; of another, none."""
    u = torch.tensor([0.5, -1.0], dtype=_DTYPE)
    y = torch.tensor([0.25, 2.0], dtype=_DTYPE)
    expected = float(Normal(u, 0.5).log_prob(y).sum())
    # The compiled runtime builds no tensor of laws, so the machine scores both.
    run = loads(_law_program(form, "N")).run(
        "p", data={"u": _nested(u), "y": _nested(y)}, sites={}, seed=0
    )
    assert float(run.log_joint) == pytest.approx(expected, abs=1e-9)
    with pytest.raises(QiecDiagnosticError, match=r"\[qiec-"):
        loads(_law_program(form, "C"))


def test_an_axis_of_unknown_object_is_refused_where_two_fit() -> None:
    """A size that two of the draw's objects have does not choose between them."""
    message = _refusal(
        "u : Real[Fin 2]", "observe y : N <- Normal(loc=u, scale=0.5) [over=C]"
    )
    assert "[qiec-axis]" in message and "'N' or 'C'" in message


def test_an_axis_of_unknown_object_is_the_only_one_of_its_size() -> None:
    """A size one of the draw's objects has chooses it."""
    u = torch.tensor([0.5, -1.0], dtype=_DTYPE)
    y = torch.arange(8.0, dtype=_DTYPE).reshape(2, 4) / 7.0
    program = loads(
        f"{_header(_APART)}export program p(u : Real[Fin 2]) : T -> R\n"
        "    observe y : N <- Normal(loc=u, scale=0.5) [over=C]\n"
        "    let r = sum(y)\n    return r\n"
    )
    expected = float(Normal(u[:, None], 0.5).log_prob(y).sum())
    assert _scores(program, {"u": u, "y": y}, {}) == pytest.approx(
        (expected, expected), abs=1e-9
    )


def test_an_object_declared_as_another_is_that_object() -> None:
    """A second name of an object names the same axis."""
    u = torch.tensor([0.5, -1.0], dtype=_DTYPE)
    y = torch.arange(4.0, dtype=_DTYPE).reshape(2, 2)
    program = loads(
        f"{_header(_TIED)}object M : N\n"
        "export program p(u : Real[Fin M]) : T -> R\n"
        "    observe y : N <- Normal(loc=u, scale=0.5) [over=C]\n"
        "    let r = sum(y)\n    return r\n"
    )
    expected = float(Normal(u[:, None], 0.5).log_prob(y).sum())
    assert _scores(program, {"u": u, "y": y}, {}) == pytest.approx(
        (expected, expected), abs=1e-9
    )


@pytest.mark.parametrize(
    "positions",
    [
        places
        for count in (1, 2, 3)
        for places in itertools.permutations(range(3), count)
    ],
)
@pytest.mark.parametrize("shared", [False, True], ids=["local", "term"])
def test_a_laid_out_argument_states_its_pairing(
    positions: tuple[int, ...], shared: bool
) -> None:
    """The pairing read off the term is the one it was written from."""
    sizes = tuple(IndexLiteral(value=n, sort=NAT) for n in (2, 3, 4))
    type_ = tensor_type(REAL, tuple(sizes[place] for place in positions))
    value: Var | TensorValue = Var(local=Local(name="u", type=type_))
    if shared:
        value = TensorValue(items=(value,), result_type=type_)
    laid = lay_out(value, type_, positions, sizes)
    read = axis_alignment(laid)
    if positions == (0, 1, 2):
        assert laid is value and read is None
    else:
        assert read is not None
        assert (read.source, read.positions) == (value, positions)


def test_the_point_of_a_tie_tells_the_axes_apart() -> None:
    """The two readings of a tied parameter have different densities here."""
    generator = torch.Generator().manual_seed(1)
    u = torch.randn(2, dtype=_DTYPE, generator=generator)
    y = torch.randn((2, 3, 2), dtype=_DTYPE, generator=generator)
    first, last = (
        float(Normal(_placed(u, own, "NBC"), 0.5).log_prob(y).sum()) for own in "NC"
    )
    assert not math.isclose(first, last, abs_tol=1e-3)
