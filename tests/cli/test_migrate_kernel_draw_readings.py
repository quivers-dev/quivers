"""A kernel's draw is read as v0.97.0 read it, by ``int(x)`` or ``x == 1``.

The values the migrated programs are compared with were recorded by running
the same sources with the published ``quivers`` 0.97.0 package.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from functools import cache
from pathlib import Path
from typing import TypedDict

import pytest
import torch

from quivers.cli.migrations import compose_checked_migration
from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.cli.migrations._features import (
    IdentityProbe,
    apply_edits,
)
from quivers.cli.migrations._unit import (
    FileContext,
    MigrationUnit,
    UnitMigration,
)
from quivers.cli.migrations.v0_97_0_to_v0_98_0.kernel_draw_readings import (
    FEATURE,
    released_values,
    site_bound,
)
from quivers.dsl import CompileError, Compiler, load, loads, parse
from quivers.dsl.program_elaboration import (
    CODOMAIN_DRAW_OBSERVER,
    DRAW_BUNDLE_OBSERVER,
    CodomainDraw,
    DrawBundle,
)
from quivers.dsl.pure_builtins import _BINARY_PRIMITIVES, BUILTIN_REGISTRY
from quivers.qiec.entries import HostValue
from quivers.qiec.evaluator import HeldValue
from quivers.qiec.execution import ExecutionFailure
from tests.cli._chain_support import at_head

HEAD = """object In : Real 2
object Out : FinSet 4

morphism kernel : In -> Out ~ Categorical

program prog(v : Real[Fin Out], k0 : Int) : In -> Out
    let x <- sample kernel
"""


def _text(body: str) -> str:
    return HEAD + body + "    return x\n"


def _run(tmp_path: Path, text: str) -> str:
    """Run the row once over a file, read by the target's check of it."""
    path = tmp_path / "draws.qvr"
    path.write_text(text, encoding="utf-8")
    source = text.encode("utf-8")
    unit = MigrationUnit.of(((str(path), source),), revision=hop.TARGET_REVISION)
    view = SchemaView(parse_validated_source("HEAD", source), source)
    edits = released_values(view, FileContext(unit=unit, path=str(path), notes=[]))
    return apply_edits(source, edits).decode("utf-8")


def test_every_read_in_scope_reads_the_released_value(tmp_path: Path) -> None:
    text = _text("    let k = x + 1\n    let r = v[x] + real(k) + real(x)\n")
    assert _run(tmp_path, text) == _text(
        "    let x_position = int(x)\n"
        "    let k = x_position + 1\n"
        "    let r = v[x_position] + real(k) + real(x_position)\n"
    )


def test_a_draw_only_returned_is_left_alone(tmp_path: Path) -> None:
    text = _text("")
    assert _run(tmp_path, text) == text


def test_the_rewrite_leaves_its_own_result_alone(tmp_path: Path) -> None:
    text = _text("    let x_position = int(x)\n    let k = x_position + 1\n")
    assert _run(tmp_path, text) == text


def test_the_new_name_is_one_the_file_does_not_use(tmp_path: Path) -> None:
    text = _text("    let x_position = 2\n    let k = x + x_position\n")
    assert _run(tmp_path, text) == _text(
        "    let x_position_2 = int(x)\n"
        "    let x_position = 2\n"
        "    let k = x_position_2 + x_position\n"
    )


def test_a_lambda_parameter_shadows_the_draw(tmp_path: Path) -> None:
    text = _text("    let k = sum(map(v, x -> x * 2.0)) + real(x)\n")
    assert _run(tmp_path, text) == _text(
        "    let x_position = int(x)\n"
        "    let k = sum(map(v, x -> x * 2.0)) + real(x_position)\n"
    )


def test_a_draw_s_arguments_read_the_released_value(tmp_path: Path) -> None:
    text = _text("    let w <- sample Binomial(total_count=x, probs=0.5)\n")
    assert _run(tmp_path, text) == _text(
        "    let x_position = int(x)\n"
        "    let w <- sample Binomial(total_count=x_position, probs=0.5)\n"
    )


def test_a_comment_after_the_step_stays_on_its_line(tmp_path: Path) -> None:
    text = _text("    let k = x + 1\n").replace(
        "sample kernel\n", "sample kernel  # a class\n"
    )
    assert _run(tmp_path, text) == text.replace(
        "# a class\n", "# a class\n    let x_position = int(x)\n"
    ).replace("x + 1", "x_position + 1")


def test_a_file_without_retyped_draws_is_left_alone(tmp_path: Path) -> None:
    """A kernel into a coordinate space draws a number, as it did."""
    text = (
        "object In : Real 2\n\nmorphism kernel : In -> In ~ Normal\n\n"
        "program prog : In -> In\n    let x <- sample kernel\n"
        "    let k = sum(x) + 1.0\n    return x\n"
    )
    assert _run(tmp_path, text) == text


_COMPOSITES = """object Symbol : FinSet 2
object State : FinSet 2
object Three : FinSet 3
object Hid : Real 1
object Num : Real 1

morphism e : Symbol -> State [role=kernel] ~ Categorical
morphism g : State -> State [role=kernel] ~ Categorical
morphism t : Symbol -> Three [role=kernel] ~ Categorical
morphism h : State -> Hid [role=kernel] ~ Normal

define both = DEFINITION

program two : Symbol -> Num
    let BOUND <- apply both
    let k = EXPRESSION
    return k

export two
"""


def _composite(definition: str, expression: str, bound: str = "a") -> str:
    """A program that draws a composite and reads its value."""
    return (
        _COMPOSITES.replace("DEFINITION", definition)
        .replace("EXPRESSION", expression)
        .replace("BOUND", bound)
    )


_TABLES = {
    "e_param_table": [[0.2, 0.8], [0.7, 0.3]],
    "g_param_table": [[0.1, 0.9], [0.6, 0.4]],
    "h_param_table": [[0.3, 0.0], [1.7, 0.0]],
}
"""The parameters of each kernel, one row per class it is drawn at."""


def _composite_value(
    source: str, kernels: str, sites: dict[str, float | list[float]]
) -> float:
    """The value of a migrated composite program at given draws."""
    tables = {f"{name}_param_table": _TABLES[f"{name}_param_table"] for name in kernels}
    run = loads(at_head(source)).run("two", data={"symbol": 1, **tables}, sites=sites)
    return float(run.value)


def test_a_composite_s_name_holds_its_last_draw() -> None:
    """The inner class of ``e >> h`` has no name in the source."""
    source = _composite("e >> h", "a / 2.0")
    migrated = hop.migrate(source.encode()).decode()
    assert migrated == source
    value = _composite_value(migrated, "eh", {"a_chain_1": 1, "a": [1.7]})
    assert value == pytest.approx(1.7 / 2.0)


@pytest.mark.parametrize(
    ("definition", "expression", "read", "kernels", "sites", "value"),
    [
        (
            "e >> g",
            "real(a + 1)",
            "real(a_position + 1)",
            "eg",
            {"a_chain_1": 0, "a": 1},
            2.0,
        ),
        (
            "fan(e, e)",
            "real(a[0] + 2 * a[1])",
            "real(a_position[0] + 2 * a_position[1])",
            "e",
            {"a_par_0_1": 0, "a_par_1_2": 1},
            2.0,
        ),
    ],
    ids=["chain", "fan"],
)
def test_a_composite_ending_in_classes_is_read_by_position(
    definition: str,
    expression: str,
    read: str,
    kernels: str,
    sites: dict[str, float | list[float]],
    value: float,
) -> None:
    source = _composite(definition, expression)
    migrated = hop.migrate(source.encode()).decode()
    assert migrated == source.replace(
        f"    let k = {expression}",
        f"    let a_position = int(a)\n    let k = {read}",
    )
    assert _composite_value(migrated, kernels, sites) == pytest.approx(value)


@pytest.mark.parametrize(
    ("definition", "bound", "reason"),
    [
        ("fan(e, e)", "(a, b)", "this step binds `a`, `b` to the value of one draw"),
        ("fan(e, t)", "a", "one an element of `Fin 2` and one of `Fin 3`"),
    ],
    ids=["taken-apart", "two-sets"],
)
def test_a_composite_whose_value_has_no_reading_is_refused_at_its_step(
    definition: str, bound: str, reason: str
) -> None:
    source = _composite(definition, "1.0", bound)
    line = source[: source.index("    let k")].count("\n")
    with pytest.raises(MigrationError) as caught:
        hop.migrate(source.encode())
    assert f"line {line}, column 5: " in str(caught.value)
    assert reason in str(caught.value)


@pytest.mark.parametrize("definition", ["e >> h", "e >> g", "fan(e, e)"])
def test_reporting_the_draws_leaves_the_program_as_it_is(definition: str) -> None:
    """A check with the observers attached elaborates the same module."""
    source = _composite(definition, "1.0")
    alone = loads(source).qiec
    draws: list[CodomainDraw] = []
    bundles: list[DrawBundle] = []
    draw_token = CODOMAIN_DRAW_OBSERVER.set(draws.append)
    bundle_token = DRAW_BUNDLE_OBSERVER.set(bundles.append)
    try:
        observed = loads(source).qiec
    finally:
        DRAW_BUNDLE_OBSERVER.reset(bundle_token)
        CODOMAIN_DRAW_OBSERVER.reset(draw_token)
    assert draws
    assert bool(bundles) == definition.startswith("fan")
    assert observed == alone


def test_a_generic_program_drawn_at_two_sizes_is_read_by_position() -> None:
    """Each size reports the generic step's class at its own type."""
    source = """object In : FinSet 2
object Num : Real 1

program pick[n : Nat](p : Real[Fin n]) : In -> Num
    let x <- sample Categorical(probs=p)
    let k = x + 1
    let w = real(k)
    return w

program outer(q : Real[Fin 3], r : Real[Fin 2]) : In -> Num
    let y <- program pick[3](q)
    let z <- program pick[2](r)
    let both = 10.0 * y + z
    return both

export outer
"""
    migrated = hop.migrate(source.encode()).decode()
    assert migrated == source.replace("probs=p", "probs=normalize(p)").replace(
        "    let k = x + 1", "    let x_position = int(x)\n    let k = x_position + 1"
    )
    run = loads(at_head(migrated)).run(
        "outer",
        data={"q": [0.2, 0.3, 0.5], "r": [0.4, 0.6]},
        sites={"y$x": 2, "z$x": 0},
    )
    assert float(run.value) == 10.0 * 3.0 + 1.0


def test_a_list_of_draws_the_source_writes_is_read_by_its_entries() -> None:
    """The list's name is bound by no draw, though the compiler reports it."""
    source = """object In : FinSet 2
object Num : Real 1

program prog : In -> Num
    let x <- sample Categorical(probs=[0.25, 0.25, 0.25, 0.25])
    let y <- sample Categorical(probs=[0.25, 0.25, 0.25, 0.25])
    let pair = [x, y]
    let k = pair[0] + 2 * pair[1]
    let w = real(k) / 2.0
    return w

export prog
"""
    program = loads(at_head(hop.migrate(source.encode()).decode()))
    for first, second, expected in ((3, 1, 2.5), (0, 2, 2.0)):
        run = program.run("prog", sites={"x": first, "y": second}, seed=1)
        assert float(run.value) == expected


def test_a_draw_of_a_program_drawn_in_place_is_read_by_its_own_name(
    tmp_path: Path,
) -> None:
    """The compiler's name for the draw is the drawing program's."""
    text = _text("    let k = x + 1\n") + (
        "\nprogram outer(v : Real[Fin Out], k0 : Int) : In -> Out\n"
        "    let z <- program prog(v, k0)\n    return z\n"
    )
    assert _run(tmp_path, text) == text.replace(
        "sample kernel\n", "sample kernel\n    let x_position = int(x)\n"
    ).replace("x + 1", "x_position + 1")


def test_the_site_bound_counts_the_names_and_arguments_of_the_draws() -> None:
    """Two names, each converted and declared at most once, and two arguments."""
    text = _text("    let k = x + 1\n    let w <- sample Normal(loc=0.0, scale=1.0)\n")
    source = text.encode()
    view = SchemaView(parse_validated_source("HEAD", source), source)
    assert site_bound(view) == 6


def test_the_row_declares_its_meaning_change_and_no_changed_draw() -> None:
    assert FEATURE.semantic
    assert FEATURE.emits == ("int", "from_int")
    assert FEATURE.redraws == ""


@pytest.mark.parametrize("probe", FEATURE.probes, ids=lambda probe: probe.name)
def test_a_returned_draw_migrates_unchanged(probe: IdentityProbe) -> None:
    assert hop.migrate(probe.source) == probe.source


RECORDED = json.loads(
    (
        Path(__file__).resolve().parent
        / "fixtures/released-v0.97.0/kernel-draw-reads.json"
    ).read_text(encoding="utf-8")
)

RETURNED_ALONE = frozenset({"count-returned"})
"""The recorded programs that read their draw only in a ``return``."""

HELD = {"truth": "let x_truth = x == 1", "count": "let x_count = int(x)"}
"""The step the row writes after each kind of recorded draw."""


@pytest.mark.parametrize(
    "name", list(dict.fromkeys(case["name"] for case in RECORDED["cases"]))
)
def test_a_migrated_program_keeps_its_released_value(name: str) -> None:
    """Each program returns, and scores, what it did at every recorded draw.

    The sites are supplied under their v0.97.0 names.
    """
    assert RECORDED["package"] == "quivers 0.97.0"
    cases = [case for case in RECORDED["cases"] if case["name"] == name]
    source = cases[0]["source"]
    migrated = hop.migrate(source.encode()).decode()
    held = HELD[name.partition("-")[0]]
    assert migrated.count(held) == (0 if name in RETURNED_ALONE else 1)
    program = loads(migrated)
    for case in cases:
        site = case["site"]
        site = tuple(site) if isinstance(site, list) else site
        data = {
            "in": (0.3,),
            "kernel_param_weight": ((0.4,),),
            "kernel_param_bias": (0.2,),
        }
        if "program inner" not in source:
            data |= {"v": (0.5, 1.5, 2.5, 3.5, 4.5), "y": 2.0}
        sites = {case.get("site_name", "x"): site}
        if "observe x" in source:
            # The observation is a value of the codomain, whose element 1 is
            # the released `true`.
            data |= {"x": int(site) if isinstance(site, bool) else site}
            sites = {}
        elif "program inner" in source:
            sites |= {"z$u": 0.3}
        run = program.run("prog", data=data, sites=sites, seed=0)
        value = run.value[0] if isinstance(run.value, tuple) else run.value
        if name in RETURNED_ALONE:
            assert _entries(value) == [float(case["value"])]
            assert type(_entries(value)[0]) is float
        else:
            assert _kinds(value) == _kinds(case["value"])
            assert _entries(value) == _entries(case["value"])
        assert run.log_joint is not None
        assert float(run.log_joint) == pytest.approx(case["log_joint"], rel=1e-12)


type RecordedValue = float | bool | str | list[RecordedValue]
"""A value as the recording holds it, a tensor as nested lists."""


class OperatorDraw(TypedDict):
    """A recorded draw and the expression's value there."""

    site: int | bool | list[int]
    value: RecordedValue


class OperatorCase(TypedDict):
    """One recorded expression over a kernel's draw ``x``."""

    kernel: str
    name: str
    expression: str
    draws: list[OperatorDraw]


class FlowRun(TypedDict):
    """One recorded run of a program."""

    seed: int
    value: RecordedValue
    log_joint: float


class FlowCase(TypedDict):
    """A program of one or more files, and its recorded runs."""

    name: str
    files: dict[str, str]
    entry: str
    data: dict[str, HostValue]
    sites: list[str]
    runs: list[FlowRun]


OPERATORS = json.loads(
    (
        Path(__file__).resolve().parent
        / "fixtures/released-v0.97.0/kernel-draw-operators.json"
    ).read_text(encoding="utf-8")
)
"""Every operator and builtin of v0.97.0's tables over a draw of each kind.

A name is recorded with an expression v0.97.0 accepts and its value at two
draws, or among the names v0.97.0 accepts at no filling tried.
"""

HELD_AS = {
    "count": ("count", "int(x)"),
    "class": ("position", "int(x)"),
    "truth": ("truth", "x == 1"),
}
"""The suffix of the name the row binds after each draw, and its value."""

KERNELS = {
    "count": ("Poisson", "Real 1"),
    "class": ("Categorical", "FinSet 4"),
    "truth": ("Bernoulli", "FinSet 2"),
}


@pytest.mark.parametrize("kernel", KERNELS)
def test_every_operator_of_the_tables_is_recorded(kernel: str) -> None:
    """An operator added to a table that v0.97.0 had too must be recorded."""
    current = {*_BINARY_PRIMITIVES, *BUILTIN_REGISTRY}
    released = {*OPERATORS["operators"], *OPERATORS["builtins"]}
    recorded = {
        case["name"] for case in OPERATORS["cases"] if case["kernel"] == kernel
    } | set(OPERATORS["refused"][kernel])
    assert current & released <= recorded
    assert released <= recorded


CODOMAINS: dict[type, str] = {
    float: "Out",
    int: "Integer",
    bool: "Truth",
    str: "Text",
}
"""The object whose elements have a recorded value's type."""


LOG_WEIGHTS = frozenset({"weight"})
"""The builtins whose numbers are log weights."""


def _entries(value: HeldValue | RecordedValue) -> list[float | bool | str]:
    """The entries of a value, those of a tensor or a list in row-major order."""
    if isinstance(value, torch.Tensor):
        return value.flatten().tolist()
    if isinstance(value, (list, tuple)):
        return [entry for item in value for entry in _entries(item)]
    assert isinstance(value, (bool, int, float, str))
    return [value]


def _kinds(value: HeldValue | RecordedValue) -> list[type]:
    """The type of each entry: ``1``, ``1.0`` and ``True`` are equal numbers."""
    return [type(entry) for entry in _entries(value)]


def _header(kernel: str) -> str:
    """The declarations of a program that draws from a recorded kernel."""
    family, codomain = KERNELS[kernel]
    return (
        f"object In : Real 1\nobject Draw : {codomain}\nobject Out : Real 1\n\n"
        f"morphism kernel : In -> Draw ~ {family}\n"
    )


def _recorded(kernel: str) -> list[OperatorCase]:
    """The recorded expressions over a kernel's draw."""
    return [case for case in OPERATORS["cases"] if case["kernel"] == kernel]


def _program(kernel: str) -> str:
    """The lines before the recorded expressions, in a program that draws ``x``."""
    return (
        _header(kernel) + "\nprogram prog(v : Real[Fin 5], y : Real) : In -> Draw\n"
        "    let x <- sample kernel\n"
    )


def _hop(kernel: str, steps: str) -> tuple[str, ...]:
    """The lines the hop writes after the draw, for the steps written there."""
    source = _program(kernel) + steps + "    return x\n"
    migrated = hop.migrate(source.encode()).decode()
    assert migrated.startswith(_program(kernel))
    return tuple(migrated.removeprefix(_program(kernel)).splitlines())


@cache
def _migrated(kernel: str) -> tuple[str, ...]:
    """The lines the hop writes for every recorded expression over the draw."""
    return _hop(
        kernel,
        "".join(
            f"    let r{number} = {case['expression']}\n"
            for number, case in enumerate(_recorded(kernel))
        ),
    )


@pytest.mark.parametrize("kernel", KERNELS)
def test_every_operator_reads_the_name_bound_after_the_draw(kernel: str) -> None:
    """One ``let`` serves every recorded expression, and nothing else changes.

    The hop's other features rewrite some of the expressions, so the result
    is compared with that of a program that reads the released value by name.
    """
    meaning, value = HELD_AS[kernel]
    held = f"    let x_{meaning} = {value}"
    named = [
        f"    let r{number} = "
        + re.sub(r"\bx\b", f"x_{meaning}", case["expression"])
        + "\n"
        for number, case in enumerate(_recorded(kernel))
    ]
    assert _migrated(kernel)[0] == held
    assert _migrated(kernel) == _hop(kernel, held + "\n" + "".join(named))


@pytest.mark.parametrize("kernel", KERNELS)
def test_every_operator_has_its_released_value(kernel: str) -> None:
    """Each migrated expression has the value v0.97.0 gave the written one."""
    held, *lines = _migrated(kernel)
    cases = _recorded(kernel)
    source = _header(kernel) + (
        "object Integer : Int\nobject Truth : Bool\nobject Text : String\n"
        "object Weight : LogWeight\n"
    )
    for number, case in enumerate(cases):
        recorded = type(_entries(case["draws"][0]["value"])[0])
        codomain = "Weight" if case["name"] in LOG_WEIGHTS else CODOMAINS[recorded]
        source += (
            f"\nprogram p{number}(v : Real[Fin 5], y : Real) : In -> {codomain}\n"
            f"    let x <- sample kernel\n{held}\n{lines[number]}\n"
            f"    return r{number}\nexport p{number}\n"
        )
    program = loads(source)
    rows = 4 if kernel == "class" else 1
    data = {
        "in": (0.3,),
        "kernel_param_weight": ((0.4,),) * rows,
        "kernel_param_bias": (0.2,) * rows,
        "v": (0.5, 1.5, 2.5, 3.5, 4.5),
        "y": 2.0,
    }
    for number, case in enumerate(cases):
        for draw in case["draws"]:
            site = draw["site"]
            site = tuple(site) if isinstance(site, list) else site
            run = program.run(f"p{number}", data=data, sites={"x": site}, seed=0)
            found, released = _entries(run.value), _entries(draw["value"])
            assert _kinds(run.value) == _kinds(draw["value"])
            if case["name"] == "string":
                assert found == released, case["expression"]
            else:
                assert found == pytest.approx(released, rel=1e-12, nan_ok=True), case[
                    "expression"
                ]


FLOWS = json.loads(
    (
        Path(__file__).resolve().parent
        / "fixtures/released-v0.97.0/kernel-draw-flows.json"
    ).read_text(encoding="utf-8")
)
"""Programs a count flows through to a division, run by v0.97.0 at four seeds.

It flows through a ``let``, a lambda, a plate, a reduction, a score, and the
return of a program drawn in place, of the same file and of another.
"""


RETURNS_ITS_DRAW = frozenset({"indexed-labeled"})
"""The recorded entries whose first result is the draw, which the hop notes."""


@pytest.mark.parametrize("case", FLOWS["cases"], ids=lambda case: case["name"])
def test_a_count_keeps_its_released_value_wherever_it_flows(
    case: FlowCase, tmp_path: Path
) -> None:
    """The migrated files draw at the same sites and return the same values."""
    unit = MigrationUnit.of(
        tuple(
            (str(tmp_path / name), text.encode())
            for name, text in case["files"].items()
        )
    )
    for item in hop.migrate_unit(unit).files:
        Path(item.path).write_bytes(item.source)
    program = load(tmp_path / "main.qvr")
    assert list(program.entry(case["entry"]).sites) == case["sites"]
    for recorded in case["runs"]:
        run = program.run(case["entry"], data=case["data"], seed=recorded["seed"])
        assert _entries(run.value) == _entries(recorded["value"])
        kinds = _kinds(recorded["value"])
        if case["name"] in RETURNS_ITS_DRAW:
            kinds[0] = float
        assert _kinds(run.value) == kinds
        assert run.log_joint is not None
        assert float(run.log_joint) == pytest.approx(recorded["log_joint"], rel=1e-12)


@pytest.mark.parametrize("returned", ["x", "(x, u)", "(draw: x, other: u)"])
@pytest.mark.parametrize(
    ("kernel", "released", "target", "conversion", "kind"),
    [
        ("count", 2, 2.0, "int(x)", "Int"),
        ("truth", True, 1, "x == 1", "Bool"),
        ("class", 2, 2, None, None),
    ],
)
def test_a_returned_draw_is_noted_where_its_kind_changes(
    returned: str,
    kernel: str,
    released: int | bool,
    target: float,
    conversion: str | None,
    kind: str | None,
) -> None:
    """The note stands at the name; a class, an integer throughout, has none.

    Each return keeps its spelling, and its value is one of the codomain.
    """
    codomain = "Draw" if returned == "x" else "Draw * Out"
    source = _header(kernel) + (
        f"\nprogram prog(u : Real[Fin 1]) : In -> {codomain}\n"
        f"    let x <- sample kernel\n    return {returned}\nexport prog\n"
    )
    unit = MigrationUnit.of((("prog.qvr", source.encode()),))
    result = hop.migrate_unit(unit)
    assert [item.source.decode() for item in result.files] == [source]
    lines = source.splitlines()
    line = lines.index(f"    return {returned}") + 1
    column = lines[line - 1].rindex("x") + 1
    if conversion is None:
        assert result.notes == ()
    else:
        (note,) = result.notes
        assert (note.path, note.line, note.column) == ("prog.qvr", line, column)
        assert f"bind `{conversion}` with a `let`" in note.message
        assert f"an object of `{kind}`" in note.message
    rows = 4 if kernel == "class" else 1
    data = {
        "in": (0.3,),
        "u": (0.5,),
        "kernel_param_weight": ((0.4,),) * rows,
        "kernel_param_bias": (0.2,) * rows,
    }
    site = (released,) if kernel == "count" else released
    value = loads(source).run("prog", data=data, sites={"x": site}, seed=0).value
    assert _entries(value)[0] == target
    assert _kinds(value)[0] is type(target)


def test_an_integer_cast_cannot_hide_a_scan_entry_extent_mismatch() -> None:
    """The cell reads a table of size Step, so its entry must index Step."""
    source = b"""object Tick : Real 1
object State : Real 1
object Visit : FinSet 1

program g_step[Step : Nat](k, s_prev) : Step * State -> State
    let d = drift[k]
    let center = s_prev + d
    marginalize s : State <- Normal(loc=center, scale=0.5)
        observe y <- Normal(loc=s, scale=0.3)
    return s

define chain = scan(g_step, init=s0)

program walk[Step : Nat](drift : Real[Fin Step], s0 : Real[Fin 1]) : Visit -> Tick
    let path <- apply chain [drift, s0]
    let w <- sample Normal(loc=0.0, scale=1.0)
    return w

export walk
"""
    with pytest.raises(MigrationError, match="give the program the domain"):
        hop.migrate(source)
    fixed = hop.migrate(source.replace(b"Visit -> Tick", b"Step -> Tick"))
    run = loads(fixed.decode()).run(
        "walk",
        data={
            "step": [0, 1, 2],
            "drift": [0.2, -0.1, 0.4],
            "s0": [0.05],
            "y": [[0.1], [0.3], [0.2]],
        },
        sites={"w": 0.0},
    )
    assert run.log_joint is not None and torch.isfinite(run.log_joint)


def test_a_composite_scan_has_no_source_parameter_at_the_apply_site() -> None:
    source = b"""object Token : FinSet 5
object Embedded : Real 3
object Hidden : Real 4
morphism tok_embed : Token -> Embedded [role=embed]
morphism cell : Embedded * Hidden -> Hidden [role=function, param_source=mlp(8), output=tanh]
define backbone = tok_embed >> scan(cell)
program lm : Token -> Hidden
    let h <- apply backbone
    return h
export lm
"""
    assert hop.migrate(source) == source
    assert loads(source.decode()).qiec is not None


def test_a_scan_cell_scores_its_input_with_an_open_emission_table() -> None:
    source = b"""object Sym : FinSet 2
object Val : Real 1
object Class : FinSet 2

program cell(x_t, h_prev) : Sym * Val -> Val
    let h <- sample Normal(loc=h_prev, scale=1.0)
    marginalize z : Class <- Categorical(probs=pi)
        let row = emission[z]
        observe x_t <- Categorical(probs=row)
    return h

define run_all = scan(cell, init=h0)

program walk(pi : Real[Fin 2], emission : Real[Fin 2, Fin 2]) : Sym -> Val
    let h0 <- sample Normal(loc=0.0, scale=1.0)
    let final <- apply run_all [pi, emission, h0]
    return final

export walk
"""
    model = loads(hop.migrate(source).decode())
    data = {"sym": [0, 1], "pi": [0.2, 0.8], "emission": [[0.9, 0.1], [0.3, 0.7]]}
    run = model.run("walk", data=data, seed=0)
    assert run.log_joint is not None and torch.isfinite(run.log_joint)


def test_a_handler_call_reads_the_observed_class_at_its_original_position() -> None:
    """Only the argument that the program observes becomes a class element."""
    source = b"""import std.weights as Weights

object Trial : FinSet 1

program respond(law : Real[Fin 2], response : Int) : Trial -> Trial
    observe response <- Categorical(probs=law)
    return response

define weighed(law : Real[Fin 2], response : Int) : Int * LogWeight !{} =
    handle score with Weights.weigh[Int] in
        respond(law, response)

define mass(response : Int) : Real !{} =
    let run <- weighed([0.25, 0.75], response)
    return exp(weight_value(run[1]))
"""
    migrated = hop.migrate(source)
    assert b"respond(law, from_int[Fin 2](response))" in migrated
    program = loads(at_head(migrated))
    for position, mass in enumerate((0.25, 0.75)):
        assert float(program.run("mass", position).value) == pytest.approx(mass)


def test_a_functor_body_calls_a_program_with_an_observed_class() -> None:
    """A functor's program can be present only in the checking module."""
    source = b"""import std.weights as Weights

object Trial : FinSet 1

signature Rule
    define law(x : Real) : Real[Fin 2] !{}

export module Apply(R : Rule)
    export program respond(x : Real, response : Int) : Trial -> Trial
        let law <- R.law(x)
        observe response <- Categorical(probs=law)
        return response

    define weighed(x : Real, response : Int) : Int * LogWeight !{} =
        handle score with Weights.weigh[Int] in
            respond(x, response)
"""
    migrated = hop.migrate(source)
    assert b"respond(x, from_int[Fin 2](response))" in migrated
    loads(at_head(migrated))


def test_a_scan_receives_a_sequence_of_finite_elements_from_integer_callers() -> None:
    source = b"""object Symbol : FinSet 2
object State : FinSet 2
object Tick : Real 1

program cell(symbol, previous) : Symbol * State -> State
    marginalize z : State <- Categorical(probs=transition[previous])
        observe symbol <- Categorical(probs=emission[z])
    return z

define chain = scan(cell, init=start)

program law(start : Real[Fin 2], transition : Real[Fin 2, Fin 2], emission : Real[Fin 2, Fin 2]) : Symbol -> Tick
    let path <- apply chain [start, transition, emission]
    let total = 0.0
    return total

define read(symbols : Int[Fin 3]) : Real !{score} =
    law(symbols, [1.0, 0.0], [[1.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]])
"""
    migrated = hop.migrate(source)
    assert b"law(from_int[Fin 2](symbols)," in migrated
    assert hop.migrate(migrated) == migrated
    assert loads(migrated.decode()).qiec is not None


def test_a_documented_scan_cell_is_read_as_an_undocumented_one() -> None:
    """The compiler places a documented program at the first line of its docs."""
    source = """object Tick : FinSet 1
object Tally : Real 3

program cell(tick, previous) : Tick * Tally -> Tally
    let tally = previous + gain
    return tally

define chain = scan(cell, init=start)

program total(gain : Real) : Tick -> Tally
    let start = [0.0, 0.0, 0.0]
    let tallies <- apply chain [gain, start]
    return tallies
"""
    documented = source.replace(
        "program cell",
        "#! Adds the gain to each count.\n#! One tick at a time.\nprogram cell",
    )
    assert hop.migrate(source.encode()).decode() == source
    assert hop.migrate(documented.encode()).decode() == documented


_FROM_RELEASE = compose_checked_migration("v0.97.0", "HEAD")


def _released(*sources: str) -> UnitMigration:
    """Migrate files v0.97.0 accepts to the compiler's language, checked."""
    return _FROM_RELEASE(
        MigrationUnit.of(
            (f"file{index}.qvr", source.encode("utf-8"))
            for index, source in enumerate(sources)
        )
    )


def _evidence(
    symbols: tuple[int, ...],
    start: tuple[float, ...],
    transition: tuple[tuple[float, ...], ...],
    emission: tuple[tuple[float, ...], ...],
) -> float:
    """The log evidence of a chain, summed over every path of its states."""
    total = 0.0
    for path in itertools.product(range(len(start)), repeat=len(symbols) + 1):
        weight = start[path[0]] / math.fsum(start)
        for time, symbol in enumerate(symbols):
            weight *= transition[path[time]][path[time + 1]]
            weight *= emission[path[time + 1]][symbol]
        total += weight
    return math.log(total)


SCANNED = """import std.weights as Weights

program cell[Time : Nat, S : Nat](t, before) : Time * S -> S
    let row = scores[t]
    marginalize now : S <- Categorical(probs=transition[before])
        score seen = log(row[now])
    return now

define chain = scan(cell, init=start)

program law[S : Nat, Time : Nat](
    start : Real[Fin S], transition : Real[Fin S, Fin S], scores : Real[Fin Time, Fin S],
) : Time -> Int
    let path <- apply chain [transition, scores, start]
    let v = 0
    return v

define weighed[S : Nat, Time : Nat](
    start : Real[Fin S], transition : Real[Fin S, Fin S], scores : Real[Fin Time, Fin S],
) : Int * LogWeight !{} =
    let order = for t : Fin Time. int(t)
    handle score with Weights.weigh in
        law[S, Time, Time](order, start, transition, scores)
"""


def test_a_table_of_integers_runs_a_program_at_the_elements_of_its_domain() -> None:
    """The kernel refuses the call at the computation's first binding.

    v0.97.0 gave the log weight -1.7260.
    """
    migrated = _released(SCANNED).files[0].source.decode()
    assert "law[S, Time, Time](from_int[Fin Time](order), start," in migrated
    start, transition = (0.5, 0.5), ((0.9, 0.1), (0.1, 0.9))
    scores = ((0.8, 0.2), (0.2, 0.8))
    run = loads(migrated).run(
        "weighed",
        torch.tensor(start),
        torch.tensor(transition),
        torch.tensor(scores),
    )
    assert isinstance(run.value, tuple)
    # Column `m` of the scores by state is the likelihood of the symbol at `m`.
    emission = tuple(zip(*scores, strict=True))
    expected = _evidence((0, 1), start, transition, emission)
    assert float(torch.as_tensor(run.value[1])) == pytest.approx(expected, abs=1e-6)
    assert expected == pytest.approx(-1.7260, abs=5e-5)


HANDLED_CALLS = """import std.weights as Weights

object Point : Real 1

program drift(point) : Point -> Point
    observe seen <- Normal(loc=point, scale=1.0)
    return point

program cell[Time : Nat, S : Nat](t, before) : Time * S -> S
    let row = scores[t]
    marginalize now : S <- Categorical(probs=transition[before])
        score seen = log(row[now])
    return now

define chain = scan(cell, init=start)

program law[S : Nat, Time : Nat](
    start : Real[Fin S], transition : Real[Fin S, Fin S], scores : Real[Fin Time, Fin S],
) : Time -> Int
    let path <- apply chain [transition, scores, start]
    let v = 0
    return v

define weighed[S : Nat, Time : Nat](
    start : Real[Fin S], transition : Real[Fin S, Fin S], scores : Real[Fin Time, Fin S], seen : Real[Fin 1],
) : Int * LogWeight !{} =
    let order = for t : Fin Time. int(t)
    handle score with Weights.weigh in
        let moved <- drift([0.5], seen)
        let first <- law[S, Time, Time](order, start, transition, scores)
        law[S, Time, Time](order, start, transition, scores)
"""


def test_a_call_after_others_in_a_handler_is_the_one_given_elements() -> None:
    """The kernel places the last call's refusal where the computation starts.

    The calls before it there are one of another program, at a real, and one
    already given elements. v0.97.0 gave the log weight -4.390882.
    """
    migrated = _released(HANDLED_CALLS).files[0].source.decode()
    assert "drift([0.5], seen)" in migrated
    assert migrated.count("law[S, Time, Time](from_int[Fin Time](order), start,") == 2
    start, transition = (0.5, 0.5), ((0.9, 0.1), (0.1, 0.9))
    scores = ((0.8, 0.2), (0.2, 0.8))
    run = loads(migrated).run(
        "weighed",
        torch.tensor(start),
        torch.tensor(transition),
        torch.tensor(scores),
        torch.tensor([0.7]),
    )
    assert isinstance(run.value, tuple)
    emission = tuple(zip(*scores, strict=True))
    normal = -0.5 * 0.2**2 - 0.5 * math.log(2.0 * math.pi)
    expected = 2 * _evidence((0, 1), start, transition, emission) + normal
    assert float(torch.as_tensor(run.value[1])) == pytest.approx(expected, abs=1e-5)
    assert expected == pytest.approx(-4.390882, abs=5e-7)


CALLED_TWICE = """import std.weights as Weights

program cell[Time : Nat, S : Nat](t, before) : Time * S -> S
    let row = scores[t]
    marginalize now : S <- Categorical(probs=transition[before])
        score seen = log(row[now])
    return now

define chain = scan(cell, init=start)

program law[S : Nat, Time : Nat, K : Nat](
    start : Real[Fin S], marks : Int[Fin Time], transition : Real[Fin S, Fin S], scores : Real[Fin Time, Fin S], tones : Real[Fin K],
) : Time -> Int
    let path <- apply chain [transition, scores, start]
    observe marks <- Categorical(probs=tones) [iid_over=Time]
    let v = 0
    return v

define both[S : Nat, Time : Nat, K : Nat](
    start : Real[Fin S], marks : Int[Fin Time], transition : Real[Fin S, Fin S], scores : Real[Fin Time, Fin S], tones : Real[Fin K],
) : Int !{score} =
    let order = for t : Fin Time. int(t)
    let first <- law[S, Time, K, Time](order, start, marks, transition, scores, tones)
    let second <- law[S, Time, K, Time](order, start, marks, transition, scores, tones)
    return first + second

define weighed(
    start : Real[Fin 2], marks : Int[Fin 2], transition : Real[Fin 2, Fin 2], scores : Real[Fin 2, Fin 2], tones : Real[Fin 3],
) : Int * LogWeight !{} =
    handle score with Weights.weigh in
        both(start, marks, transition, scores, tones)
"""


def test_every_call_is_given_elements_at_the_domain_and_the_observed_table() -> None:
    """A call lists the domain's values before the arguments the program declares.

    v0.97.0 gave the log weight -7.246183.
    """
    migrated = _released(CALLED_TWICE).files[0].source.decode()
    call = "law[S, Time, K, Time](from_int[Fin Time](order), start, from_int[Fin K](marks), "
    assert migrated.count(call) == 2
    start, transition = (0.5, 0.5), ((0.9, 0.1), (0.1, 0.9))
    scores = ((0.8, 0.2), (0.2, 0.8))
    run = loads(migrated).run(
        "weighed",
        torch.tensor(start),
        torch.tensor([2, 1]),
        torch.tensor(transition),
        torch.tensor(scores),
        torch.tensor([0.2, 0.3, 0.5]),
    )
    assert isinstance(run.value, tuple)
    emission = tuple(zip(*scores, strict=True))
    once = _evidence((0, 1), start, transition, emission) + math.log(0.5 * 0.3)
    assert float(torch.as_tensor(run.value[1])) == pytest.approx(2 * once, abs=1e-5)
    assert 2 * once == pytest.approx(-7.246183, abs=5e-7)


OBSERVED_LET = """object Trial : Real 1

program p[N : Nat, K : Nat](codes : Int[Fin N], law : Real[Fin K]) : Trial -> Int
"""


@pytest.mark.parametrize(
    ("before", "after", "returned"),
    [
        (
            """    let code = codes[1]
    observe code <- Categorical(probs=law)
    let v = 0
    return v
""",
            """    let code = from_int[Fin K](codes[1])
    observe code <- Categorical(probs=normalize(law))
    let v = 0
    return v
""",
            0,
        ),
        (
            """    let code = codes[1]
    observe code <- Categorical(probs=law)
    return code
""",
            """    let code_position = codes[1]
    let code = from_int[Fin K](code_position)
    observe code <- Categorical(probs=normalize(law))
    return code_position
""",
            2,
        ),
        (
            """    let code = codes[1]
    let w = code * 3
    observe code <- Categorical(probs=law)
    let v = w + code / 2
    return v
""",
            """    let code_position = codes[1]
    let code = from_int[Fin K](code_position)
    let w = code_position * 3
    observe code <- Categorical(probs=normalize(law))
    let v = w + code_position / 2
    return v
""",
            7,
        ),
    ],
    ids=["observed", "returned", "read-as-a-number"],
)
def test_an_integer_a_let_binds_is_observed_as_the_class_at_it(
    before: str, after: str, returned: int
) -> None:
    """The program takes the integers it took, and other reads keep them.

    v0.97.0 gave each program the log joint -0.693147.
    """
    migrated = hop.migrate((OBSERVED_LET + before).encode()).decode()
    assert migrated == OBSERVED_LET + after
    assert hop.migrate(migrated.encode()).decode() == migrated
    run = loads(at_head(migrated)).run(
        "p", data={"trial": [0.0], "codes": [0, 2, 1], "law": [0.2, 0.3, 0.5]}
    )
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(math.log(0.5), abs=1e-6)
    assert float(torch.as_tensor(run.value)) == returned


CHAIN = """program cell[Time : Nat, S : Nat](t, before) : Time * S -> S
    let code = codes[t]
    marginalize now : S <- Categorical(probs=transition[before])
        observe code <- Categorical(probs=emission[now])
    return now

define chain = scan(cell, init=start)

export program p[S : Nat, K : Nat, Time : Nat](
    codes : Int[Fin Time], start : Real[Fin S], transition : Real[Fin S, Fin S], emission : Real[Fin S, Fin K],
) : Time -> Int
    let path <- apply chain [codes, transition, emission, start]
    let v = 0
    return v
"""
CHAIN_DATA: dict[str, HostValue] = {
    "time": [0, 1, 2],
    "codes": [0, 2, 1],
    "start": [0.4, 0.6],
    "transition": [[0.9, 0.1], [0.2, 0.8]],
    "emission": [[0.2, 0.3, 0.5], [0.1, 0.1, 0.8]],
}
CHAIN_EVIDENCE = _evidence(
    (0, 2, 1), (0.4, 0.6), ((0.9, 0.1), (0.2, 0.8)), ((0.2, 0.3, 0.5), (0.1, 0.1, 0.8))
)


def _chain_log_joint(source: str, **data: HostValue) -> float:
    """The log joint of a chain's program over the chain's data."""
    run = loads(source).run("p", data={**CHAIN_DATA, **data})
    assert run.log_joint is not None
    return float(run.log_joint)


@pytest.mark.parametrize(
    ("before", "after", "size"),
    [
        ("let code = codes[t]", "let code = from_int[Fin K](codes[t])", "K"),
        (
            "let K = 0\n    let code = codes[t] + K",
            "    let code = from_int[Fin K_2](codes[t] + K)",
            "K_2",
        ),
    ],
    ids=["named", "name-in-use"],
)
def test_a_cell_takes_the_number_of_classes_its_caller_knows(
    before: str, after: str, size: str
) -> None:
    """A size the cell cannot name is a static parameter the scan infers.

    v0.97.0 gave the log joint -3.948355.
    """
    result = _released(CHAIN.replace("let code = codes[t]", before))
    migrated = result.files[0].source.decode()
    assert f"program cell[Time : Nat, S : Nat, {size} : Nat](t, before)" in migrated
    assert after in migrated
    assert any(f"a static parameter `{size}`" in note.message for note in result.notes)
    assert _chain_log_joint(migrated) == pytest.approx(CHAIN_EVIDENCE, abs=1e-6)
    assert pytest.approx(-3.948355, abs=5e-7) == CHAIN_EVIDENCE


FIXED_CHAIN = """object Time : FinSet 3
object S : FinSet 2

program cell(t, before) : Time * S -> S
    let code = codes[t]
    marginalize now : S <- Categorical(probs=transition[before])
        observe code <- Categorical(probs=emission[now])
    return now

define chain = scan(cell, init=start)
"""
FIXED_PROGRAM = """
export program {name}[N : Nat](
    codes : Int[Fin 3], start : Real[Fin 2], transition : Real[Fin 2, Fin 2], emission : Real[Fin 2, Fin {size}], other : Real[Fin N],
) : Time -> Int
    let path <- apply chain [codes, transition, emission, start]
    let v = 0
    return v
"""


def test_a_cell_run_at_one_number_of_classes_reads_that_number() -> None:
    """v0.97.0 gave the log joint -3.948355."""
    migrated = (
        _released(FIXED_CHAIN + FIXED_PROGRAM.format(name="p", size=3))
        .files[0]
        .source.decode()
    )
    assert "program cell(t, before)" in migrated
    assert "let code = from_int[Fin 3](codes[t_position])" in migrated
    assert _chain_log_joint(migrated, other=[1.0]) == pytest.approx(
        CHAIN_EVIDENCE, abs=1e-6
    )


def test_a_cell_run_at_two_numbers_of_classes_is_refused_at_its_observation() -> None:
    """No one type names the class at both sizes, which v0.97.0 ran."""
    source = (
        FIXED_CHAIN
        + FIXED_PROGRAM.format(name="p", size=3)
        + FIXED_PROGRAM.format(name="q", size=4)
    )
    with pytest.raises(
        MigrationError,
        match=r"column 9: .*program input 'code' is read as Fin 4 here but as Fin 3",
    ):
        _released(source)


def test_an_integer_outside_the_classes_is_noted_and_refused_as_it_runs() -> None:
    """v0.97.0 gave both programs the log density -inf there."""
    header = OBSERVED_LET.replace("codes : Int[Fin N]", "code : Int, w : Real[Fin N]")
    declared = header + "    observe code <- Categorical(probs=law)\n    return code\n"
    for source, data in (
        (CHAIN, {**CHAIN_DATA, "codes": [0, 3, 1]}),
        (declared, {"trial": [0.0], "code": 3, "w": [1.0], "law": [0.2, 0.3, 0.5]}),
    ):
        result = _released(source)
        assert [
            note.message
            for note in result.notes
            if "an integer outside it is refused as the program runs" in note.message
        ] == [
            "`code` is read as an element of `Fin K`, so an integer outside it is "
            "refused as the program runs; v0.97.0 gave it the log density `-inf`"
        ]
        model = loads(result.files[0].source.decode())
        with pytest.raises(ExecutionFailure, match="outside Fin 3"):
            model.run("p", data=data)


UNNAMED_SIZE = """import std.weights as Weights

object Trial : FinSet 1

program seen[N : Nat](codes : Int[Fin N]) : Trial -> Int
    let code = codes[1]
    observe code <- Categorical(probs=law)
    let v = 0
    return v
"""


@pytest.mark.parametrize("statics", ["", "[3, 3]"], ids=["inferred", "listed"])
def test_a_call_of_a_program_given_a_static_parameter_still_checks(
    statics: str,
) -> None:
    """A call lists the size of the program's input, where the parameter stands."""
    source = (
        UNNAMED_SIZE
        + f"""
define read(codes : Int[Fin 3], law : Real[Fin 3]) : Int * LogWeight !{{}} =
    handle score with Weights.weigh in
        seen{statics}(codes, law)
"""
    )
    migrated = _released(source).files[0].source.decode()
    assert "program seen[N : Nat, K : Nat](codes : Int[Fin N])" in migrated
    assert f"seen{statics}(codes, law)" in migrated
    run = loads(migrated).run(
        "read", torch.tensor([0, 2, 1]), torch.tensor([0.2, 0.3, 0.5])
    )
    assert isinstance(run.value, tuple)
    assert float(torch.as_tensor(run.value[1])) == pytest.approx(
        math.log(0.5), abs=1e-6
    )


def test_a_draw_of_a_program_given_a_static_parameter_is_refused_at_the_draw() -> None:
    """A draw lists each static argument, and the hop does not choose one."""
    source = (
        UNNAMED_SIZE
        + """
program outer[N : Nat](codes : Int[Fin N]) : Trial -> Int
    let r <- program seen[N](codes) [law = law]
    return r
"""
    )
    with pytest.raises(
        MigrationError, match="list the number of classes after"
    ) as error:
        _released(source)
    place = source[: source.index("let r <-")].count("\n") + 1
    assert re.search(r"line (\d+), column 5: this step draws", str(error.value))
    assert f"line {place}, column 5" in str(error.value)


_RETURNED = """import std.weights as weights

object Trial : FinSet 1
object Cat : FinSet 3
object Out : Real 1

program seen(logits : Real[Fin 3], selected : Int) : Trial -> Cat
    observe selected <- Categorical(logits=logits)
    return selected

program pair(logits : Real[Fin 3], selected : Int) : Trial -> Cat * Out
    observe selected <- Categorical(logits=logits)
    let half = 0.5
    return (selected, half)

program drawn(logits : Real[Fin 3]) : Trial -> Cat
    let z <- sample Categorical(logits=logits)
    return z

program nested(logits : Real[Fin 3], selected : Int) : Trial -> Cat
    let inner <- program seen(logits, selected)
    return inner

define twice(x : Int) : Int !{} =
    return 2 * x

"""
"""Programs whose codomain holds the class they return, in v0.97.0's language."""

_DRAW = "    let k <- program seen(logits, selected)\n"
_CALL = "    let k <- seen(logits, selected)\n"
_SEEN = -0.4076059644443804
"""The log density of class 2 at logits 0, 1 and 2, as v0.97.0 gave it."""


@pytest.mark.parametrize(
    ("steps", "codomain", "value", "log_joint"),
    [
        (_DRAW + "    let v = k + 1\n    return v\n", "Out", 3, _SEEN),
        (_DRAW + "    let v = k / 2\n    return v\n", "Out", 1, _SEEN),
        (_DRAW + "    return k\n", "Out", 2, _SEEN),
        (_DRAW + "    return k\n", "Cat", 2, _SEEN),
        (_DRAW + "    return k\n", "Trial", 2, _SEEN),
        (
            "    let (k, h) <- program pair(logits, selected)\n"
            "    let v = (k + 1) * h\n    return v\n",
            "Out",
            1.5,
            _SEEN,
        ),
        (
            "    let k <- program drawn([0.0, 900.0, 0.0])\n"
            "    let v = k + 1\n    return v\n",
            "Out",
            2,
            0.0,
        ),
        (
            "    let k <- program nested(logits, selected)\n"
            "    let v = k + 1\n    return v\n",
            "Out",
            3,
            _SEEN,
        ),
        (_CALL + "    let v = k + 1\n    return v\n", "Out", 3, _SEEN),
        (_CALL + "    let v <- twice(k)\n    return v\n", "Out", 4, _SEEN),
        (
            "    let k <- nested(logits, selected)\n    let v = k + 1\n    return v\n",
            "Out",
            3,
            _SEEN,
        ),
    ],
)
def test_a_program_reads_the_class_another_returns_as_v0_97_0_did(
    steps: str, codomain: str, value: float, log_joint: float
) -> None:
    """The values and log densities are v0.97.0's own, of the same sources."""
    source = (
        _RETURNED
        + "export program outer(logits : Real[Fin 3], selected : Int) : "
        + f"Trial -> {codomain}\n{steps}"
    )
    migrated = _released(source).files[0].source.decode()
    assert "Trial -> Cat\n    observe selected" in migrated
    run = loads(migrated).run(
        "outer",
        data={
            "logits": torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64),
            "selected": 2,
        },
    )
    assert float(torch.as_tensor(run.value)) == value
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(log_joint, abs=1e-12)


@pytest.mark.parametrize(
    ("body", "result", "value"),
    [
        ("        seen(logits, selected)\n", "Int", 2),
        ("        nested(logits, selected)\n", "Int", 2),
        ("        let r <- seen(logits, selected)\n        return r + 1\n", "Int", 3),
        ("        let r <- seen(logits, selected)\n        return r / 2\n", "Int", 1),
        (
            "        let r : Int <- seen(logits, selected)\n        return r + 1\n",
            "Int",
            3,
        ),
        (
            "        let r <- seen(logits, selected)\n"
            "        let q <- seen(logits, r)\n        return q + r\n",
            "Int",
            4,
        ),
        (
            "        let r <- seen(logits, selected)\n        seen(logits, r)\n",
            "Int",
            2,
        ),
        ("        seen(logits, selected)\n        return 4\n", "Int", 4),
        (
            "        let r <- seen(logits, selected)\n        let v = int(r)\n"
            "        return v + r / 2\n",
            "Int",
            3,
        ),
        (
            "        let r <- pair(logits, selected)\n        return r[0] + 1\n",
            "Int",
            3,
        ),
        (
            "        let (a, b) <- pair(logits, selected)\n        return real(a + 1) * b\n",
            "Real",
            1.5,
        ),
        (
            "        if selected == 2 then\n            seen(logits, selected)\n"
            "        else\n            return 0\n",
            "Int",
            2,
        ),
    ],
)
def test_a_computation_reads_the_class_a_program_returns_as_v0_97_0_did(
    body: str, result: str, value: float
) -> None:
    """Every place a computation's call can stand, under a handler.

    The values are v0.97.0's own, of the same sources.
    """
    source = (
        _RETURNED
        + "define ran(logits : Real[Fin 3], selected : Int) : "
        + f"{result} * LogWeight !{{}} =\n    handle score with weights.weigh in\n{body}\n"
        + f"export define outer(logits : Real[Fin 3], selected : Int) : {result} !{{}} =\n"
        + "    let run <- ran(logits, selected)\n    return run[0]\n"
    )
    migrated = _released(source).files[0].source.decode()
    run = loads(migrated).run(
        "outer", torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64), 2
    )
    assert float(torch.as_tensor(run.value)) == value


_COMPOSED = """object Trial : FinSet 1
object Cat : FinSet 3

export program chosen(selected : Int) : Trial -> CODOMAIN
    observe selected <- Categorical(logits=[LOGITS])
    return selected
"""
_EMITTED = """
object Out : Real 1

morphism emit : Cat -> Out ~ Normal
define both = chosen >> emit
export both
"""
_ACROSS = "import file0 as a\n\nobject Cat : FinSet 3\n" + _EMITTED.replace(
    "= chosen", "= a.chosen"
)


@pytest.mark.parametrize("codomain", ["Cat", "Trial"])
@pytest.mark.parametrize("files", [1, 2])
@pytest.mark.parametrize(
    ("logits", "location"),
    [
        ("0.0, -900.0, -900.0", 100.0),
        ("-900.0, 0.0, -900.0", 200.0),
        ("-900.0, -900.0, 0.0", 300.0),
    ],
)
def test_a_composed_program_runs_the_next_kernel_at_its_class(
    tmp_path: Path, codomain: str, files: int, logits: str, location: float
) -> None:
    """The locations are v0.97.0's own, at a codomain of either size.

    v0.97.0 compared no sizes and ran the next kernel at the class. A codomain
    of the class's size keeps the class, and one of another size takes its
    position.
    """
    source = _COMPOSED.replace("CODOMAIN", codomain).replace("LOGITS", logits)
    # One export a file, so that a loaded file's morphism is the composite.
    alone = source.replace("export program", "program") + _EMITTED
    sources = (alone,) if files == 1 else (source, _ACROSS)
    migrated = _released(*sources).files
    held = "Cat" if codomain == "Cat" else "Int"
    assert f"(selected : Fin 3) : Trial -> {held}\n".encode() in migrated[0].source
    for item in migrated:
        (tmp_path / item.path).write_bytes(item.source)
    both = load(tmp_path / migrated[-1].path).morphism
    ((_, table),) = both.named_parameters()
    with torch.no_grad():
        # One row a class: the location, and a scale that leaves no spread.
        table.copy_(torch.tensor([[100.0, -20.0], [200.0, -20.0], [300.0, -20.0]]))
    drawn = both.rsample(torch.zeros(2, dtype=torch.long))
    assert drawn.tolist() == [[location], [location]]


@pytest.mark.parametrize("before", [False, True])
@pytest.mark.parametrize("held", [True, False])
def test_a_caller_in_another_file_reads_the_position(before: bool, held: bool) -> None:
    """The class stays where the codomain holds it, whatever file calls it.

    A codomain of another size takes the integer, which its caller then reads
    as it is. The check stops at the first program whose codomain it refuses,
    and reports the later ones all the same.
    """
    called = _RETURNED.replace("\nprogram seen", "\nexport program seen")
    if not held:
        called = called.replace(
            "Trial -> Cat\n    observe selected <- Categorical(logits=logits)\n    return",
            "Trial -> Trial\n    observe selected <- Categorical(logits=logits)\n    return",
        )
    if before:
        called = called.replace(
            "export program seen",
            "program first(logits : Real[Fin 3], selected : Int) : Trial -> Trial\n"
            "    observe selected <- Categorical(logits=logits)\n"
            "    return selected\n\nexport program seen",
        )
    caller = (
        "import file0 as held\nimport std.weights as weights\n\n"
        "define ran(logits : Real[Fin 3], selected : Int) : Int * LogWeight !{} =\n"
        "    handle score with weights.weigh in\n"
        "        held.seen(logits, selected)\n\n"
        "export define outer(logits : Real[Fin 3], selected : Int) : Int !{} =\n"
        "    let run <- ran(logits, selected)\n    return run[0]\n"
    )
    migrated = _released(called, caller).files[1].source.decode()
    assert ("        let seen_class <- held.seen(" in migrated) == held
    assert ("        return int(seen_class)\n" in migrated) == held
    assert ("        held.seen(" in migrated) != held


_READ = """object Trial : FinSet 1
object Out : Real 1

export program chosen(selected : Int) : Trial -> Out
    observe selected <- Categorical(logits=[-900.0, 0.0, -900.0])
    let loc = 100.0 * real(selected)
    return loc

export program outer(selected : Int) : Trial -> Out
    let k <- program chosen(selected)
    return k

morphism wide : Out -> Out ~ Normal
define both = chosen >> wide
"""


def test_the_position_is_bound_where_a_composite_draws_the_class() -> None:
    """A composite supplies no data, so the observation draws the class.

    v0.97.0 gave 100 for each row of the composed program, and 200 for class
    2 given to the exported program and to the one that draws it.
    """
    migrated = _released(_READ).files[0].source.decode()
    assert (
        "    observe selected <- Categorical(logits=[-900.0, 0.0, -900.0])\n"
        "    let selected_position = int(selected)\n"
    ) in migrated
    both = Compiler(parse(migrated)).compile_env()["both"]
    assert both.left.rsample(torch.zeros(2, dtype=torch.long)).tolist() == [100.0] * 2
    program = loads(migrated)
    for name in ("chosen", "outer"):
        value = program.run(name, data={"selected": 2}).value
        assert float(torch.as_tensor(value)) == 200.0


def test_the_position_is_bound_first_when_a_read_precedes_the_observation() -> None:
    """The datum is supplied, so it is read before the step that scores it."""
    observe, read = (
        "    observe selected <- Categorical(logits=[-900.0, 0.0, -900.0])\n",
        "    let loc = 100.0 * real(selected)\n",
    )
    source = _READ.replace(observe + read, read + observe).partition("\nmorphism")[0]
    migrated = _released(source).files[0].source.decode()
    assert (
        "Trial -> Out\n    let selected_position = int(selected)\n    let loc"
        in migrated
    )
    value = loads(migrated).run("chosen", data={"selected": 2}).value
    assert float(torch.as_tensor(value)) == 200.0


def test_a_composite_that_reads_a_datum_before_drawing_it_has_no_value() -> None:
    """No step has drawn the class where it is read, at either release.

    v0.97.0 refused to sample the same composite with this text, about the
    name the source reads.
    """
    observe, read = (
        "    observe selected <- Categorical(logits=[-900.0, 0.0, -900.0])\n",
        "    let loc = 100.0 * real(selected)\n",
    )
    migrated = _released(_READ.replace(observe + read, read + observe)).files[0]
    both = Compiler(parse(migrated.source.decode())).compile_env()["both"]
    with pytest.raises(CompileError, match="undefined variable 'selected'"):
        both.rsample(torch.zeros(2, dtype=torch.long))
