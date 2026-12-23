"""The first-order translation agrees with the reference machine.

Each program is run three ways: on the reference machine as written, and
on the reference machine after the translation with each strategy,
specialization and defunctionalization. The values must agree exactly,
the translated module must hold no row, record, variant, or function, and
it must check. A program with draws is also compiled, and its log joint
compared with the reference machine's at the same sites.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers._values import HeldValue
from quivers.cli import main as qvr
from quivers.continuous import MonadicProgram
from quivers.dsl import Compiler, check_module_language, loads, parse
from quivers.dsl.modules import interpret_source
from quivers.effects.checked_program import CheckedProgram
from quivers.qiec import run_named
from quivers.qiec.elimination import (
    EliminationError,
    Strategy,
    eliminate,
    first_order_module,
    is_first_order,
    nodes,
)
from quivers.qiec.module import QiecModule, validate_module
from quivers.qiec.terms import Call, Case, ConstructorValue
from quivers.qiec.types import AbstractAxisExtent, VariantType
from tests.dsl.test_alphabets_in_generic_code import _COMPOSE
from tests.dsl.test_function_values import (
    COLLECTIONS,
    DYNAMIC,
    HIGHER_ORDER,
    LOCAL,
    TALLY,
)
from tests.dsl.test_records_and_variants import RECORDS, ROW_POLYMORPHIC, SCORER

GENERIC_BOX = """
family Box[A : Type] : Type
    constructor Boxed : A -> Box[A]

define pack[A : Type](value : A) : Box[A] !{} =
    return Boxed(value)

define unpack[A : Type](box : Box[A]) : A !{} =
    case box motive => A
        Boxed(value) =>
            return value
"""

GENERIC_CLOSURES = (
    GENERIC_BOX
    + """
define choose(offset : Real, add_offset : Bool) : Box[Real -> Real !{}] !{} =
    if add_offset then
        pack[Real -> Real !{}](value -> value + offset)
    else
        pack[Real -> Real !{}](value -> value * offset)

define main() : Real !{} =
    let first <- choose(3.0, true)
    let second <- choose(4.0, false)
    let add <- unpack[Real -> Real !{}](first)
    let multiply <- unpack[Real -> Real !{}](second)
    let two <- pack[Real](2.0)
    let constant <- unpack[Real](two)
    let left <- add(constant)
    let right <- multiply(constant)
    return left + right
"""
)

GENERIC_EFFECTFUL_CLOSURES = GENERIC_BOX + TALLY.replace(
    """define make() : Real -> Real !{tally} !{} =
    return x -> ticking(x)""",
    """define make(offset : Real) : Box[Real -> Real !{tally}] !{} =
    pack[Real -> Real !{tally}](x -> ticking(x + offset))""",
).replace(
    """    let f <- make()
    handle tally""",
    """    let wrapped <- make(1.0)
    let f <- unpack[Real -> Real !{tally}](wrapped)
    handle tally""",
)

PROGRAMS = {
    "static": HIGHER_ORDER,
    "dynamic": DYNAMIC,
    "effectful": TALLY,
    "generic_closures": GENERIC_CLOSURES,
    "generic_effectful_closures": GENERIC_EFFECTFUL_CLOSURES,
    "local": LOCAL,
    "collections": COLLECTIONS,
    "scorer": SCORER,
    "rows": ROW_POLYMORPHIC,
    "records": RECORDS,
}


def _module(source: str) -> QiecModule:
    """The checked module of a source."""
    module = Compiler(parse(source), module_name="fo", file_path="fo.qvr").qiec_module
    assert module is not None
    return module


_STRATEGIES: tuple[Strategy, ...] = ("specialize", "defunctionalize")


def _integer(value: HeldValue) -> int:
    """A returned integer, held as a tensor of rank zero.

    Parameters
    ----------
    value : HeldValue
        The value a run returned.

    Returns
    -------
    int
        Its integer.
    """
    assert isinstance(value, torch.Tensor) and value.dim() == 0
    return int(value.item())


def _flat(value: HeldValue) -> list[float]:
    """A returned value as a flat list of floats."""
    if isinstance(value, tuple):
        return [item for part in value for item in _flat(part)]
    assert isinstance(value, torch.Tensor | int | float)
    return [float(value)]


@pytest.mark.parametrize("name", sorted(PROGRAMS))
@pytest.mark.parametrize("strategy", _STRATEGIES)
def test_the_translation_agrees_with_the_reference_machine(
    name: str, strategy: Strategy
) -> None:
    module = _module(PROGRAMS[name])
    expected = _flat(run_named(module, "main").value)
    translated = eliminate(module, strategy=strategy)
    assert _flat(run_named(translated.module, "main").value) == expected


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_the_translation_is_first_order_and_checks(name: str) -> None:
    module = _module(PROGRAMS[name])
    assert not is_first_order(module)
    for strategy in _STRATEGIES:
        translated = eliminate(module, strategy=strategy).module
        assert is_first_order(translated)
        validate_module(translated)


def test_a_first_order_module_is_its_own_translation() -> None:
    module = _module("define main() : Real !{} =\n    return 1.0\n")
    assert is_first_order(module)
    assert first_order_module(module) is module


def test_first_order_translation_erases_a_variant_inside_an_abstract_shape() -> None:
    """A functor's comprehension and its tensor type use the same axis."""
    module = check_module_language(interpret_source(_COMPOSE))
    assert module is not None
    assert any(
        isinstance(node, AbstractAxisExtent) and isinstance(node.axis, VariantType)
        for node in nodes(module)
    )

    translated = first_order_module(module)
    assert is_first_order(translated)
    assert any(isinstance(node, AbstractAxisExtent) for node in nodes(translated))
    assert not any(isinstance(node, VariantType) for node in nodes(translated))


def test_a_program_applies_closures_passed_through_a_generic_family() -> None:
    source = (
        GENERIC_CLOSURES
        + """
object Trial : FinSet 1
object Result : Real 1

program boxed : Trial -> Result
    let value <- main()
    return value

export boxed
"""
    )
    assert _flat(loads(source).run("boxed").value) == [13.0]


def test_a_generic_box_keeps_effects_at_the_point_of_application() -> None:
    module = first_order_module(_module(GENERIC_EFFECTFUL_CLOSURES))
    assert _flat(run_named(module, "main").value) == [10.0, 7.0]


def _closure_cases(module: QiecModule) -> int:
    """How many cases dispatch on a closure family."""
    closures = {
        family.id for family in module.families if family.name.startswith("__Closure")
    }
    constructors = {item.id for item in module.constructors if item.family in closures}
    return sum(
        1
        for computation in module.computations
        for node in nodes(computation.body)
        if isinstance(node, Case)
        and node.branches
        and node.branches[0].constructor in constructors
    )


def test_specialization_leaves_no_closure_where_functions_are_static() -> None:
    module = _module(LOCAL)
    specialized = eliminate(module, strategy="specialize").module
    defunctionalized = eliminate(module, strategy="defunctionalize").module
    assert _closure_cases(specialized) == 0
    assert not any(
        family.name.startswith("__Closure") for family in specialized.families
    )
    assert _closure_cases(defunctionalized) > 0


def test_a_function_chosen_at_run_time_is_dispatched_on_its_constructor() -> None:
    specialized = eliminate(_module(DYNAMIC), strategy="specialize").module
    assert _closure_cases(specialized) > 0
    assert any(
        isinstance(node, ConstructorValue)
        for computation in specialized.computations
        for node in nodes(computation.body)
    )


def test_templates_are_specialized_once_per_row() -> None:
    translated = eliminate(_module(ROW_POLYMORPHIC))
    assert set(translated.templates) == {"get_prior", "merge"}
    names = {computation.name for computation in translated.module.computations}
    assert "get_prior" not in names
    assert {translated.source_name(name) for name in names} >= {"get_prior", "merge"}
    copies = [name for name in names if translated.source_name(name) == "get_prior"]
    assert len(copies) == 3


def test_polymorphic_recursion_over_rows_is_refused() -> None:
    module = _module(
        """
define grow[r : Row](x : {| r}, n : Int) : Int !{} =
    if n <= 0 then
        return 0
    else
        let y <- grow({wrapped = n}, n - 1)
        return y

define main() : Int !{} =
    let r <- grow({start = 1}, 2)
    return r
"""
    )
    assert _flat(run_named(module, "main").value) == [0.0]
    with pytest.raises(EliminationError, match="polymorphic recursion"):
        eliminate(module)


DRAWING = """
define noisy(scale : Real) : Real -> Real !{random} !{} =
    return x -> jitter(x, scale)

define jitter(x : Real, s : Real) : Real !{random} =
    let z <- perform random.sample[Real](site("z"), Normal(loc=x, scale=s))
    return z

define pick(flag : Bool) : Real -> Real !{} =
    if flag then
        return x -> x + 1.0
    else
        return x -> x * 2.0

define width(base : Real) : Real !{random} =
    let f <- noisy(0.5)
    let g <- pick(base > 1.0)
    let w <- f(base)
    let v <- g(w)
    return v

object Trial : FinSet 4
object Val : Real 1

program drawing : Trial -> Val
    let base <- sample HalfNormal(scale=1.0)
    let w <- width(base)
    observe y : Trial <- Normal(loc=0.0, scale=w)
    return base

export drawing
"""

_Y4 = (0.4, -0.3, 0.9, 0.2)


@pytest.mark.parametrize(("base", "z"), [(0.7, 0.9), (1.4, 2.2)])
def test_a_compiled_program_with_closures_has_the_reference_log_joint(
    base: float, z: float
) -> None:
    sites = {"base": base, "z": z}
    log_joint = (
        loads(DRAWING).run("drawing", data={"y": _Y4}, sites=sites, seed=0).log_joint
    )
    assert log_joint is not None
    reference = float(log_joint)
    program = loads(DRAWING).morphism
    assert isinstance(program, MonadicProgram)
    compiled = float(
        program.log_joint(
            torch.zeros(1, 1),
            {
                "base": torch.tensor([base]),
                "z": torch.tensor([z]),
                "y": torch.tensor(_Y4),
            },
        ).sum()
    )
    assert compiled == pytest.approx(reference, rel=1e-5)
    scale = z + 1.0 if base > 1.0 else 2.0 * z

    def f64(value: float | tuple[float, ...]) -> torch.Tensor:
        return torch.tensor(value, dtype=torch.float64)

    oracle = (
        torch.distributions.HalfNormal(f64(1.0)).log_prob(f64(base))
        + torch.distributions.Normal(f64(base), f64(0.5)).log_prob(f64(z))
        + torch.distributions.Normal(f64(0.0), f64(scale)).log_prob(f64(_Y4)).sum()
    )
    assert reference == pytest.approx(float(oracle), rel=1e-12)


@pytest.mark.parametrize("name", ["records", "first_order"])
@pytest.mark.parametrize("first", [0, 1])
def test_equal_modules_never_share_a_translation(name: str, first: int) -> None:
    source = (
        PROGRAMS[name]
        if name in PROGRAMS
        else "define main() : Real !{} =\n    return 1.0\n"
    )
    modules = (_module(source), _module(source))
    assert modules[0] == modules[1] and modules[0] is not modules[1]
    order = (modules[first], modules[1 - first])
    results = [eliminate(module).module for module in order]
    assert results[0] is not results[1]
    assert {id(item) for item in results[0].computations}.isdisjoint(
        id(item) for item in results[1].computations
    )
    for module, result in zip(order, results, strict=True):
        if is_first_order(module):
            assert result is module
        assert eliminate(module).module is result


INDEXED = """
index Ty = E | T

family Ar(t : Ty) : Type
    constructor EA : Ar(E)
    constructor TA : Ar(T)

family Wraps : Type
    constructor Done : Wraps
    constructor More[hidden : Ty] : Ar(hidden) * Int * Wraps -> Wraps

family Chain(t : Ty) : Type
    constructor End : Chain(E)
    constructor Link[u : Ty, v : Ty] : Ar(v) * Chain(u) -> Chain(v)

family Box(t : Ty) : Type
    constructor Boxed[index : Ty] : Int * Ar(index) -> Box(index)

define use[b : Ty](k : Ar(b)) : Int !{} =
    case k
        EA =>
            return 1
        TA =>
            return 2

define apply_to(op : Int -> Int !{}, n : Int) : Int !{} =
    let r <- op(n)
    return r * 10 + n
"""

PATTERN_BOUND = """
define coordinated[a : Ty](k : Ar(a), c : Int) : Int !{} =
    let shifted <- apply_to(x -> x * 100 + c, c)
    let tagged <- apply_to(x -> use(k), c)
    return shifted * 100 + tagged

define total(ws : Wraps) : Int !{} =
    case ws
        Done =>
            return 0
        More[h](k, c, rest) =>
            let here <- coordinated[h](k, c)
            let later <- total(rest)
            return here + later * 1000000

define main() : Int !{} =
    let r <- total(More(TA, 3, More(EA, 4, Done)))
    return r
"""

INDEX_RECURSION = """
define walk[a : Ty](chain : Chain(a)) : Int !{} =
    case chain
        End =>
            return 0
        Link[u, v](k, rest) =>
            let here <- apply_to(x -> use(k), 1)
            let later <- walk[u](rest)
            return here + later * 100

define main() : Int !{} =
    let r <- walk[T](Link(TA, Link(EA, End)))
    return r
"""

SKOLEM_CAPTURE = """
define f[a : Ty](x : Box(a)) : Int !{} =
    let Boxed(m, k) = x
    let r <- apply_to(j -> use(k), m)
    return r

define main() : Int !{} =
    let left <- f[T](Boxed(4, TA))
    let right <- f[E](Boxed(5, EA))
    return left * 1000 + right
"""

SKOLEM_CAPTURE_IN_TEMPLATE = """
define g[a : Ty](x : Box(a), h : Ar(a) -> Int !{}) : Int !{} =
    let Boxed(m, k) = x
    let r <- apply_to(j -> use(k), m)
    let s <- h(k)
    return r * 10 + s

define main() : Int !{} =
    let left <- g[T](Boxed(4, TA), y -> use(y))
    let right <- g[E](Boxed(6, EA), y -> use(y))
    return left * 10000 + right
"""

BINDER_CAPTURE_IN_GROUP = """
define repeat_use[a : Ty](k : Ar(a), n : Int) : Int !{} =
    let r <- count(n)
    return r
where
    define count(m : Int) : Int !{} =
        if m == 0 then
            let u <- use(k)
            return u
        else
            let rest <- count(m - 1)
            return rest + 10

define main() : Int !{} =
    let first <- repeat_use[T](TA, 3)
    let second <- repeat_use[E](EA, 2)
    return first * 100 + second
"""


def _existential_closures(module: QiecModule) -> int:
    """How many closure constructors bind static variables existentially."""
    closures = {
        family.id for family in module.families if family.name.startswith("__Closure")
    }
    return sum(
        1 for item in module.constructors if item.family in closures and item.telescope
    )


@pytest.mark.parametrize(
    ("body", "expected", "templates", "existential"),
    [
        pytest.param(PATTERN_BOUND, 404414303323, (), True, id="pattern-bound-statics"),
        pytest.param(
            INDEX_RECURSION, 1121, (), True, id="recursion-at-subterm-indices"
        ),
        pytest.param(SKOLEM_CAPTURE, 24015, (), True, id="lambda-captures-skolem"),
        pytest.param(
            SKOLEM_CAPTURE_IN_TEMPLATE,
            2420161,
            ("g",),
            False,
            id="template-captures-skolem",
        ),
        pytest.param(
            BINDER_CAPTURE_IN_GROUP, 3221, (), True, id="group-captures-binder"
        ),
    ],
)
def test_functions_over_indexed_families_agree_with_the_reference_machine(
    body: str, expected: int, templates: tuple[str, ...], existential: bool
) -> None:
    """Statics bound by patterns or kept by a generic computation translate.

    A computation whose function types are closed keeps its static
    binders, so it is called at a pattern's skolems, and recurses at the
    indices of its subterms, with no copy per index; a function capturing
    a value typed at a binder or a skolem closes over it existentially,
    unless specialization closes the skolem, as ``index = a`` at ``a = T``
    does in the template ``g``.
    Each program gives the reference machine's value as written and
    after either translation, which is first order and checks.
    """
    module = _module(INDEXED + body)
    assert _integer(run_named(module, "main").value) == expected
    for strategy in _STRATEGIES:
        translated = eliminate(module, strategy=strategy)
        assert translated.templates == templates
        assert is_first_order(translated.module)
        validate_module(translated.module)
        assert _integer(run_named(translated.module, "main").value) == expected
    closures = _existential_closures(
        eliminate(module, strategy="defunctionalize").module
    )
    assert bool(closures) is existential


def test_a_generic_computation_is_called_at_a_patterns_skolems() -> None:
    """The consumer calls the one generic copy at the skolem its arm binds."""
    translated = eliminate(_module(INDEXED + PATTERN_BOUND)).module
    by_name = {item.name: item for item in translated.computations}
    assert [binder.name for binder in by_name["coordinated"].telescope] == ["a"]
    (call,) = (
        node
        for node in nodes(by_name["total"].body)
        if isinstance(node, Call) and node.name == "coordinated"
    )
    assert [type(argument).__name__ for argument in call.static_arguments] == [
        "IndexVariable"
    ]


GRADIENT = """
define apply_real(op : Real -> Real !{}, v : Real) : Real !{} =
    let r <- op(v)
    return r

define weight_of[b : Ty](k : Ar(b), x : Real) : Real !{} =
    let n <- use(k)
    return x * n

define weigh[a : Ty](k : Ar(a), w : Real) : Real !{} =
    apply_real(x -> weight_of(k, x * w), w)

define weigh_all(ws : Wraps, w : Real) : Real !{} =
    case ws
        Done =>
            return 0.0
        More[h](k, c, rest) =>
            let here <- weigh[h](k, w)
            let later <- weigh_all(rest, w)
            return here + later * 2.0

define main(w : Real) : Real !{} =
    weigh_all(More(TA, 3, More(EA, 4, Done)), w)
"""


def test_a_closure_over_a_pattern_bound_index_keeps_the_gradient() -> None:
    """The translated closure computes the value and gradient of the source.

    ``main(w)`` is ``2 w^2 + 2 w^2 = 4 w^2`` (``use`` gives 2 for ``TA``
    and 1 for ``EA``), whose derivative at ``w = 1.5`` is ``12``.
    """
    module = _module(INDEXED + GRADIENT)
    for checked in (
        module,
        *(eliminate(module, strategy=strategy).module for strategy in _STRATEGIES),
    ):
        weight = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
        value = run_named(checked, "main", (weight,)).value
        assert isinstance(value, torch.Tensor)
        value.backward()
        assert float(value.detach()) == 9.0
        assert weight.grad is not None
        assert float(weight.grad) == 12.0


REFUSED = """
define pick[b : Ty](k : Ar(b), f : Ar(b) -> Int !{}) : Int !{} =
    let r <- f(k)
    return r

define total(ws : Wraps) : Int !{} =
    case ws
        Done =>
            return 0
        More[h](k, c, rest) =>
            let here <- pick[h](k, use)
            let later <- total(rest)
            return here + later * 10

define main() : Int !{} =
    let r <- total(More(TA, 3, More(EA, 4, Done)))
    return r
"""

REFUSED_FUNCTION = """
define total(ws : Wraps) : Int !{} =
    case ws
        Done =>
            return 0
        More[h](k, c, rest) =>
            let f : Ar(h) -> Int !{} = y -> use(y)
            let here <- f(k)
            let later <- total(rest)
            return here + later * 10

define main() : Int !{} =
    let r <- total(More(TA, 3, More(EA, 4, Done)))
    return r
"""


def _line_of(source: str, text: str) -> int:
    """The one-based line of the only line of a source holding a text."""
    (line,) = (
        number
        for number, content in enumerate(source.splitlines(), start=1)
        if text in content
    )
    return line


@pytest.mark.parametrize(
    ("body", "culprit", "message"),
    [
        pytest.param(
            REFUSED,
            "let here <- pick[h](k, use)",
            "calls template 'pick' at [hidden] for its binders [b], which are not "
            "closed",
            id="template-at-a-skolem",
        ),
        pytest.param(
            REFUSED_FUNCTION,
            "y -> use(y)",
            "of type Ar[hidden] -> Int, which mentions a static variable bound by "
            "a pattern",
            id="function-typed-at-a-skolem",
        ),
    ],
)
def test_a_function_type_at_a_skolem_is_refused_where_it_is_written(
    body: str, culprit: str, message: str
) -> None:
    """A closure family exists only for a closed function type.

    Calling a template whose binder a function type mentions at a
    pattern's skolem, or building a function whose own type mentions
    one, has no first-order form. The program still runs on the reference
    machine; the refusal names the computation and is located at the call
    or the function.
    """
    source = INDEXED + body
    module = _module(source)
    assert _integer(run_named(module, "main").value) == 12
    with pytest.raises(EliminationError) as caught:
        eliminate(module)
    error = caught.value
    assert error.computation == "total"
    assert message in error.reason
    assert error.origin is not None
    assert error.origin.line == _line_of(source, culprit)
    assert f"fo.qvr:{error.origin.line}:" in str(error)


PROGRAMS_OF_REFUSED = (
    INDEXED
    + REFUSED
    + """
object Trial : FinSet 1
object Result : Real 1

program counted : Trial -> Result
    let n <- main()
    return n

program composed : Trial -> Result
    let m <- program counted()
    return m

export composed
"""
)


def test_a_refused_module_keeps_its_located_refusal_where_its_programs_compile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The refusal is kept, located at the call, for a fit.

    A program whose call has no compiled form runs on the reference
    machine and keeps the reason at the first step of its body; a program
    that draws from it lowers the drawn body's calls as compiling it does,
    so it keeps the same located reason, runs on the reference machine,
    and passes `qvr check`, which notes the reason at the call.
    """
    line = _line_of(PROGRAMS_OF_REFUSED, "let n <- main()")
    composed = loads(PROGRAMS_OF_REFUSED)
    program = composed.morphism
    assert isinstance(program, CheckedProgram)
    message = str(program.refusal)
    assert message.startswith(
        f"line {line}, col 4: program 'counted' cannot be fit on the compiled runtime"
    )
    assert "computation 'total': calls template 'pick'" in message
    assert _flat(composed.run("composed").value) == [12.0]

    alone = PROGRAMS_OF_REFUSED.replace("export composed", "export counted")
    alone = alone[: alone.index("program composed")] + "export counted\n"
    assert _flat(loads(alone).run("counted").value) == [12.0]

    path = tmp_path / "refused.qvr"
    path.write_text(PROGRAMS_OF_REFUSED)
    assert qvr(["check", str(path)]) == 0
    output = capsys.readouterr().err
    assert "error[" not in output
    for name in ("counted", "composed"):
        note = next(
            row for row in output.splitlines() if f"program {name!r} runs as" in row
        )
        assert note.startswith(f"{path}:{line}:4: note[checked-program]: ")
        assert "program 'counted' cannot be fit on the compiled runtime" in note
        assert "computation 'total': calls template 'pick'" in note
    assert "Traceback" not in output
